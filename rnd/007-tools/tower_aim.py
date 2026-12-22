"""물기 직전과 놓기 직전에 가까이서 재어, 그만큼 옮겨 움직이기 (갈래 007, 2026-12-23).

믿는 탑은 멀리서 본 사진으로 맞춘 것이고, 실물 팔은 셈한 자리에서 자세마다 다르게 몇 mm 벗어나 선다 (12-13 실물 장 90여 장: 옆 -9 ~ +4.5,
위아래 -3 ~ +2 mm). 도구로 밀 때는 그 앞에서 재어 고쳤는데(`tower_near`), 맨 손가락으로 물 때와 위에 놓을 때는 셈한 자리로 그냥 갔다. 그
틀림을 넣은 리허설에서는 도구로 민 블록이 네 판 모두 둘 가운데 하나는 떨어졌다 (12-23 e0·e2·e4·e5). 손을 대는 자리는 닿기 직전에 가까이서
직접 잰 것을 쓴다 (일하는 원칙 3).

- `Aim`: 게임과 로봇 사이의 얇은 층. 게임은 믿는 탑의 좌표로 말하고, 로봇에는 잰 벗어남(`off`)만큼 옮긴 자리를 보낸다. 로봇이 피해 갈 장면의
  탑도 같이 옮긴다. 물기 출발 자세에 서면 스스로 재고, 놓기 앞에서는 게임이 잰다 (`ToolGame.near_first`). 다른 보기 자세로 가면 도로 0이다:
  벗어나는 양은 자세마다 다르다.
- `measure`: 선 자리에서 찍은 장으로 그 벗어남을 낸다. 탑 면(`tower_near.look`)으로 재고, 물 블록은 그 옆면으로도 직접 잰다
  (`tower_near.block_offset`). 못 읽은 것은 0이고, 다 못 읽으면 None이다: 그때는 지금까지처럼 셈한 자리로 간다.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import tower_near as tn  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from numpy.typing import NDArray

from horilab_msgs import Ask, Pose
from horilab_robot import (
    Attach,
    Box,
    Chain,
    Go,
    Grip,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    Named,
    PathTo,
    RobotState,
    SceneSet,
    ToPose,
)
from horilab_vision.depth import median_depth
from jenga_skills.names import TOWER

F = NDArray[np.float64]
UP = np.array([0.0, 0.0, 1.0])

GRAB, PLACE = "jenga/잡기/", "jenga/놓기/"
"""물기와 놓기 출발 자세의 이름 앞"""
LIMIT_MM = (12.0, 6.0, 12.0)
"""이보다 크게 벗어나 보이면(옆, 위, 앞뒤) 잘못 잰 것으로 본다 (12-13 실물에서 가장 큰 것: 옆 9, 위아래 3 mm)"""
AGREE_MM = 6.0
"""블록의 옆면으로 잰 것이 탑 면으로 잰 것과 이보다 다르면 다른 것을 본 것이다: 탑 면으로 잰 것을 쓴다"""
SHOTS = 4
EXPOSURES_US = (20000.0, 45848.0, 5000.0)
"""앞에서 잘 읽힌 노출로 못 읽으면 차례대로 해 보는 노출"""
ENOUGH_LAYERS, ENOUGH_SEAMS = 3, 3
"""이만큼 읽히면 다른 노출을 해 보지 않는다"""


def _pose(pose: Pose, off_m: F) -> Pose:
    xyz = np.asarray(pose.xyz_mm, float) + off_m * 1e3
    return Pose(xyz_mm=[float(v) for v in xyz], quat_xyzw=list(pose.quat_xyzw))


def _box(box: Box, off_m: F) -> Box:
    return box.model_copy(update={"pose": _pose(box.pose, off_m)})


def shifted[Q: Ask](q: Q, off_m: F) -> Q:
    """믿는 탑의 좌표로 한 물음을 로봇의 좌표로: 자리가 든 것은 off_m만큼 옮긴다. 이름 자세와 관절 각은 그대로다."""
    if not off_m.any():
        return q
    if isinstance(q, PathTo | Go):
        if not isinstance(q.to, ToPose):
            return q
        to = q.to.model_copy(update={"pose": _pose(q.to.pose, off_m)})
        return q.model_copy(update={"to": to})
    if isinstance(q, Line | GuardedLine):
        leave = None if q.exit_to is None else _pose(q.exit_to, off_m)
        return q.model_copy(update={"to": _pose(q.to, off_m), "exit_to": leave})
    if isinstance(q, Attach):
        return q.model_copy(update={"box": _box(q.box, off_m)})
    if isinstance(q, SceneSet) and q.group == TOWER:
        return q.model_copy(update={"boxes": {k: _box(b, off_m) for k, b in q.boxes.items()}})
    if isinstance(q, Chain):
        return q.model_copy(update={"steps": [shifted(s, off_m) for s in q.steps]})
    return q


def told(reply: object, off_m: F) -> object:
    """로봇의 답을 믿는 탑의 좌표로."""
    if off_m.any() and isinstance(reply, Moved | Guarded | RobotState) and reply.tcp is not None:
        return reply.model_copy(update={"tcp": _pose(reply.tcp, -off_m)})
    return reply


class Aim:
    """게임의 물음을 그 자리에서 잰 벗어남만큼 옮겨 로봇에 보낸다."""

    def __init__(
        self,
        answer: Callable[[Ask], object],
        scene: Callable[[], SceneSet],
        grab: Callable[[F], F | None],
        front: Callable[[F, int], F | None],
        open_mm: float,
    ) -> None:
        self.answer = answer
        self.scene = scene
        """믿는 탑의 장면"""
        self.grab = grab
        """물기 출발 자세(끝점)에 섰을 때 탑이 벗어나 보이는 양 [m]. 못 재면 None이다"""
        self.front = front
        """놓을 탑 앞에 섰을 때 (탑 면의 안쪽, 볼 층)"""
        self.open_mm = open_mm
        """물러 갈 때 손가락을 벌리는 폭. 재기 전에 벌린다: 오므린 손가락은 물 블록의 끝을 가린다 (12-23 리허설)"""
        self.off: F = np.zeros(3)
        """지금 자리에서 탑이 믿는 자리보다 벗어나 보이는 양 [m] (셀, 팔 셈의 좌표)"""

    def set(self, off_m: F) -> None:
        if (off_m == self.off).all():
            return
        self.off = off_m
        self.answer(shifted(self.scene(), off_m))

    def look(self, d: F, layer: int) -> bool:
        """놓을 탑 앞에 섰다: 재어 그 뒤의 움직임을 그만큼 옮긴다. 못 재면 거짓이고, 앞에서 잰 것을 그대로 둔다."""
        off = self.front(d, layer)
        if off is None:
            return False
        self.set(off)
        return True

    def __call__(self, q: Ask) -> object:
        reply = self.answer(shifted(q, self.off))
        if isinstance(q, PathTo) and isinstance(q.to, Named) and isinstance(reply, Moved):
            if q.to.name.startswith(GRAB):
                self.answer(Grip(action="move", width_mm=self.open_mm))
                off = None if reply.tcp is None else self.grab(reply.tcp.to_matrix())
                self.set(np.zeros(3) if off is None else off)
            elif not q.to.name.startswith(PLACE):
                self.set(np.zeros(3))
        return told(reply, self.off)


@dataclass(frozen=True)
class Pick:
    """물 블록."""

    T_block: F
    """믿는 자세"""
    end: F
    """나온 쪽 (단위, 길이 방향)"""
    out_mm: float
    look: F
    """도구 축"""


def agreed(near: tn.Near, block: tn.BlockSeen | None, d: F, end: F | None) -> F | None:
    """잰 것들을 모아 탑이 벗어나 보이는 양 [m, 셀]: 옆과 앞뒤는 물 블록의 옆면으로 잰 것이 먼저이고, 위는 층 사이 줄이 먼저다 (실물 장에서
    0.3 mm로 되풀이됐다). 둘이 크게 다르거나 하나만 읽혔으면 탑 면으로 잰 것을 쓴다. 아무것도 못 읽었으면 None이다."""
    side = np.cross(UP, d)
    tower = [near.side_mm, near.up_mm, near.ahead_mm]
    own: list[float | None] = [None, None, None]
    if block is not None and end is not None:
        if block.along_mm is not None:
            own[0] = block.along_mm * float(np.sign(end @ side))
        own[1] = block.up_mm
        own[2] = block.ahead_mm
    out: list[float | None] = []
    for k, (t, b) in enumerate(zip(tower, own, strict=True)):
        first, second = (t, b) if k == 1 else (b, t)
        if t is not None and b is not None and abs(t - b) > AGREE_MM:
            first = t
        value = first if first is not None else second
        out.append(None if value is None or abs(value) > LIMIT_MM[k] else value)
    if all(v is None for v in out):
        return None
    s, u, a = (0.0 if v is None else v for v in out)
    return (side * s + UP * u + d * a) * 1e-3


def measure(
    tool: Any,
    blocks: Mapping[tuple[int, int], F],
    d: F,
    layer: int,
    tag: str,
    pick: Pick | None = None,
) -> F | None:
    """선 자리에서 찍어, 탑이 믿는 자리(blocks)보다 벗어나 보이는 양 [m, 셀]. tool은 `push_tower.ToolArm`(settle, expose, sight, note,
    half, bare_us), d는 도구가 보는 탑 면의 안쪽, layer는 볼 층이다. 어떤 까닭으로든 못 재면 None이다: 판은 셈한 자리로 이어 간다."""
    try:
        return _measure(tool, blocks, d, layer, tag, pick)
    except Exception as error:
        tool.note(f"{tag}: 가까이서 재지 못했다 ({type(error).__name__} {error})")
        return None


def _measure(
    tool: Any,
    blocks: Mapping[tuple[int, int], F],
    d: F,
    layer: int,
    tag: str,
    pick: Pick | None,
) -> F | None:
    tool.settle()
    best: tuple[int, float, tn.Near, tn.BlockSeen | None] | None = None
    for us in dict.fromkeys((tool.bare_us, *EXPOSURES_US)):
        tool.expose(us)
        shots = tool.sight.shots(SHOTS, f"tool/aim/{tag}-{us / 1e3:.0f}ms")
        depth = median_depth(shots.depths)
        near = tn.look(depth, shots.images[-1], shots.K, shots.T_cam, blocks, tool.half, d, layer)
        block = None
        if pick is not None:
            block = tn.block_offset(
                depth,
                shots.K,
                shots.T_cam,
                pick.T_block,
                tool.half,
                pick.look,
                pick.end,
                pick.out_mm,
            )
        score = near.layers + near.seams + 3 * (block is not None)
        if best is None or score > best[0]:
            best = (score, us, near, block)
        clear = near.layers >= ENOUGH_LAYERS and near.seams >= ENOUGH_SEAMS
        if clear and (pick is None or block is not None):
            break
    assert best is not None
    _, tool.bare_us, near, block = best
    off = agreed(near, block, d, None if pick is None else pick.end)
    row: dict[str, Any] = {
        "side": near.side_mm,
        "up": near.up_mm,
        "ahead": near.ahead_mm,
        "layers": near.layers,
        "seams": near.seams,
    }
    if block is not None:
        row |= {
            "block_along": block.along_mm,
            "block_up": block.up_mm,
            "block_ahead": block.ahead_mm,
            "block_tall": block.tall_mm,
            "block_turn": block.turn_deg,
        }
    row = {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}
    move = (
        "못 잼: 셈한 자리로 간다" if off is None else f"{np.round(off * 1e3, 1).tolist()} mm 옮긴다"
    )
    tool.note(
        f"{tag}: 가까이서 잰 벗어남 {json.dumps(row, ensure_ascii=False)}"
        f" (노출 {tool.bare_us / 1e3:.0f} ms) → {move}"
    )
    return off
