"""물기 직전과 놓기 직전에 가까이서 재어, 그만큼 옮겨 움직이기 (갈래 007, 2026-12-23).

믿는 탑은 멀리서 본 사진으로 맞춘 것이고, 실물 팔은 셈한 자리에서 자세마다 다르게 몇 mm 벗어나 선다 (12-13 실물 장 90여 장: 옆 -9 ~ +4.5,
위아래 -3 ~ +2 mm). 도구로 밀 때는 그 앞에서 재어 고쳤는데(`tower_near`), 맨 손가락으로 물 때와 위에 놓을 때는 셈한 자리로 그냥 갔다. 그
틀림을 넣은 리허설에서는 도구로 민 블록이 네 판 모두 둘 가운데 하나는 떨어졌다 (12-23 e0·e2·e4·e5). 손을 대는 자리는 닿기 직전에 가까이서
직접 잰 것을 쓴다 (일하는 원칙 3).

- `Aim`: 게임과 로봇 사이의 얇은 층. 게임은 믿는 탑의 좌표로 말하고, 로봇에는 잰 벗어남(`off`)만큼 옮긴 자리를 보낸다. 로봇이 피해 갈 장면의
  탑도 같이 옮긴다. 물기 앞에서는 스스로 재고, 놓기 앞에서는 게임이 잰다 (`ToolGame.near_first`). 다른 보기 자세로 가면 도로 0이다: 벗어나는
  양은 자세마다 다르다.
- 물기 앞에서는 표의 출발 자세보다 더 물러난 곳(`behind`)에 서서 잰다. 출발 자세에서 카메라는 탑 면의 89 ~ 102 mm 앞에 비스듬히 서고,
  재려는 모서리는 76 ~ 90 mm 앞이다. 실물 카메라는 92 mm보다 가까운 것을 못 읽고 92 ~ 95 mm라는 틀린 값을 낸다 (12-05·12-13 실물 장
  376장).
- `measure`: 선 자리에서 찍은 장으로 그 벗어남을 낸다. 탑 면(`tower_near.look`)만 쓴다. 물 블록의 옆면은 실물 깊이가 11 mm까지 틀려(12-05)
  쓰지 않는다. 탑이 LIMIT_MM 넘게 벗어나 보이면 들어가지 않고 다시 둘러본다 (`Elsewhere`): 12-13 실물에서는 27 mm 끌려간 탑으로
  손가락이 그대로 들어가 블록이 떨어졌다.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import tower_near as tn  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from numpy.typing import NDArray

from horilab_msgs import Ask, Pose
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    Go,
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
SPARE_MM = 3.0
"""재러 설 때 모서리를 읽히는 거리(`tower_near.CLEAR_MM`)보다 이만큼 더 멀리 둔다"""
LIMIT_MM = 12.0
"""탑이 옆이나 앞뒤로 이보다 크게 벗어나 보이면 믿는 자리가 틀렸다 (팔만으로는 12-13 실물에서 가장 큰 것이 9 mm)"""
SURE_MM = 14.0
"""여기까지는 크게 벗어나 보여도 그 양은 맞다. 더 크면 재는 폭(`tower_near`: 앞뒤 15 mm)의 끝이라 얼마나 벗어났는지 모른다"""
SURE_SIDE_MM = 20.0
"""옆은 양쪽으로 여기까지 맞다 (`tower_near.look`이 찾는 폭을 읽은 자리로 옮겨 가며 읽는다)"""
UP_LIMIT_MM = 6.0
"""위아래로 이보다 크게 벗어나 보이면 이웃 층의 줄을 읽었을 수 있다 (층 사이 줄은 18.17 mm마다 같은 모양이다). 끝면의 홈으로 층까지 맞게
읽은 높이(`Near.sure_up`)는 `LIMIT_MM`까지 믿는다"""
SHOTS = 4
EXPOSURES_US = (20000.0, 45848.0, 5000.0)
"""앞에서 잘 읽힌 노출로 못 읽으면 차례대로 해 보는 노출"""
ENOUGH_LAYERS, ENOUGH_SEAMS = 2, 3
"""이만큼 읽히거나, 놓기 앞에서 받칠 층이 두 모서리로 읽히면 다른 노출을 해 보지 않는다"""


class Elsewhere(Exception):
    """탑이 믿는 자리에 없다: 그대로 들어가면 손가락으로 탑을 친다. 다시 둘러본다."""

    def __init__(
        self,
        why: str,
        off: F | None = None,
        near: tn.Near | None = None,
        sure: bool = False,
    ) -> None:
        super().__init__(why)
        self.off = off
        """잰 벗어남 [m, 셀]. 안 읽혔으면 None이다"""
        self.near = near
        self.sure = sure
        """다시 둘러봐도 같으면 로봇이 이만큼 옮긴다. 거짓이면 얼마나인지 못 믿을 만큼 큰 것이라 곁이 사진을 보고 골라야 쓴다"""


@dataclass(frozen=True)
class Found:
    """선 자리에서 잰 것. 앞 자리에서 잰 것이 있으면 합친 것이다."""

    near: tn.Near
    off: F | None
    """탑이 믿는 자리보다 벗어나 보이는 양 [m, 셀]. 옆도 앞뒤도 못 읽었거나, 벗어났지만 얼마나인지 모르면 None이다"""

    @property
    def whole(self) -> bool:
        """블록을 받칠 층을 두 모서리로 읽었다: 다른 곳에서 더 볼 것이 없다."""
        return self.off is not None and self.near.grade == 3

    @property
    def blank(self) -> bool:
        """탑의 옆도 앞뒤도 못 읽었다: 탑이 거기 없을 수도 있다."""
        return self.near.side_mm is None and self.near.ahead_mm is None


def joined(before: tn.Near | None, now: tn.Near) -> tn.Near:
    """앞 자리에서 잰 것과 지금 잰 것을 합친다: 옆과 앞뒤는 블록을 받칠 층을 더 잘 읽은 쪽, 같으면 끝면이 더 많은 층에서 읽힌 쪽을 쓰고, 거기서
    못 읽은 것은 다른 쪽으로 채운다."""
    if before is None:
        return now
    earlier = (before.grade, before.ends) > (now.grade, now.ends)
    first, second = (before, now) if earlier else (now, before)

    def pick(a: float | None, b: float | None) -> float | None:
        return b if a is None else a

    return replace(
        now,
        side_mm=pick(first.side_mm, second.side_mm),
        ahead_mm=pick(first.ahead_mm, second.ahead_mm),
        up_mm=pick(now.up_mm, before.up_mm),
        sure_up=before.sure_up if now.up_mm is None else now.sure_up,
        layers=first.layers,
        ends=first.ends,
        seams=max(now.seams, before.seams),
        grade=first.grade,
    )


def hand_eye() -> F:
    """도구 끝점에서 본 손목 카메라 (12-13 캘리브레이션 값): 도구 y로 67 mm 옆, 83 mm 뒤, 광축이 도구 쪽으로 19.6° 기운다. 장의 오른쪽이
    도구 y 쪽이다. 설 곳을 정하는 데와 가짜 장을 그리는 데만 쓴다: 재는 데는 그때그때의 캘리브레이션 값을 쓴다."""
    a = math.radians(19.6)
    T = np.eye(4)
    T[:3, 2] = (0.0, -math.sin(a), math.cos(a))
    T[:3, 1] = (-1.0, 0.0, 0.0)
    T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
    T[:3, 3] = np.array([1.8, 67.3, -82.9]) * 1e-3
    return T


def behind(tcp: F, blocks: Mapping[tuple[int, int], F], half_m: F, d: F, layer: int) -> F:
    """물기 출발 자세(tcp)에서 도구 축으로 물러나, 손목 카메라가 탑의 모서리를 읽을 수 있는 가장 가까운 끝점."""
    T_cam = tcp @ hand_eye()
    short = tn.CLEAR_MM + SPARE_MM - tn.corner_mm(T_cam, blocks, half_m, d, layer)
    away = tcp.copy()
    away[:3, 3] -= tcp[:3, 2] * max(short, 0.0) / float(tcp[:3, 2] @ T_cam[:3, 2]) * 1e-3
    return away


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
        start: Callable[[str], Pose | None],
        grab: Callable[[F], F | None],
        front: Callable[[F, tn.Carrier, Found | None], Found | None],
        choose: Callable[[F, tn.Carrier, Found | None], F | None],
        note: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.answer = answer
        self.note = note
        self.scene = scene
        """믿는 탑의 장면"""
        self.start = start
        """물기 출발 자세(이름)로 갈 때, 탑을 재러 설 끝점. 이번에는 재지 않을 것이면 None이다"""
        self.grab = grab
        """물 블록 앞(끝점)에 섰을 때 탑이 벗어나 보이는 양 [m]. 못 재면 None이다"""
        self.front = front
        """놓을 탑 앞에 섰을 때 (탑 면의 안쪽, 받칠 층, 앞 자리에서 잰 것)"""
        self.choose = choose
        """놓을 탑을 다 보고 난 뒤, 탑이 벗어나 있다고 보고 놓을 양 [m]. 물 때 잰 만큼이라고 보면 None이다"""
        self.off: F = np.zeros(3)
        """지금 자리에서 탑이 믿는 자리보다 벗어나 보이는 양 [m] (셀, 팔 셈의 좌표)"""

    def set(self, off_m: F) -> None:
        if (off_m == self.off).all():
            return
        self.off = off_m
        self.answer(shifted(self.scene(), off_m))

    def look(self, d: F, under: tn.Carrier, before: Found | None = None) -> Found | None:
        """놓을 탑 앞에 섰다: 재어 before와 합친다. 다른 곳에서 더 볼 수 있으니 아직 쓰지 않는다."""
        return self.front(d, under, before)

    def settle(self, d: F, under: tn.Carrier, found: Found | None) -> None:
        """놓을 탑을 다 봤다: 그 뒤의 움직임을 정한 만큼 옮긴다. 물 때 잰 만큼이라고 보면 그대로다."""
        off = self.choose(d, under, found)
        if off is not None:
            self.set(off)

    def approach(self, q: PathTo, name: str) -> object:
        """물기 출발 자세로. 잴 것이면 더 물러난 곳에 서서 재고 끝낸다: 그 뒤의 곧은 길이 거기서 이어진다. 거기 설 길이 없으면 재지 않고
        출발 자세로 간다."""
        stand = self.start(name)
        if stand is not None:
            try:
                reply = self.answer(PathTo(to=ToPose(pose=stand, near=name)))
            except Blocked as error:
                self.note(f"{name}: 탑을 재러 설 길이 없다: 재지 않고 문다 ({error})")
            else:
                assert isinstance(reply, Moved)
                off = None if reply.tcp is None else self.grab(reply.tcp.to_matrix())
                self.set(np.zeros(3) if off is None else off)
                return reply
        reply = self.answer(q)
        self.set(np.zeros(3))
        return reply

    def __call__(self, q: Ask) -> object:
        name = q.to.name if isinstance(q, PathTo) and isinstance(q.to, Named) else ""
        if isinstance(q, PathTo) and name.startswith(GRAB):
            return told(self.approach(q, name), self.off)
        reply = self.answer(shifted(q, self.off))
        if name and not name.startswith(PLACE):
            self.set(np.zeros(3))
        return told(reply, self.off)


def up_limit(near: tn.Near) -> float:
    """위아래로 이만큼까지는 믿는다 [mm]."""
    return LIMIT_MM if near.sure_up else UP_LIMIT_MM


def offset_of(near: tn.Near, d: F) -> F | None:
    """탑이 벗어나 보이는 양 [m, 셀]. 못 읽은 것은 0으로 둔다. 옆도 앞뒤도 못 읽었으면 None이다: 층 사이 줄은 탑이 옆으로 25 mm 옮겨져
    있어도 제자리로 읽힌다."""
    side, up, ahead = near.side_mm, near.up_mm, near.ahead_mm
    if side is None and ahead is None:
        return None
    off = (np.cross(UP, d) * (side or 0.0) + UP * (up or 0.0) + d * (ahead or 0.0)) * 1e-3
    most = max(abs(side or 0.0), abs(ahead or 0.0))
    sure = abs(side or 0.0) <= SURE_SIDE_MM and abs(ahead or 0.0) <= SURE_MM
    if most > LIMIT_MM or abs(up or 0.0) > up_limit(near):
        s, u, a = ("모름" if v is None else f"{v:+.1f} mm" for v in (side, up, ahead))
        far = f"탑이 믿는 자리에서 옆으로 {s}, 위아래로 {u}, 앞뒤로 {a} 벗어나 보인다"
        raise Elsewhere(far, off, near, sure)
    return off


def measure(
    tool: Any,
    blocks: Mapping[tuple[int, int], F],
    d: F,
    layer: int,
    tag: str,
    before: tn.Near | None = None,
    under: tn.Carrier | None = None,
) -> Found | None:
    """선 자리에서 찍어, 탑이 믿는 자리(blocks)보다 벗어나 보이는 양을 잰다. tool은 `push_tower.ToolArm`(settle, expose, sight, note,
    half, bare_us), d는 도구가 보는 탑 면의 안쪽, layer는 볼 층, before는 앞 자리에서 잰 것, under는 든 블록을 받칠 층이다
    (`tower_near.look`). 탑이 딴 데 있으면 `Elsewhere`이고, 어떤 까닭으로든 못 찍으면 None이다."""
    try:
        return _measure(tool, blocks, d, layer, tag, before, under)
    except Elsewhere:
        raise
    except Exception as error:
        tool.note(f"{tag}: 가까이서 재지 못했다 ({type(error).__name__} {error})")
        return None


def _measure(
    tool: Any,
    blocks: Mapping[tuple[int, int], F],
    d: F,
    layer: int,
    tag: str,
    before: tn.Near | None,
    under: tn.Carrier | None,
) -> Found:
    tool.settle()
    best: tuple[tuple[int, int], float, tn.Near] | None = None
    for us in dict.fromkeys((tool.bare_us, *EXPOSURES_US)):
        tool.expose(us)
        shots = tool.sight.shots(SHOTS, f"tool/aim/{tag}-{us / 1e3:.0f}ms")
        depth = median_depth(shots.depths)
        image = shots.images[-1]
        near = tn.look(depth, image, shots.K, shots.T_cam, blocks, tool.half, d, layer, under=under)
        well = (near.grade, near.layers + near.seams)
        if best is None or well > best[0]:
            best = (well, us, near)
        if near.grade == 3 or (near.layers >= ENOUGH_LAYERS and near.seams >= ENOUGH_SEAMS):
            break
    assert best is not None
    _, tool.bare_us, now = best
    near = joined(before, now)
    seen = {"side": near.side_mm, "up": near.up_mm, "ahead": near.ahead_mm}
    row = {k: None if v is None else round(v, 1) for k, v in seen.items()}
    row |= {"layers": near.layers, "ends": near.ends, "seams": near.seams}
    row |= {} if under is None else {"grade": near.grade}
    both = "" if before is None else ", 앞 자리와 합침"
    text = f"{json.dumps(row, ensure_ascii=False)} (노출 {tool.bare_us / 1e3:.0f} ms{both})"
    try:
        off = offset_of(near, d)
    except Elsewhere:
        tool.note(f"{tag}: 가까이서 잰 벗어남 {text} → 탑이 믿는 자리에 없다")
        raise
    move = (
        "못 잼: 셈한 자리로 간다" if off is None else f"{np.round(off * 1e3, 1).tolist()} mm 옮긴다"
    )
    tool.note(f"{tag}: 가까이서 잰 벗어남 {text} → {move}")
    return Found(near, off)
