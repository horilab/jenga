"""쌓기 v2 (0003의 3, 0003의 9의 걸음 3): 든 블록을 셈한 자리(`jenga_tower.aim_for`)에 놓고 위에서 한 장으로 잰다. 값은
[stack]이고 12-08 R1 도구가 실물에서 쓴 것이다.

1. 손가락 방향과 팔 꼴: 블록은 반 바퀴 돌려도 같아 놓는 자세가 둘이다. 둘의 IK 해를 모두 물어 지금 관절에서 덜 도는
   차례로, 그 해에서 내려가는 직선을 사슬로 보아 처음 지나는 것을 고른다 (`arm`, horibot 0055의 1: 로봇 모듈은 꼴을
   스스로 바꾸지 않고, 고른 해를 기준 자세로 준다).
2. 놓을 자리 위(든 블록 밑이 놓을 면 위 clear_mm)로 길 찾아 간다. 든 블록 윗면이 keep_deg 넘게 기울지 않는 길이고(로봇
   모듈이 본다), 경유 자세 사이는 서지 않고 잇는다. 길이 없으면 놓지 않는다 (blocked).
3. 빠른 단: 빈 공중이라 fast_mm_s 직선으로 slow_from_mm 위까지. 옆 자리는 이웃 윗면 mid_above_mm 위까지 가고, 거기부터
   mid_mm_s·지킴이 mid_guard_percent로 slow_from_mm 위까지. 닿는 단: descend_mm_s·지킴이로 놓을 면보다 overshoot_mm 아래를
   겨눠 닿으면 선다.
4. 놓을 높이보다 high_mm 넘게 위에서 닿으면, 옆 자리는 이웃 모서리에 얹힌 것이라 올라가 탑 바깥으로 hop_mm 비켜 한 번 더
   내려간다. 그래도면 놓지 않고 든 채 올라온다 (high). 끝까지 닿지 않으면 no_contact.
5. 닿았으면 풀고, 장면에서 탑 묶음에 넣고, 손가락이 홈에서 나오게 물러나 놓을 자리 위로 돌아간다.
6. 놓은 뒤 위 보기 한 장: 놓은 블록을 같은 층 이웃에 대어 어긋남을 잰다 (0006의 1의 확인 보기).
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    DESK,
    Blocked,
    ChainStep,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Keep,
    Line,
    Moved,
    PathTo,
    ToPose,
)
from jenga_msgs import Look, PlacedFound, Seen
from jenga_skills.arm import reach_arm
from jenga_skills.names import PLACED_VIEW, TOWER
from jenga_tower import TOOL_TURN, JengaParams, T_block_tool, TowerGeometry, Z, moved

MM = 1e-3

Stacked = Literal["placed", "high", "no_contact", "blocked"]
"""placed: 놓았다. high: 놓을 높이보다 너무 위에서 닿아 든 채 나왔다. no_contact: 끝까지 닿지 않아 든 채 나왔다. blocked:
놓을 자리 위로 가는 길이나 IK 해가 없어 가지 않았다."""


@dataclass(frozen=True)
class Placed:
    """놓기의 결과."""

    outcome: Stacked
    aim: NDArray[np.float64]
    """겨눈 블록 자세 (비켜 다시 내려갔으면 비킨 자리)"""
    seen: PlacedFound | None = None
    """놓은 뒤 위 보기의 답 (놓았을 때만)"""
    measured: dict[str, float] = field(default_factory=dict)
    """잰 값: rise_mm(닿은 곳이 놓을 높이에서 위로), hop_mm(비킨 길이), 놓은 뒤 위 보기의 어긋남 [mm, °]"""


def _drop(T_place: NDArray[np.float64], params: JengaParams, side: bool) -> list[ChainStep]:
    """놓을 자리 위에서 내려가는 직선 (사슬로 볼 걸음): 빠른 단과 닿는 단."""
    s, t = params.stack, params.block.thickness
    fast_end = moved(T_place, Z * ((t + s.mid_above) if side else s.slow_from))
    return [
        Line(to=Pose.from_matrix(fast_end), speed_mm_s=s.fast_speed / MM),
        Line(
            to=Pose.from_matrix(moved(T_place, -Z * s.overshoot)), speed_mm_s=s.descend_speed / MM
        ),
    ]


def stack(
    aim: NDArray[np.float64],
    name: str,
    geom: TowerGeometry,
    params: JengaParams,
    *,
    layer: int,
    side: bool,
    neighbours: list[NDArray[np.float64]],
) -> Steps[Placed]:
    """든 블록(장면에 붙인 name)을 겨눈 자세 aim(블록 가운데, 셀 좌표 4 × 4)에 놓는다. side는 같은 층에 이웃이 먼저 놓인
    옆 자리이고, neighbours는 놓은 뒤 위 보기에서 대어 잴 같은 층 이웃의 자세다."""
    s, t = params.stack, params.block.thickness
    support = [Contact(part="held", other=TOWER)]
    if layer == 1:
        support.append(Contact(part="held", other=DESK))

    # 1·2. 손가락 방향과 팔 꼴: 지금 관절에서 덜 도는 것부터, 내려가는 직선이 지나고 든 블록을 기울이지 않고 갈 수 있는 해로
    T_place0 = aim @ T_block_tool(params.grip, t)
    keep = Keep(axis=[0.0, 0.0, 1.0], max_deg=math.degrees(s.keep))

    def go(T: NDArray[np.float64], q: list[float]) -> Steps[None]:
        over = Pose.from_matrix(moved(T, Z * s.clear))
        yield from ask(
            PathTo(to=ToPose(pose=over, near_deg=q), keep=keep, blend_mm=s.blend / MM), Moved
        )

    reached = yield from reach_arm(
        [T_place0, T_place0 @ TOOL_TURN],
        lambda T: moved(T, Z * s.clear),
        lambda T: [step.model_copy(update={"allowed": support}) for step in _drop(T, params, side)],
        go,
        fingers_mm=None,
    )
    if reached is None:
        return Placed("blocked", aim)
    T_place, _ = reached
    above = Pose.from_matrix(moved(T_place, Z * s.clear))

    # 3. 내려가기 (옆 자리에서 이웃 모서리에 얹히면 한 번 비켜 다시)
    try:
        down = yield from _descend(T_place, above, support, params, side=side)
    except Blocked:
        return Placed("blocked", aim)
    rise = down.tcp.xyz_mm[2] * MM - float(T_place[2, 3])
    hop = 0.0
    if side and down.tripped and rise > s.high:
        out = aim[:2, 3] - geom.center[:2]
        out = out / max(float(np.linalg.norm(out)), 1e-9) * s.hop
        clear_of = Pose.from_matrix(moved(down.tcp.to_matrix(), Z * (t - rise + s.slow_from)))
        yield from ask(Line(to=clear_of, speed_mm_s=s.mid_speed / MM, allowed=support), Moved)
        shift = np.array([out[0], out[1], 0.0])
        T_place, aim = moved(T_place, shift), moved(aim, shift)
        beside = Pose.from_matrix(moved(clear_of.to_matrix(), shift))
        yield from ask(Line(to=beside, speed_mm_s=s.mid_speed / MM, allowed=support), Moved)
        above = Pose.from_matrix(moved(T_place, Z * s.clear))
        down = yield from _descend(T_place, beside, support, params, side=True, mid_only=True)
        rise = down.tcp.xyz_mm[2] * MM - float(T_place[2, 3])
        hop = s.hop
    measured = {"rise_mm": round(rise / MM, 2)} | ({"hop_mm": round(hop / MM, 2)} if hop else {})
    outcome: Stacked = "placed"
    if not down.tripped:
        outcome = "no_contact"
    elif rise > s.high:
        outcome = "high"
    if outcome != "placed":
        yield from ask(Line(to=above, allowed=support, exit_to=above), Moved)
        return Placed(outcome, aim, None, measured)

    # 5. 풀고, 탑 묶음에 넣고, 물러나 위로
    yield from ask(Grip(action="release", width_mm=params.grip.insert_width / MM), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    up = Pose.from_matrix(moved(down.tcp.to_matrix(), Z * s.retreat))
    fingers = [Contact(part="fingers", other=name)]
    yield from ask(Line(to=up, allowed=fingers, exit_to=up), Moved)
    yield from ask(Line(to=above, speed_mm_s=s.fast_speed / MM, exit_to=above), Moved)

    # 6. 놓은 뒤 위 보기
    look = Look(
        view=PLACED_VIEW,
        what="placed",
        target=Pose.from_matrix(aim),
        neighbours=[Pose.from_matrix(n) for n in neighbours],
    )
    seen = yield from ask(look, Seen)
    found = seen.placed
    if found is not None and found.found:
        off = found.in_photo_mm or found.to_aim_mm
        turn = found.in_photo_deg if found.in_photo_mm is not None else found.to_aim_deg
        if off is not None:
            measured |= {"placed_along_mm": off[0], "placed_across_mm": off[1]}
        if turn is not None:
            measured["placed_turn_deg"] = turn
    return Placed("placed", aim, found, measured)


def _descend(
    T_place: NDArray[np.float64],
    back: Pose,
    support: list[Contact],
    params: JengaParams,
    *,
    side: bool,
    mid_only: bool = False,
) -> Steps[Guarded]:
    """빠른 단(mid_only면 뺀다) → 옆 자리의 가운데 단 → 닿는 단. 닿는 단의 답을 낸다 (가운데 단에서 닿았으면 그 답)."""
    s, t = params.stack, params.block.thickness
    if not mid_only:
        fast_end = moved(T_place, Z * ((t + s.mid_above) if side else s.slow_from))
        yield from ask(
            Line(to=Pose.from_matrix(fast_end), speed_mm_s=s.fast_speed / MM, exit_to=back), Moved
        )
    if side:
        mid = yield from ask(
            GuardedLine(
                to=Pose.from_matrix(moved(T_place, Z * s.slow_from)),
                speed_mm_s=s.mid_speed / MM,
                load_change_percent=s.mid_guard_percent,
                allowed=support,
                exit_to=back,
            ),
            Guarded,
        )
        if mid.tripped:
            return mid
    return (
        yield from ask(
            GuardedLine(
                to=Pose.from_matrix(moved(T_place, -Z * s.overshoot)),
                speed_mm_s=s.descend_speed / MM,
                load_change_percent=s.guard_load_change_percent,
                allowed=support,
                exit_to=back,
            ),
            Guarded,
        )
    )
