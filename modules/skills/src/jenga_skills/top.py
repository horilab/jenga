"""탑 위에 놓기 (0004의 4, 0003의 3): 옆에서 문 블록을 그대로 눕혀, 문 끝이 탑 밖으로 나오게 놓는다.

출발 자세(자세 표)로 가서 → 놓을 자리(`jenga_tower.top_spots`)에서 끝점을 셈하고 → 놓을 자리 위로 곧게 고쳐 서고 →
닿을 때까지 내려간다 (탑 위 높이가 몇 mm 틀릴 수 있어서). 놓을 높이보다 너무 위에서 닿거나 끝까지 닿지 않으면 놓지 않고
든 채 위로 나온다. 닿았으면 쥔 것을 풀고, 장면에서 탑 묶음에 넣고, 도구 축 뒤로 곧게 물러난다 (손가락이 블록
위아래에서 빠진다).

놓는 끝점은 문 때의 블록과 도구의 관계(`Pull.held`)를 그대로 쓴다 (`place_tool`): 블록은 대칭이라 같은 자리를 차지하는
도구 자세가 넷이고, 그 가운데 출발 자세 끝점 가까이에서 손목을 돌리지 않는 것이다. 그런 것이 없으면(출발 자세의 손가락
쪽이 든 블록과 반대) 놓지 않고 막힘으로 낸다 (2026-12-12 리허설 15: 자세 표의 잡기·놓기 출발 자세는 손가락이 위로
벌어지는 것과 아래로 벌어지는 것이 섞여 있어, 출발 자세의 도구 x만 따르면 블록이 도구의 반대쪽에 와 탑 밖에 놓였다).
관계를 모르면 도구 축 eta로 두 자세 가운데 출발 자세의 도구 x에 가까운 쪽이다 (`facing`).

출발 자세에서 놓고 물러날 때까지의 직선은 탑 묶음의 여유를 줄인다 (`[top]`의 tower_margin_mm): 든 블록과 그리퍼가 탑에
장면의 여유보다 가까이 온다. 출발 자세까지의 관절 이동은 장면의 여유 그대로다: 지킴이가 없어, 탑을 잰 자리가 틀리면
맨 위층 블록을 칠 수 있다 (2026-12-09 리허설에서 출발 자세가 탑에 2.7 mm인 자리는 고르지 않는다).

출발 자세의 끝점을 알면(`start_tcp`, 게임이 로봇에 물은 것) 움직이기 전에 놓는 끝점을 셈하고, 출발 자세보다 HOVER 위에
그 팔 꼴로 먼저 길 찾아 선 뒤 곧게 내려온다 (출발 자세에서 든 블록 밑은 같은 층 이웃 블록 윗면과 2 mm라 길 찾기의
장면 여유에 걸린다, 2026-12-12 리허설 18). 그 위에 서지 못하면 출발 자세로 바로 간다.
"""

import math

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Margin,
    Moved,
    Named,
    PathTo,
    ToPose,
)
from jenga_skills.names import TOWER, place_start
from jenga_skills.stack import Stacked
from jenga_tower import JengaParams, T_block_side, TopSpot, Z, facing, moved

MM = 1e-3
TURNS = (
    np.eye(4),
    np.diag([-1.0, -1.0, 1.0, 1.0]),
    np.diag([1.0, -1.0, -1.0, 1.0]),
    np.diag([-1.0, 1.0, -1.0, 1.0]),
)
"""블록의 대칭: 블록 좌표를 z·x·y 둘레로 반 바퀴 돌려도 같은 자리를 차지한다"""
NEAR = 0.035
"""놓는 도구 자세가 출발 자세 끝점에서 이만큼 [m] 안이어야 한다: 출발 자세는 놓는 자리 lift(20 mm) 위다. 블록의 다른
끝(무는 가운데가 블록 가운데에서 23.5 mm)을 무는 자세는 47 mm 넘게 떨어져 걸러진다 (그 끝은 탑 위라 손가락이 탑에
닿는다)"""
TURN_DEG = 30.0
"""놓는 도구 자세가 출발 자세의 방향에서 이만큼 [°] 넘게 돌아야 하면 그 출발 자세로는 놓지 않는다 (손가락 쪽이 반대면
반 바퀴다)"""
HOVER = 0.015
"""놓기 출발 자세(놓는 자리 lift 20 mm 위)보다 이만큼 [m] 위에 먼저 선다: 든 블록 밑이 같은 층 이웃 블록 윗면과 17 mm"""
RETREAT_CLEAR = 0.022
"""놓은 뒤 물러나는 직선이 막히면 이만큼만 물러난다 [m]: 손가락이 블록 끝에서 14 mm 들어가 물고 손가락 끝이 블록 가운데
선을 8 mm 지난다 (0003의 3의 빼기)"""


def turn_deg(A: NDArray[np.float64], B: NDArray[np.float64]) -> float:
    """두 자세의 방향 차 [°]."""
    c = (float(np.trace(A[:3, :3].T @ B[:3, :3])) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def place_tool(
    T_block: NDArray[np.float64], held: NDArray[np.float64], start: NDArray[np.float64]
) -> NDArray[np.float64] | None:
    """든 블록(블록 좌표의 도구 자세 held)을 T_block 자리에 놓는 도구 끝점 자세: 블록의 대칭으로 넷 가운데 출발 자세 끝점
    start에서 NEAR 안이고 방향이 가장 덜 다른 것. 그것도 TURN_DEG 넘게 돌아야 하면 None이다."""
    near = [T_block @ S @ held for S in TURNS]
    near = [T for T in near if float(np.linalg.norm(T[:3, 3] - start[:3, 3])) <= NEAR]
    if not near:
        return None
    best = min(near, key=lambda T: turn_deg(T, start))
    return best if turn_deg(best, start) <= TURN_DEG else None


def place_top(
    params: JengaParams,
    spot: TopSpot,
    eta: int,
    name: str,
    held: NDArray[np.float64] | None = None,
    start_tcp: Pose | None = None,
) -> Steps[Stacked]:
    """도구 축 eta의 출발 자세(끝점 start_tcp를 알면 그 위)로 가서 문 블록(장면에 붙인 name, 도구와의 관계 held)을 탑 위
    spot에 놓는다."""
    s = params.stack
    touching = [Contact(part="held", other=TOWER)]
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]

    start_name = place_start(spot.layer, spot.index, spot.sign, eta)
    go = PathTo(to=Named(name=start_name))
    at = start_tcp
    if at is None:
        at = (yield from ask(go, Moved)).tcp
    if held is not None and at is not None:
        found = place_tool(spot.T_block, held, at.to_matrix())
        if found is None:
            raise Blocked(
                go, "놓기 출발 자세의 손가락 쪽이 든 블록과 반대다 (도구 축 둘레 반 바퀴)"
            )
        T_place = found
    else:
        tool_x = None if at is None else at.to_matrix()[:3, 0]
        T_place = facing(spot.T_block @ T_block_side(params, eta), tool_x)
    if start_tcp is not None:
        hover = Pose.from_matrix(moved(start_tcp.to_matrix(), Z * HOVER))
        try:
            yield from ask(PathTo(to=ToPose(pose=hover, near=start_name)), Moved)
        except Blocked:
            yield from ask(go, Moved)
    above = Pose.from_matrix(moved(T_place, Z * params.top.lift))
    end = Pose.from_matrix(moved(T_place, -Z * s.overshoot))
    yield from ask(Line(to=above, allowed=touching, margins=tower, exit_to=above), Moved)
    down = yield from ask(
        GuardedLine(
            to=end,
            speed_mm_s=s.descend_speed / MM,
            load_change_percent=s.guard_load_change_percent,
            allowed=touching,
            margins=tower,
            exit_to=above,
        ),
        Guarded,
    )
    rise = down.tcp.xyz_mm[2] * MM - float(T_place[2, 3])
    outcome: Stacked = "placed"
    if not down.tripped:
        outcome = "no_contact"
    elif rise > s.high:
        outcome = "high"
    if outcome != "placed":
        yield from ask(Line(to=above, allowed=touching, margins=tower, exit_to=above), Moved)
        return outcome

    yield from ask(Grip(action="release", width_mm=params.extract.open / MM), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    T_down = down.tcp.to_matrix()
    fingers = [Contact(part="fingers", other=name)]
    for retreat in (params.top.retreat, RETREAT_CLEAR):
        back = Pose.from_matrix(moved(T_down, -T_down[:3, 2] * retreat))
        try:
            yield from ask(Line(to=back, allowed=fingers, margins=tower, exit_to=back), Moved)
            break
        except Blocked:
            # 12-12 리허설: 도구 축 뒤로 50 mm 물러나는 직선이 26 mm 자리에서 위팔과 D405가 3 mm로 막혔다. 손가락이
            # 블록에서 빠지는 만큼만 물러나고, 다음 자세로는 길을 찾아 간다
            if retreat == RETREAT_CLEAR:
                raise
    return "placed"
