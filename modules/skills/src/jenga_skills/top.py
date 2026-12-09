"""탑 위에 놓기 (0004의 4, 0003의 3): 옆에서 문 블록을 그대로 눕혀, 문 끝이 탑 밖으로 나오게 놓는다.

출발 자세(자세 표)로 가서 → 놓을 자리(`jenga_tower.top_spots`)에서 끝점을 셈하고 (도구 축 둘레 두 자세 가운데 선 도구
x에 가까운 쪽, `facing`) → 놓을 자리 위로 곧게 고쳐 서고 → 닿을 때까지 내려간다 (탑 위 높이가 몇 mm 틀릴 수 있어서).
놓을 높이보다 너무 위에서 닿거나 끝까지 닿지 않으면 놓지 않고 든 채 위로 나온다. 닿았으면 쥔 것을 풀고, 장면에서 탑
묶음에 넣고, 도구 축 뒤로 곧게 물러난다 (손가락이 블록 위아래에서 빠진다). 문 블록과 도구의 관계는 문 때 그대로라, 문
eta로 놓는 자세만 쓴다.

출발 자세에서 놓고 물러날 때까지의 직선은 탑 묶음의 여유를 줄인다 (`[top]`의 tower_margin_mm): 든 블록과 그리퍼가 탑에
장면의 여유보다 가까이 온다. 출발 자세까지의 관절 이동은 장면의 여유 그대로다: 지킴이가 없어, 탑을 잰 자리가 틀리면
맨 위층 블록을 칠 수 있다 (2026-12-09 리허설에서 출발 자세가 탑에 2.7 mm인 자리는 고르지 않는다).
"""

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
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
)
from jenga_skills.names import TOWER, place_start
from jenga_skills.stack import Stacked
from jenga_tower import JengaParams, T_block_side, TopSpot, Z, facing, moved

MM = 1e-3


def place_top(params: JengaParams, spot: TopSpot, eta: int, name: str) -> Steps[Stacked]:
    """도구 축 eta로 문 블록(장면에 붙인 name)을 탑 위 spot에 놓는다."""
    s = params.stack
    held = [Contact(part="held", other=TOWER)]
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]

    start = yield from ask(
        PathTo(to=Named(name=place_start(spot.layer, spot.index, spot.sign, eta))), Moved
    )
    tool_x = None if start.tcp is None else start.tcp.to_matrix()[:3, 0]
    T_place = facing(spot.T_block @ T_block_side(params, eta), tool_x)
    above = Pose.from_matrix(moved(T_place, Z * params.top.lift))
    end = Pose.from_matrix(moved(T_place, -Z * s.overshoot))
    yield from ask(Line(to=above, allowed=held, margins=tower, exit_to=above), Moved)
    down = yield from ask(
        GuardedLine(
            to=end,
            speed_mm_s=s.descend_speed / MM,
            load_change_percent=s.guard_load_change_percent,
            allowed=held,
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
        yield from ask(Line(to=above, allowed=held, margins=tower, exit_to=above), Moved)
        return outcome

    yield from ask(Grip(action="release", width_mm=params.extract.open / MM), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    T_down = down.tcp.to_matrix()
    back = Pose.from_matrix(moved(T_down, -T_down[:3, 2] * params.top.retreat))
    yield from ask(
        Line(to=back, allowed=[Contact(part="fingers", other=name)], margins=tower, exit_to=back),
        Moved,
    )
    return "placed"
