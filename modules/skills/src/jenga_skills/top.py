"""탑 위에 놓기 (0004의 4, 0003의 3): 옆에서 문 블록을 그대로 눕혀, 문 끝이 탑 밖으로 나오게 놓는다.

놓을 자리(`jenga_tower.top_spots`)에서 끝점을 셈한다 → 출발 자세(자세 표)로 가서 → 놓을 자리 위로 곧게 고쳐 서고 → 닿을
때까지 내려간다 (탑 위 높이가 몇 mm 틀릴 수 있어서). 놓을 높이보다 너무 위에서 닿거나 끝까지 닿지 않으면 놓지 않고 든 채
위로 나온다. 닿았으면 쥔 것을 풀고, 장면에서 탑 묶음에 넣고, 도구 축 뒤로 곧게 물러난다 (손가락이 블록 위아래에서
빠진다). 문 블록과 도구의 관계는 문 때 그대로라, 문 eta로 놓는 자세만 쓴다.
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
    Moved,
    Named,
    PathTo,
)
from jenga_skills.names import TOWER, place_start
from jenga_skills.stack import Stacked
from jenga_tower import JengaParams, T_block_side, TopSpot, Z, moved

MM = 1e-3


def place_top(params: JengaParams, spot: TopSpot, eta: int, name: str) -> Steps[Stacked]:
    """도구 축 eta로 문 블록(장면에 붙인 name)을 탑 위 spot에 놓는다."""
    s = params.stack
    T_place = spot.T_block @ T_block_side(params, eta)
    above = Pose.from_matrix(moved(T_place, Z * params.top.lift))
    end = Pose.from_matrix(moved(T_place, -Z * s.overshoot))
    held = [Contact(part="held", other=TOWER)]

    yield from ask(
        PathTo(to=Named(name=place_start(spot.layer, spot.index, spot.sign, eta))), Moved
    )
    yield from ask(Line(to=above, allowed=held, exit_to=above), Moved)
    down = yield from ask(
        GuardedLine(
            to=end,
            speed_mm_s=s.descend_speed / MM,
            load_change_percent=s.guard_load_change_percent,
            allowed=held,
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
        yield from ask(Line(to=above, allowed=held, exit_to=above), Moved)
        return outcome

    yield from ask(Grip(action="release", width_mm=params.extract.open / MM), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    T_down = down.tcp.to_matrix()
    back = Pose.from_matrix(moved(T_down, -T_down[:3, 2] * params.top.retreat))
    yield from ask(
        Line(to=back, allowed=[Contact(part="fingers", other=name)], exit_to=back), Moved
    )
    return "placed"
