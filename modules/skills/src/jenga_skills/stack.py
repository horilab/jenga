"""쌓기 (0003의 3): 든 블록을 처음 쌓는 탑의 자리에 놓는다.

출발 자세(자세 표)로 길 찾아 가서 → 셈한 다가가기 자리로 곧게 고쳐 서고 → (옆으로 들어오는 자리는 옆으로 들어와) →
닿을 때까지 내려간다 (책상 면과 아래층 높이가 몇 mm 틀릴 수 있어서, 0002의 1). 놓을 높이보다 너무 위에서 닿거나 끝까지
닿지 않으면 놓지 않고 든 채 다가가기 자리로 나온다. 닿았으면 쥔 것을 풀고, 장면에서 탑 묶음에 넣고, 손가락이 홈에서
나오도록 위로 물러난다.
"""

from typing import Literal

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    DESK,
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
from jenga_skills.names import TOWER, stack_start
from jenga_tower import (
    JengaParams,
    T_block_tool,
    TowerGeometry,
    Z,
    approach_offsets,
    is_side,
    moved,
    place_target,
)

MM = 1e-3

Stacked = Literal["placed", "high", "no_contact"]
"""placed: 놓았다. high: 놓을 높이보다 너무 위에서 닿아 든 채 나왔다. no_contact: 끝까지 닿지 않아 든 채 나왔다."""


def stack(
    layer: int, index: int, name: str, geom: TowerGeometry, params: JengaParams
) -> Steps[Stacked]:
    """든 블록(장면에 붙인 name)을 자리 (layer, index)에 놓는다."""
    s = params.stack
    T_place = place_target(geom, params, layer, index) @ T_block_tool(
        params.grip, params.block.thickness
    )
    to_above, to_start = approach_offsets(geom, params, layer, index)
    above = Pose.from_matrix(moved(T_place, to_above))
    start = Pose.from_matrix(moved(T_place, to_start))
    end = Pose.from_matrix(moved(T_place, -Z * s.overshoot))
    side = is_side(params, layer, index)
    support = [Contact(part="held", other=TOWER)]
    if layer == 1:
        support.append(Contact(part="held", other=DESK))

    yield from ask(PathTo(to=Named(name=stack_start(layer, index))), Moved)
    yield from ask(Line(to=start), Moved)
    if side:
        yield from ask(Line(to=above, exit_to=start), Moved)
    down = yield from ask(
        GuardedLine(
            to=end,
            speed_mm_s=s.descend_speed / MM,
            load_change_percent=s.guard_load_change_percent,
            allowed=support,
            exit_to=above,
        ),
        Guarded,
    )
    rise = down.tcp.xyz_mm[2] * MM - T_place[2, 3]
    outcome: Stacked = "placed"
    if not down.tripped:
        outcome = "no_contact"
    elif rise > s.high:
        outcome = "high"
    if outcome != "placed":
        yield from ask(Line(to=above, allowed=support, exit_to=above), Moved)
        if side:
            yield from ask(Line(to=start, exit_to=start), Moved)
        return outcome

    yield from ask(Grip(action="release", width_mm=params.grip.insert_width / MM), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    up = Pose.from_matrix(moved(down.tcp.to_matrix(), Z * s.retreat))
    yield from ask(Line(to=up, allowed=[Contact(part="fingers", other=name)], exit_to=up), Moved)
    return "placed"
