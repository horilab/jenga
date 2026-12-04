"""집기 (0003의 3): 블록 하나를 홈으로 집어 든다.

블록 위로 길 찾아 가서 → 닫은 손가락을 홈에 곧게 넣고 → 벌려 잡고 → 장면에서 그 블록을 무게와 같이 도구에 붙이고 →
곧게 들어 올린다. 잡은 폭이 홈을 잡은 폭과 다르면 못 잡은 것이다: 손가락을 모아 홈에서 곧게 나온다. 손가락 방향은
지금 도구 x에 가까운 쪽을 골라 손목을 덜 돌린다.
"""

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    DESK,
    Attach,
    Contact,
    Done,
    Grip,
    GripAction,
    Gripped,
    Line,
    Moved,
    PathTo,
    ReadState,
    RobotState,
    ToPose,
)
from jenga_msgs import Block
from jenga_skills.scene import block_box
from jenga_tower import JengaParams, Z, groove_grasp, moved

MM = 1e-3
GRAM = 1e-3
"""1 g [kg]"""


def pick(block: Block, name: str, group: str, params: JengaParams) -> Steps[bool]:
    """block(장면에서 group 묶음의 name)을 집어 든다. 잡았으면 참이다."""
    g, k = params.grip, params.pick
    state = yield from ask(ReadState(), RobotState)
    toward = None if state.tcp is None else state.tcp.to_matrix()[:3, 0]
    T_block = block.pose.to_matrix()
    T_grasp = groove_grasp(T_block, g, params.block.thickness, toward)
    above = Pose.from_matrix(moved(T_grasp, T_block[:3, 2] * k.approach))
    lift = Pose.from_matrix(moved(T_grasp, Z * k.lift))
    speed = k.speed / MM
    fingers = [Contact(part="fingers", other=name)]

    yield from ask(Grip(action="move", width_mm=g.insert_width / MM), Gripped)
    yield from ask(PathTo(to=ToPose(pose=above)), Moved)
    yield from ask(
        Line(to=Pose.from_matrix(T_grasp), speed_mm_s=speed, allowed=fingers, exit_to=above),
        Moved,
    )
    got = yield from ask(Grip(action="expand", width_mm=g.expand_to / MM), Gripped)
    if not got.holding or abs(got.width_mm * MM - g.grasp_width) > g.grasp_tolerance:
        let_go: GripAction = "release" if got.holding else "move"
        yield from ask(Grip(action=let_go, width_mm=g.insert_width / MM), Gripped)
        yield from ask(Line(to=above, speed_mm_s=speed, allowed=fingers, exit_to=above), Moved)
        return False
    box = block_box(T_block, params)
    yield from ask(Attach(name=name, box=box, mass_g=params.block.mass / GRAM), Done)
    held = [Contact(part="held", other=group), Contact(part="held", other=DESK)]
    yield from ask(Line(to=lift, speed_mm_s=speed, allowed=held, exit_to=lift), Moved)
    return True
