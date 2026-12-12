"""빼기 (0001, 0003의 3): 반대편으로 나온 끝을 옆에서 위아래로 물어 마저 뺀다.

출발 자세(자세 표)로 가서 → 나온 끝을 본 블록 자세로 끝점을 셈하고 (도구 축 둘레 두 자세 가운데 선 도구 x에 가까운
쪽, `facing`) → 손가락을 벌리고 → 도구 축으로 띄운 곳에서 곧게 고쳐 서고 → 무는 자리로 곧게 들어가 → 닫아 문다. 문 폭이 블록 두께와 다르면 못 문 것이다: 손가락을 벌려 곧게 나온다. 물었으면
장면에서 그 블록을 무게와 같이 도구에 붙이고, 지킴이 있는 직선으로 블록 길이 방향으로 뺀다. 빼다 지킴이에 서면 쥔 것을
풀어 장면에 되돌리고 나온다.

나가는 직선: 물러 들어가는 동안은 거꾸로, 쥐고 빼는 동안은 남은 빼기를 마저 (0002의 3).

답에는 든 블록과 도구의 관계(블록 좌표의 무는 도구 자세)를 싣는다: 놓기가 그 관계를 그대로 써서 놓을 자리에서 도구
자세를 셈한다. 무는 두 자세(도구 축 둘레 반 바퀴) 가운데 어느 것으로 물었느냐에 따라 블록이 도구의 어느 쪽에 있는지가
바뀐다 (2026-12-12 리허설 15: 손가락이 아래로 벌어진 잡기 출발 자세로 물고, 위로 벌어진 놓기 출발 자세로 놓는 자세를
셈해 블록이 탑 밖 80 mm에 놓였다).
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Attach,
    Contact,
    Detach,
    Done,
    Grip,
    GripAction,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    Named,
    PathTo,
    ReadState,
    RobotState,
)
from jenga_skills.names import TOWER, grab_start
from jenga_skills.scene import block_box
from jenga_tower import JengaParams, T_block_side, TowerGeometry, facing, moved, push_frame

MM = 1e-3
GRAM = 1e-3
TEST_PULL_MM = 3.0
"""문 뒤 먼저 당겨 보는 길이 [mm]: 그 뒤에도 쥐고 있어야 마저 뺀다 (Fable 검토 12-13: 폭 문턱 대신 따라오나로 본다)"""

Pulled = Literal["held", "missed", "stuck"]
"""held: 물어 뺐다 (쥐고 있다). missed: 못 물어 손가락을 벌려 나왔다. stuck: 빼다 지킴이에 서서 쥔 것을 풀고 나왔다."""


@dataclass(eq=False)
class Pull:
    """빼기의 답."""

    outcome: Pulled
    held: NDArray[np.float64]
    """블록 좌표의 무는 도구 끝점 자세 (inv(블록 자세) @ 무는 자세): 든 블록과 도구의 관계"""


def grab_tool(
    params: JengaParams,
    geom: TowerGeometry,
    layer: int,
    sign: int,
    eta: int,
    T_block: NDArray[np.float64],
    tool_x: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """sign 쪽으로 나온 블록(T_block)을 도구 축 eta로 옆에서 무는 도구 끝점 자세: 도구 축 둘레 두 자세 가운데 도구 x가
    tool_x(출발 자세에 선 도구 x)에 가까운 쪽 (손목을 덜 돌린다)."""
    return facing(push_frame(geom, layer, sign, T_block) @ T_block_side(params, eta), tool_x)


def pull_out(
    params: JengaParams,
    geom: TowerGeometry,
    layer: int,
    index: int,
    sign: int,
    eta: int,
    T_block: NDArray[np.float64],
    name: str,
    neighbours: list[str],
) -> Steps[Pull]:
    """sign 쪽으로 나온 블록(본 자세 T_block, 장면의 name)을 도구 축 eta로 물어 뺀다. neighbours는 위아래 층과 같은 층
    이웃 블록의 장면 이름이다 (빼는 동안 쥔 블록이 닿아도 된다: 틈 1 mm로 붙어 있어 미끄러져 나온다, 2026-12-09)."""
    e = params.extract
    frame = push_frame(geom, layer, sign, T_block)
    speed = e.speed / MM
    open_mm = e.open / MM
    fingers = [Contact(part="fingers", other=name)]

    start = yield from ask(PathTo(to=Named(name=grab_start(layer, index, sign, eta))), Moved)
    tool_x = None if start.tcp is None else start.tcp.to_matrix()[:3, 0]
    T_grab = grab_tool(params, geom, layer, sign, eta, T_block, tool_x)
    relation = np.linalg.inv(T_block) @ T_grab
    approach = Pose.from_matrix(moved(T_grab, -T_grab[:3, 2] * e.approach))
    pulled = Pose.from_matrix(moved(T_grab, frame[:3, 0] * e.pull))
    yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
    yield from ask(Line(to=approach, allowed=fingers, exit_to=approach), Moved)
    yield from ask(
        Line(to=Pose.from_matrix(T_grab), speed_mm_s=speed, allowed=fingers, exit_to=approach),
        Moved,
    )
    got = yield from ask(Grip(action="close", width_mm=0.0), Gripped)
    if not got.holding:
        yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
        yield from ask(
            Line(to=approach, speed_mm_s=speed, allowed=fingers, exit_to=approach), Moved
        )
        return Pull("missed", relation)
    # 문 폭은 판단에 쓰지 않는다: 12-13 실물에서 두께 18 ± 1 mm 가정이 쥔(holding) 블록을 16.26 mm라고 놓게 했고, 그리퍼
    # 폭은 허공에서도 명령과 0.8 ~ 0.9 mm 다르다. 대신 TEST_PULL_MM 당겨 본 뒤에도 쥐고 있는지로 본다
    yield from ask(
        Attach(name=name, box=block_box(T_block, params), mass_g=params.block.mass / GRAM), Done
    )
    held = [Contact(part="held", other=n) for n in neighbours]
    test = Pose.from_matrix(moved(T_grab, frame[:3, 0] * TEST_PULL_MM * MM))
    first = yield from ask(
        GuardedLine(
            to=test,
            speed_mm_s=speed,
            load_change_percent=e.guard_load_change_percent,
            allowed=held,
            exit_to=test,
        ),
        Guarded,
    )
    state = yield from ask(ReadState(), RobotState)
    if first.tripped or not state.holding:
        let_go: GripAction = "release" if state.holding else "move"
        yield from ask(Grip(action=let_go, width_mm=open_mm), Gripped)
        yield from ask(Detach(name=name, group=TOWER), Done)
        back = Pose.from_matrix(moved(first.tcp.to_matrix(), -T_grab[:3, 2] * e.approach))
        yield from ask(Line(to=back, speed_mm_s=speed, allowed=fingers, exit_to=back), Moved)
        return Pull("stuck" if state.holding else "missed", relation)
    out = yield from ask(
        GuardedLine(
            to=pulled,
            speed_mm_s=speed,
            load_change_percent=e.guard_load_change_percent,
            allowed=held,
            exit_to=pulled,
        ),
        Guarded,
    )
    if not out.tripped:
        return Pull("held", relation)
    yield from ask(Grip(action="release", width_mm=open_mm), Gripped)
    yield from ask(Detach(name=name, group=TOWER), Done)
    back = Pose.from_matrix(moved(out.tcp.to_matrix(), -T_grab[:3, 2] * e.approach))
    yield from ask(Line(to=back, speed_mm_s=speed, allowed=fingers, exit_to=back), Moved)
    return Pull("stuck", relation)
