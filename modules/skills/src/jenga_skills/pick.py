"""집기 v2 (0003의 3, 0003의 9의 걸음 3): 장면이 아는 블록 하나를 홈으로 집어 든다. 값은 [pick]이고 12-08 R1 도구가
실물에서 쓴 것이다.

1. 블록의 홈 위(손끝이 윗면 위 near_mm)로 길 찾아 간다. 경유 자세 사이는 서지 않고 잇는다. 손가락 방향 둘과 IK 해마다
   그 자리에서 홈으로 내려가는 직선을 사슬로 보아, 지금 관절에서 덜 도는 것부터 처음 지나는 것으로 간다 (`arm`): 몸 쪽
   블록은 손목을 뒤집은 해로만 내려간다.
2. 가까운 보기 한 장으로 홈을 찾는다. 못 찾으면 그 까닭을 결과로 내고 끝난다: 흐름이 그 답을 장면에 넣고 판단이 다음
   시도를 고른다 (솜씨 안에서 되풀이하지 않는다). 판단이 고른 다시 보기는 near_high_mm 더 위에서 본다 (`look_near`).
3. 찾은 홈 위로 곧게 옮겨 (J6로 돌려) 맞춘다: 같은 사진 안에서 잰 홈이다.
4. 손끝이 윗면 위 slow_from_mm까지 fast_mm_s로, 거기부터 slow_mm_s 지킴이 직선으로 손가락 어깨가 얹히는 깊이보다
   extra_mm 더 겨눠 내려간다: 어깨가 윗면에 얹혀 선다. 선 손끝이 윗면 아래 groove_min_mm에 못 미치면 홈을 놓친 것이라
   벌리지 않고 올라온다.
5. 벌려 잡고 폭으로 잡았는지 본다. 잡았으면 장면에서 블록을 무게와 같이 도구에 붙이고(어댑터가 팔이 선 뒤 보낸다) 곧게
   들어 올린다.

지나는 팔 꼴이 없거나 로봇 모듈이 이동을 막으면(움직이기 전에 답한다) blocked로 끝난다.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    DESK,
    Attach,
    Blocked,
    ChainStep,
    Contact,
    Done,
    Grip,
    GripAction,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    PathTo,
    ReadState,
    RobotState,
    ToPose,
)
from jenga_msgs import Block, Look, NearFound, Seen
from jenga_skills.arm import reach_arm
from jenga_skills.names import NEAR_VIEW
from jenga_skills.scene import block_box
from jenga_tower import TOOL_TURN, JengaParams, Z, groove_grasp, moved
from jenga_tower.params import GripValues

MM = 1e-3
GRAM = 1e-3
"""1 g [kg]"""


@dataclass(frozen=True)
class Picked:
    """집기의 결과."""

    outcome: str
    """held(들었다), missed(홈을 놓쳤거나 못 잡았다), blocked(지나는 팔 꼴이 없거나 이동이 막혔다), 그 밖은 가까운 보기가
    홈을 못 찾은 까닭 (no_block, groove_weak, groove_edges, far_from_target, outer_few, off_center …)"""
    near: NearFound | None
    """가까운 보기의 답 (흐름이 장면에 넣는다)"""
    t_ms: int
    """가까운 보기의 버스 시각 [ms]"""
    measured: dict[str, float] = field(default_factory=dict)
    """한 사진 안에서 잰 값: near_shift_mm(장면이 안 자리에서 가까운 보기의 블록 가운데까지), below_mm(선 손끝이 윗면
    아래)"""

    @property
    def held(self) -> bool:
        return self.outcome == "held"


def tip_above(T_grasp: NDArray[np.float64], grip: GripValues, h: float) -> NDArray[np.float64]:
    """홈을 잡는 자세 T_grasp에서 손끝이 블록 윗면 위 h [m]인 도구 끝점 자세: 도구 축(블록 윗면 법선)을 따라 물러난다.
    기댄 블록은 그 기울기대로 다가간다."""
    return moved(T_grasp, -T_grasp[:3, 2] * (h + grip.tip_beyond_tcp + grip.tcp_below_top))


def below_top(
    T_block: NDArray[np.float64], tcp: NDArray[np.float64], grip: GripValues, t: float
) -> float:
    """손끝이 블록 윗면 아래로 들어간 깊이 [m] (윗면 법선을 따라)."""
    n = T_block[:3, 2]
    top = T_block[:3, 3] + n * t / 2
    tip = tcp[:3, 3] + tcp[:3, 2] * grip.tip_beyond_tcp
    return float((top - tip) @ n)


def seen_pose(T_block: NDArray[np.float64], near: NearFound) -> NDArray[np.float64]:
    """가까운 보기로 고친 블록 자세: 옆 자리는 잰 블록 가운데, 길이 방향은 잰 방향(반 바퀴 돌린 둘 가운데 장면 자세에
    가까운 쪽), 높이와 기울기는 장면 자세 그대로."""
    assert near.block_mm is not None and near.yaw_deg is not None
    yaw_old = math.atan2(float(T_block[1, 0]), float(T_block[0, 0]))
    turn = (math.radians(near.yaw_deg) - yaw_old + math.pi / 2) % math.pi - math.pi / 2
    c, s = math.cos(turn), math.sin(turn)
    T = T_block.copy()
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T_block[:3, :3]
    T[:2, 3] = np.asarray(near.block_mm, float) * MM
    return T


def _descent(T_grasp: NDArray[np.float64], name: str, params: JengaParams) -> list[ChainStep]:
    """홈 위에서 넣는 두 단 (사슬로 볼 걸음): 손끝이 윗면 위 slow_from_mm까지, 거기부터 어깨가 얹히는 깊이 아래까지."""
    g, k = params.grip, params.pick
    return [
        Line(to=Pose.from_matrix(tip_above(T_grasp, g, k.slow_from)), speed_mm_s=k.fast_speed / MM),
        GuardedLine(
            to=Pose.from_matrix(moved(T_grasp, T_grasp[:3, 2] * k.extra)),
            speed_mm_s=k.slow_speed / MM,
            load_change_percent=k.guard_load_change_percent,
            allowed=[Contact(part="fingers", other=name)],
        ),
    ]


def look_near(
    block: Block, name: str, params: JengaParams, *, high: bool = False
) -> Steps[tuple[Seen, NDArray[np.float64]] | None]:
    """블록(장면의 name)의 홈 위로 길 찾아 가서 가까운 보기 한 장: (답, 그때의 홈 잡는 자세). 갈 팔 꼴이 없으면
    움직이지 않고 None이다."""
    g, k = params.grip, params.pick
    h = k.near + (k.near_high if high else 0.0)
    state = yield from ask(ReadState(), RobotState)
    toward = None if state.tcp is None else state.tcp.to_matrix()[:3, 0]
    T0 = groove_grasp(block.pose.to_matrix(), g, params.block.thickness, toward)

    def go(T: NDArray[np.float64], q: list[float]) -> Steps[None]:
        view = Pose.from_matrix(tip_above(T, g, h))
        yield from ask(PathTo(to=ToPose(pose=view, near_deg=q), blend_mm=k.blend / MM), Moved)

    yield from ask(Grip(action="move", width_mm=g.insert_width / MM), Gripped)
    reached = yield from reach_arm(
        [T0, T0 @ TOOL_TURN],
        lambda T: tip_above(T, g, h),
        lambda T: _descent(T, name, params),
        go,
        fingers_mm=g.insert_width / MM,
    )
    if reached is None:
        return None
    T_grasp, _ = reached
    seen = yield from ask(Look(view=NEAR_VIEW, what="near", target=block.pose), Seen)
    return seen, T_grasp


def pick(
    block: Block, name: str, group: str, params: JengaParams, *, high: bool = False
) -> Steps[Picked]:
    """block(장면에서 group 묶음의 name)을 집어 든다. high면 가까운 보기를 더 위에서 한다 (그 높이에서 찾은 블록)."""
    g, k, t = params.grip, params.pick, params.block.thickness
    try:
        looked = yield from look_near(block, name, params, high=high)
    except Blocked:
        return Picked("blocked", None, 0)
    if looked is None:
        return Picked("blocked", None, 0)
    seen, T_grasp = looked
    near = seen.near
    if near is None or not near.found or near.block_mm is None or near.yaw_deg is None:
        why = "not_found" if near is None or near.why is None else near.why
        return Picked(why, near, seen.t_ms)
    T_block = block.pose.to_matrix()
    T_seen = seen_pose(T_block, near)
    shift = float(np.linalg.norm(T_seen[:2, 3] - T_block[:2, 3])) / MM
    T_grasp = groove_grasp(T_seen, g, t, T_grasp[:3, 0])
    over = Pose.from_matrix(tip_above(T_grasp, g, k.near + (k.near_high if high else 0.0)))
    fingers = [Contact(part="fingers", other=name)]
    speed = k.speed / MM

    fast, slow = _descent(T_grasp, name, params)
    try:
        yield from ask(Line(to=over, speed_mm_s=speed, exit_to=over), Moved)
        yield from ask(fast.model_copy(update={"exit_to": over}), Moved)
        down = yield from ask(slow.model_copy(update={"exit_to": over}), Guarded)
    except Blocked:
        return Picked("blocked", near, seen.t_ms, {"near_shift_mm": round(shift, 2)})
    T_down = down.tcp.to_matrix()
    below = below_top(T_seen, T_down, g, t)
    measured = {"near_shift_mm": round(shift, 2), "below_mm": round(below / MM, 2)}
    if below < k.groove_min:
        yield from ask(Line(to=over, speed_mm_s=speed, allowed=fingers, exit_to=over), Moved)
        return Picked("missed", near, seen.t_ms, measured)

    got = yield from ask(Grip(action="expand", width_mm=g.expand_to / MM), Gripped)
    if not got.holding or abs(got.width_mm * MM - g.grasp_width) > g.grasp_tolerance:
        let_go: GripAction = "release" if got.holding else "move"
        yield from ask(Grip(action=let_go, width_mm=g.insert_width / MM), Gripped)
        yield from ask(Line(to=over, speed_mm_s=speed, allowed=fingers, exit_to=over), Moved)
        return Picked("missed", near, seen.t_ms, measured | {"width_mm": got.width_mm})
    box = block_box(T_seen, params)
    yield from ask(Attach(name=name, box=box, mass_g=params.block.mass / GRAM), Done)
    held = [Contact(part="held", other=group), Contact(part="held", other=DESK)]
    lift = Pose.from_matrix(moved(T_down, Z * k.lift))
    yield from ask(Line(to=lift, speed_mm_s=speed, allowed=held, exit_to=lift), Moved)
    return Picked("held", near, seen.t_ms, measured | {"width_mm": got.width_mm})
