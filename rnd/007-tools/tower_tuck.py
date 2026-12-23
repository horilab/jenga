"""방금 놓은 블록의 나온 끝을, 오므린 손가락의 옆면으로 밀어 넣는다 (갈래 007, 2026-12-24).

그리퍼의 랙 집이 탑 위로 못 와서 블록은 30 mm쯤 나오게 놓인다. 그대로 두면 다음 블록을 놓을 때 D405와 그리퍼 몸이 그 끝에 걸려, 사람과 번갈아
둔 리허설 셋이 모두 "탑 위에 놓을 자리가 없다"로 끝났다 (i1 ~ i3). 사람처럼 끝을 밀어 층에 맞추면 자리도 무게 중심의 여유도 살아난다. 위에 얹힌
블록은 12 g이라 스치는 힘이 0.05 N이 안 되고, 아래층은 움직이지 않는다.

손의 방향은 놓을 때 그대로다: 손등이 탑 바깥으로 10° 돌아 있어 손가락은 줄기의 앞 모서리 하나로 끝면에 닿는다. 그 모서리를 끝면의 한가운데에 대고
밀면 블록이 돌지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Chain,
    Checked,
    Contact,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Margin,
    Moved,
    ReadState,
    RobotState,
)
from jenga_skills import TOWER
from jenga_tower import JengaParams, moved

F = NDArray[np.float64]
MM = 1e-3
UP = np.array([0.0, 0.0, 1.0])

CORNERS_MM = ((6.5, -4.5), (4.0, 5.0))
"""손가락 옆면의 앞 모서리들: (폭의 반, 도구 끝점에서 도구 축으로). 줄기의 앞 끝과, 그보다 좁은 손끝이다 (horibot 설계 gripper.FINGER_HW, TIP_HW,
TIP_LEN, TCP_UP)"""
RAISE_MM = 3.0
"""손가락의 가운데를 블록 두께의 가운데보다 이만큼 위에 둔다: 오므린 두 손가락은 두께가 16 mm라 아래층과 4 mm 떨어진다"""
GAP_MM = 4.0
"""끝면 앞에 먼저 서는 틈: 문 자리에서 끝까지가 1 mm 안으로 읽힌다"""
LEFT_MM = (4.0, 7.0, 10.0, 13.0, 16.0)
"""탑 면에서 남겨 둘 길이: 앞의 것부터 길이 있는지 묻는다"""
WORTH_MM = 6.0
"""이만큼도 못 넣으면 하지 않는다"""
PUSH_MM_S = 30.0
GUARD_PERCENT = 25.0
"""빼는 동안의 지킴이와 같다 (`tower_place.PULL_GUARD_PERCENT`): 부딪힘만 막는다. 12 g 블록은 팔 부하로 느껴지지 않는다"""


@dataclass(frozen=True)
class Way:
    """밀어 넣는 길 (도구 끝점의 자세, 믿는 탑의 좌표)."""

    beside: F
    """끝면 바깥으로 비켜선 자리 (손가락을 여기서 오므린다)"""
    before: F
    """끝면 앞"""
    pushed: F
    """다 민 자리"""
    away: F
    """물러난 자리"""
    out: F
    """블록의 나온 쪽 (단위, 수평)"""
    left_mm: float


def corner(T: F, inward: F) -> F:
    """손가락의 옆면에서 inward 쪽으로 가장 나온 모서리 (도구 끝점에서, 셀 방향)."""
    side = T[:3, 1] * math.copysign(1.0, float(T[:3, 1] @ inward))
    found = [side * half * MM + T[:3, 2] * z * MM for half, z in CORNERS_MM]
    v = max(found, key=lambda v: float(v @ inward))
    return np.array([v[0], v[1], 0.0])


def out_of(T_now: F, block: F) -> F:
    """블록의 나온 쪽: 손이 있는 쪽의 길이 방향."""
    out = block[:3, 0] * math.copysign(1.0, float((T_now[:3, 3] - block[:3, 3]) @ block[:3, 0]))
    return np.array([out[0], out[1], 0.0]) / math.hypot(out[0], out[1])


def sticks_out(block: F, center: F, out: F) -> float:
    """끝이 탑 면에서 나온 길이 [mm]: 블록과 탑의 길이가 같아 가운데끼리의 거리다."""
    return float((block[:3, 3] - center)[:2] @ out[:2]) / MM


def way_in(
    T_now: F, block: F, center: F, params: JengaParams, left_mm: float, risen_mm: float
) -> Way | None:
    """물러나 선 자리(T_now)에서 블록을 left_mm만 나오게 밀어 넣는 길. 밀 것이 없으면 None이다. risen_mm는 블록이 셈한 높이보다 높이 앉은 양
    (놓을 때 닿은 높이)이다."""
    out = out_of(T_now, block)
    across = np.cross(UP, out)
    run = sticks_out(block, center, out) - left_mm
    if run < WORTH_MM:
        return None
    v = corner(T_now, -out)
    half = params.block.length / 2
    before = T_now.copy()
    before[:3, 3] = block[:3, 3] + out * (half + GAP_MM * MM - float(v @ out))
    before[:3, 3] -= across * float(v @ across)
    before[2, 3] = block[2, 3] + (RAISE_MM + risen_mm) * MM
    pushed = moved(before, -out * (run + GAP_MM) * MM)
    beside = moved(T_now, out * float((before[:3, 3] - T_now[:3, 3]) @ out))
    back = -T_now[:3, 2] * params.top.retreat
    return Way(beside, before, pushed, moved(pushed, back + out * GAP_MM * MM), out, left_mm)


def steps_of(way: Way, name: str, params: JengaParams) -> list[Any]:
    """그 길의 움직임들: 비켜서서 오므리고, 끝면 앞에 서서, 밀고, 물러나 도로 벌린다."""
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]
    fingers = [Contact(part="fingers", other=name)]

    def line(T: F) -> Line:
        to = Pose.from_matrix(T)
        return Line(to=to, allowed=fingers, margins=tower, exit_to=to)

    push = GuardedLine(
        to=Pose.from_matrix(way.pushed),
        speed_mm_s=PUSH_MM_S,
        load_change_percent=GUARD_PERCENT,
        allowed=fingers,
        margins=tower,
        exit_to=Pose.from_matrix(way.before),
    )
    return [
        line(way.beside),
        Grip(action="move", width_mm=0.0),
        line(way.before),
        push,
        line(way.away),
        Grip(action="move", width_mm=params.extract.open / MM),
    ]


def tuck_in(
    params: JengaParams,
    center: F,
    block: F,
    name: str,
    say: Callable[[str], None],
    risen_mm: float = 0.0,
) -> Steps[F | None]:
    """놓고 물러난 자리에서 그 블록(믿는 자세 block, 장면의 이름 name)을 밀어 넣는다: 민 뒤의 블록 자세를 낸다. 길이 없거나 밀 것이 없으면
    움직이지 않고 None이다. 장면은 부른 쪽이 고친다."""
    state = yield from ask(ReadState(), RobotState)
    if state.tcp is None or state.holding:
        return None
    T_now = state.tcp.to_matrix()
    why = ""
    for left in LEFT_MM:
        way = way_in(T_now, block, center, params, left, risen_mm)
        if way is None:
            break
        steps = steps_of(way, name, params)
        checked = yield from ask(Chain(steps=steps), Checked)
        if checked.passed:
            return (yield from push_in(way, steps, block, params, say))
        why = f"{left:.0f} mm 남기는 길의 {len(checked.steps)}번째 걸음: {checked.steps[-1].why}"
    if why:
        say(f"밀어 넣지 않는다: 길이 없다 ({why})")
    return None


def push_in(
    way: Way, steps: list[Any], block: F, params: JengaParams, say: Callable[[str], None]
) -> Steps[F]:
    """그 길로 밀고 물러난다. 밀다가 무엇에 걸려 서면 거기까지 민 것으로 친다."""
    aside, close, near, push, away, open_ = steps
    yield from ask(aside, Moved)
    yield from ask(close, Gripped)
    yield from ask(near, Moved)
    done = yield from ask(push, Guarded)
    T = done.tcp.to_matrix()
    end = float((T[:3, 3] + corner(T, -way.out) - block[:3, 3]) @ way.out)
    run = max(params.block.length / 2 - end, 0.0)
    if done.tripped:
        say(f"밀어 넣다 걸려 섰다: {run / MM:.0f} mm 들어갔다")
    try:
        yield from ask(away, Moved)
    except Blocked:
        # 물러나는 길이 막혔다: 들어온 길로 나온다
        back = push.model_copy(update={"to": near.to, "exit_to": near.to})
        yield from ask(back, Guarded)
        yield from ask(near.model_copy(update={"to": aside.to, "exit_to": aside.to}), Moved)
    yield from ask(open_, Gripped)
    return moved(block, -way.out * run)
