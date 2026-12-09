"""팔 꼴 고르기 (horibot 0055의 1, 0003의 9의 걸음 3): 로봇 모듈은 팔 꼴을 스스로 바꾸지 않아 응용이 IK 해를 물어 고른다.

후보 자세마다 관절 한계 안의 해를 모두 묻고, 지금 관절 각에서 덜 도는 차례로, 그 해에서 시작하는 직선들(내려가기 등)을
사슬 물음으로 본다 (움직이지 않는다). 지나는 해로 가 본다 (`go`: 그 해를 기준 자세로 길 찾아 가기). 로봇 모듈이 그 길을
막으면(움직이기 전에 답한다) 다음 해로 간다. 간 (후보, 해)를 낸다.

- 몸 쪽 블록은 손목을 뒤집은 해로만 내려간다: 다른 해로는 아래팔이 쉬는 자세 선반에 3 mm까지 온다 (2026-12-07 R1,
  2026-12-09 시뮬레이션 판).
- 블록을 든 채로는 손목을 뒤집는 해로 가는 길이 든 블록의 방향 조건(4°)에 막힌다 (2026-12-09 시뮬레이션 판: 179°
  기운다): 그때 다음 해로 간다.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Chain,
    ChainStep,
    Checked,
    Ik,
    Joints,
    ReadState,
    RobotState,
    Solved,
)

Go = Callable[[NDArray[np.float64], list[float]], Steps[None]]
"""(후보, 해) → 그 해를 기준 자세로 가는 걸음 (막히면 `Blocked`)"""


def turns(a: list[float], b: list[float | None]) -> float:
    """두 관절 각의 차의 제곱 합 [°²] (모르는 관절은 뺀다)."""
    return sum(
        ((x - y + 180.0) % 360.0 - 180.0) ** 2 for x, y in zip(a, b, strict=True) if y is not None
    )


def reach_arm(
    candidates: list[NDArray[np.float64]],
    start_of: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    steps_for: Callable[[NDArray[np.float64]], list[ChainStep]],
    go: Go,
    *,
    fingers_mm: float | None,
) -> Steps[tuple[NDArray[np.float64], list[float]] | None]:
    """후보(솜씨의 자세, 예: 홈 잡는 자세의 두 손가락 방향)마다 start_of(후보)의 IK 해를 모두 묻고, 지금 관절에서 덜 도는
    차례로 해에서 steps_for(후보)를 사슬로 보고, 지나면 go(후보, 해)로 간다. fingers_mm는 사슬 처음의 손가락 폭 (없으면
    지금 폭). 간 (후보, 해)를 내고, 갈 해가 없으면 움직이지 않고 None이다."""
    state = yield from ask(ReadState(), RobotState)
    options: list[tuple[float, int, NDArray[np.float64], list[float]]] = []
    for n, T in enumerate(candidates):
        solved = yield from ask(Ik(pose=Pose.from_matrix(start_of(T)), every=True), Solved)
        for q in solved.q_deg:
            cost = 0.0 if state.q_deg is None else turns(q, state.q_deg)
            options.append((cost, n, T, q))
    for _, _, T, q in sorted(options, key=lambda o: (o[0], o[1])):
        checked = yield from ask(
            Chain(steps=steps_for(T), start=Joints(q_deg=q), fingers_mm=fingers_mm), Checked
        )
        if not checked.passed:
            continue
        try:
            yield from go(T, q)
        except Blocked:
            continue
        return T, q
    return None
