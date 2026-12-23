"""팔이 돌 때 밑동 관절(J1)이 떠는 빠르기를 비켜 간다 (갈래 007, 2026-12-24).

J1은 초당 11.5 ~ 13°로 돌 때만 크게 떤다 (초당 10.5번, log.md "떨림"). 그 빠르기는 정해 둔 것이 아니다: 컨트롤러는 한계에 먼저 닿는 관절이 이끌게
하고 나머지를 거기에 맞추므로, 다른 관절이 이끄는 이동에서 J1이 그 띠에 걸린다. 그런 이동만 빠르기를 낮춰 J1을 띠 아래로 돌린다. J1이 이끄는
이동(15°/s)은 띠 위라 그대로 둔다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Any

from horibot_bus import bus

LIMITS_DEG_S = (30.0, 30.0, 30.0, 45.0, 30.0, 36.0)
"""관절마다 속도 한계 (horibot data/robot.toml의 max_speed_deg_s)"""
SHAKY_DEG_S = ((10.0, 13.5), (10.5, 13.5), (11.0, 13.0))
"""J1이 떠는 띠: 12-11 ~ 12-23 실물 기록에서 0.35° 넘게 떤 토막이 11.5 ~ 13°/s에서 31 %, 그 위아래 1.5°/s에서 1 ~ 9 %. 토막이 여럿이라 넓은 띠를 다
비키지 못하면 좁은 띠라도 비킨다"""
LEAST_TURN_DEG = 10.0
"""J1이 이보다 덜 도는 토막은 그 빠르기까지 오르지 않거나 금방 지난다"""
SLOWEST_PERCENT = 70
"""이보다 느리게 하지는 않는다"""


def base_speed(start: Sequence[float], to: Sequence[float], share: float) -> float:
    """start에서 to로 가는 관절 이동에서 J1이 고르게 도는 빠르기 [°/s]. share는 속도 한계에 곱하는 몫이다."""
    turns = [abs(b - a) for a, b in zip(start, to, strict=True)]
    lead = max(turn / limit for turn, limit in zip(turns, LIMITS_DEG_S, strict=True))
    return turns[0] / lead * share if lead > 0.0 else 0.0


def calm_percent(
    start: Sequence[float], waypoints: Iterable[Sequence[float]], share: float
) -> float | None:
    """경유 자세들을 지나는 이동에 줄 빠르기 [%]: 어느 토막에서도 J1이 띠에 걸리지 않는 가장 빠른 것. 그대로 두어도 되거나 그런 것이 없으면
    None이다. 12-23 실물 판 1에서 띠에 있던 16.7초 가운데 12.7초가 이동 둘에서 났고, 그 둘이 여기에 걸린다."""
    speeds = [
        base_speed(a, b, share)
        for a, b in pairwise([start, *waypoints])
        if abs(b[0] - a[0]) >= LEAST_TURN_DEG
    ]
    for low, high in SHAKY_DEG_S:
        for percent in range(100, SLOWEST_PERCENT - 1, -1):
            if not any(low < v * percent / 100 < high for v in speeds):
                return None if percent == 100 else float(percent)
    return None


class Calm:
    """로봇 (`horibot_bus.Robot`): 빠르기를 정하지 않은 경유 자세 이동에 `calm_percent`를 넣는다. 다른 것은 그대로 넘긴다."""

    def __init__(self, robot: Any) -> None:
        self._robot = robot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def move(self, motion: Any, **more: Any) -> Any:
        if isinstance(motion, bus.WaypointsMove) and motion.speed_percent is None:
            c = self._robot.state.controller
            if c is not None and c.q_deg:
                share = (c.speed_percent or 100.0) / 100.0
                percent = calm_percent(c.q_deg, motion.q_deg, share)
                motion = motion.model_copy(update={"speed_percent": percent})
        return self._robot.move(motion, **more)
