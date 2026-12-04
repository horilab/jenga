"""시각 (jenga 0003의 7, horibot 0046의 1의 7): 모듈은 버스 시각으로 재고 기다린다.

- 버스 시각: 로봇 모듈이 `cell/clock`에 10 ms마다 낸다. 실물은 PC 벽시계, 시뮬레이션은 시뮬레이션 시각이다 (horibot
  0050의 11). 빠른 시뮬레이션에서도 같은 코드가 돈다.
- 벽시계: 로봇 모듈 없이 도는 판(가짜 셋)과 띄우개.
- 손으로 돌리는 시각: 시험.
"""

import json
import threading
import time
from typing import Protocol

import zenoh

from horilab_runtime.keys import CELL_CLOCK


class ClockStalled(RuntimeError):
    """버스 시각이 오지 않는다 (로봇 모듈이 없거나 멈췄다)."""


class Clock(Protocol):
    def now_ms(self) -> int:
        """지금 시각 [ms]."""
        ...

    def sleep(self, seconds: float) -> None:
        """이 시각으로 seconds만큼 기다린다."""
        ...


class WallClock:
    """벽시계 (유닉스 시각)."""

    def now_ms(self) -> int:
        return time.time_ns() // 1_000_000

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class ManualClock:
    """손으로 돌리는 시각 (시험). 기다리면 그만큼 바로 간다."""

    def __init__(self, start_ms: int = 0) -> None:
        self.t_ms = start_ms

    def now_ms(self) -> int:
        return self.t_ms

    def sleep(self, seconds: float) -> None:
        self.t_ms += round(seconds * 1000)


class BusClock:
    """버스 시각: `cell/clock` 봉투의 `t` [ms]. 기다림은 시각을 받을 때마다 깨어 본다."""

    def __init__(
        self, session: zenoh.Session, *, key: str = CELL_CLOCK, stall_s: float = 1.0
    ) -> None:
        self.stall_s = stall_s
        """벽시계로 이만큼 시각이 오지 않으면 `ClockStalled`다"""
        self._t: int | None = None
        self._cond = threading.Condition()
        self._sub = session.declare_subscriber(key, self._on_sample)

    def _on_sample(self, sample: zenoh.Sample) -> None:
        try:
            t = json.loads(sample.payload.to_bytes())["t"]
        except (ValueError, KeyError, TypeError):
            return
        if not isinstance(t, int):
            return
        with self._cond:
            self._t = t
            self._cond.notify_all()

    def _first(self) -> int:
        """첫 시각을 기다린다. self._cond를 쥔 채 부른다."""
        if self._t is None and not self._cond.wait_for(lambda: self._t is not None, self.stall_s):
            raise ClockStalled(f"버스 시각이 {self.stall_s}초 넘게 오지 않는다")
        assert self._t is not None
        return self._t

    def now_ms(self) -> int:
        with self._cond:
            return self._first()

    def sleep(self, seconds: float) -> None:
        with self._cond:
            end = self._first() + round(seconds * 1000)
            while self._t is None or self._t < end:
                if not self._cond.wait(self.stall_s):
                    raise ClockStalled(f"버스 시각이 {self.stall_s}초 넘게 오지 않는다")

    def close(self) -> None:
        self._sub.undeclare()
