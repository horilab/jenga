"""팔이 가라앉았는지 (horibot 0053의 3): 로봇 상태의 관절 각이 창(`window_ms`) 동안 관절마다 `tolerance_deg` 안이면 팔이
선 것이다. 그 창의 시작부터 찍힌 장만 셀 좌표로 바꾼다: 엔코더는 헐거움과 휨을 못 보지만 그 창 동안 팔은 서 있었다.

- 상태는 버스로 받은 차례대로 넣는다 (`push`: 버스 시각 [ms]과 관절 각). 관절 각을 다 읽지 못한 상태는 꼬리를 끊는다.
- `since`: 맨 끝 상태에서 거꾸로 가며 관절마다 움직인 폭(가장 큰 값 − 가장 작은 값)이 한계 안인 가장 긴 꼬리의 시작.
  그 꼬리가 창보다 짧으면 아직 가라앉지 않았다 (없음).
- `wait`: 물은 뒤에 온 상태까지 넣어 가라앉은 꼬리를 기다린다 (흐름이 멈춘 상태를 믿지 않는다).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Sequence

KEEP_MS = 1000.0
"""들고 있는 상태의 길이 [ms]: 꼬리의 시작이 이보다 앞이 아니어서, 묻는 장이 카메라 모듈의 버퍼(최근 2초의 장)와
캘리브레이션 도우미가 든 로봇 상태(최근 2초) 안에 든다"""
POLL_S = 0.02


class SettleTimeout(TimeoutError):
    """상한 안에 팔이 가라앉지 않았다."""


class Settle:
    """받은 로봇 상태로 팔이 가라앉은 창을 찾는다. 받는 쪽(버스 구독)과 묻는 쪽이 다른 스레드다."""

    def __init__(self, window_ms: float, tolerance_deg: float, keep_ms: float = KEEP_MS) -> None:
        self.window_ms = window_ms
        self.tolerance_deg = tolerance_deg
        self.keep_ms = keep_ms
        self._states: deque[tuple[float, tuple[float, ...] | None]] = deque()
        self._lock = threading.Lock()

    def push(self, t_ms: float, q_deg: Sequence[float | None]) -> None:
        """상태 하나 (버스 시각 [ms], 관절 각 [°])."""
        q = (
            None
            if any(v is None for v in q_deg)
            else tuple(float(v) for v in q_deg if v is not None)
        )
        with self._lock:
            self._states.append((t_ms, q))
            while self._states and t_ms - self._states[0][0] > self.keep_ms:
                self._states.popleft()

    def latest(self) -> float | None:
        """마지막 상태의 버스 시각 [ms]."""
        with self._lock:
            return self._states[-1][0] if self._states else None

    def since(self) -> float | None:
        """가라앉은 꼬리의 시작 [ms] (꼬리가 창보다 짧으면 없음)."""
        with self._lock:
            states = list(self._states)
        if not states or states[-1][1] is None:
            return None
        end, last = states[-1]
        assert last is not None
        lo, hi = list(last), list(last)
        start = end
        for t, q in reversed(states[:-1]):
            if q is None:
                break
            wider_lo = [min(a, b) for a, b in zip(lo, q, strict=True)]
            wider_hi = [max(a, b) for a, b in zip(hi, q, strict=True)]
            if any(h - low > self.tolerance_deg for low, h in zip(wider_lo, wider_hi, strict=True)):
                break
            lo, hi, start = wider_lo, wider_hi, t
        return start if end - start >= self.window_ms else None

    def wait(self, timeout_s: float) -> float:
        """물은 뒤에 온 상태까지 보고 가라앉은 꼬리의 시작 [ms]을 낸다. 상한을 넘으면 `SettleTimeout`."""
        asked = self.latest()
        deadline = time.monotonic() + timeout_s
        while True:
            latest = self.latest()
            if latest is not None and (asked is None or latest > asked):
                start = self.since()
                if start is not None:
                    return start
            if time.monotonic() > deadline:
                raise SettleTimeout(
                    f"{timeout_s:g} s 안에 팔이 가라앉지 않았다 ({self.window_ms:g} ms 동안 관절마다 "
                    f"{self.tolerance_deg:g}° 안)"
                )
            time.sleep(POLL_S)
