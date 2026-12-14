"""가라앉은 창 (horibot 0053의 3): 팔이 정말 선 뒤에 찍힌 장만 쓴다.

jenga의 버티기와 걸음 장은 가라앉은 창(0.3 s 동안 관절마다 0.10° 안)의 시작 + 노출의 반 + 10 ms 뒤의 장을 묻는다. 그
창 동안 팔은 서 있었다. 팔이 이미 서 있었으면 물은 때 뒤의 장이다.

까닭 (2026-12-15, 갈래 001): 보기 모듈은 물은 때 바로 뒤의 장을 받아 왔다. 12-13 실물 판 넷의 미는 자세 장 묶음에서,
제어기가 "멈춤"이 된 뒤 0.03 ~ 0.26초에 찍은 27묶음은 탑 면에서 가운데 1.0 mm(가장 큼 4.0 mm) 움직였고, 그동안 관절은
가운데 0.26°(가장 큼 0.70°) 바뀌었다. 2초 넘게 선 뒤 찍은 7묶음은 0.008 mm였다 (관절 변화는 한 칸 0.088° 안).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Sequence

import numpy as np
import zenoh
from horibot_bus import bus
from horibot_bus.robot import parse

WINDOW_MS = 300.0
"""이만큼 서 있어야 가라앉았다고 본다 (horibot 0053의 3)"""
TOL_DEG = 0.10
"""창 안에서 관절마다 (가장 큰 값 − 가장 작은 값)의 한계 (0053의 3). STS3215 한 칸(0.088°)은 받는다"""
MARGIN_MS = 33.0
"""노출의 반(가장 긴 노출 45.8 ms의 반, 0053의 3) + 10 ms: 장의 노출이 창 안에서 시작하게 한다"""
KEEP_MS = 3000.0
"""들고 있는 로봇 상태의 길이 [ms]"""
WAIT_MS = 3000.0
"""이만큼 기다려도 안 서면 기다리지 않는다 (가정): 그 장은 받는 쪽의 멈춤 검사(`still`)와 책상 고침 한계가 거른다"""
POLL_S = 0.02

State = tuple[float, Sequence[float | None]]
"""(버스 시각 [ms], 관절 각 [°]). 못 읽은 관절은 None이다"""


def still_since(states: Sequence[State], tol_deg: float = TOL_DEG) -> float | None:
    """마지막 상태부터 거꾸로 가며, 관절마다 (가장 큰 값 − 가장 작은 값)이 `tol_deg` 안인 동안의 첫 시각.
    상태가 없거나 마지막 상태에 못 읽은 관절이 있으면 None이다."""
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    start: float | None = None
    for t, q in reversed(states):
        if any(v is None for v in q):
            break
        a = np.asarray(q, float)
        if lo is None or hi is None:
            lo, hi = a.copy(), a.copy()
        else:
            lo_next, hi_next = np.minimum(lo, a), np.maximum(hi, a)
            if np.any(hi_next - lo_next > tol_deg):
                break
            lo, hi = lo_next, hi_next
        start = t
    return start


class StateWatch:
    """로봇 상태(관절 각)를 들고 가라앉은 창을 기다린다. 실물은 `bus_state_watch`가 버스에 붙인다."""

    def __init__(self, keep_ms: float = KEEP_MS) -> None:
        self.keep_ms = keep_ms
        self._lock = threading.Lock()
        self._states: deque[State] = deque()

    def add(self, t_ms: float, q_deg: Sequence[float | None]) -> None:
        with self._lock:
            self._states.append((t_ms, tuple(q_deg)))
            while self._states and t_ms - self._states[0][0] > self.keep_ms:
                self._states.popleft()

    def _snapshot(self) -> list[State]:
        with self._lock:
            return list(self._states)

    def settled_after(
        self, wait_ms: float = WAIT_MS, window_ms: float = WINDOW_MS, poll_s: float = POLL_S
    ) -> float | None:
        """쓸 장의 시작 시각 (버스 시각 [ms], 카메라 모듈의 `after_ms`).

        물은 때는 가장 새 상태의 시각이다. 팔이 `window_ms` 넘게 서 있으면 max(선 때 + `MARGIN_MS`, 물은 때)를 낸다.
        `wait_ms` 안에 서지 않거나 로봇 상태가 없으면 None이다 (물은 때 뒤의 장을 쓴다)."""
        states = self._snapshot()
        if not states:
            return None
        asked = states[-1][0]
        deadline = time.monotonic() + wait_ms / 1000
        while True:
            since = still_since(states)
            if since is not None and states[-1][0] - since >= window_ms:
                return max(since + MARGIN_MS, asked)
            if time.monotonic() >= deadline:
                return None
            time.sleep(poll_s)
            states = self._snapshot()


def bus_state_watch(
    session: zenoh.Session, robot: str = "horibot", keep_ms: float = KEEP_MS
) -> tuple[StateWatch, zenoh.Subscriber[None]]:
    """로봇 상태 키를 받아 `StateWatch`에 넣는다. 다 쓰면 받는 쪽(`undeclare`)을 닫는다."""
    watch = StateWatch(keep_ms)

    def on_state(sample: zenoh.Sample) -> None:
        try:
            message = parse(sample.payload.to_bytes())
        except ValueError:
            return
        if not isinstance(message, bus.RobotStateMsg) or message.body.controller is None:
            return
        watch.add(float(message.t), message.body.controller.q_deg)

    key = bus.KEYS["state"].replace("{robot}", robot)
    return watch, session.declare_subscriber(key, on_state)
