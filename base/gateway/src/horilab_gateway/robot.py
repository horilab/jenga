"""로봇 쪽 포트 (jenga docs/decisions/0005-game-screen.md의 4): 화면이 보는 로봇 상태와, 백엔드가 로봇에 보내는 둘
(정지, 사람 확인). 차례 1은 백엔드 안의 흉내(`DemoRobot`), 차례 2부터 가짜 셋의 가짜 로봇, 차례 5에 horibot 로봇 모듈이다.

사람 확인(`confirm`)을 부르는 곳은 `Gateway`의 잠금 풀기 하나다 (horibot 0046의 4의 경계 9). 다른 패키지가 부르지 않는
것은 tests/test_structure.py가 본다.
"""

import threading
from collections.abc import Callable
from typing import Protocol

from horilab_gateway.models import LockView, RobotView

UNLOCK_AFTER_MS = 1000
"""컨트롤러는 건 지 이만큼 지난 잠금만 푼다 (horibot 0050의 7, 가정)"""


class RobotSide(Protocol):
    """로봇 쪽. 메서드는 어느 스레드에서나 부른다."""

    def view(self) -> RobotView:
        """지금 상태."""
        ...

    def watch(self, callback: Callable[[RobotView], None]) -> None:
        """상태가 바뀔 때마다 부를 함수를 건다."""
        ...

    def stop(self, by: str) -> None:
        """정지 (누구나): 팔이 서고 조종권이 풀린다."""
        ...

    def confirm(self, by: str) -> None:
        """사람 확인 (사람 확인 키): 잠금을 푼다. 로봇 쪽이 다시 조건(잠김, 팔 멈춤, 건 지 1초)을 본다."""
        ...

    def close(self) -> None: ...


class DemoRobot:
    """백엔드 안의 흉내 로봇 (차례 1): 버스 없이 화면의 틀을 본다.

    처음에 잠겨 있다. 사람 확인은 컨트롤러처럼 건 지 1초가 지난 잠금만 풀고, 풀린 뒤 `relock_s`가 지나면 다음 까닭으로
    다시 잠근다 (없으면 다시 잠그지 않는다). 정지는 섰다고 보이고 조종권을 놓으며, 다음 잠금에서 지운다.
    """

    REASONS = ("블록 채우기", "사람 차례")

    def __init__(
        self,
        name: str = "demo",
        *,
        now_ms: Callable[[], int],
        relock_s: float | None = 3.0,
    ) -> None:
        self.now_ms = now_ms
        self.relock_s = relock_s
        self.confirms: list[str] = []
        """받은 사람 확인의 누른 곳 (시험)"""
        self.stops: list[str] = []
        """받은 정지의 누른 곳 (시험)"""
        self._lock = threading.Lock()
        self._watchers: list[Callable[[RobotView], None]] = []
        self._timer: threading.Timer | None = None
        self._turn = 0
        self._view = RobotView(
            name=name, kind="demo", alive=True, connected=True, mode="auto", control="흉내 게임"
        )
        self.lock(self.REASONS[0])

    def view(self) -> RobotView:
        with self._lock:
            return self._view

    def watch(self, callback: Callable[[RobotView], None]) -> None:
        with self._lock:
            self._watchers.append(callback)

    def lock(self, reason: str) -> None:
        """잠금을 건다 (흉내 게임이 사람 차례를 여는 것)."""
        self._set(
            lock=LockView(reason=reason, by="흉내 게임", since_ms=self.now_ms()),
            stopped=None,
            control="흉내 게임",
        )

    def stop(self, by: str) -> None:
        with self._lock:
            self.stops.append(by)
        self._set(stopped=f"정지 ({by})", control=None)

    def confirm(self, by: str) -> None:
        with self._lock:
            self.confirms.append(by)
            lock = self._view.lock
        if lock is None or self.now_ms() - lock.since_ms < UNLOCK_AFTER_MS:
            return  # 컨트롤러처럼 받지 않는다
        self._set(lock=None)
        if self.relock_s is not None:
            with self._lock:
                self._turn += 1
                reason = self.REASONS[self._turn % len(self.REASONS)]
                self._timer = threading.Timer(self.relock_s, self.lock, args=(reason,))
                self._timer.daemon = True
                self._timer.start()

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()

    def _set(self, **changes: object) -> None:
        with self._lock:
            self._view = self._view.model_copy(update=changes)
            view, watchers = self._view, list(self._watchers)
        for callback in watchers:
            callback(view)
