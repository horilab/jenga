"""화면에 미는 상태 (jenga docs/decisions/0005-game-screen.md의 4).

몫(이름 → JSON 값)마다 가장 새 값만 둔다. 화면이 붙으면 전부, 그 뒤 바뀐 몫만 보낸다. 느린 화면은 사이 값을 건너뛰고
가장 새 값을 받는다 (링크 자리처럼 자주 바뀌는 몫이 쌓이지 않는다). 보낼 것이 없으면 0.5초마다 살아 있다는 표시를
보낸다. 몫은 어느 스레드에서나 고친다 (Zenoh 콜백, 로봇 쪽, 요청 처리).
"""

import asyncio
import contextlib
import threading
from collections.abc import Callable

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import JsonValue

from horilab_gateway.models import Full, Part, Tick

TICK_S = 0.5
"""보낼 것이 없을 때 살아 있다는 표시의 간격 [s]"""


class _Client:
    """붙은 화면 하나: 보낼 몫의 이름. 이벤트 고리 스레드에서만 고친다."""

    def __init__(self) -> None:
        self.dirty: set[str] = set()
        self.event = asyncio.Event()
        self.closed = False

    def mark(self, name: str) -> None:
        self.dirty.add(name)
        self.event.set()


class Hub:
    def __init__(self, now_ms: Callable[[], int], *, tick_s: float = TICK_S) -> None:
        self.now_ms = now_ms
        self.tick_s = tick_s
        self._parts: dict[str, JsonValue] = {}
        self._lock = threading.Lock()
        self._clients: set[_Client] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set(self, name: str, value: JsonValue) -> None:
        """몫 하나를 고친다. 같은 값이면 보내지 않는다."""
        with self._lock:
            if name in self._parts and self._parts[name] == value:
                return
            self._parts[name] = value
            loop, clients = self._loop, list(self._clients)
        if loop is None:
            return
        for client in clients:
            with contextlib.suppress(RuntimeError):  # 고리가 이미 닫혔다 (끄는 중)
                loop.call_soon_threadsafe(client.mark, name)

    def parts(self) -> dict[str, JsonValue]:
        """지금 몫 전부 (복사)."""
        with self._lock:
            return dict(self._parts)

    async def serve(self, ws: WebSocket) -> None:
        """받아들인 화면 하나에 끊길 때까지 보낸다."""
        client = _Client()
        with self._lock:
            self._loop = asyncio.get_running_loop()
            self._clients.add(client)
            first = Full(parts=dict(self._parts), t=self.now_ms())
        receiver = asyncio.create_task(self._receive(ws, client))
        try:
            await ws.send_text(first.model_dump_json())
            while not client.closed:
                try:
                    await asyncio.wait_for(client.event.wait(), self.tick_s)
                except TimeoutError:
                    await ws.send_text(Tick(t=self.now_ms()).model_dump_json())
                    continue
                client.event.clear()
                names, client.dirty = client.dirty, set()
                with self._lock:
                    values = {name: self._parts.get(name) for name in sorted(names)}
                for name, value in values.items():
                    await ws.send_text(Part(name=name, value=value).model_dump_json())
        except (WebSocketDisconnect, RuntimeError):
            pass  # 화면이 떠났다
        finally:
            with self._lock:
                self._clients.discard(client)
            receiver.cancel()

    async def _receive(self, ws: WebSocket, client: _Client) -> None:
        """화면이 보내는 것을 읽어 떠난 것을 바로 안다 (카메라 켜고 끄기는 차례 3에서 읽는다)."""
        try:
            while True:
                await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            client.closed = True
            client.event.set()
