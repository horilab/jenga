"""uvicorn을 스레드 하나에서 돌린다 (모듈 안의 흐름은 스레드다, jenga 0003의 7). HTTPS는 집 안 이름 인증서를
받는다 (jenga 0005의 4).

이벤트 고리는 Selector다: Windows의 기본(Proactor)은 화면이 연결을 갑자기 끊을 때마다(폰이 잠들거나 탭을 닫을 때)
`ConnectionResetError`를 오류처럼 찍는다. 화면 서버는 하위 프로세스를 띄우지 않아 Selector로 된다.
"""

import asyncio
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI


class Server:
    def __init__(
        self,
        app: FastAPI,
        host: str,
        port: int,
        *,
        certfile: Path | None = None,
        keyfile: Path | None = None,
    ) -> None:
        """port가 0이면 빈 포트를 쓴다 (시험). 띄운 뒤의 포트는 `port`다."""
        self.secure = certfile is not None
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            ssl_certfile=certfile,
            ssl_keyfile=keyfile,
            log_level="warning",
            lifespan="off",
            ws_ping_interval=None,  # 살아 있다는 표시는 앱이 보낸다 (Hub)
        )
        self.server = uvicorn.Server(config)
        self.host = host
        self.port = port
        self._thread = threading.Thread(target=self._run, name="gateway", daemon=True)

    def _run(self) -> None:
        asyncio.run(self.server.serve(), loop_factory=asyncio.SelectorEventLoop)

    def start(self, timeout_s: float = 10.0) -> None:
        """띄우고 듣기 시작할 때까지 기다린다."""
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self.server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(f"화면 서버가 뜨지 않았다: {self.host}:{self.port}")
            time.sleep(0.02)
        sockets = [s for server in self.server.servers for s in server.sockets]
        if sockets:
            self.port = sockets[0].getsockname()[1]

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"{'https' if self.secure else 'http'}://{host}:{self.port}"

    def stop(self, timeout_s: float = 5.0) -> None:
        self.server.should_exit = True
        self._thread.join(timeout_s)
