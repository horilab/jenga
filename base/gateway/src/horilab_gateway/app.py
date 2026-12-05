"""화면의 백엔드 틀 (jenga docs/decisions/0005-game-screen.md의 4): FastAPI 앱, 출처 검사, 상태 밀기, 누름 받기와 그
기록, 로봇 쪽 포트. 젠가를 모른다: 응용은 `app`에 제 경로를 더하고 `hub`에 제 몫을 낸다.

- `GET /api/state`: 지금 몫 전부 (살펴보기와 시험)
- `WS /api/ws`: 붙으면 몫 전부, 그 뒤 바뀐 몫 (`Hub`)
- `POST /api/press/stop`, `POST /api/press/unlock`: 누름 하나가 요청 하나다 (0005의 3)
- 그 밖의 경로: 화면 파일 (`web`)
"""

from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path

from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import JsonValue

from horilab_gateway.hub import Hub
from horilab_gateway.models import (
    SCREEN_NAMES,
    Press,
    PressBody,
    PressReply,
    ScreenKind,
    UnlockBody,
)
from horilab_gateway.robot import RobotSide

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class Gateway:
    def __init__(
        self,
        *,
        title: str,
        robot: RobotSide,
        now_ms: Callable[[], int],
        on_press: Callable[[Press], None],
        web: Path | None = None,
        origins: Sequence[str] = (),
    ) -> None:
        """title은 사람 확인의 "누른 곳"에 붙는 화면 이름이다 (예: 젠가 화면). origins는 출처 검사에 더 받을 출처다
        (개발 서버 등). web은 만든 화면 파일 폴더이고, 없으면 화면 없이 API만 낸다."""
        self.title = title
        self.robot = robot
        self.on_press = on_press
        self.origins = frozenset(origins)
        self.hub = Hub(now_ms)
        self.hub.set("robot", robot.view().model_dump(mode="json"))
        robot.watch(lambda view: self.hub.set("robot", view.model_dump(mode="json")))

        app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)
        app.middleware("http")(self._check_origin)
        app.get("/api/state")(self._state)
        app.websocket("/api/ws")(self._ws)
        app.post("/api/press/stop")(self._stop)
        app.post("/api/press/unlock")(self._unlock)
        if web is not None and web.is_dir():
            app.mount("/", StaticFiles(directory=web, html=True), name="web")
        else:
            app.get("/")(self._no_web)
        self.app = app

    def record(self, what: str, screen: ScreenKind, forwarded: bool, why: str = "") -> None:
        """누름 하나를 기록에 낸다 (응용의 누름 경로도 이것을 부른다)."""
        self.on_press(Press(what=what, screen=screen, forwarded=forwarded, why=why))

    def by(self, screen: ScreenKind) -> str:
        """로봇 쪽 기록에 남는 누른 곳 (예: 젠가 화면 (폰))."""
        return f"{self.title} ({SCREEN_NAMES[screen]})"

    def origin_ok(self, origin: str | None, host: str | None, secure: bool) -> bool:
        """출처 검사 (0005의 4): 백엔드가 낸 화면에서 온 요청만 받는다. 출처가 없으면 브라우저가 아니다 (시험, 사람
        흉내): 브라우저는 POST와 웹소켓에 늘 출처를 붙여서, 남의 사이트가 빌린 브라우저는 여기서 걸린다."""
        if origin is None or origin in self.origins:
            return True
        return host is not None and origin == f"{'https' if secure else 'http'}://{host}"

    async def _check_origin(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.method not in SAFE_METHODS and not self.origin_ok(
            request.headers.get("origin"),
            request.headers.get("host"),
            request.url.scheme == "https",
        ):
            return JSONResponse({"detail": "다른 출처의 요청은 받지 않는다"}, status_code=403)
        return await call_next(request)

    def _state(self) -> JSONResponse:
        parts: dict[str, JsonValue] = self.hub.parts()
        return JSONResponse({"parts": parts})

    async def _ws(self, websocket: WebSocket) -> None:
        if not self.origin_ok(
            websocket.headers.get("origin"),
            websocket.headers.get("host"),
            websocket.url.scheme == "wss",
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        await self.hub.serve(websocket)

    def _stop(self, body: PressBody) -> PressReply:
        self.robot.stop(self.by(body.screen))
        self.record("stop", body.screen, True)
        return PressReply(forwarded=True)

    def _unlock(self, body: UnlockBody, response: Response) -> PressReply:
        """잠금 풀기: 화면이 본 잠금이 지금 잠금일 때만 사람 확인을 보낸다 (0005의 3). 늦게 온 누름이 다음 잠금을
        풀지 않게 한다."""
        lock = self.robot.view().lock
        if lock is None:
            why = "잠금이 이미 풀렸어요"
        elif (lock.reason, lock.since_ms) != (body.lock.reason, body.lock.since_ms):
            why = "그사이 잠금이 바뀌었어요"
        else:
            self.robot.confirm(self.by(body.screen))
            self.record("unlock", body.screen, True)
            return PressReply(forwarded=True)
        self.record("unlock", body.screen, False, why)
        response.status_code = 409
        return PressReply(forwarded=False, why=why)

    def _no_web(self) -> PlainTextResponse:
        return PlainTextResponse("화면 파일이 없다: web/에서 `corepack pnpm build`를 돌린다")
