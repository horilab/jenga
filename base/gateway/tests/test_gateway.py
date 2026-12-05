"""화면의 백엔드 틀 (0005의 3, 4): 상태 밀기, 잠금 풀기의 같은 잠금 검사, 정지, 누름 기록, 출처 검사, 화면 파일."""

from pathlib import Path

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from horilab_gateway import UNLOCK_AFTER_MS, DemoRobot, Full, Gateway, Part, Press, Server, Tick

SAME = {"origin": "http://testserver"}
"""TestClient의 주소와 같은 출처 (브라우저가 붙이는 머리글)"""


class Clock:
    def __init__(self) -> None:
        self.ms = 1_000

    def __call__(self) -> int:
        return self.ms


class Setup:
    def __init__(self, web: Path | None = None, origins: tuple[str, ...] = ()) -> None:
        self.clock = Clock()
        self.robot = DemoRobot(now_ms=self.clock, relock_s=None)
        self.presses: list[Press] = []
        self.gateway = Gateway(
            title="시험 화면",
            robot=self.robot,
            now_ms=self.clock,
            on_press=self.presses.append,
            web=web,
            origins=origins,
        )
        self.client = TestClient(self.gateway.app)

    def lock(self) -> dict[str, object]:
        lock = self.robot.view().lock
        assert lock is not None
        return {"reason": lock.reason, "since_ms": lock.since_ms}


@pytest.fixture
def s() -> Setup:
    return Setup()


def test_the_state_has_the_robot_part(s: Setup) -> None:
    parts = s.client.get("/api/state").json()["parts"]
    assert parts["robot"]["kind"] == "demo"
    assert parts["robot"]["lock"]["reason"] == "블록 채우기"


def test_a_screen_gets_everything_then_changed_parts_then_ticks(s: Setup) -> None:
    with s.client.websocket_connect("/api/ws", headers=SAME) as ws:
        first = Full.model_validate_json(ws.receive_text())
        assert first.parts["robot"] == s.robot.view().model_dump(mode="json")
        s.robot.stop("시험")
        part = Part.model_validate_json(ws.receive_text())
        assert part.name == "robot"
        assert isinstance(part.value, dict)
        assert part.value["stopped"] == "정지 (시험)"
        Tick.model_validate_json(ws.receive_text())  # 보낼 것이 없으면 0.5초마다


def test_unlock_forwards_the_confirm_only_for_the_lock_the_screen_saw(s: Setup) -> None:
    seen = s.lock()
    s.clock.ms += UNLOCK_AFTER_MS
    stale = {"reason": seen["reason"], "since_ms": 1}
    r = s.client.post("/api/press/unlock", json={"screen": "phone", "lock": stale}, headers=SAME)
    assert r.status_code == 409
    assert r.json() == {"forwarded": False, "why": "그사이 잠금이 바뀌었어요"}
    assert s.robot.confirms == []

    r = s.client.post("/api/press/unlock", json={"screen": "phone", "lock": seen}, headers=SAME)
    assert r.status_code == 200
    assert r.json() == {"forwarded": True, "why": ""}
    assert s.robot.confirms == ["시험 화면 (폰)"]
    assert s.robot.view().lock is None

    # 두 번 누른 둘째는 이미 풀린 잠금이라 버린다
    r = s.client.post("/api/press/unlock", json={"screen": "pc", "lock": seen}, headers=SAME)
    assert r.status_code == 409
    assert r.json()["why"] == "잠금이 이미 풀렸어요"
    assert s.robot.confirms == ["시험 화면 (폰)"]
    assert [(p.what, p.screen, p.forwarded, p.why) for p in s.presses] == [
        ("unlock", "phone", False, "그사이 잠금이 바뀌었어요"),
        ("unlock", "phone", True, ""),
        ("unlock", "pc", False, "잠금이 이미 풀렸어요"),
    ]


def test_stop_goes_to_the_robot_and_is_recorded(s: Setup) -> None:
    r = s.client.post("/api/press/stop", json={"screen": "pc"}, headers=SAME)
    assert r.json() == {"forwarded": True, "why": ""}
    assert s.robot.stops == ["시험 화면 (PC)"]
    assert s.presses == [Press(what="stop", screen="pc", forwarded=True)]


def test_a_bad_body_is_refused(s: Setup) -> None:
    r = s.client.post("/api/press/stop", json={"screen": "watch"}, headers=SAME)
    assert r.status_code == 422
    assert s.robot.stops == []


def test_requests_from_another_site_are_refused(s: Setup) -> None:
    evil = {"origin": "http://evil.example"}
    r = s.client.post("/api/press/stop", json={"screen": "pc"}, headers=evil)
    assert r.status_code == 403
    assert s.robot.stops == []
    assert s.presses == []
    with (
        pytest.raises(WebSocketDisconnect),
        s.client.websocket_connect("/api/ws", headers=evil) as ws,
    ):
        ws.receive_text()
    # 출처를 붙이지 않는 것은 브라우저가 아니다 (시험, 사람 흉내)
    assert s.client.post("/api/press/stop", json={"screen": "pc"}).status_code == 200


def test_extra_origins_are_accepted() -> None:
    s = Setup(origins=("http://localhost:5173",))
    r = s.client.post(
        "/api/press/stop", json={"screen": "pc"}, headers={"origin": "http://localhost:5173"}
    )
    assert r.status_code == 200


def test_the_screen_files_are_served(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<p>젠가</p>", encoding="utf-8")
    s = Setup(web=tmp_path)
    assert s.client.get("/").text == "<p>젠가</p>"
    assert "화면 파일이 없다" in Setup(web=tmp_path / "없음").client.get("/").text


def test_the_server_runs_in_a_thread(s: Setup) -> None:
    server = Server(s.gateway.app, "127.0.0.1", 0)
    server.start()
    try:
        assert server.port != 0
        r = httpx.get(f"{server.url}/api/state", timeout=5)
        assert r.json()["parts"]["robot"]["name"] == "demo"
    finally:
        server.stop()
