"""백엔드 모듈을 띄우개로 띄운다 (0005의 7의 차례 1): 기록기 → 백엔드(흉내 로봇). 화면처럼 HTTP로 누르면 흉내 로봇에
닿고, 누름이 판 폴더의 버스 기록에 남는다."""

import json
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx2 as httpx
import pytest
import zenoh
from mcap.reader import make_reader

from horilab_gateway import UNLOCK_AFTER_MS
from horilab_msgs import Envelope, Health, unwrap
from horilab_runtime import free_endpoint, keys, open_router, open_session
from horilab_runtime.launch import Launcher, ProcessSpec, StackSpec

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_the_backend_takes_presses_like_the_screen_and_they_are_recorded(
    router: str, tmp_path: Path
) -> None:
    backend = ["python", "-m", "jenga_backend", "--port", "0", "--web", str(tmp_path / "web")]
    stack = StackSpec(
        app="jenga",
        name="screen",
        kind="fake",
        router=router,
        records=str(tmp_path / "records"),
        process=[
            ProcessSpec(name="recorder", cmd=["python", "-m", "horilab_record"]),
            ProcessSpec(name="backend", cmd=backend),
        ],
    )
    health: queue.Queue[Health] = queue.Queue()

    def on_health(sample: zenoh.Sample) -> None:
        health.put(unwrap(Envelope.model_validate_json(sample.payload.to_bytes()), Health))

    lines: list[str] = []
    launcher = Launcher(stack, root=ROOT, out=lines.append)
    codes: list[int] = []
    with open_session(router) as bus:
        bus.declare_subscriber(keys.health("jenga", "backend"), on_health)
        thread = threading.Thread(target=lambda: codes.append(launcher.run()))
        thread.start()
        try:
            ready = health.get(timeout=30)
            while ready.state != "ok":
                ready = health.get(timeout=30)
            url = ready.detail.split()[0]  # 들은 주소 (로봇 쪽: 흉내)
            robot = httpx.get(f"{url}/api/state", timeout=5).json()["parts"]["robot"]
            assert robot["kind"] == "demo"
            lock = robot["lock"]
            time.sleep(UNLOCK_AFTER_MS / 1000)  # 컨트롤러처럼 건 지 1초가 지나야 풀린다
            seen = {"reason": lock["reason"], "since_ms": lock["since_ms"]}
            r = httpx.post(f"{url}/api/press/unlock", json={"screen": "phone", "lock": seen})
            assert r.json() == {"forwarded": True, "why": ""}
            r = httpx.post(f"{url}/api/press/stop", json={"screen": "pc"})
            assert r.json() == {"forwarded": True, "why": ""}
            robot = httpx.get(f"{url}/api/state", timeout=5).json()["parts"]["robot"]
            assert robot["lock"] is None
            assert robot["stopped"] == "정지 (젠가 화면 (PC))"
        finally:
            launcher.stop()
            thread.join(30)
    assert codes == [0], "\n".join(lines)

    run_dir = launcher.run_dir
    assert run_dir is not None
    with (run_dir / "bus" / "bus.mcap").open("rb") as f:
        rows = [(c.topic, m.data) for _, c, m in make_reader(f).iter_messages()]
    presses = [json.loads(data)["body"] for topic, data in rows if topic == "jenga/screen/press"]
    assert presses == [
        {"what": "unlock", "screen": "phone", "forwarded": True, "why": ""},
        {"what": "stop", "screen": "pc", "forwarded": True, "why": ""},
    ]
