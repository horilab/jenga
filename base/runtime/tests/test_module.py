"""모듈 틀: 프로세스 안의 라우터로 살아 있음, 건강, 메시지 내기, 끄기 신호를 본다 (0003의 7)."""

import queue
import threading
from collections.abc import Iterator

import pytest
import zenoh

from horilab_msgs import Envelope, Health, Shutdown, unwrap, wrap
from horilab_runtime import ManualClock, Module, free_endpoint, keys, open_router, open_session


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_name_must_be_a_key_segment() -> None:
    with pytest.raises(ValueError, match="소문자"):
        Module("jenga", "Game/1")


def test_ready_declares_the_alive_token_and_closing_removes_it(router: str) -> None:
    seen: queue.Queue[tuple[str, zenoh.SampleKind]] = queue.Queue()
    with open_session(router) as watcher:
        watcher.liveliness().declare_subscriber(
            keys.alive("jenga"), lambda s: seen.put((str(s.key_expr), s.kind)), history=True
        )
        with Module("jenga", "game", router=router) as m:
            assert seen.empty()  # 준비를 마치기 전에는 토큰이 없다
            m.ready()
            assert seen.get(timeout=2) == ("jenga/alive/game", zenoh.SampleKind.PUT)
        assert seen.get(timeout=2) == ("jenga/alive/game", zenoh.SampleKind.DELETE)


def test_messages_carry_sender_sequence_and_time(router: str) -> None:
    got: queue.Queue[Envelope] = queue.Queue()
    with open_session(router) as watcher:
        watcher.declare_subscriber(
            keys.health("jenga"),
            lambda s: got.put(Envelope.model_validate_json(s.payload.to_bytes())),
        )
        with Module("jenga", "game", router=router, clock=ManualClock(700)) as m:
            m.ready("쌓는 중")
        envelopes = [got.get(timeout=2) for _ in range(3)]
    assert [e.seq for e in envelopes] == [0, 1, 2]
    assert {e.sender for e in envelopes} == {"game"}
    assert {e.t for e in envelopes} == {700}
    states = [unwrap(e, Health) for e in envelopes]
    assert [h.state for h in states] == ["starting", "ok", "stopping"]
    assert states[1].detail == "쌓는 중"


def test_an_error_inside_the_module_is_its_last_health(router: str) -> None:
    got: queue.Queue[Health] = queue.Queue()
    with open_session(router) as watcher:
        watcher.declare_subscriber(
            keys.health("jenga"),
            lambda s: got.put(unwrap(Envelope.model_validate_json(s.payload.to_bytes()), Health)),
        )
        with pytest.raises(RuntimeError), Module("jenga", "game", router=router):
            raise RuntimeError("탑이 없다")
        last = [got.get(timeout=2) for _ in range(2)][-1]
    assert last == Health(state="error", detail="RuntimeError: 탑이 없다")


def test_the_shutdown_signal_sets_stopping(router: str) -> None:
    with Module("jenga", "recorder", router=router) as m, open_session(router) as launcher:
        m.ready()
        envelope = wrap(Shutdown(reason="띄우개가 끈다"), sender="launcher", seq=0, t=0)
        launcher.put(keys.shutdown("jenga", "recorder"), envelope.model_dump_json())
        assert m.stopping.wait(2)
        assert m.stop_reason == "띄우개가 끈다"


def test_wait_alive_sees_a_module_that_is_already_up(router: str) -> None:
    with Module("jenga", "recorder", router=router) as recorder:
        recorder.ready()
        with Module("jenga", "game", router=router) as game:
            assert game.wait_alive("recorder", 2.0)
            assert not game.wait_alive("perception", 0.2)


def test_wait_alive_sees_a_module_that_comes_up_later(router: str) -> None:
    with Module("jenga", "game", router=router) as game:
        result: list[bool] = []
        waiter = threading.Thread(target=lambda: result.append(game.wait_alive("recorder", 5.0)))
        waiter.start()
        with Module("jenga", "recorder", router=router) as recorder:
            recorder.ready()
            waiter.join()
    assert result == [True]
