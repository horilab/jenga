"""정책 실행기: 버스로 묻고 답하고, 결정마다 기록을 내며, 그 기록으로 같은 결정을 다시 낸다 (0003의 5)."""

import queue
from collections.abc import Iterator

import pytest

from horilab_msgs import Envelope, unwrap
from horilab_policy import Decision, PolicySpec, make_policy, replay
from horilab_policy.fake import Noisy, Number
from horilab_runner import PolicyError, Runner, ask, served
from horilab_runtime import Module, free_endpoint, keys, open_router, open_session

SPEC = PolicySpec(name="noise", tier=1, version="0", entry="horilab_policy.fake:make")


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def test_asks_are_answered_and_recorded(router: str) -> None:
    policy = make_policy(SPEC)
    records: queue.Queue[Decision] = queue.Queue()
    with (
        Module("jenga", "runner", router=router) as m,
        Runner(m, [policy], seed=4),
        open_session(router) as game,
    ):
        game.declare_subscriber(
            keys.decisions("jenga", "noise"),
            lambda s: records.put(
                unwrap(Envelope.model_validate_json(s.payload.to_bytes()), Decision)
            ),
        )
        first = ask(game, "jenga", "noise", Number(value=2.0), Noisy)
        second = ask(game, "jenga", "noise", Number(value=2.0), Noisy)
        assert first.value == pytest.approx(2.0 + first.noise)
        assert first != second
        a, b = records.get(timeout=2), records.get(timeout=2)
    assert (a.n, b.n) == (1, 2)
    assert replay(policy, a) == first and replay(policy, b) == second


def test_the_same_seed_gives_the_same_decisions(router: str) -> None:
    answers = []
    for _ in range(2):
        with (
            Module("jenga", "runner", router=router) as m,
            Runner(m, [make_policy(SPEC)], seed=9),
            open_session(router) as game,
        ):
            answers.append(ask(game, "jenga", "noise", Number(value=0.0), Noisy))
    assert answers[0] == answers[1]


def test_the_served_policies_and_seed_can_be_asked(router: str) -> None:
    """게임이 판 정보에 정책 판과 씨앗을 남기려고 묻는다 (0003의 6)."""
    with (
        Module("jenga", "runner", router=router) as m,
        Runner(m, [make_policy(SPEC)], seed=7),
        open_session(router) as game,
    ):
        listing = served(game, "jenga")
    assert listing.specs == [SPEC] and listing.seed == 7
    with open_session(router) as game, pytest.raises(PolicyError, match="실행기"):
        served(game, "jenga", timeout_s=0.3)


def test_a_bad_request_is_refused(router: str) -> None:
    with (
        Module("jenga", "runner", router=router) as m,
        Runner(m, [make_policy(SPEC)], seed=0),
        open_session(router) as game,
    ):
        with pytest.raises(PolicyError, match="noise"):
            ask(game, "jenga", "noise", Noisy(value=1.0, noise=0.5), Noisy)
        with pytest.raises(PolicyError, match="답하지 않았다"):
            ask(game, "jenga", "nothing", Number(value=1.0), Noisy, timeout_s=0.3)


def test_a_shadow_decides_the_same_asks_without_answering(router: str) -> None:
    """그림자 칸 (jenga 0008): 같은 물음에 결정만 내고 그 이름으로 기록한다. 답은 본 정책의 것이다."""
    shadow_spec = SPEC.model_copy(update={"name": "noise-shadow", "version": "1"})
    main, shadow = make_policy(SPEC), make_policy(shadow_spec)
    records: dict[str, queue.Queue[Decision]] = {
        "noise": queue.Queue(),
        "noise-shadow": queue.Queue(),
    }
    with (
        Module("jenga", "runner", router=router) as m,
        Runner(m, [main], seed=4, shadows={"noise": [shadow]}),
        open_session(router) as game,
    ):
        for name, got in records.items():
            game.declare_subscriber(
                keys.decisions("jenga", name),
                lambda s, got=got: got.put(
                    unwrap(Envelope.model_validate_json(s.payload.to_bytes()), Decision)
                ),
            )
        answer = ask(game, "jenga", "noise", Number(value=1.0), Noisy)
        mine, kept = records["noise"].get(timeout=2), records["noise-shadow"].get(timeout=2)
        listing = served(game, "jenga")
    assert replay(main, mine) == answer
    assert kept.policy == "noise-shadow" and kept.version == "1" and kept.request == mine.request
    assert replay(shadow, kept) != answer, "그림자는 제 난수로 따로 정한다"
    assert listing.shadows == {"noise": [shadow_spec]}
    with pytest.raises(ValueError, match="그림자를 붙일"):
        Runner(m, [main], seed=0, shadows={"other": [shadow]})
