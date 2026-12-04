"""정책 약속: 명세로 정책을 만들고, 결정을 기록하고, 기록으로 같은 결정을 다시 낸다 (0003의 5)."""

from pathlib import Path

import pytest

from horilab_policy import Decision, PolicySpec, decide, load_spec, make_policy, replay, seeded
from horilab_policy.fake import Noisy, Number

SPEC = PolicySpec(name="noise", tier=1, version="0", entry="horilab_policy.fake:make")


def test_the_spec_file_makes_the_policy(tmp_path: Path) -> None:
    path = tmp_path / "noise.toml"
    path.write_text(
        'name = "noise"\ntier = 1\nversion = "0"\nentry = "horilab_policy.fake:make"\n'
        'rules = "normal@1"\n[values]\nspeed_mm_s = 5.0\n',
        encoding="utf-8",
    )
    spec = load_spec(path)
    assert spec.rules == "normal@1" and spec.values == {"speed_mm_s": 5.0}
    policy = make_policy(spec)
    assert policy.request is Number and policy.answer is Noisy
    with pytest.raises(ValueError, match="entry"):
        make_policy(SPEC.model_copy(update={"entry": "horilab_policy.fake"}))


def test_a_recorded_decision_replays_the_same() -> None:
    policy = make_policy(SPEC)
    rng = seeded(7, "noise")
    first, record = decide(policy, Number(value=1.0), rng, n=1)
    second, _ = decide(policy, Number(value=1.0), rng, n=2)
    assert first != second, "난수는 결정마다 나아간다"
    assert isinstance(record, Decision) and (record.policy, record.version, record.n) == (
        "noise",
        "0",
        1,
    )
    back = Decision.model_validate_json(record.model_dump_json())
    assert replay(policy, back) == first
    other = make_policy(SPEC.model_copy(update={"version": "1"}))
    with pytest.raises(ValueError, match="판"):
        replay(other, back)


def test_seeds_differ_per_policy_and_repeat_per_seed() -> None:
    assert seeded(3, "select").random() == seeded(3, "select").random()
    assert seeded(3, "select").random() != seeded(3, "skill").random()
