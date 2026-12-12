"""2층 밀기 걸음 (0007의 1): 받은 것에서 정책 입력이 시뮬레이션과 같은 셈으로 나오고, 정책 0판이 지금 손 규칙대로,
배운 정책이 내보낸 파일대로 고른다."""

import json
from pathlib import Path

import numpy as np
import pytest

from horilab_policy import PolicySpec, decide, load_spec, make_policy, replay, seeded
from jenga_msgs import PushReading, PushStepAnswer, PushStepRequest, Slot
from jenga_policy.push import OBS_NAMES, STEPS_MM, observation

ROOT = Path(__file__).resolve().parents[3]
RULE = make_policy(load_spec(ROOT / "params" / "policies" / "push-0.toml"))


def request(*readings: PushReading, steps: tuple[float, ...] = (), **kw: object) -> PushStepRequest:
    fields: dict[str, object] = {
        "rules": "normal@1",
        "slot": Slot.model_validate({"layer": 7, "index": -1}),
        "must_extract": False,
        "middle": False,
        "readings": list(readings),
        "steps_mm": list(steps) or [2.0] * len(readings),
        "pushed_mm": -3.0 + sum(steps or [2.0] * len(readings)),
    }
    fields.update(kw)
    return PushStepRequest.model_validate(fields)


def seen(
    target: float = 0.0, upper: float = 0.0, neighbor: float = 0.0, **kw: object
) -> PushReading:
    return PushReading.model_validate(
        {
            "target_mm": target,
            "upper_mm": upper,
            "neighbor_mm": neighbor,
            "target_seen": True,
            "seen": True,
            **kw,
        }
    )


def obs(r: PushStepRequest) -> dict[str, float]:
    return dict(zip(OBS_NAMES, observation(r).tolist(), strict=True))


def test_the_observation_carries_unread_steps_and_counts_steps() -> None:
    start = obs(request())
    assert start["seen"] == 1.0 and start["target_seen"] == 1.0 and start["steps"] == 0.0
    assert start["pushed_mm"] == -3.0 and start["last_step_mm"] == 0.0
    missed = PushReading()
    second = seen(2.5, 0.2, 0.3, reference_mm=0.7)
    o = obs(request(seen(1.0, 0.1, 0.2), second, missed, steps=(2.0, 2.0, 5.0)))
    now = (o["target_mm"], o["upper_mm"], o["neighbor_mm"], o["reference_mm"])
    assert now == pytest.approx((2.5, 0.2, 0.3, 0.7)), "못 읽은 장은 앞 값"
    assert o["seen"] == 0.0 and o["target_seen"] == 0.0
    assert (o["target_1"], o["target_2"]) == pytest.approx((2.5, 1.0))
    assert o["last_step_mm"] == 5.0 and o["pushed_mm"] == pytest.approx(6.0)
    assert o["steps"] == pytest.approx(3 / 30) and o["layer"] == pytest.approx(7 / 13)
    middle = obs(request(middle=True, slot=Slot.model_validate({"layer": 4, "index": 0})))
    assert middle["target_seen"] == 0.0 and middle["middle"] == 1.0


def test_a_request_needs_one_reading_per_step() -> None:
    with pytest.raises(ValueError, match="읽기"):
        request(seen(1.0), steps=(2.0, 2.0))


def rule(r: PushStepRequest) -> PushStepAnswer:
    answer, record = decide(RULE, r, seeded(0, "push"), n=1)
    assert isinstance(answer, PushStepAnswer)
    assert replay(RULE, record) == answer
    return answer


def test_the_rule_probes_stops_on_trouble_and_pushes_a_loose_block_out() -> None:
    assert rule(request()) == PushStepAnswer(action="push", step_mm=2.0), "처음은 더듬기"
    assert rule(request(seen(0.2))).step_mm == 2.0, "아직 안 닿음"
    assert rule(request(seen(1.0, upper=0.8))).action == "stop", "위층이 같이 밀림"
    assert rule(request(seen(1.0, neighbor=0.8))).action == "stop", "이웃이 끌림"
    assert rule(request(seen(0.2, reference_mm=1.2))).action == "stop", (
        "기준이 움직였는데 과녁은 아직"
    )
    assert rule(request(PushReading())).action == "stop", "못 봄"
    assert rule(request(seen(3.5))).step_mm == 10.0, "헐거움: 밀어내기"
    must = request(seen(1.0, upper=0.8), must_extract=True)
    assert rule(must) == PushStepAnswer(action="push", step_mm=2.0), "꼭 빼야 하면 그만두지 않는다"


def test_the_learned_policy_reads_its_file_and_never_stops_when_it_must_extract(
    tmp_path: Path,
) -> None:
    hidden = 4
    rng = np.random.default_rng(0)
    arrays = {
        "obs_mean": np.zeros(len(OBS_NAMES)),
        "obs_var": np.ones(len(OBS_NAMES)),
        "w0": rng.normal(size=(hidden, len(OBS_NAMES))),
        "b0": np.zeros(hidden),
        "w1": rng.normal(size=(hidden, hidden)),
        "b1": np.zeros(hidden),
        "w2": np.zeros((5, hidden)),
        "b2": np.array([5.0, 0.0, 0.0, 0.0, 1.0]),
        "meta": np.array(json.dumps({"obs": OBS_NAMES, "steps_mm": STEPS_MM})),
    }
    path = tmp_path / "policy.npz"
    np.savez(path, **arrays)
    spec = PolicySpec(
        name="push",
        tier=2,
        version="t",
        entry="jenga_policy.push:make_net",
        values={"model": str(path)},
    )
    net = make_policy(spec)
    assert decide(net, request(seen(1.0)), seeded(0, "push"), n=1)[0] == PushStepAnswer(
        action="stop"
    )
    forced = decide(net, request(seen(1.0), must_extract=True), seeded(0, "push"), n=1)[0]
    assert forced == PushStepAnswer(action="push", step_mm=10.0)
    arrays["meta"] = np.array(json.dumps({"obs": ["x"], "steps_mm": STEPS_MM}))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="관측 이름"):
        make_policy(spec)
