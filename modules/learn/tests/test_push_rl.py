"""밀기 1단계 강화학습의 과제: 판이 끝나며 맺는 숫자를 내고, 꼭 빼야 하는 판은 그만을 막고, 정책 입력은 실물 정책과 같은
셈(처음 장 대비 쌓인 읽기)으로 나오며, 기준선인 지금 손 규칙이 정책 0판·`watch_stop`대로 고른다."""

import numpy as np

from jenga_learn.push_rl import (
    OBS_NAMES,
    OBS_NAMES_V1,
    always,
    make_env,
    make_env_v1,
    push_rule,
    watch_rule_v1,
)
from jenga_msgs import PushReading, PushStepRequest, Slot
from jenga_policy.push import observation


def test_an_episode_ends_with_its_numbers() -> None:
    for factory, names in ((make_env, OBS_NAMES), (make_env_v1, OBS_NAMES_V1)):
        env = factory(3)
        obs, info = env.reset()
        assert obs.shape == (len(names),) and info["mask"].shape == (5,)
        done, steps = False, 0
        while not done:
            obs, _, done, info = env.step(4 if steps else 3)
            steps += 1
        episode = info["episode"]
        assert {"return", "success", "fall", "stopped", "damage_mm", "load_share"} <= set(episode)
        assert episode["success"] + episode["fall"] + episode["stopped"] == 1
        assert np.all(np.isfinite(obs))


def test_the_observation_is_the_real_policy_input_and_readings_add_up() -> None:
    env = make_env(5)
    obs, _ = env.reset()
    assert np.array_equal(obs, observation(env.request()))
    assert env.request().pushed_mm == -3.0, "실물처럼 첫 걸음(free 3 mm)을 간 뒤 처음 묻는다"
    done = False
    for _ in range(3):
        obs, _, done, _ = env.step(3)
        if done:
            break
    request = env.request()
    assert np.array_equal(obs, observation(request)) or done
    assert len(request.readings) == len(request.steps_mm) >= 1
    assert all(r.reference_mm >= 0.0 for r in request.readings)


def test_a_must_extract_episode_cannot_stop() -> None:
    env = make_env(0)
    env.spread = type(env.spread)(must_extract=1.0)
    _, info = env.reset()
    assert not info["mask"][0] and info["mask"][1:].all()


def step_obs(reading: PushReading, **kw: object) -> np.ndarray:
    fields: dict[str, object] = {
        "rules": "normal@1",
        "slot": Slot.model_validate({"layer": 6, "index": 1}),
        "must_extract": False,
        "middle": False,
        "readings": [reading],
        "steps_mm": [2.0],
        "pushed_mm": -1.0,
    }
    fields.update(kw)
    return observation(PushStepRequest.model_validate(fields))


def test_the_push_2_rule_asks_policy_zero() -> None:
    allowed, forced = np.ones(5, bool), np.array([False, True, True, True, True])
    env = make_env(1)
    start, _ = env.reset()
    assert push_rule(start, allowed) == 2, "처음에는 2 mm 더듬기"
    upper = PushReading(target_mm=1.0, upper_mm=0.8, target_seen=True, seen=True)
    assert push_rule(step_obs(upper), allowed) == 0 and push_rule(step_obs(upper), forced) == 2
    loose = PushReading(target_mm=4.0, target_seen=True, seen=True)
    assert push_rule(step_obs(loose), allowed) == 4, "헐거우면 10 mm씩 밀어 낸다"
    assert push_rule(step_obs(PushReading()), allowed) == 0, "못 본 장"


def obs_v1(**values: float) -> np.ndarray:
    o: dict[str, float] = dict.fromkeys(OBS_NAMES_V1, 0.0)
    o.update(values)
    return np.array([o[k] for k in OBS_NAMES_V1], np.float32)


def test_the_push_1_rule_follows_watch_stop() -> None:
    allowed, forced = np.ones(5, bool), np.array([False, True, True, True, True])
    start = obs_v1()
    assert watch_rule_v1(start, allowed) == 2, "처음에는 2 mm 더듬기"
    unseen = obs_v1(steps=0.1, seen=1.0, target_seen=0.0, last_step_mm=2.0)
    assert watch_rule_v1(unseen, allowed) == 0 and watch_rule_v1(unseen, forced) != 0
    resisted = obs_v1(
        steps=0.1, seen=1.0, target_seen=1.0, target_mm=2.0, upper_mm=0.8, last_step_mm=2.0
    )
    assert watch_rule_v1(resisted, allowed) == 0
    pushed = obs_v1(
        steps=0.1, seen=1.0, target_seen=1.0, target_mm=2.1, upper_mm=0.1, last_step_mm=2.0
    )
    assert watch_rule_v1(pushed, allowed) == 4, "민 만큼 갔으면 10 mm씩 밀어 낸다"
    assert always(3)(start, allowed) == 3
