"""강화학습 틀: 작은 고르기 문제에서 PPO가 배우고, 내보낸 numpy 정책이 같은 답을 내며 막힌 행동은 고르지 않는다."""

from pathlib import Path

import numpy as np

from horilab_learn.rl import (
    PPOConfig,
    RunningNorm,
    evaluate,
    fit_logistic,
    logistic_prob,
    numpy_policy,
    shuffled,
    train,
)


class Pick:
    """관측(셋 가운데 하나에 1)이 가리키는 행동을 고르면 1점인 한 걸음 판."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.want = 0

    def _new(self) -> tuple[np.ndarray, dict]:
        self.want = int(self.rng.integers(0, 3))
        obs = np.zeros(3, np.float32)
        obs[self.want] = 1.0
        return obs, {"mask": np.ones(3, bool), "privileged": obs.copy()}

    def reset(self) -> tuple[np.ndarray, dict]:
        return self._new()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        reward = 1.0 if action == self.want else 0.0
        obs, info = self._new()
        return obs, reward, True, {**info, "episode": {"return": reward}}


def make_pick(seed: int) -> Pick:
    return Pick(seed)


def one_hot(k: int) -> np.ndarray:
    obs = np.zeros(3, np.float32)
    obs[k] = 1.0
    return obs


def test_ppo_learns_a_small_choice(tmp_path: Path) -> None:
    config = PPOConfig(envs=2, steps=64, iterations=40, lr=3e-3, minibatch=64, checkpoint_every=40)
    path = train(make_pick, config, tmp_path, log=lambda row: None)
    act = numpy_policy(path)
    assert [act(one_hot(k), np.ones(3, bool)) for k in range(3)] == [0, 1, 2]
    episodes = evaluate(make_pick, act, 20, envs=2)
    assert len(episodes) == 20
    assert np.mean([e["return"] for e in episodes]) > 0.9
    assert (tmp_path / "log.jsonl").read_text(encoding="utf-8").count("\n") == 40


def test_a_masked_action_is_never_chosen(tmp_path: Path) -> None:
    config = PPOConfig(envs=2, steps=16, iterations=1, checkpoint_every=1)
    act = numpy_policy(train(make_pick, config, tmp_path, log=lambda row: None))
    for k in range(3):
        mask = np.ones(3, bool)
        mask[k] = False
        assert act(one_hot(k), mask) != k


def test_the_running_norm_follows_the_data() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal([5.0, -2.0], [3.0, 0.5], size=(4000, 2))
    norm = RunningNorm(2)
    for chunk in np.array_split(data, 40):
        norm.update(chunk)
    assert np.allclose(norm.mean, data.mean(axis=0), atol=1e-6)
    assert np.allclose(norm.var, data.var(axis=0), rtol=1e-3)


def test_evaluate_can_keep_the_steps_of_each_episode() -> None:
    episodes = evaluate(make_pick, lambda obs, mask: 0, 4, envs=2, trace=True)
    assert len(episodes) == 4
    for e in episodes:
        [(obs, priv, mask, action)] = e["trace"]
        assert action == 0 and mask.all() and np.array_equal(obs, priv)
        assert e["return"] == float(obs[0] == 1.0)


def test_logistic_regression_finds_a_straight_rule() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 3))
    y = (x[:, 0] - 0.5 * x[:, 1] + rng.normal(0.0, 0.3, 2000) > 0).astype(float)
    model = fit_logistic(x, y)
    p = logistic_prob(model, x)
    assert np.mean((p > 0.5) == (y > 0.5)) > 0.9
    assert logistic_prob(model, np.array([2.0, 0.0, 0.0]))[0] > 0.95
    assert logistic_prob(model, np.array([0.0, 2.0, 0.0]))[0] < 0.1


def test_shuffling_swaps_only_the_named_columns_for_earlier_ones() -> None:
    got: list[np.ndarray] = []

    def record(obs: np.ndarray, mask: np.ndarray) -> int:
        got.append(obs)
        return 0

    act = shuffled(record, [1], seed=0)
    rows = [np.array([k, 10.0 + k, 20.0 + k], np.float32) for k in range(6)]
    for row in rows:
        act(row, np.ones(1, bool))
    assert np.array_equal(got[0], rows[0]), "처음에는 앞서 본 것이 없어 그대로"
    for k in range(1, 6):
        assert got[k][0] == k and got[k][2] == 20.0 + k
        assert got[k][1] in [10.0 + j for j in range(k)]
