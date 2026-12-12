"""강화학습: PPO (jenga 0007의 1, Fable 검토 2026-12-12의 걸음 1). 대결 밖에서 돈다.

바탕은 젠가를 모르므로 환경은 만드는 함수(`factory(seed)`, 프로세스 사이로 넘기려고 모듈 맨 위의 함수)로 받는다. 환경
하나는 이렇다:

- `reset() -> (관측, 정보)`, `step(행동) -> (관측, 보상, 끝, 정보)`. 관측은 1차원 float 배열, 행동은 고르는 번호다.
- 정보의 `mask`는 지금 고를 수 있는 행동(bool), `privileged`는 값 함수만 보는 참값(1차원 float)이다 (0007의 1: 정책은
  관측만, 값 함수는 참값도). 판이 끝난 걸음의 정보에는 `episode`(그 판을 맺는 숫자들의 dict)를 둔다.

환경 여럿을 프로세스마다 하나씩 띄워 같이 걸린다: 이 일은 CPU가 빠르기를 정한다. 판이 끝난 환경은 그 자리에서 다시
시작한다. 정책 가중치는 numpy 파일(`policy.npz`)로도 내보낸다: 대결 쪽은 torch와 이 패키지 없이 그 파일만 읽는다
(jenga 0008의 8).
"""

import json
import multiprocessing as mp
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn


class Env(Protocol):
    def reset(self) -> tuple[NDArray[np.float32], dict[str, Any]]: ...

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]: ...


EnvFactory = Callable[[int], Env]
Chooser = Callable[[NDArray[np.float32], NDArray[np.bool_]], int]
"""고르기: (관측, 고를 수 있는 행동) → 행동"""


@dataclass(frozen=True)
class PPOConfig:
    envs: int = 16
    """같이 걸리는 환경(프로세스) 수"""
    steps: int = 32
    """한 번 모을 때 환경마다 결정 수"""
    iterations: int = 300
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    lr: float = 3e-4
    lr_end: float | None = None
    """있으면 학습률을 모으기마다 lr에서 이 값까지 곧게 줄인다 (PPO의 흔한 설정: 끝에서 덜 흔들린다)"""
    entropy: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    seed: int = 0
    checkpoint_every: int = 25


def _worker(remote: Connection, factory: EnvFactory, seed: int) -> None:
    env = factory(seed)
    while True:
        command, data = remote.recv()
        if command == "reset":
            remote.send(env.reset())
        elif command == "step":
            obs, reward, done, info = env.step(int(data))
            if done:
                episode = info.get("episode", {})
                obs, info = env.reset()
                info = {**info, "episode": episode}
            remote.send((obs, reward, done, info))
        elif command == "close":
            remote.close()
            return


class VecEnv:
    """환경 n개를 프로세스마다 하나씩 띄운다. 행동을 다 보내고 결과를 다 받는다 (같이 걸음)."""

    def __init__(self, factory: EnvFactory, n: int, seed: int = 0) -> None:
        ctx = mp.get_context("spawn")
        self.remotes: list[Any] = []  # 윈도는 PipeConnection이다
        self.procs = []
        for k in range(n):
            here, there = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(there, factory, seed * 1000 + k), daemon=True)
            proc.start()
            there.close()
            self.remotes.append(here)
            self.procs.append(proc)

    def reset(self) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.float32]]:
        for r in self.remotes:
            r.send(("reset", None))
        got = [r.recv() for r in self.remotes]
        return _stack([o for o, _ in got], [i for _, i in got])

    def step(self, actions: NDArray[np.int64]) -> tuple[Any, ...]:
        for r, a in zip(self.remotes, actions, strict=True):
            r.send(("step", int(a)))
        got = [r.recv() for r in self.remotes]
        obs, masks, priv = _stack([g[0] for g in got], [g[3] for g in got])
        rewards = np.array([g[1] for g in got], dtype=np.float32)
        dones = np.array([g[2] for g in got], dtype=bool)
        episodes = [g[3]["episode"] for g in got if g[2]]
        return obs, rewards, dones, masks, priv, episodes

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def _stack(obs: list[Any], infos: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
    return (
        np.stack(obs).astype(np.float32),
        np.stack([i["mask"] for i in infos]).astype(bool),
        np.stack([i["privileged"] for i in infos]).astype(np.float32),
    )


class RunningNorm:
    """관측의 달리는 평균·분산으로 고르게 한다 (PPO가 숫자 크기에 덜 흔들린다). 내보낼 때 같이 남긴다."""

    def __init__(self, size: int) -> None:
        self.mean = np.zeros(size)
        self.var = np.ones(size)
        self.count = 1e-4

    def update(self, x: NDArray[np.floating[Any]]) -> None:
        mean, var, n = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + var * n + delta**2 * self.count * n / total) / total
        self.count = total

    def __call__(self, x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0).astype(np.float32)


def _mlp(inputs: int, outputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, outputs),
    )


class ActorCritic(nn.Module):
    def __init__(self, obs: int, priv: int, actions: int, hidden: int) -> None:
        super().__init__()
        self.actor = _mlp(obs, actions, hidden)
        self.critic = _mlp(obs + priv, 1, hidden)

    def dist(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
        logits = self.actor(obs).masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits)

    def value(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([obs, priv], dim=-1)).squeeze(-1)


def export_policy(model: ActorCritic, norm: RunningNorm, path: Path, meta: dict[str, Any]) -> None:
    """정책(행동 쪽)만 numpy 파일로: 층마다 W·b, 관측 평균·분산, 설명. 읽는 쪽은 tanh 두 층 뒤 logits에서 고른다."""
    arrays: dict[str, Any] = {"obs_mean": norm.mean, "obs_var": norm.var}
    linears = [m for m in model.actor if isinstance(m, nn.Linear)]
    for k, layer in enumerate(linears):
        arrays[f"w{k}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{k}"] = layer.bias.detach().cpu().numpy()
    arrays["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    np.savez(path, **arrays)


def train(
    factory: EnvFactory,
    config: PPOConfig,
    out: Path,
    meta: dict[str, Any] | None = None,
    log: Callable[[dict[str, Any]], None] = print,
) -> Path:
    """PPO로 가르치고 out 폴더에 `log.jsonl`(모을 때마다), `policy.pt`, `policy.npz`를 쓴다. 돌려주는 것은 npz 경로."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(config.seed)
    envs = VecEnv(factory, config.envs, config.seed)
    try:
        obs, mask, priv = envs.reset()
        model = ActorCritic(obs.shape[1], priv.shape[1], mask.shape[1], config.hidden)
        opt = torch.optim.Adam(model.parameters(), lr=config.lr)
        norm_o, norm_p = RunningNorm(obs.shape[1]), RunningNorm(priv.shape[1])
        n, T = config.envs, config.steps
        decisions = 0
        t_start = time.time()
        with (out / "log.jsonl").open("a", encoding="utf-8") as logfile:
            for it in range(1, config.iterations + 1):
                t0 = time.time()
                if config.lr_end is not None:
                    frac = (it - 1) / max(1, config.iterations - 1)
                    for group in opt.param_groups:
                        group["lr"] = config.lr + (config.lr_end - config.lr) * frac
                buf_o = np.zeros((T, n, obs.shape[1]), np.float32)
                buf_p = np.zeros((T, n, priv.shape[1]), np.float32)
                buf_m = np.zeros((T, n, mask.shape[1]), bool)
                buf_a = np.zeros((T, n), np.int64)
                buf_lp = np.zeros((T, n), np.float32)
                buf_v = np.zeros((T, n), np.float32)
                buf_r = np.zeros((T, n), np.float32)
                buf_d = np.zeros((T, n), np.float32)
                episodes: list[dict[str, Any]] = []
                for t in range(T):
                    norm_o.update(obs)
                    norm_p.update(priv)
                    o, p = norm_o(obs), norm_p(priv)
                    with torch.no_grad():
                        ot, pt, mt = (
                            torch.from_numpy(o),
                            torch.from_numpy(p),
                            torch.from_numpy(mask),
                        )
                        d = model.dist(ot, mt)
                        a = d.sample()
                        buf_lp[t] = d.log_prob(a).numpy()
                        buf_v[t] = model.value(ot, pt).numpy()
                    buf_o[t], buf_p[t], buf_m[t], buf_a[t] = o, p, mask, a.numpy()
                    obs, rew, done, mask, priv, eps = envs.step(a.numpy())
                    buf_r[t], buf_d[t] = rew, done
                    episodes += eps
                decisions += T * n
                with torch.no_grad():
                    last_v = model.value(
                        torch.from_numpy(norm_o(obs)), torch.from_numpy(norm_p(priv))
                    ).numpy()
                adv = np.zeros((T, n), np.float32)
                gae = np.zeros(n, np.float32)
                for t in reversed(range(T)):
                    next_v = last_v if t == T - 1 else buf_v[t + 1]
                    nonterminal = 1.0 - buf_d[t]
                    delta = buf_r[t] + config.gamma * next_v * nonterminal - buf_v[t]
                    gae = delta + config.gamma * config.lam * nonterminal * gae
                    adv[t] = gae
                ret = adv + buf_v
                flat = T * n
                b_o = torch.from_numpy(buf_o.reshape(flat, -1))
                b_p = torch.from_numpy(buf_p.reshape(flat, -1))
                b_m = torch.from_numpy(buf_m.reshape(flat, -1))
                b_a = torch.from_numpy(buf_a.reshape(flat))
                b_lp = torch.from_numpy(buf_lp.reshape(flat))
                b_adv = torch.from_numpy(adv.reshape(flat))
                b_ret = torch.from_numpy(ret.reshape(flat))
                stats: dict[str, list[float]] = {"policy": [], "value": [], "entropy": [], "kl": []}
                for _ in range(config.epochs):
                    order = rng.permutation(flat)
                    for start in range(0, flat, config.minibatch):
                        idx = torch.from_numpy(order[start : start + config.minibatch])
                        d = model.dist(b_o[idx], b_m[idx])
                        lp = d.log_prob(b_a[idx])
                        ratio = torch.exp(lp - b_lp[idx])
                        a_n = b_adv[idx]
                        a_n = (a_n - a_n.mean()) / (a_n.std() + 1e-8)
                        loss_pi = -torch.min(
                            ratio * a_n, torch.clamp(ratio, 1 - config.clip, 1 + config.clip) * a_n
                        ).mean()
                        loss_v = ((model.value(b_o[idx], b_p[idx]) - b_ret[idx]) ** 2).mean()
                        ent = d.entropy().mean()
                        loss = loss_pi + config.value_coef * loss_v - config.entropy * ent
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                        opt.step()
                        stats["policy"].append(loss_pi.item())
                        stats["value"].append(loss_v.item())
                        stats["entropy"].append(ent.item())
                        stats["kl"].append((b_lp[idx] - lp).mean().item())
                row: dict[str, Any] = {
                    "iteration": it,
                    "decisions": decisions,
                    "seconds": round(time.time() - t_start, 1),
                    "decisions_per_s": round(T * n / (time.time() - t0), 1),
                    "episodes": len(episodes),
                    **{k: round(float(np.mean(v)), 4) for k, v in stats.items()},
                }
                if episodes:
                    for key in episodes[0]:
                        values = [
                            float(e[key])
                            for e in episodes
                            if isinstance(e.get(key), (int, float, bool))
                        ]
                        if values:
                            row[key] = round(float(np.mean(values)), 4)
                logfile.write(json.dumps(row, ensure_ascii=False) + "\n")
                logfile.flush()
                log(row)
                if it % config.checkpoint_every == 0 or it == config.iterations:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "obs": (norm_o.mean, norm_o.var),
                            "priv": (norm_p.mean, norm_p.var),
                            "config": asdict(config),
                        },
                        out / "policy.pt",
                    )
                    export_policy(
                        model,
                        norm_o,
                        out / "policy.npz",
                        {**(meta or {}), "iteration": it, "decisions": decisions},
                    )
        return out / "policy.npz"
    finally:
        envs.close()


def numpy_policy(path: Path) -> Chooser:
    """`policy.npz`를 읽어 (관측, 고를 수 있는 행동) → 가장 높은 행동을 내는 함수 (시험과 견줌용. 대결 쪽은 같은 셈을
    정책 패키지에 둔다)."""
    data = np.load(path)
    mean, var = data["obs_mean"], data["obs_var"]
    layers = [(data[f"w{k}"], data[f"b{k}"]) for k in range(3)]

    def act(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
        x = np.clip((obs - mean) / np.sqrt(var + 1e-8), -10.0, 10.0)
        for k, (w, b) in enumerate(layers):
            x = w @ x + b
            if k < len(layers) - 1:
                x = np.tanh(x)
        return int(np.argmax(np.where(mask, x, -np.inf)))

    return act


def evaluate(
    factory: EnvFactory,
    choose: Chooser,
    episodes: int,
    envs: int = 16,
    seed: int = 12345,
    *,
    trace: bool = False,
) -> list[dict[str, Any]]:
    """정해진 고르기로 판을 돌려 판마다의 `episode` 숫자를 모은다. 환경마다 같은 수(episodes를 환경 수로 나눈 올림)의
    판을 받아, 같은 seed면 고르기가 달라도 같은 판들(탑과 흩은 값)로 견준다. trace면 판마다 고른 자리들의 (관측, 참값,
    마스크, 고른 행동)을 차례대로 `trace`에 붙인다 (기준선 가르치기용)."""
    vec = VecEnv(factory, envs, seed)
    quota = -(-episodes // envs)
    try:
        obs, mask, priv = vec.reset()
        per: list[list[dict[str, Any]]] = [[] for _ in range(envs)]
        steps: list[list[tuple[Any, ...]]] = [[] for _ in range(envs)]
        while min(len(p) for p in per) < quota:
            actions = np.array([choose(o, m) for o, m in zip(obs, mask, strict=True)])
            if trace:
                for k in range(envs):
                    steps[k].append((obs[k], priv[k], mask[k], int(actions[k])))
            obs, _, dones, mask, priv, eps = vec.step(actions)
            finished = iter(eps)
            for k, done in enumerate(dones):
                if done:
                    episode = next(finished)
                    if trace:
                        episode = {**episode, "trace": steps[k]}
                        steps[k] = []
                    if len(per[k]) < quota:
                        per[k].append(episode)
        return [e for p in per for e in p]
    finally:
        vec.close()


def shuffled(choose: Chooser, columns: list[int], seed: int = 0, memory: int = 4096) -> Chooser:
    """관측 섞기 시험: 관측의 columns 칸을 앞서 본 다른 관측(다른 판·걸음)의 같은 칸으로 바꿔 고르게 한다. 바꾼 값도 실제로
    나온 값이라 칸마다의 퍼짐은 그대로다. 성적이 떨어지면 고르기가 그 칸을 쓴다."""
    rng = np.random.default_rng(seed)
    seen: list[NDArray[np.float32]] = []
    cols = np.asarray(columns)

    def act(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
        x = obs.copy()
        if seen:
            x[cols] = seen[int(rng.integers(len(seen)))][cols]
        if len(seen) < memory:
            seen.append(obs.copy())
        else:
            seen[int(rng.integers(memory))] = obs.copy()
        return choose(x, mask)

    return act


Logistic = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
"""로지스틱 회귀: (칸마다 평균, 칸마다 표준편차, 가중치(마지막이 치우침))"""


def fit_logistic(
    x: NDArray[np.floating[Any]],
    y: NDArray[np.floating[Any]],
    l2: float = 1e-2,
    iterations: int = 50,
) -> Logistic:
    """로지스틱 회귀를 뉴턴 방법으로 맞춘다 (칸마다 고르게 한 뒤, 치우침 밖에 L2). 기준선용: 같은 관측에서 일어날 일의 몫을
    곧은 셈으로 어림하면 어디까지 되나를 본다."""
    x = np.asarray(x, dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-6
    z = np.hstack([(x - mean) / std, np.ones((len(x), 1))])
    w = np.zeros(z.shape[1])
    reg = l2 * np.eye(z.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -30.0, 30.0)))
        hess = (z * (p * (1.0 - p))[:, None]).T @ z + reg
        step = np.linalg.solve(hess, z.T @ (p - y) + reg @ w)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return mean, std, w


def logistic_prob(model: Logistic, x: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """`fit_logistic`의 몫 (x는 관측 하나나 여럿)."""
    mean, std, w = model
    z = (np.atleast_2d(x) - mean) / std
    return 1.0 / (1.0 + np.exp(-np.clip(z @ w[:-1] + w[-1], -30.0, 30.0)))
