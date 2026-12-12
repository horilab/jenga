"""밀기 1단계 강화학습 (0007의 1, Fable 검토 2026-12-12의 걸음 1): 보며 밀기의 걸음마다 더 밀기(1·2·5·10 mm)나 그만을 고른다.

판 하나는 손끝 환경(`jenga_sim.fingertip`)에서 블록 하나를 끝면에서 빼낼 깊이(과녁 35 mm)까지 미는 시도다. 걸음마다
실물 보며 밀기(`jenga_skills.tap.push_watched`)처럼 출발 자리로 돌아와 본 읽기를 받는다. 서보 부하는 보지 않는다 (Fable
검토 (3)의 1).

- 과제 push-2 (`PushEnv`): 걸음마다 실물과 같은 물음(`jenga_msgs.PushStepRequest`)을 만들고, 정책 입력은 실물 정책과 같은
  셈(`jenga_policy.push.observation`)으로 낸다. 읽기는 실물처럼 시도의 처음 장 대비 쌓인 움직임에서 같은 장의 아래층(기준)을
  뺀 크기다 (`jenga_perception.change`가 처음 장에 대어 잰다). 걸음마다 돌아온 카메라가 비켜 선 만큼 모든 블록이 같이
  움직인 것으로 읽힌다 (기준을 빼면 사라지고 기준 옮김에만 남는다). 정책에 처음 묻는 자리는 실물처럼 출발 자리에서 첫
  걸음(`[tap] free_mm`)을 간 뒤다. 기준선 "지금 손 규칙"은 정책 0판(`params/policies/push-0.toml`)이다.
- 과제 push-1 (`PushEnvV1`, 학습 1이 쓴 것): 읽기가 걸음마다 새로 움직인 양이라 실물과 뜻이 달랐다. 학습 1을 평가하려고만
  남긴다.
- 흩는 것 (넓은 가정 폭. 실물 결과로 좁히기 전에는 이 정책을 실물 실행 칸에 올리지 않는다, 0007의 5): 블록 두께 흩어짐과
  휨, 마찰, 닿음 시간 상수, 손끝 무름, 출발 자리(트윈 오차), 미는 빠르기, 층·자리·미는 쪽, 읽기 잡음과 놓침, 카메라 비킴.
- 가운데 블록은 옆에서 안 보여 과녁 읽기가 없다 (Fable 검토 (3)의 3).
- 보상: 빼냄 +1, 그만 −0.3, 걸음마다 −0.01, 다른 몸이 1 mm 넘게 움직인 만큼 깎고(mm당 0.05, 1까지), 무너뜨림 −3.
  무너뜨림은 블록이 5 mm 넘게 내려가거나 15° 넘게 기울거나, 다른 몸이 10 mm 넘게 밀린 것이다 (줄인 탑의 위 덩어리는
  한 몸이라 밀려도 안 무너진다: 실물에서는 그만큼 밀린 위쪽 탑이 무너진다고 본다).
- 꼭 빼야 하는 판(하드 모드나 마지막 시도, 0004의 2)은 그만을 못 고른다.

    uv run python -m jenga_learn.push_rl train --out build/push-rl/run2 --iterations 400
    uv run python -m jenga_learn.push_rl eval --policy build/push-rl/run2/policy.npz --episodes 512 --logistic 768 --shuffle
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from horilab_learn.rl import (
    Chooser,
    EnvFactory,
    PPOConfig,
    evaluate,
    fit_logistic,
    logistic_prob,
    numpy_policy,
    shuffled,
    train,
)
from horilab_policy import load_spec, make_policy
from jenga_msgs import PushReading, PushStepAnswer, PushStepRequest, Slot
from jenga_policy.push import MAX_STEPS, OBS_NAMES, STEPS_MM, observation
from jenga_sim import block_names, surface_heights
from jenga_sim.fingertip import FingertipCase, FingertipEnv
from jenga_skills.tap import Watch, watch_stop
from jenga_tower import JengaParams, load_params

ROOT = Path(__file__).resolve().parents[4]
GOAL = 0.035
"""과녁이 이만큼 나오면 빼낼 수 있다 [m]: 끝면에서 미는 깊이 38 mm(`params` [push])에서 손끝 무름을 뺀 어림"""
FALL_SHIFT = 0.010
"""과녁 밖의 몸이 이만큼 넘게 밀리면 무너뜨린 것으로 본다 [m]"""
READINGS = (
    "target_mm", "upper_mm", "neighbor_mm", "reference_mm",
    "target_1", "upper_1", "neighbor_1", "target_2", "upper_2", "neighbor_2",
)  # fmt: skip
"""관측 섞기 시험에서 바꾸는 칸: 눈으로 읽은 움직임 (보였나·자리·깊이는 그대로 둔다)"""
OBS_NAMES_V1 = (
    "target_mm", "upper_mm", "neighbor_mm", "target_seen", "seen",
    "target_1", "upper_1", "neighbor_1", "target_2", "upper_2", "neighbor_2",
    "target_total", "upper_total", "neighbor_max",
    "last_step_mm", "pushed_mm", "steps", "layer", "middle", "must_extract",
)  # fmt: skip
"""push-1의 관측: 이번 걸음의 읽기 셋(걸음마다 새로 움직인 양)과 보였나, 앞 두 걸음의 읽기, 모은 값, 마지막으로 더 민
깊이, 믿은 끝면에서 더 민 깊이, 걸음 수, 층, 가운데 블록인가, 꼭 빼야 하나"""
READINGS_V1 = (
    "target_mm", "upper_mm", "neighbor_mm", "target_1", "upper_1", "neighbor_1",
    "target_2", "upper_2", "neighbor_2", "target_total", "upper_total", "neighbor_max",
)  # fmt: skip
PROBE = 2
"""로지스틱 회귀 기준선이 더 미는 행동 (2 mm)"""
RULES = "normal@1"
"""시뮬레이션 물음의 규칙 묶음 (밀기 걸음은 규칙 묶음마다 다르지 않다)"""


@dataclass(frozen=True)
class Spread:
    """흩는 폭 (넓은 가정). 실물 찌르기 결과가 모이면 좁힌다 (Fable 검토 걸음 4)."""

    thickness_sigma_mm: tuple[float, float] = (0.05, 0.2)
    bow_sigma_mm: tuple[float, float] = (0.0, 0.05)
    friction: tuple[float, float] = (0.12, 0.3)
    contact_time_ms: tuple[float, float] = (2.0, 4.0)
    stiffness_push: tuple[float, float] = (150.0, 1000.0)
    """미는 쪽 손끝 용수철 [N/m] (로그로 고르게)"""
    standoff_error_mm: tuple[float, float] = (-2.0, 8.0)
    """참 끝면이 믿은 끝면(출발 자리 앞 `gap`)보다 먼 양 [mm]: 12-09는 6 ~ 8 mm 멀었다"""
    side_mm: float = 2.0
    up_mm: float = 1.2
    speed_mm_s: tuple[float, float] = (3.0, 5.0)
    layers: tuple[int, int] = (2, 12)
    must_extract: float = 0.25
    read_sigma_mm: tuple[float, float] = (0.1, 0.3)
    """읽기 잡음 [mm]: 층 띠 0.1 ~ 0.3 mm (12-12 판 1)"""
    miss: float = 0.05
    """걸음 장의 읽기를 통째로 못 얻을 몫"""
    camera_sigma_mm: tuple[float, float] = (0.2, 1.0)
    """걸음마다 출발 자리로 돌아온 카메라가 비켜 서는 양의 축마다 표준편차 [mm] (push-2): 12-12 판 1은 1 ~ 1.5 mm"""


class _PushBase:
    """두 과제가 같이 쓰는 것: 판 뽑기, 마스크, 참값, 이웃 움직임, 판 맺기."""

    def __init__(self, params: JengaParams, seed: int, spread: Spread = Spread()) -> None:
        self.base, self.spread = params, spread
        self.rng = np.random.default_rng(seed)
        """판 뽑기 (탑, 흩은 값, 자리): 고르기가 달라도 k번째 판은 같다"""
        self.noise = np.random.default_rng(seed + 7_000_000)
        """걸음마다의 읽기 잡음과 놓침"""
        self.gap = params.tap.gap
        """믿은 끝면까지 출발 자리에서 [m] (실물 보며 밀기의 `gap_mm`)"""
        self.env: FingertipEnv | None = None

    def _case(self) -> tuple[JengaParams, FingertipCase, dict[str, float]]:
        s, r = self.spread, self.rng
        sigma = r.uniform(*s.thickness_sigma_mm) * 1e-3
        bow = r.uniform(*s.bow_sigma_mm) * 1e-3
        names = block_names(self.base)
        surfaces = {
            n: surface_heights(
                self.base,
                thickness=float(np.clip(r.normal(0.0, sigma), -2.5 * sigma, 2.5 * sigma)),
                bow=float(r.normal(0.0, bow)) if bow > 0 else 0.0,
            )
            for n in names
        }
        friction = r.uniform(*s.friction)
        contact = r.uniform(*s.contact_time_ms) * 1e-3
        params = replace(
            self.base,
            sim=replace(self.base.sim, friction=friction, contact_time=contact, timestep=0.001),
        )
        k = float(np.exp(r.uniform(np.log(s.stiffness_push[0]), np.log(s.stiffness_push[1]))))
        standoff = max(0.001, self.gap + r.uniform(*s.standoff_error_mm) * 1e-3)
        case = FingertipCase(
            layer=int(r.integers(s.layers[0], s.layers[1] + 1)),
            index=int(r.integers(-1, 2)),
            sign=int(r.choice([-1, 1])),
            surfaces=surfaces,
            stiffness=(k, r.uniform(150.0, 400.0), r.uniform(200.0, 600.0)),
            standoff=standoff,
            offset=(
                float(np.clip(r.normal(0.0, s.side_mm), -5.0, 5.0)) * 1e-3,
                float(np.clip(r.normal(0.0, s.up_mm), -3.0, 1.5)) * 1e-3,
            ),
        )
        hidden = {
            "sigma_mm": sigma * 1e3,
            "friction": friction,
            "contact_ms": contact * 1e3,
            "stiffness": k,
            "standoff_mm": standoff * 1e3,
        }
        return params, case, hidden

    def _start(self) -> FingertipEnv:
        """판 하나를 뽑아 손끝 환경을 만들고 판의 값을 둔다 (판 뽑기의 차례는 고르기와 상관없다)."""
        params, case, self.hidden = self._case()
        self.env = env = FingertipEnv(params, case)
        s = self.spread
        self.speed = self.rng.uniform(*s.speed_mm_s) * 1e-3
        self.read_sigma = self.rng.uniform(*s.read_sigma_mm)
        self.must = bool(self.rng.random() < s.must_extract)
        self.middle = case.index == 0
        layer_load = sum(env.load_on(n) for n in env.free if env.layer_of[n] == case.layer)
        self.load_share = env.load_on(env.target) / layer_load if layer_load > 0 else 0.0
        self.steps = 0
        self.ret = 0.0
        return env

    def _obs(self) -> NDArray[np.float32]:
        raise NotImplementedError

    def _mask(self) -> NDArray[np.bool_]:
        return np.array([not self.must, True, True, True, True])

    def _privileged(self) -> NDArray[np.float32]:
        env = self.env
        assert env is not None
        h = self.hidden
        return np.array(
            [
                self.load_share,
                env.target_moved() * 1e3,
                self._damage() * 1e3,
                h["sigma_mm"],
                h["friction"],
                h["contact_ms"],
                h["stiffness"] / 1000.0,
                h["standoff_mm"] - self.gap * 1e3,
            ],
            dtype=np.float32,
        )

    def _info(self) -> dict[str, Any]:
        return {"mask": self._mask(), "privileged": self._privileged()}

    def _damage(self) -> float:
        """과녁 밖의 몸이 가라앉힌 자리에서 가장 많이 움직인 길이 [m]."""
        env = self.env
        assert env is not None
        now = env.poses()
        return max(
            float(np.linalg.norm(now[n][:3, 3] - env.settled[n][:3, 3]))
            for n in now
            if n != env.target
        )

    def _outcome(self, reward: float) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]:
        """민 걸음 뒤: 무너뜨렸나, 빼낼 만큼 나왔나, 걸음이 다 됐나."""
        env = self.env
        assert env is not None
        damage = self._damage()
        if env.fallen() or damage > FALL_SHIFT or not np.isfinite(damage):
            return self._end(reward - 3.0, fell=True)
        if env.target_moved() >= GOAL:
            return self._end(reward + 1.0, success=True)
        if self.steps >= MAX_STEPS:
            return self._end(reward - 0.3, stopped=True)
        self.ret += reward
        return self._obs(), reward, False, self._info()

    def _end(
        self, reward: float, *, stopped: bool = False, fell: bool = False, success: bool = False
    ) -> tuple[Any, ...]:
        env = self.env
        assert env is not None
        damage = self._damage()
        if not fell and np.isfinite(damage):
            reward -= min(1.0, 0.05 * max(0.0, damage * 1e3 - 1.0))
        self.ret += reward
        episode = {
            "return": self.ret,
            "success": success,
            "fall": fell,
            "stopped": stopped,
            "steps": self.steps,
            "damage_mm": damage * 1e3 if np.isfinite(damage) else 999.0,
            "target_mm": env.target_moved() * 1e3,
            "load_share": self.load_share,
            "loose": self.load_share < 0.01,
            "middle": self.middle,
            "must": self.must,
            "layer": env.case.layer,
        }
        return self._obs(), reward, True, {**self._info(), "episode": episode}


class PushEnv(_PushBase):
    """과제 push-2: 실물과 같은 물음과 읽기 (모듈 설명)."""

    def reset(self) -> tuple[NDArray[np.float32], dict[str, Any]]:
        env = self._start()
        self.camera_sigma = self.rng.uniform(*self.spread.camera_sigma_mm)
        self.reached = self.base.tap.free
        """출발 자리에서 손가락이 간 깊이 [m]: 실물처럼 첫 걸음(닿지 않을 거리)을 간 뒤 정책에 처음 묻는다"""
        self.first = env.poses()
        """처음 장: 읽기는 이 장 대비다"""
        self.readings: list[PushReading] = []
        self.steps_mm: list[float] = []
        return self._obs(), self._info()

    def request(self) -> PushStepRequest:
        """지금 정책에 물을 것 (실물 흐름이 묻는 것과 같은 꼴)."""
        env = self.env
        assert env is not None
        return PushStepRequest(
            rules=RULES,
            slot=Slot.model_validate({"layer": env.case.layer, "index": env.case.index}),
            must_extract=self.must,
            middle=self.middle,
            readings=list(self.readings),
            steps_mm=list(self.steps_mm),
            pushed_mm=(self.reached - self.gap) * 1e3,
        )

    def _obs(self) -> NDArray[np.float32]:
        return observation(self.request())

    def _read(self, now: dict[str, NDArray[np.float64]]) -> PushReading:
        """걸음 장의 읽기: 처음 장 대비 가로 움직임에 카메라 비킴(모든 블록에 같이)과 블록마다 읽기 잡음을 얹고, 아래층
        가운데 값을 기준으로 뺀다 (`jenga_skills.tap.watch`와 같은 셈). 아래층에는 고정 받침 층(L − 2)의 셋도 든다."""
        env = self.env
        assert env is not None
        if self.noise.random() < self.spread.miss:
            return PushReading()
        L = env.case.layer
        shift = self.noise.normal(0.0, self.camera_sigma, 2)

        def seen(n: str | None) -> NDArray[np.float64]:
            moved = np.zeros(2) if n is None else (now[n][:3, 3] - self.first[n][:3, 3])[:2] * 1e3
            return moved + shift + self.noise.normal(0.0, self.read_sigma, 2)

        below = [seen(n) for n in env.free if env.layer_of[n] == L - 1] + [
            seen(None) for _ in range(3)
        ]
        ref = np.median(below, axis=0)
        above = [n for n in now if n == "lump" or env.layer_of.get(n, 0) > L]
        same = [n for n in env.free if env.layer_of[n] == L and n != env.target]
        upper = float(np.linalg.norm(np.median([seen(n) for n in above], axis=0) - ref))
        neighbor = max(float(np.linalg.norm(seen(n) - ref)) for n in [*same, *above])
        target = 0.0 if self.middle else float(np.linalg.norm(seen(env.target) - ref))
        return PushReading(
            target_mm=target,
            upper_mm=upper,
            neighbor_mm=neighbor,
            reference_mm=float(np.linalg.norm(ref)),
            target_seen=not self.middle,
            seen=True,
        )

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]:
        env = self.env
        assert env is not None
        self.steps += 1
        reward = -0.01
        if action == 0:
            return self._end(reward - 0.3, stopped=True)
        step = STEPS_MM[action - 1]
        self.reached += step * 1e-3
        env.push_step(self.reached, self.speed)
        self.readings.append(self._read(env.poses()))
        self.steps_mm.append(step)
        return self._outcome(reward)


class PushEnvV1(_PushBase):
    """과제 push-1 (학습 1): 읽기가 걸음마다 새로 움직인 양이다. 학습 1을 평가하려고만 남긴다."""

    def reset(self) -> tuple[NDArray[np.float32], dict[str, Any]]:
        self._start()
        self.reached = self.gap - 0.002
        """지금까지 보낸 깊이 [m]: 믿은 끝면 2 mm 앞에서 더듬기 시작한다"""
        self.history: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 3
        self.totals = [0.0, 0.0, 0.0]
        self.last_step = 0.0
        self.reading = (0.0, 0.0, 0.0, 0.0 if self.middle else 1.0, 1.0)
        return self._obs(), self._info()

    def _obs(self) -> NDArray[np.float32]:
        env = self.env
        assert env is not None
        t, u, nb, seen_t, seen = self.reading
        (t1, u1, n1), (t2, u2, n2) = self.history[-2], self.history[-3]
        return np.array(
            [
                t, u, nb, seen_t, seen, t1, u1, n1, t2, u2, n2,
                self.totals[0], self.totals[1], self.totals[2],
                self.last_step * 1e3, (self.reached - self.gap) * 1e3,
                self.steps / MAX_STEPS, env.case.layer / 13.0, float(self.middle), float(self.must),
            ],
            dtype=np.float32,
        )  # fmt: skip

    def _read(
        self, before: dict[str, NDArray[np.float64]], after: dict[str, NDArray[np.float64]]
    ) -> tuple[float, ...]:
        """걸음 장의 읽기 (Watch와 같은 셋): 아래층 가운데 움직임을 기준으로 빼고, 가로 움직임에 읽기 잡음을 얹는다."""
        env = self.env
        assert env is not None
        L = env.case.layer
        move = {n: (after[n][:3, 3] - before[n][:3, 3])[:2] * 1e3 for n in after}
        below = [move[n] for n in env.free if env.layer_of[n] == L - 1]
        ref = np.median(below, axis=0)
        above = [n for n in move if n == "lump" or env.layer_of.get(n, 0) > L]
        same = [n for n in env.free if env.layer_of[n] == L and n != env.target]

        def noisy(v: NDArray[np.float64]) -> float:
            return float(np.linalg.norm(v - ref + self.noise.normal(0.0, self.read_sigma, 2)))

        if self.noise.random() < self.spread.miss:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        target = 0.0 if self.middle else noisy(move[env.target])
        upper = noisy(np.median([move[n] for n in above], axis=0))
        neighbor = max(noisy(move[n]) for n in [*same, *above])
        return (target, upper, neighbor, 0.0 if self.middle else 1.0, 1.0)

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]:
        env = self.env
        assert env is not None
        self.steps += 1
        reward = -0.01
        if action == 0:
            return self._end(reward - 0.3, stopped=True)
        step = STEPS_MM[action - 1] * 1e-3
        self.reached += step
        self.last_step = step
        before = env.poses()
        env.push_step(self.reached, self.speed)
        after = env.poses()
        self.reading = self._read(before, after)
        t, u, nb, _, seen = self.reading
        self.history.append((t, u, nb))
        if seen:
            self.totals = [self.totals[0] + t, self.totals[1] + u, max(self.totals[2], nb)]
        return self._outcome(reward)


def make_env(seed: int) -> PushEnv:
    """프로세스마다 부르는 환경 만들기 (`horilab_learn.rl`의 factory)."""
    return PushEnv(load_params(ROOT / "params" / "jenga.toml"), seed)


def make_env_v1(seed: int) -> PushEnvV1:
    """학습 1의 과제 (평가용)."""
    return PushEnvV1(load_params(ROOT / "params" / "jenga.toml"), seed)


def always(step_action: int):
    """늘 같은 깊이로 더 민다 (기준선 "늘 계속")."""

    def choose(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
        return step_action

    return choose


RULE = make_policy(load_spec(ROOT / "params" / "policies" / "push-0.toml"))
"""정책 0판 (push-2의 기준선 "지금 손 규칙")"""


def push_rule(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
    """정책 0판에 묻는다 (push-2 기준선). 정책 0판은 지금 읽기만 보므로 관측에서 그 읽기로 물음을 다시 만든다."""
    o = dict(zip(OBS_NAMES, obs.tolist(), strict=True))
    readings = []
    if o["steps"] > 0:
        readings.append(
            PushReading(
                target_mm=o["target_mm"],
                upper_mm=o["upper_mm"],
                neighbor_mm=o["neighbor_mm"],
                reference_mm=o["reference_mm"],
                target_seen=o["target_seen"] > 0.5,
                seen=o["seen"] > 0.5,
            )
        )
    request = PushStepRequest(
        rules=RULES,
        slot=Slot.model_validate(
            {"layer": max(1, round(o["layer"] * 13)), "index": 0 if o["middle"] > 0.5 else 1}
        ),
        must_extract=not bool(mask[0]),
        middle=o["middle"] > 0.5,
        readings=readings,
        steps_mm=[max(o["last_step_mm"], 1.0)] * len(readings),
        pushed_mm=o["pushed_mm"],
    )
    answer = RULE.decide(request, np.random.default_rng(0))
    assert isinstance(answer, PushStepAnswer)
    return 0 if answer.action == "stop" else STEPS_MM.index(answer.step_mm) + 1


def watch_rule_v1(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
    """push-1의 기준선: 지금 손 규칙(`watch_stop`)을 걸음마다 새로 움직인 양에 쓴다. 첫 걸음이나 아직 끝면에 못 닿았으면
    2 mm씩 더듬고, 위층이 같이 밀리거나(resisted) 이웃이 끌리면(dragged) 그만둘 수 있을 때 그만, 과녁이 민 만큼
    갔으면(pushed) 10 mm씩 밀어 낸다. 과녁이 안 보이면(가운데 블록, 놓친 장) 그만둘 수 있을 때 그만둔다."""
    o = dict(zip(OBS_NAMES_V1, obs, strict=True))
    if o["steps"] == 0:
        return 2
    command = o["last_step_mm"]
    w = None
    if o["seen"] and o["target_seen"]:
        w = Watch(
            float(o["target_mm"]), float(o["upper_mm"]), float(o["neighbor_mm"]), None, 0.0, 3
        )
    reason = watch_stop(w, command)
    if reason in ("unseen", "resisted", "dragged") and mask[0]:
        return 0
    if reason == "pushed" or o["target_total"] > 3.0:
        return 4
    return 2


def logistic_rule(
    episodes: int,
    envs: int = 16,
    seed: int = 777,
    factory: EnvFactory = make_env,
    names: tuple[str, ...] = OBS_NAMES,
) -> tuple[Chooser, dict[str, Any]]:
    """로지스틱 회귀 기준선 (Fable 검토 걸음 1의 통과 기준): 평가와 다른 판들을 늘 2 mm로 밀어, 걸음마다의 관측에서 "이대로
    2 mm씩 밀면 빼낼 몫"을 로지스틱 회귀로 배운다. 고르기는 그 몫이 문턱 아래면 (그만둘 수 있을 때) 그만, 아니면 2 mm 더
    밀기다. 이 고르기는 그만둘 때까지 늘 2 mm와 같은 길을 가므로, 문턱마다의 보상을 모은 판들에서 그대로 셈해 가장 좋은
    문턱을 고른다."""
    eps = evaluate(factory, always(PROBE), episodes, envs=envs, seed=seed, trace=True)
    x = np.array([s[0] for e in eps for s in e["trace"]], dtype=np.float64)
    y = np.array([float(e["success"]) for e in eps for _ in e["trace"]])
    model = fit_logistic(x, y)
    prob = [logistic_prob(model, np.array([s[0] for s in e["trace"]])) for e in eps]

    def mean_return(theta: float) -> float:
        total = 0.0
        for e, p in zip(eps, prob, strict=True):
            ret = float(e["return"])
            for k, (_, priv, mask, _) in enumerate(e["trace"]):
                if mask[0] and p[k] < theta:
                    ret = -0.01 * (k + 1) - 0.3 - min(1.0, 0.05 * max(0.0, float(priv[2]) - 1.0))
                    break
            total += ret
        return total / len(eps)

    thetas = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    scores = [mean_return(float(t)) for t in thetas]
    theta = float(thetas[int(np.argmax(scores))])

    def choose(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
        return 0 if mask[0] and logistic_prob(model, obs)[0] < theta else PROBE

    report = {
        "episodes": len(eps),
        "states": len(x),
        "success_share": float(y.mean()),
        "theta": theta,
        "train_return": max(scores),
        "weights": dict(zip(names, model[2][:-1].round(3).tolist(), strict=True)),
    }
    return choose, report


def compare(results: dict[str, list[dict[str, Any]]], name: str = "배운 정책") -> None:
    """같은 판들에서 name과 나머지의 보상 차(판끼리 짝지은 차의 평균 ± 표준오차)와 빼냄·무너뜨림 몫의 차를 적는다."""
    mine = results[name]
    for other, eps in results.items():
        if other == name:
            continue
        diff = np.array([a["return"] - b["return"] for a, b in zip(mine, eps, strict=True)])

        def share(xs: list[dict[str, Any]], key: str) -> float:
            return 100.0 * float(np.mean([bool(x[key]) for x in xs]))

        print(
            f"{name} - {other}: 보상 {diff.mean():+.3f} ± {diff.std(ddof=1) / np.sqrt(len(diff)):.3f}, "
            f"빼냄 {share(mine, 'success') - share(eps, 'success'):+.1f} %p, "
            f"무너뜨림 {share(mine, 'fall') - share(eps, 'fall'):+.1f} %p",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="밀기 1단계 강화학습: 가르치기와 기준선 견줌")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--iterations", type=int, default=300)
    t.add_argument("--envs", type=int, default=16)
    t.add_argument("--steps", type=int, default=32)
    t.add_argument("--lr-end", type=float, default=None, help="학습률을 이 값까지 곧게 줄인다")
    e = sub.add_parser("eval")
    e.add_argument("--policy", type=Path)
    e.add_argument("--episodes", type=int, default=512)
    e.add_argument("--envs", type=int, default=16)
    e.add_argument("--out", type=Path)
    e.add_argument(
        "--logistic", type=int, default=0, help="로지스틱 회귀 기준선을 가르칠 판 수 (0이면 안 함)"
    )
    e.add_argument("--shuffle", action="store_true", help="배운 정책을 읽기 칸을 섞어서도 돌린다")
    args = parser.parse_args()
    if args.command == "train":
        config = PPOConfig(
            envs=args.envs, steps=args.steps, iterations=args.iterations, lr_end=args.lr_end
        )
        train(
            make_env,
            config,
            args.out,
            meta={"task": "push-2", "obs": OBS_NAMES, "steps_mm": STEPS_MM},
        )
        return
    task = "push-2"
    if args.policy:
        task = json.loads(str(np.load(args.policy)["meta"])).get("task", "push-1")
    factory, names, readings, rule = (
        (make_env_v1, OBS_NAMES_V1, READINGS_V1, watch_rule_v1)
        if task == "push-1"
        else (make_env, OBS_NAMES, READINGS, push_rule)
    )
    print(f"과제 {task}", flush=True)
    choosers: dict[str, Any] = {
        "늘 2 mm": always(2),
        "늘 10 mm": always(4),
        "지금 손 규칙": rule,
    }
    reports: dict[str, Any] = {}
    if args.logistic:
        choosers["로지스틱 회귀"], reports["logistic"] = logistic_rule(
            args.logistic, envs=args.envs, factory=factory, names=names
        )
        r = reports["logistic"]
        print(
            f"로지스틱 회귀: 늘 2 mm로 민 판 {r['episodes']}개(걸음 {r['states']}개, 빼냄 몫 {r['success_share']:.2f})로 "
            f"배움, 문턱 {r['theta']:.2f}, 그 판들에서 보상 {r['train_return']:+.3f}",
            flush=True,
        )
    if args.policy:
        choosers["배운 정책"] = numpy_policy(args.policy)
        if args.shuffle:
            columns = [names.index(n) for n in readings]
            choosers["배운 정책, 읽기 섞음"] = shuffled(numpy_policy(args.policy), columns, seed=1)
    results = {}
    for name, choose in choosers.items():
        eps = evaluate(factory, choose, args.episodes, envs=args.envs)
        results[name] = eps
        loose = [e for e in eps if e["loose"]]
        tight = [e for e in eps if not e["loose"]]
        free = [e for e in eps if not e["must"]]

        def rate(xs: list[dict[str, Any]], key: str) -> str:
            return f"{sum(bool(x[key]) for x in xs)}/{len(xs)}" if xs else "-"

        print(
            f"{name}: 판 {len(eps)}, 보상 평균 {np.mean([x['return'] for x in eps]):+.3f}, 빼냄 {rate(eps, 'success')}, "
            f"무너뜨림 {rate(eps, 'fall')}, 그만 {rate(eps, 'stopped')} | 헐거운 블록 빼냄 {rate(loose, 'success')}, "
            f"짐 받는 블록 무너뜨림 {rate(tight, 'fall')}, 그만둘 수 있는 판 무너뜨림 {rate(free, 'fall')}, "
            f"이웃 움직임 가운데값 {np.median([x['damage_mm'] for x in eps]):.2f} mm, 걸음 평균 {np.mean([x['steps'] for x in eps]):.1f}",
            flush=True,
        )
    if "배운 정책" in results:
        compare(results)
    if args.out:
        args.out.write_text(
            json.dumps({"episodes": results, **reports}, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
