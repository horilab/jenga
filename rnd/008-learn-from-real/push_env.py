"""밀기의 "더 밀기 / 그만"을 배우는 환경 (갈래 008, 첫 바퀴). 물리에서 뽑은 책(`rollout.py`) 위에서 돈다.

- 판 하나는 책의 밀기 하나다. 정책은 걸음마다 그만, 1 mm, 4 mm 가운데 하나를 고른다 (갈래 007의 걸음과 같다).
- 정책이 보는 것은 실물에서도 읽히는 일곱 숫자(갈래 007의 `PushStep`)에 실물만큼의 잡음을 섞은 것이다. 잡음의 크기는 12-23
  실물 밀기 여섯의 걸음(`push_steps.json`)에서 어림했다 (`Noise`). 값 함수만 참값을 본다.
- 결과는 넷이다: 깨끗이 빼냄(끝까지 밀었고 위 탑이 5 mm 안으로만 끌렸다), 끌고 빼냄, 무너짐(민 블록 말고 셋 넘게 넘어짐),
  그만둠.

읽은 숫자에서 정책에 넣을 칸을 만드는 `features`는 실물 걸음 기록에도 그대로 쓴다.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rollout
from numpy.typing import NDArray

F = NDArray[np.float64]

STOP, STEP, SLIDE = 0, 1, 2
JUMP = (0, 1, 4)
"""행동마다 가는 걸음 [mm]"""
GOAL_K = 41
"""이 걸음(믿는 끝면에서 38 mm)에 닿으면 다 민 것이다 (params/jenga.toml의 depth_mm)"""
OUT_MM = 30.0
"""다 밀었을 때 블록이 이만큼 넘게 나가 있어야 빼낸 것이다"""
CLEAN_MM = 5.0
"""빼냈을 때 위층들이 끌려간 양(가운데 값)이 이보다 작아야 깨끗이 빼낸 것이다"""
READ = ("at", "flex", "block", "above", "beside", "base", "below")
MIDWAY = 0.7
"""배울 때 이 몫의 판은 밀던 중간 걸음에서 시작한다"""


@dataclass(frozen=True)
class Reward:
    out: float = 1.0
    fell: float = -5.0
    stop: float = -0.2
    """그만두면 다른 블록을 다시 밀어야 한다 (실물에서 한 번에 1 ~ 2분)"""
    look: float = -0.005
    """결정 하나 (서서 보고 읽는 시간)"""
    drag_per_mm: float = 0.1
    drag_most: float = 1.5
    """위층을 끌고 간 양의 벌. 물리에서 빡빡한 블록은 위 탑을 통째로 업고 가서(블록이 간 만큼 위층도 간다) 끝에서야
    무너진다. 블록이 나가도 위 탑이 10 mm 넘게 틀어졌으면 빼낸 것이 아니다"""


@dataclass(frozen=True)
class Noise:
    """읽기의 잡음 [mm]. 12-23 실물 밀기 여섯에서 어림했다: 끌려가지 않은 셋의 위층 읽기는 표준편차 1.9 ~ 4.3(−10 ~ +7),
    옆 블록 0.15 ~ 0.2, 바로 아래층 0.8 ~ 2.2(−6 ~ +3), 블록 0.3 ~ 0.8, 팔 셈은 깊이에 따라 0에서 1 ~ 2로 는다."""

    at: float = 0.3
    flex: float = 0.04
    block: float = 0.45
    block_bias: float = 0.5
    block_lost: float = 0.05
    above: float = 1.6
    above_bias: float = 1.6
    above_wild: float = 0.06
    beside: float = 0.2
    beside_bias: float = 0.15
    below: float = 1.3
    below_wild: float = 0.05
    base: float = 0.3
    base_drift: tuple[float, float] = (0.5, 2.0)


class Table:
    """책에서 정책과 결과에 쓰는 참값만 뽑은 표: 걸음마다 휨, 블록·위층·옆·아래층이 간 양, 넘어진 수."""

    def __init__(self, book: dict[str, Any]) -> None:
        meta = book["meta"]
        gone = np.clip(rollout.travel(book), -60.0, 60.0)
        n = len(meta)
        self.n = n
        self.layer = np.array([m["layer"] for m in meta])
        self.place = np.array([m["place"] for m in meta])
        self.share = np.array([m["share"] for m in meta])
        self.mu = np.array([m["mu"] for m in meta])
        self.sigma = np.array([m["sigma_mm"] for m in meta])
        self.gap = np.array([m["gap_mm"] for m in meta])
        self.flex = book["tip"][:, :, 0].astype(np.float64)
        self.down = book["down"].astype(np.int64)
        self.after = book["after"].astype(np.int64)
        steps = gone.shape[1]
        self.block = np.zeros((n, steps))
        self.above = np.zeros((n, steps))
        self.over = np.zeros((n, steps))
        self.beside = np.zeros((n, steps))
        self.below = np.zeros((n, steps))
        for i in range(n):
            layer, place = int(self.layer[i]), int(self.place[i])
            at = (layer - 1) * 3
            self.block[i] = gone[i, :, at + place + 1]
            ups = [np.median(gone[i, :, (u - 1) * 3 : u * 3], axis=1) for u in range(layer + 1, 14)]
            self.above[i] = np.max(ups, axis=0)
            self.over[i] = np.median(gone[i, :, layer * 3 :], axis=1)
            self.beside[i] = np.max(
                [gone[i, :, at + p + 1] for p in (-1, 0, 1) if p != place], axis=0
            )
            self.below[i] = np.median(gone[i, :, at - 3 : at], axis=1)
        self.fell_at = np.array(
            [
                int(np.argmax(d >= rollout.COLLAPSE)) if (d >= rollout.COLLAPSE).any() else 99
                for d in self.down
            ]
        )
        """무너진 걸음 (안 무너지면 99)"""

    @staticmethod
    def load(folder: str | Path) -> Table:
        return Table(rollout.load(folder))

    def readings(self, i: int, rng: np.random.Generator, noise: Noise = Noise()) -> F:
        """밀기 i의 걸음마다 읽기 (걸음, 7): at, flex, block, above, beside, base, below. 안 읽힌 것은 nan이다."""
        steps = self.flex.shape[1]
        k = np.arange(steps, dtype=np.float64)
        out = np.zeros((steps, 7))
        out[:, 0] = k - rollout.START_MM + rng.normal(0.0, noise.at, steps)
        out[:, 1] = self.flex[i] + rng.normal(0.0, noise.flex, steps)
        out[:, 2] = (
            self.block[i] + rng.normal(0.0, noise.block_bias) + rng.normal(0.0, noise.block, steps)
        )
        out[rng.random(steps) < noise.block_lost, 2] = np.nan
        out[:, 3] = (
            self.above[i] + rng.normal(0.0, noise.above_bias) + rng.normal(0.0, noise.above, steps)
        )
        wild = rng.random(steps) < noise.above_wild
        out[wild, 3] = self.above[i][wild] + rng.uniform(-10.0, 6.0, int(wild.sum()))
        out[:, 4] = (
            self.beside[i]
            + rng.normal(0.0, noise.beside_bias)
            + rng.normal(0.0, noise.beside, steps)
        )
        drift = rng.uniform(*noise.base_drift)
        out[:, 5] = drift * np.clip(out[:, 0], 0.0, None) / 40.0 + rng.normal(
            0.0, noise.base, steps
        )
        out[:, 6] = self.below[i] + rng.normal(0.0, noise.below, steps)
        wild = rng.random(steps) < noise.below_wild
        out[wild, 6] = self.below[i][wild] + rng.uniform(-6.0, 4.0, int(wild.sum()))
        return out

    def result(self, i: int, k: int, stopped: bool) -> tuple[str, float]:
        """걸음 k에서 끝났을 때의 결과와 위층이 끌려간 양 [mm]. 결과는 out(깨끗이 빼냄), dragged(위 탑을 CLEAN_MM 넘게
        끌고 빼냄), fell(무너짐), stop(그만둠)이다."""
        drag = float(max(self.over[i, k], 0.0))
        if (self.after[i, k] if stopped or k >= GOAL_K else self.down[i, k]) >= rollout.COLLAPSE:
            return "fell", drag
        if not stopped and k >= GOAL_K and self.block[i, k] >= OUT_MM:
            return ("out" if drag < CLEAN_MM else "dragged"), drag
        return "stop", drag

    def score(
        self, i: int, k: int, stopped: bool, looks: int, reward: Reward = Reward()
    ) -> tuple[str, float]:
        what, drag = self.result(i, k, stopped)
        base = {"out": reward.out, "dragged": reward.out, "fell": reward.fell, "stop": reward.stop}[
            what
        ]
        pen = 0.0 if what == "fell" else min(reward.drag_per_mm * drag, reward.drag_most)
        return what, base - pen + reward.look * looks

    def best(self, i: int, reward: Reward = Reward()) -> tuple[str, float]:
        """참값을 다 알 때 가장 좋은 끝 (1 mm 걸음으로): 견줄 위 한계다."""
        ends = [self.score(i, k, True, k + 1, reward) for k in range(GOAL_K)]
        ends.append(self.score(i, GOAL_K, False, GOAL_K, reward))
        return max(ends, key=lambda e: e[1])


SIZE = 22
TOUCH_MM = 0.15


def _slope(x: F, y: F) -> float:
    ok = ~np.isnan(y)
    if ok.sum() < 3 or np.ptp(x[ok]) < 1.0:
        return 0.0
    return float(np.clip(np.polyfit(x[ok], y[ok], 1)[0], -2.0, 2.0))


def features(steps: F, layer: int, place: int) -> NDArray[np.float32]:
    """지금까지 읽은 걸음들 (걸음, 7) → 정책에 넣는 칸. 실물 걸음 기록에도 같은 것을 쓴다."""
    a = np.asarray(steps, dtype=np.float64)
    at, flex = a[:, 0], np.nan_to_num(a[:, 1], nan=0.0)
    hit = np.flatnonzero(flex > TOUCH_MM)
    first = int(hit[0]) if len(hit) else -1
    touch_at = float(at[first] - flex[first]) if first >= 0 else 0.0
    gone = (
        np.where(np.arange(len(a)) >= first, at - flex - touch_at, 0.0)
        if first >= 0
        else np.zeros(len(a))
    )
    block = a[:, 2]
    near = gone >= gone[-1] - 10.0

    def last(col: int, n: int = 3) -> float:
        v = a[-n:, col]
        return float(np.nanmedian(v)) if not np.isnan(v).all() else 0.0

    def now(col: int) -> float:
        return 0.0 if np.isnan(a[-1, col]) else float(a[-1, col])

    def first3(col: int) -> float:
        v = a[:3, col]
        return float(np.nanmedian(v)) if not np.isnan(v).all() else 0.0

    out = [
        at[-1] / 40.0,
        len(a) / 40.0,
        flex[-1],
        flex[-2] if len(a) > 1 else 0.0,
        float(flex[-4:].mean()),
        float(flex.max()),
        float(flex[first:].mean()) if first >= 0 else 0.0,
        1.0 if first >= 0 else 0.0,
        gone[-1] / 40.0,
        (gone[-1] if np.isnan(block[-1]) else block[-1]) / 40.0,
        now(3) / 5.0,
        last(3) / 5.0,
        first3(3) / 5.0,
        _slope(gone[near], a[near, 3]),
        now(4) / 5.0,
        (last(4) - first3(4)) / 5.0,
        _slope(gone[near], a[near, 4]),
        last(6) / 5.0,
        _slope(gone[near], a[near, 6]),
        now(5) / 5.0,
        layer / 13.0,
        1.0 if place == 0 else 0.0,
    ]
    return np.asarray(out, dtype=np.float32)


class PushEnv:
    """`horilab_learn.rl`의 환경 꼴: reset() → (관측, 정보), step(행동) → (관측, 보상, 끝, 정보)."""

    def __init__(
        self, table: Table, seed: int, reward: Reward = Reward(), noise: Noise = Noise()
    ) -> None:
        self.table, self.reward, self.noise = table, reward, noise
        self.rng = np.random.default_rng(seed)
        self.i, self.k, self.looks = 0, 0, 0
        self.read: F = np.zeros((1, 7))
        self.seen: list[int] = []

    def reset(self) -> tuple[NDArray[np.float32], dict[str, Any]]:
        t = self.table
        self.i = int(self.rng.integers(t.n))
        self.read = t.readings(self.i, self.rng, self.noise)
        self.k, self.looks, self.seen = 0, 0, [0]
        if self.rng.random() < MIDWAY:
            # 밀던 중간에서 시작한다 (되감기): 처음부터만 하면 끝까지 가 본 판이 없어 "바로 그만"에 갇힌다
            last = min(GOAL_K - 1, int(t.fell_at[self.i]) - 1)
            self.k = int(self.rng.integers(0, max(last, 0) + 1))
            self.seen = list(range(self.k + 1))
            self.looks = self.k
        return self._obs(), self._info()

    def _obs(self) -> NDArray[np.float32]:
        t = self.table
        return features(self.read[self.seen], int(t.layer[self.i]), int(t.place[self.i]))

    def _info(self) -> dict[str, Any]:
        t, i, k = self.table, self.i, self.k
        mask = np.array([True, k + 1 <= GOAL_K, k + 4 <= GOAL_K])
        end, _ = t.result(i, GOAL_K, False)
        priv = np.array(
            [
                min(t.share[i], 2.0),
                t.mu[i] * 5.0,
                t.sigma[i] * 10.0,
                t.gap[i] / 5.0,
                t.flex[i, k],
                t.block[i, k] / 40.0,
                t.above[i, k] / 5.0,
                t.beside[i, k] / 5.0,
                t.below[i, k] / 5.0,
                min(t.fell_at[i] - k, 45) / 40.0,
                1.0 if end == "out" else 0.0,
                1.0 if end == "fell" else 0.0,
                min(t.over[i, GOAL_K], 40.0) / 40.0,
            ],
            dtype=np.float32,
        )
        return {"mask": mask, "privileged": priv}

    def step(self, action: int) -> tuple[NDArray[np.float32], float, bool, dict[str, Any]]:
        t, i = self.table, self.i
        self.looks += 1
        stopped = action == STOP
        if not stopped:
            self.k = min(self.k + JUMP[action], GOAL_K)
            self.seen.append(self.k)
        fell = t.down[i, self.k] >= rollout.COLLAPSE
        done = stopped or fell or self.k >= GOAL_K
        if not done:
            return self._obs(), self.reward.look, False, self._info()
        what, total = t.score(i, self.k, stopped, self.looks, self.reward)
        paid = self.reward.look * (self.looks - 1)
        info = self._info()
        info["episode"] = {
            "out": what == "out",
            "dragged": what == "dragged",
            "fell": what == "fell",
            "stopped": what == "stop",
            "drag_mm": 0.0 if what == "fell" else t.result(i, self.k, stopped)[1],
            "looks": self.looks,
            "depth": self.k,
            "reward": total,
        }
        return self._obs(), total - paid, True, info


_TABLES: dict[str, Table] = {}


def make(seed: int, folder: str, reward: Reward = Reward()) -> PushEnv:
    """환경 만드는 함수 (프로세스마다 표를 한 번 읽는다). `functools.partial`로 폴더와 보상을 묶어 넘긴다."""
    if folder not in _TABLES:
        _TABLES[folder] = Table.load(folder)
    return PushEnv(_TABLES[folder], seed, reward)


if __name__ == "__main__":
    table = Table.load(sys.argv[1])
    ends = [table.best(i) for i in range(table.n)]
    print(
        f"판 {table.n}: 참값을 다 알면 빼냄 {np.mean([e[0] == 'out' for e in ends]):.0%}, 점수 {np.mean([e[1] for e in ends]):.3f}"
    )
