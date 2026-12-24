"""실물과 시뮬레이션에서 같은 판단으로 밀었을 때 일어나는 일의 종류와 잦기를 견준다 (갈래 008, 관문 1).

실물 한 판을 똑같이 다시 내는지로 재지 않는다 (12-24 사용자: 무슨 일이 일어날지는 사람도 모른다). 실물의 밀기는 그때의
규칙(갈래 007의 `Judge`)이 걸음을 정했으므로, 시뮬레이션의 밀기도 같은 규칙으로 밀고, 실물만큼 잡음을 섞은 읽기에서 같은
셈으로 "무슨 일이 있었나"를 낸다.

- 일의 종류: 끝까지 밀림, 처음부터 빡빡해 일찍 그만둠, 빡빡하지 않은데 일찍 그만둠, 가다가 중간에 그만둠, 무너짐.
  겹쳐 세는 것: 옆 블록이 따라옴(1 · 2 · 4 mm), 밀리다가 중간에 걸림.
- 세상 후보의 점수: 실물 밀기 하나하나에 대해 그와 닮은 시뮬레이션 밀기의 몫을 내고, 그 몫들의 기하 평균을 낸다.
  실물 기록이 늘면 이 점수가 후보를 더 날카롭게 가른다. 지금 실물은 밀기 여섯이다.

    python census.py build/008/push-train build/008/push-messy
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import push_env as pe
import teach
from numpy.typing import NDArray

F = NDArray[np.float64]
REPEATS = 2
EARLY_MM = 12.0
OUT_MM = 30.0
TIGHT_MM = 0.5
"""닿은 뒤 처음 5 mm의 평균 휨이 이보다 크면 빡빡한 블록이다"""
CATCH_MM = 0.4
FREE_MM = 0.3


@dataclass(frozen=True)
class What:
    """밀기 하나에서 있었던 일 (읽기에서 낸 것)."""

    kind: str
    """through, tight, early, mid, fell"""
    travel: float
    flex_early: float
    beside: float
    catch: bool


def _median(v: F) -> float:
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) else 0.0


def describe(steps: F, fell: bool = False) -> What:
    """걸음들 (걸음, 7: at, flex, block, above, beside, base, below) → 있었던 일."""
    a = np.asarray(steps, dtype=np.float64)
    flex = np.nan_to_num(a[:, 1], nan=0.0)
    before = (a[:, 0] < 0.2) & (flex < 0.12)
    zero = _median(a[before, 2]) if before.any() else 0.0
    block = a[:, 2] - zero
    hit = np.flatnonzero((flex >= 0.12) | (np.nan_to_num(block, nan=0.0) >= 0.5))
    first = int(hit[0]) if len(hit) else len(a) - 1
    travel = max(_median(block[-2:]), 0.0)
    gone = np.where(
        np.isnan(block),
        np.interp(np.arange(len(a)), np.flatnonzero(~np.isnan(block)), block[~np.isnan(block)]),
        block,
    )
    after = np.arange(len(a)) >= first
    near = after & (gone <= 5.0)
    if near.sum() < 3:
        near = after & (np.arange(len(a)) < first + 3)
    flex_early = float(flex[near].mean()) if near.any() else 0.0
    beside = _median(a[-2:, 4]) - (_median(a[before, 4]) if before.any() else 0.0)
    free = after & (gone >= 2.0) & (gone <= 10.0)
    late = np.flatnonzero(after & (gone > 10.0))
    late_max = max((float(flex[j : j + 3].mean()) for j in late if j + 3 <= len(a)), default=0.0)
    catch = bool(free.any() and flex[free].mean() < FREE_MM and late_max >= CATCH_MM)
    if fell:
        kind = "fell"
    elif travel >= OUT_MM or a[-1, 0] >= 36.0:
        kind = "through"
    elif travel < EARLY_MM:
        kind = "tight" if flex_early >= TIGHT_MM else "early"
    else:
        kind = "mid"
    return What(kind, travel, flex_early, beside, catch)


def real_pushes() -> dict[str, What]:
    book = json.loads((teach.TOOLS / "push_steps.json").read_text(encoding="utf-8"))
    out = {}
    for p in book["pushes"]:
        rows = np.array(
            [[np.nan if v is None else v for v in r] for r in p["steps"]], dtype=np.float64
        )
        out[p["name"]] = describe(rows)
    return out


def sim_pushes(folder: str, middle: bool = True) -> list[What]:
    """책의 밀기마다 규칙으로 밀고 있었던 일을 낸다. 실물 여섯이 다 가운데 블록이라 가운데 블록만 센다."""
    table = pe.Table.load(folder)
    reward = pe.Reward()
    out = []
    for i in range(table.n):
        if middle and table.place[i] != 0:
            continue
        for rep in range(REPEATS):
            read = table.readings(i, np.random.default_rng([11, i, rep]))
            what, _, k, _, _ = teach.play_rule(table, i, read, reward)
            out.append(describe(read[: k + 1], what == "fell"))
    return out


def like(real: What, sim: What) -> bool:
    if real.kind != sim.kind:
        return False
    if abs(real.flex_early - sim.flex_early) > max(0.15, 0.4 * real.flex_early):
        return False
    if abs(real.beside - sim.beside) > max(0.6, 0.5 * abs(real.beside)):
        return False
    return real.kind == "through" or abs(real.travel - sim.travel) <= max(4.0, 0.5 * real.travel)


ROWS = (
    ("끝까지 밀림", lambda w: w.kind == "through"),
    ("처음부터 빡빡해 일찍 그만둠", lambda w: w.kind == "tight"),
    ("빡빡하지 않은데 일찍 그만둠", lambda w: w.kind == "early"),
    ("가다가 중간에 그만둠", lambda w: w.kind == "mid"),
    ("무너짐", lambda w: w.kind == "fell"),
    ("옆 블록이 1 mm 넘게 따라옴", lambda w: w.beside >= 1.0),
    ("옆 블록이 2 mm 넘게 따라옴", lambda w: w.beside >= 2.0),
    ("옆 블록이 4 mm 넘게 따라옴", lambda w: w.beside >= 4.0),
    ("빡빡하고 옆 블록이 1 mm 넘게 따라옴", lambda w: w.kind == "tight" and w.beside >= 1.0),
    ("밀리다가 중간에 걸림", lambda w: w.catch),
)


def main() -> None:
    real = real_pushes()
    worlds = {Path(f).name: sim_pushes(f) for f in sys.argv[1:]}
    print("실물 밀기 여섯에서 있었던 일")
    for name, w in real.items():
        print(
            f"  {name}: {w.kind}, 블록 {w.travel:.1f} mm, 처음 휨 {w.flex_early:.2f}, 옆 블록 {w.beside:+.2f}, 중간에 걸림 {'예' if w.catch else '아니오'}"
        )
    print("\n있었던 일 | 실물 (6) | " + " | ".join(f"{n} ({len(w)})" for n, w in worlds.items()))
    for title, test in ROWS:
        cells = [f"{sum(test(w) for w in real.values())}/6"]
        cells += [f"{np.mean([test(w) for w in ws]):.1%}" for ws in worlds.values()]
        print(f"{title} | " + " | ".join(cells))
    print("\n실물 밀기마다 닮은 시뮬레이션 밀기의 몫 | " + " | ".join(worlds))
    scores = {n: [] for n in worlds}
    for name, r in real.items():
        cells = []
        for n, ws in worlds.items():
            share = float(np.mean([like(r, w) for w in ws]))
            scores[n].append(share)
            cells.append(f"{share:.1%}")
        print(f"{name} | " + " | ".join(cells))
    print(
        "점수 (기하 평균, 닮은 것이 없으면 판 수의 역수로 친다) | "
        + " | ".join(
            f"{float(np.exp(np.mean(np.log(np.maximum(s, 1.0 / (len(worlds[n]) + 1)))))):.2%}"
            for n, s in scores.items()
        )
    )


if __name__ == "__main__":
    main()
