"""관문 1: 12-23 실물에서 민 여섯 번과 당긴 세 번을 물리에서 같은 조건으로 다시 한다.

한 번마다 모르는 값(블록 높이, 마찰, 도구 단단함, 손의 무름)을 흩은 탑을 많이 만든다. 밀기는 닿은 뒤 처음 네 걸음의 휨이 실물과
비슷한 탑만 남기고(`TOLERANCE_MM`), 남은 탑의 절반 넘게가 실물과 같은 결과면 "같다"로 센다. 당기기는 그 블록을 밀 때 남은 탑으로
한다. 처음 네 걸음 뒤의 실물 값은 맞추는 데 쓰지 않는다.

    python replay.py --seeds 200 --out replay.json
"""

import argparse
import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tower_world as tw
from tower_world import F, Slot

HERE = Path(__file__).parent
ROOT = next(p for p in HERE.parents if (p / "build" / "wt" / "007-tools").is_dir())
PUSH_STEPS = ROOT / "build/wt/007-tools/rnd/007-tools/push_steps.json"
GRIP_SHOTS = ROOT / "build/wt/007-tools/rnd/007-tools/grip_shots.json"
REAL_PULLS = HERE / "real_pulls.json"

TOLERANCE_MM = 0.15
"""네 걸음 휨의 차(제곱평균제곱근)가 이 안이면 실물과 비슷한 탑이다. 실물의 휨은 같은 블록에서도 걸음마다 0.1 mm쯤 오르내린다"""
DRAG_MM = 2.0
"""위층 블록이 이만큼 넘게 따라가면 끌려간 것이다 (spec의 관문 1)"""
COLLAPSE = 3
"""당긴 블록 말고 이만큼 넘어지거나 떨어지면 무너진 것이다"""


def shift(
    tower: tw.Tower, slots: list[Slot], x: float = 0.0, y: float = 0.0, yaw: float = 0.0
) -> None:
    """블록들을 mm만큼 옮긴다."""
    for s in slots:
        T = tower.poses[s]
        T[:3, 3] += np.array([x, y, 0.0]) * 1e-3
        T[:3, :3] = tw.rotz(np.radians(yaw)) @ T[:3, :3]


def layers(tower: tw.Tower, lo: int, hi: int) -> list[Slot]:
    return [s for s in tower.poses if lo <= s[0] <= hi]


# ---- 밀 때마다의 실물 상태 (log 12-23의 두 판, 사진과 걸음 기록에서) ----


def fresh(t: tw.Tower) -> None:
    """새로 쌓은 탑."""


def before_run1_11(t: tw.Tower) -> None:
    shift(t, [(12, 0)], y=37.0)
    shift(t, [(13, 1)], y=23.0)


def before_run2_8(t: tw.Tower) -> None:
    shift(t, [(9, 0)], x=39.0)


def before_run2_7(t: tw.Tower) -> None:
    before_run2_8(t)
    shift(t, [(8, 0)], y=4.8)
    shift(t, layers(t, 9, 13), y=3.4)


def before_run2_10(t: tw.Tower) -> None:
    before_run2_7(t)
    shift(t, [(7, 0)], x=8.0)
    shift(t, layers(t, 8, 13), x=4.0)


@dataclass(frozen=True)
class Push:
    slot: Slot
    state: Callable[[tw.Tower], None]
    dragged: bool
    """실물에서 위층이 통째로 끌려갔나"""


PUSHES = {
    "run1-12": Push((12, 0), fresh, False),
    "run1-11": Push((11, 0), before_run1_11, False),
    "run2-9": Push((9, 0), fresh, False),
    "run2-8": Push((8, 0), before_run2_8, True),
    "run2-7": Push((7, 0), before_run2_7, True),
    "run2-10": Push((10, 0), before_run2_10, True),
}


@dataclass(frozen=True)
class RealPush:
    base: F
    """닿은 뒤 걸음마다 도구 밑동이 끝면에서 간 깊이 [mm] (블록이 간 양 + 휨)"""
    flex: F
    block: F


def real_push(name: str) -> RealPush:
    book = json.loads(PUSH_STEPS.read_text(encoding="utf-8"))
    p = next(q for q in book["pushes"] if q["name"] == name)
    rows = [dict(zip(book["columns"], r, strict=True)) for r in p["steps"]]
    before = [r["block"] for r in rows if r["at"] < 0.2 and r["flex"] < 0.12]
    zero = float(np.mean(before))
    first = next(
        i for i, r in enumerate(rows) if r["flex"] >= 0.12 or (r["block"] or 0.0) - zero >= 0.5
    )
    base, flex, block, last = [], [], [], 0.0
    for r in rows[first:]:
        moved = max(0.0, (r["block"] - zero) if r["block"] is not None else last)
        last = moved
        block.append(moved)
        flex.append(r["flex"])
        base.append(moved + max(0.0, r["flex"]))
    return RealPush(np.maximum.accumulate(np.array(base)), np.array(flex), np.array(block))


def tower_for(seed: int, state: Callable[[tw.Tower], None]) -> tuple[tw.Tower, np.random.Generator]:
    rng = np.random.default_rng(seed)
    t = tw.draw(rng)
    state(t)
    return t, rng


def push_once(args: tuple[str, int]) -> dict[str, Any]:
    name, seed = args
    p, real = PUSHES[name], real_push(name)
    t, rng = tower_for(seed, p.state)
    layer = p.slot[0]
    T = t.poses[p.slot]
    axis = np.array([1.0, 0.0, 0.0]) if layer % 2 else np.array([0.0, 1.0, 0.0])
    face = T[:3, 3] - axis * tw.LENGTH / 2
    face = face + np.cross([0.0, 0.0, 1.0], axis) * rng.normal(0.0, 0.7e-3)
    face[2] += rng.normal(0.0, 0.7e-3)
    w = tw.World(
        t, frozen=[s for s in t.poses if s[0] <= layer - 3], tool=tw.Tool(face=face, axis=axis)
    )
    w.run(0.4)
    start = w.snapshot()
    load = w.load_on(p.slot)
    weight = tw.MASS * tw.G * sum(1 for s in t.poses if s[0] > layer)
    out: dict[str, Any] = {
        "seed": seed,
        "share": load / weight,
        "mu": t.friction,
        "spring": t.spring,
        "sigma_mm": t.extra["sigma_mm"],
    }
    upper = [s for s in w.free if s[0] == layer + 1]
    beside = [s for s in w.free if s[0] == layer and s != p.slot]

    def gone(s: Slot) -> float:
        return float((w.at(s)[:3, 3] - start[s][:3, 3]) @ axis) * 1e3

    rows = []
    for k, depth in enumerate(real.base):
        w.push_to(depth * 1e-3, 0.01)
        w.run(0.12)
        rows.append(
            [
                round(w.flex * 1e3, 3),
                round(gone(p.slot), 2),
                [round(gone(s), 2) for s in upper],
                [round(gone(s), 2) for s in beside],
            ]
        )
        if k == 3:
            miss = np.array([r[0] for r in rows]) - real.flex[:4]
            out["miss_mm"] = float(np.sqrt(np.mean(miss**2)))
            if out["miss_mm"] > TOLERANCE_MM:
                out["kept"] = False
                out["rows"] = rows
                return out
    out["kept"] = True
    out["rows"] = rows
    out["upper_mm"] = rows[-1][2]
    out["dragged"] = bool(sum(v > DRAG_MM for v in rows[-1][2]) * 2 > len(upper))
    out["fallen"] = [list(s) for s in tw.fallen(start, w.snapshot(), p.slot)]
    return out


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, default=64)
    a.add_argument("--jobs", type=int, default=16)
    a.add_argument("--only", default="")
    a.add_argument("--out", default="")
    o = a.parse_args()
    names = [n for n in PUSHES if not o.only or n in o.only.split(",")]
    book: dict[str, Any] = {}
    with ProcessPoolExecutor(o.jobs) as pool:
        for n in names:
            rows = list(pool.map(push_once, [(n, s) for s in range(o.seeds)], chunksize=2))
            kept = [r for r in rows if r["kept"]]
            same = [r for r in kept if r["dragged"] == PUSHES[n].dragged]
            book[n] = rows
            share = len(same) / len(kept) if kept else float("nan")
            print(
                f"{n}: 실물 {'끌려감' if PUSHES[n].dragged else '가만함'} | 남은 탑 {len(kept)}/{len(rows)},"
                f" 같은 결과 {len(same)} ({share:.0%}) → {'같다' if share > 0.5 else '다르다'}",
                flush=True,
            )
    if o.out:
        Path(o.out).write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
