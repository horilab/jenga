"""밀기 하나를 실물 블록으로 쌓은 후보 탑들과 견줘, 그 탑이 어떤 탑일지와 더 밀면 어떻게 될지를 낸다 (갈래 008).

로봇이 실물에서 정밀하게 읽는 것은 도구의 휨이다 (닿기 전 걸음에서 표준편차 0.02 mm, 12-23 실물 밀기 여섯). 그래서 밀기
하나를 "도구 밑동이 닿은 뒤 간 거리 s마다의 휨" 곡선으로 본다. 후보 탑은 `rollout.py`가 `--spread real`로 뽑은 책이고,
실물에서 본 곡선의 앞부분과 닮은 후보일수록 무겁게 쳐서(가중치) 뒷부분과 끝을 미리 낸다.

- 후보를 지어내지 않는다: 후보마다 실물 블록의 모양·무게·잰 마찰로 쌓은 탑을 물리로 민 것이다.
- 실물의 결과 숫자에 맞추지 않는다: 실물 밀기는 후보를 고르는 데만 쓰고, 후보 묶음을 만드는 값은 건드리지 않는다.
- 후보 묶음이 실물을 덮는지는 따로 잰다 (`cover`): 실물 곡선과 닮은 후보가 하나도 없으면 묶음에 빠진 것이 있다는 뜻이다.

    python belief.py cover build/008/push-real           # 실물 밀기 여섯이 후보 묶음 안에 드는가
    python belief.py skill build/008/push-real           # 답을 아는 탑에서, 몇 mm 밀어 보면 끝을 얼마나 맞히나
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import push_env as pe
import rollout
import teach
import tower_world as tw
from numpy.typing import NDArray

F = NDArray[np.float64]

GRID = np.arange(0.0, 39.0, 1.0)
"""닿은 뒤 밑동이 간 거리 s의 눈금 [mm]"""
SIGMA_FLEX = 0.12
"""휨 곡선이 이만큼 다르면 한 걸음에서 표준편차 하나만큼 다른 것으로 친다 [mm]. 읽기 잡음(0.02 ~ 0.04)보다 크게 둔 것은
같은 탑을 다시 밀어도 달라지는 양(미끄러졌다 붙었다 하는 흔들림)을 아직 재지 않아서다 (확인 필요)"""
SIGMA_BESIDE = 0.35
"""옆 블록이 간 양 [mm]: 읽기 잡음 0.15 ~ 0.2에 치우침 0.15를 더했다"""
SHIFT = np.arange(-1.5, 1.6, 0.5)
"""닿은 자리를 잘못 잡았을 수 있어 곡선을 이만큼 밀어 가며 가장 닮은 자리에서 견준다 [mm]"""
TOUCH_MM = 0.12
SPRING = 290.0
"""실물 도구의 용수철 [N/m] (셈한 값, 확인 필요). 후보 탑은 230 ~ 360에서 뽑혀 있다"""


def weight_above(blocks: int) -> float:
    """위에 얹힌 블록 수 → 그 무게와 제 무게 [N]."""
    return tw.MASS * tw.G * (blocks + 1)


@dataclass(frozen=True)
class Curve:
    """밀기 하나: s 눈금마다의 휨과 옆 블록이 간 양. 읽지 못한 눈금은 nan이다."""

    flex: F
    beside: F
    layer: int
    place: int
    above: int
    """위에 얹힌 블록 수"""
    name: str = ""

    @property
    def last(self) -> int:
        """읽힌 마지막 눈금."""
        ok = np.flatnonzero(~np.isnan(self.flex))
        return int(ok[-1]) if len(ok) else -1


def _onto_grid(s: F, v: F) -> F:
    """(s, v) 걸음들을 눈금에 옮긴다. 걸음이 닿지 않은 눈금은 nan으로 둔다."""
    ok = ~np.isnan(v) & ~np.isnan(s)
    out = np.full(len(GRID), np.nan)
    if ok.sum() < 2:
        return out
    s, v = s[ok], v[ok]
    order = np.argsort(s)
    s, v = s[order], v[order]
    inside = (GRID >= s[0] - 0.5) & (GRID <= s[-1] + 0.5)
    out[inside] = np.interp(GRID[inside], s, v)
    return out


def curve_from_steps(steps: F, layer: int, place: int, above: int, name: str = "") -> Curve:
    """걸음들 (걸음, 7: at, flex, block, above, beside, base, below) → 곡선. 실물 기록과 후보의 읽기에 같이 쓴다."""
    a = np.asarray(steps, dtype=np.float64)
    at, flex = a[:, 0], np.nan_to_num(a[:, 1], nan=0.0)
    block = a[:, 2]
    hit = np.flatnonzero((flex >= TOUCH_MM) | (np.nan_to_num(block, nan=0.0) >= 0.8))
    first = int(hit[0]) if len(hit) else len(a) - 1
    # 닿은 자리: 처음 닿은 걸음에서 끝이 있던 자리 (밑동 − 휨)에서 블록이 그때까지 간 양을 뺀다
    gone = (
        0.0 if np.isnan(block[first]) or flex[first] >= TOUCH_MM else max(float(block[first]), 0.0)
    )
    touch = float(at[first] - flex[first] - gone)
    before = np.arange(len(a)) < first
    zero = (
        float(np.nanmedian(a[before, 4]))
        if before.any() and not np.isnan(a[before, 4]).all()
        else 0.0
    )
    s = at - touch
    return Curve(_onto_grid(s, flex), _onto_grid(s, a[:, 4] - zero), layer, place, above, name)


PLACED = {"run1"}
"""빼낸 블록을 탑 위에 얹은 판 (12-23: 첫 판은 12층 블록을 14층에 놓았고, 둘째 판은 9층 블록을 빼기만 했다. 갈래 007 log)"""


def real_curves() -> list[Curve]:
    """12-23 실물 밀기 여섯. 위에 얹힌 블록 수는 13층 탑에서 그 판에 앞서 뺀 블록을 빼고, 위에 얹은 블록을 더해 센다."""
    book = json.loads((teach.TOOLS / "push_steps.json").read_text(encoding="utf-8"))
    out = []
    taken: dict[str, list[int]] = {}
    for p in book["pushes"]:
        run = p["name"].split("-")[0]
        rows = np.array(
            [[np.nan if v is None else v for v in r] for r in p["steps"]], dtype=np.float64
        )
        layer = int(p["layer"])
        gone = taken.get(run, [])
        above = (
            (13 - layer) * 3
            - sum(1 for m in gone if m > layer)
            + (len(gone) if run in PLACED else 0)
        )
        out.append(curve_from_steps(rows, layer, int(p["index"]), above, p["name"]))
        if rows[-1, 0] >= 30.0:
            # 끝까지 민 블록은 빼냈다 (12-23: run1-12, run1-11, run2-9)
            taken.setdefault(run, []).append(layer)
    return out


class Library:
    """후보 탑 묶음: 책의 밀기마다 참값 곡선과 끝."""

    def __init__(self, folder: str | Path) -> None:
        book = rollout.load(folder)
        self.table = pe.Table(book)
        t = self.table
        self.n = t.n
        self.meta: list[dict[str, Any]] = book["meta"]
        self.spring = np.array([m["spring"] for m in self.meta])
        self.above = (13 - t.layer) * 3
        k = np.arange(t.flex.shape[1], dtype=np.float64)
        self.flex = np.full((t.n, len(GRID)), np.nan)
        self.beside = np.full((t.n, len(GRID)), np.nan)
        self.block = np.full((t.n, len(GRID)), np.nan)
        self.over = np.full((t.n, len(GRID)), np.nan)
        self.fell_s = np.full(t.n, 99.0)
        for i in range(t.n):
            s = k - t.gap[i]
            end = int(self.meta[i]["end"])
            live = np.arange(len(k)) <= end
            for store, v in (
                (self.flex, t.flex[i]),
                (self.beside, t.beside[i]),
                (self.block, t.block[i]),
                (self.over, t.over[i]),
            ):
                store[i] = _onto_grid(s[live], v[live])
            if t.fell_at[i] < 99:
                self.fell_s[i] = s[int(t.fell_at[i])]
        self.out = np.array([t.result(i, pe.GOAL_K, False)[0] for i in range(t.n)])
        """끝까지 밀었을 때의 결과: out, dragged, fell, stop"""
        self.drag = np.array([t.result(i, pe.GOAL_K, False)[1] for i in range(t.n)])

    def scaled_flex(self, i: NDArray[np.intp] | slice, above: int) -> F:
        """후보의 휨을 실물 도구(용수철)와 위에 얹힌 무게에 맞춰 옮긴다: 버틴 힘은 얹힌 무게에 비례한다."""
        ratio = (weight_above(above) / weight_above_many(self.above[i])) * (self.spring[i] / SPRING)
        return self.flex[i] * ratio[:, None]

    def weights(self, c: Curve, upto: float = 99.0, place: bool = True) -> F:
        """곡선 c의 s ≤ upto 부분과 닮은 정도로 후보마다 매긴 가중치 (합 1). 닮은 것이 없으면 고르게 준다."""
        use = (~np.isnan(c.flex)) & (GRID <= upto)
        logw = np.full(self.n, -np.inf)
        flex = self.scaled_flex(slice(None), c.above)
        for shift in SHIFT:
            # 후보 곡선을 shift만큼 민다: 후보의 s + shift 자리를 실물의 s와 견준다
            f = _shifted(flex, shift)
            b = _shifted(self.beside, shift)
            both = use[None, :] & ~np.isnan(f)
            n = both.sum(1)
            d2 = np.where(both, (f - c.flex[None, :]) ** 2, 0.0).sum(1) / SIGMA_FLEX**2
            bb = both & ~np.isnan(b) & ~np.isnan(c.beside)[None, :]
            d2 = d2 + np.where(bb, (b - c.beside[None, :]) ** 2, 0.0).sum(1) / SIGMA_BESIDE**2
            # 후보가 그 전에 무너져 견줄 눈금이 모자라면 뺀다
            enough = n >= max(1, int(0.8 * use.sum()))
            logw = np.maximum(logw, np.where(enough, -0.5 * d2, -np.inf))
        if place:
            logw = np.where((self.table.place == 0) == (c.place == 0), logw, -np.inf)
        if not np.isfinite(logw).any():
            return np.full(self.n, 1.0 / self.n)
        w = np.exp(logw - logw[np.isfinite(logw)].max())
        return w / w.sum()

    def distance(self, c: Curve, upto: float = 99.0) -> F:
        """후보마다 곡선 c와 다른 정도 [mm]: 견준 눈금의 휨 차의 제곱평균제곱근 (가장 닮은 자리에서)."""
        use = (~np.isnan(c.flex)) & (GRID <= upto)
        best = np.full(self.n, np.inf)
        flex = self.scaled_flex(slice(None), c.above)
        for shift in SHIFT:
            f = _shifted(flex, shift)
            both = use[None, :] & ~np.isnan(f)
            n = both.sum(1)
            rms = np.sqrt(np.where(both, (f - c.flex[None, :]) ** 2, 0.0).sum(1) / np.maximum(n, 1))
            best = np.minimum(best, np.where(n >= max(1, int(0.8 * use.sum())), rms, np.inf))
        return best


def weight_above_many(blocks: NDArray[Any]) -> F:
    return tw.MASS * tw.G * (np.asarray(blocks, dtype=np.float64) + 1.0)


def _shifted(v: F, shift: float) -> F:
    """눈금 위의 곡선들을 shift [mm]만큼 민다 (0.5 mm는 이웃 눈금의 가운데로)."""
    whole = int(np.floor(shift))
    part = shift - whole
    a = _roll(v, whole)
    if part == 0.0:
        return a
    return (1.0 - part) * a + part * _roll(v, whole + 1)


def _roll(v: F, n: int) -> F:
    out = np.full_like(v, np.nan)
    if n == 0:
        return v.copy()
    if n > 0:
        out[:, n:] = v[:, :-n]
    else:
        out[:, :n] = v[:, -n:]
    return out


def neff(w: F) -> float:
    """가중치가 실제로 몇 후보에 실려 있나."""
    return float(1.0 / (w**2).sum())


def cover(o: argparse.Namespace) -> None:
    lib = Library(o.folder)
    mid = lib.table.place == 0
    print(
        f"후보 밀기 {lib.n}개 (가운데 블록 {mid.sum()}개). 끝까지 밀면: "
        + ", ".join(f"{k} {np.mean(lib.out == k):.0%}" for k in ("out", "dragged", "fell", "stop"))
    )
    print(
        "\n실물 밀기마다: 후보 가운데 가장 닮은 것과의 차, 0.15 mm 안으로 닮은 후보의 몫, 눈금마다 후보 범위 밖인 몫"
    )
    for c in real_curves():
        d = lib.distance(c)
        d = np.where(mid == (c.place == 0), d, np.inf)
        flex = lib.scaled_flex(slice(None), c.above)[mid == (c.place == 0)]
        lo, hi = np.nanpercentile(flex, 1, axis=0), np.nanpercentile(flex, 99, axis=0)
        ok = ~np.isnan(c.flex)
        outside = ((c.flex < lo - 0.04) | (c.flex > hi + 0.04)) & ok
        w = lib.weights(c)
        ends = ", ".join(
            f"{k} {w[lib.out == k].sum():.0%}" for k in ("out", "dragged", "fell", "stop")
        )
        print(
            f"  {c.name}: {c.layer}층, 위에 {c.above}개, 읽힌 눈금 {ok.sum()} | 가장 닮은 후보와 {np.min(d):.2f} mm,"
            f" 닮은 후보 {np.mean(d[np.isfinite(d)] <= 0.15):.1%} | 범위 밖 {outside.sum()}/{ok.sum()} 눈금"
            f" | 닮은 후보들이 끝까지 밀렸을 때: {ends} (실린 후보 {neff(w):.1f}개)"
        )
        if o.verbose:
            near = np.argsort(d)[:3]
            print("     실물 휨:", np.round(c.flex[ok], 2))
            for j in near:
                print(
                    f"     후보 {lib.meta[j]['seed']} ({lib.table.layer[j]}층, 몫 {lib.table.share[j]:.2f}, {lib.out[j]}):",
                    np.round(lib.scaled_flex(np.array([j]), c.above)[0][ok], 2),
                )


def skill(o: argparse.Namespace) -> None:
    """답을 아는 탑: 후보 묶음의 일부를 "실물"로 떼어, 잡음 섞인 읽기의 앞부분만 보고 끝을 맞히는지 본다."""
    lib = Library(o.folder)
    rng = np.random.default_rng(7)
    test = np.flatnonzero(np.arange(lib.n) % 4 == 0)
    train = np.arange(lib.n) % 4 != 0
    fell = lib.out == "fell"
    clean = lib.out == "out"
    base_fell, base_clean = fell[train].mean(), clean[train].mean()
    print(
        f"후보 {train.sum()}개로 추론, 떼어 둔 {len(test)}개로 시험. 아무것도 안 보고 내는 값: 무너짐 {base_fell:.0%}, 깨끗이 빼냄 {base_clean:.0%}"
    )
    print(
        "본 거리 | 무너짐 Brier (안 보고 → 보고) | 깨끗이 빼냄 Brier | 무너질 탑을 가려냄 (AUC) | 끝 휨 예측 오차 [mm] (안 보고 → 보고)"
    )
    for upto in (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0):
        pf, pc, yf, yc, ef, e0 = [], [], [], [], [], []
        for i in test:
            read = lib.table.readings(int(i), rng)
            c = curve_from_steps(
                read, int(lib.table.layer[i]), int(lib.table.place[i]), int(lib.above[i])
            )
            c = Curve(c.flex * (lib.spring[i] / SPRING), c.beside, c.layer, c.place, c.above)
            if lib.fell_s[i] <= upto:
                continue
            w = lib.weights(c, upto) * train
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            pf.append(w[fell].sum())
            pc.append(w[clean].sum())
            yf.append(float(fell[i]))
            yc.append(float(clean[i]))
            # 20 mm 자리의 휨을 미리 낸다 (그때까지 안 무너진 후보만)
            g = 20
            ok = ~np.isnan(lib.flex[:, g]) & train
            true = lib.scaled_flex(np.array([i]), int(lib.above[i]))[0][g]
            if ok.any() and not np.isnan(true) and upto < 20.0:
                cand = lib.scaled_flex(slice(None), int(lib.above[i]))[:, g]
                ef.append(abs(float((w[ok] * cand[ok]).sum() / max(w[ok].sum(), 1e-12)) - true))
                e0.append(abs(float(np.nanmean(cand[ok])) - true))
        pf_, pc_, yf_, yc_ = (np.array(v) for v in (pf, pc, yf, yc))
        auc = _auc(pf_, yf_)
        print(
            f"{upto:5.0f} mm | {np.mean((base_fell - yf_) ** 2):.3f} → {np.mean((pf_ - yf_) ** 2):.3f}"
            f" | {np.mean((base_clean - yc_) ** 2):.3f} → {np.mean((pc_ - yc_) ** 2):.3f} | {auc:.2f}"
            f" | {np.mean(e0) if e0 else float('nan'):.2f} → {np.mean(ef) if ef else float('nan'):.2f}  ({len(yf_)}판)"
        )


def _auc(p: F, y: F) -> float:
    pos, neg = p[y > 0.5], p[y <= 0.5]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    for name in ("cover", "skill"):
        p = sub.add_parser(name)
        p.add_argument("folder")
        p.add_argument("--verbose", action="store_true")
    o = a.parse_args()
    {"cover": cover, "skill": skill}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
