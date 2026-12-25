"""SmolVLA가 그림에서 읽는지 재는 셈 (모델 없이, 걸음마다의 표만으로). numpy만 쓴다.

`vla_fit.py`는 lerobot이 든 가상환경에서만 읽히므로, 시험할 수 있는 셈은 여기에 둔다. `vla_fit.py`가 걸음마다 적는 표
(held.csv, held_sim.csv, learn.csv)의 칸 가운데 여기서 읽는 것:

    data, push, k                         데이터셋 폴더 이름, 밀기 이름, 걸음 번호 (셋이 걸음 하나를 가리킨다)
    at_mm                                 밀대가 간 깊이
    real_stop, stop_share                 답이 그만인가(1), 뽑은 것 가운데 그만의 몫
    seen_<칸>, say_<칸>                    그 걸음의 참값(트윈)이나 눈의 읽기(실물) [mm], 모델이 말한 값 [mm]
    swapped_seen_<칸>, swapped_say_<칸>    같은 밀기의 다른 걸음 그림으로 바꿔 넣었을 때: 그 그림의 참값, 그때 말한 값
    across_seen_<칸>, across_say_<칸>      다른 밀기의 깊이가 같은 걸음 그림으로 바꿔 넣었을 때 (`partners`가 고른 짝. 없으면 빈 칸)

재는 것과 까닭:
- 말한 값의 틀림(mae_mm)은 그림을 안 보고도 낼 수 있는 답과 견준다: 늘 배운 걸음의 평균(usual)을 말하기, 밀대가 간 깊이만
  알고 말하기(`ByDepth`), 모델이 받는 상태 숫자를 다 알고 말하기(`ByState`: 밀대 깊이, 휨, 층, 칸). 그림에서 읽은 것인지는
  마지막 것과 견줘야 안다: 위층이 끌려갈 때 밀대가 더 휘고 층마다 끌리는 정도가 달라서, 12-25의 트윈 기록에서 상태 숫자만으로
  위층이 간 양을 1.28 mm 틀림으로 맞혔다 (늘 평균 2.86, 깊이만 2.64. 컬러 그림을 받은 모델이 1.30, 깊이 그림을 받은 모델이 0.91).
- 그림을 따라가는가(follows, slope)는 그림만 바꾸고 상태는 그대로 둔 채 말이 얼마나 옮겨 가는지로 잰다. 깊이로만 말하는 모델은
  옮겨 가지 않는다.
- 바꿔 넣는 그림은 다른 밀기의 깊이가 같은 걸음 것이어야 한다 (across_*, `partners`). 같은 밀기의 다른 걸음 그림(swapped_*)은
  상태의 깊이와 어긋난다: 위층은 미는 블록보다 더 갈 수 없으므로, 밀대가 아직 얕은 상태에 깊이 민 걸음의 그림을 넣으면 그림을
  읽는 모델도 0에 가깝게 말하는 것이 맞다. 12-25의 첫 깊이 그림 모델에서 "얕은 상태 + 깊은 걸음의 그림"은 slope 0.105,
  "깊은 상태 + 얕은 걸음의 그림"은 0.405였다 (합쳐 0.274). swapped_*는 옛 결과와 견주려고 남긴다.
- 두 모델의 판단은 같은 걸음에서 짝지어 견준다 (`paired`): 걸음마다 쉬운 정도가 달라, 따로 낸 몫의 차보다 짝이 또렷하다.

    python vla_marks.py compare <hold-* 폴더 A> <hold-* 폴더 B>      # 두 모델의 표를 짝지어 견준다
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

TWIN_PUSH = re.compile(r"^.+-(\d+)-\d+$")
"""트윈 밀기의 이름: <기록 폴더>-<탑 씨앗>-<시도> (`vla_twin.py write`)"""
APART_MM = 1.0
"""그림을 바꿔 볼 때, 두 걸음의 참값이 이만큼 넘게 달라야 센다 (같은 값이면 따라갈 것이 없다)"""
ACROSS_DEPTH_MM = 1.0
"""다른 밀기의 그림으로 바꿔 볼 때, 두 걸음의 밀대 깊이가 이 안이어야 한다 (좁은 밀기 한 걸음)"""
DEPTH_BIN_MM = 2.0
STATE_NEAR = 10
"""상태만 알고 말하기에서 평균을 내는 이웃 걸음의 수. 12-25의 트윈 기록(배우는 탑 안에서 넷으로 갈라 잼)에서 5, 10, 25, 50개가 위층
1.33, 1.28, 1.31, 1.29 mm 틀렸다: 어느 것이나 비슷하다"""
RESAMPLES = 1000
NAMES = ("data", "push", "across_data", "across_push")

Row = Mapping[str, Any]


def tower_seed(name: str) -> int | None:
    """트윈 밀기의 이름에서 탑 씨앗. 그 꼴이 아니면 None. 실물 밀기의 이름(판 날짜·시도·블록)도 숫자로 끝날 수 있으므로, 부르는
    쪽이 트윈 밀기(meta의 source가 sim)에만 쓴다."""
    m = TWIN_PUSH.match(name)
    return int(m[1]) if m else None


def kept_out(name: str, every: int) -> bool:
    """빼 두는 트윈 밀기인가: 탑 씨앗이 every로 나누어떨어진다 (0이면 아무것도 빼지 않는다). 탑마다 가르므로 같은 탑의 시도는
    같이 빠지고, 같은 씨앗의 탑을 다른 정책이 민 기록도 같이 빠진다: 뺀 밀기는 가르칠 때 본 적 없는 탑(다른 마찰·들쭉날쭉)이다."""
    seed = tower_seed(name)
    return bool(every) and seed is not None and seed % every == 0


@dataclass(frozen=True)
class ByDepth:
    """밀대가 간 깊이만 알고 말하는 셈: 배운 걸음을 깊이 width mm 칸으로 나눠 칸마다 평균을 말한다. 배운 걸음이 없는 깊이는 가장
    가까운 칸의 것이다 (같은 거리면 얕은 쪽)."""

    width: float
    bins: NDArray[np.float64]
    means: NDArray[np.float64]

    @classmethod
    def of(cls, at_mm: NDArray[Any], seen: NDArray[Any], width: float = DEPTH_BIN_MM) -> ByDepth:
        at, value = np.asarray(at_mm, np.float64), np.asarray(seen, np.float64)
        ok = np.isfinite(at) & np.isfinite(value)
        which = np.floor(at[ok] / width)
        bins = np.unique(which)
        return cls(width, bins, np.array([value[ok][which == b].mean() for b in bins]))

    def __call__(self, at_mm: NDArray[Any]) -> NDArray[np.float64]:
        q = np.floor(np.asarray(at_mm, np.float64) / self.width)
        if len(self.bins) == 0:
            return np.full(q.shape, np.nan)
        hi = np.clip(np.searchsorted(self.bins, q), 0, len(self.bins) - 1)
        lo = np.clip(hi - 1, 0, len(self.bins) - 1)
        pick = np.where(np.abs(self.bins[lo] - q) <= np.abs(self.bins[hi] - q), lo, hi)
        return self.means[pick]


@dataclass(frozen=True)
class ByState:
    """모델이 받는 상태 숫자만 알고 말하는 셈: 배운 걸음 가운데 상태가 가장 가까운 near개의 평균. 거리는 칸마다 배운 걸음의
    표준편차로 나눈 차의 제곱 합이다 (늘 같은 칸은 1로 나눈다). 상태나 참값을 모르는 걸음은 배운 걸음에서 빼고, 상태를 모르는
    걸음에서는 말하지 못한다(NaN)."""

    spread: NDArray[np.float64]
    state: NDArray[np.float64]
    seen: NDArray[np.float64]
    near: int

    @classmethod
    def of(cls, state: NDArray[Any], seen: NDArray[Any], near: int = STATE_NEAR) -> ByState:
        """state는 (걸음, 칸), seen은 걸음마다의 참값."""
        x, y = np.asarray(state, np.float64), np.asarray(seen, np.float64)
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
        x, y = x[ok], y[ok]
        spread = x.std(axis=0) if len(x) else np.ones(x.shape[1])
        spread = np.where(spread > 1e-9, spread, 1.0)
        return cls(spread, x / spread, y, near)

    def __call__(self, state: NDArray[Any]) -> NDArray[np.float64]:
        q = np.asarray(state, np.float64) / self.spread
        out = np.full(len(q), np.nan)
        k = min(self.near, len(self.seen))
        if k:
            for i in np.flatnonzero(np.isfinite(q).all(axis=1)):
                d = ((self.state - q[i]) ** 2).sum(axis=1)
                out[i] = self.seen[np.argpartition(d, k - 1)[:k]].mean()
        return out


def partners(
    push: NDArray[Any],
    kind: NDArray[Any],
    at_mm: NDArray[Any],
    seen: NDArray[Any],
    within_mm: float = ACROSS_DEPTH_MM,
    apart_mm: float = APART_MM,
) -> NDArray[np.int64]:
    """걸음마다, 그림을 바꿔 넣어 볼 다른 밀기의 걸음 번호 (없으면 -1).

    짝은 다른 밀기(push가 다르다)의 걸음이고, 꼴이 같고(kind: 층과 칸. 상태에 남는 숫자라 그림과 어긋나면 안 된다), 밀대가 간
    깊이가 within_mm 안이고, 참값(seen)이 apart_mm 넘게 다르다. 여럿이면 깊이가 가장 가까운 것이다: 상태와 그림이 가장 덜
    어긋난다 (같으면 참값이 더 다른 것, 그래도 같으면 앞선 것). 깊이나 참값을 모르는 걸음은 짝이 없고 짝이 되지도 않는다."""
    push, kind = np.asarray(push), np.asarray(kind)
    at, value = np.asarray(at_mm, np.float64), np.asarray(seen, np.float64)
    ok = np.isfinite(at) & np.isfinite(value)
    out = np.full(len(at), -1, np.int64)
    with np.errstate(invalid="ignore"):
        for n in np.flatnonzero(ok):
            gap, differ = np.abs(at - at[n]), np.abs(value - value[n])
            can = np.flatnonzero(
                ok
                & (push != push[n])
                & (kind == kind[n])
                & (gap <= within_mm)
                & (differ > apart_mm)
            )
            if len(can):
                out[n] = can[np.lexsort((-differ[can], gap[can]))[0]]
    return out


def column(rows: Sequence[Row], name: str) -> NDArray[np.float64]:
    """표의 칸 하나 (없거나 빈 값은 NaN). 빈 글도 빈 값이다: 표를 쓰기 전의 줄은 짝이 없는 걸음의 칸을 빈 글로 둔다."""
    values = (r.get(name) for r in rows)
    return np.array(
        [np.nan if v is None or v == "" else float(v) for v in values], np.float64
    ).reshape(len(rows))


def said_score(
    rows: Sequence[Row],
    cell: str,
    usual: float,
    by_depth: ByDepth | None = None,
    apart_mm: float = APART_MM,
    by_state: ByState | None = None,
    state_cells: Sequence[str] = (),
) -> dict[str, Any]:
    """표에서 칸 하나(예: above_mm)를 말한 것의 점수. 참값과 말한 값이 다 있는 걸음만 센다.

    steps          센 걸음 수
    mae_mm         말한 값과 참값의 차의 평균
    usual_mae_mm   늘 usual(배운 걸음의 평균)을 말할 때의 것
    depth_mae_mm   밀대가 간 깊이만 알고 말할 때의 것 (by_depth를 주면)
    state_mae_mm   모델이 받는 상태 숫자만 알고 말할 때의 것 (by_state와, 표에서 그 숫자가 적힌 칸 state_cells를 주면)
    state_gain_mm  걸음마다 (상태만 알고 말한 값의 틀림 - 모델의 틀림)의 평균: 그림에서 읽어 줄인 틀림
    state_gain_low_mm
                   그 평균을, 걸음을 다시 뽑아 낸 것들의 아래 2.5 % 값. 0보다 크면 뽑힌 걸음 탓이 아니다. 걸음 수로 견주지 않는
                   까닭: 대부분의 걸음은 아무것도 안 끌려가 둘 다 0 가까이 말하고, 차이는 끌려간 걸음에서 난다
    moved_steps, moved_mae_mm, moved_state_mae_mm
                   그 칸이 apart_mm 넘게 간 걸음만의 수, 모델의 틀림, 상태만 알고 말할 때의 틀림
    follows        그림만 다른 걸음의 것으로 바꿨을 때, 말한 값이 그 그림의 참값에 더 가까워진 걸음의 몫
    follows_of     그 몫을 낸 걸음 수 (두 걸음의 참값이 apart_mm 넘게 다른 걸음만)
    slope          그때 말한 값이 옮겨 간 양 / 참값의 차 (원점을 지나는 최소제곱 기울기): 1이면 그림을 따라 다 옮겨 갔고 0이면 그림을
                   안 본다
    across_follows, across_follows_of, across_slope
                   위의 셋을 다른 밀기의 깊이가 같은 걸음 그림으로 바꿔 잰 것 (표에 그 칸이 있고 짝이 있는 걸음만). 그림을
                   따라가는지는 이것으로 본다: 위의 셋은 같은 밀기의 걸음끼리라 상태의 깊이와 그림이 어긋난다
    """
    seen, say = column(rows, f"seen_{cell}"), column(rows, f"say_{cell}")
    ok = np.isfinite(seen) & np.isfinite(say)
    out: dict[str, Any] = {
        "steps": int(ok.sum()),
        "mae_mm": None,
        "usual_mae_mm": None,
        "depth_mae_mm": None,
        "follows": None,
        "follows_of": 0,
        "slope": None,
        "across_follows": None,
        "across_follows_of": 0,
        "across_slope": None,
        "state_mae_mm": None,
        "state_gain_mm": None,
        "state_gain_low_mm": None,
        "moved_steps": 0,
        "moved_mae_mm": None,
        "moved_state_mae_mm": None,
    }
    if not ok.any():
        return out
    out["mae_mm"] = round(float(np.abs(say - seen)[ok].mean()), 3)
    out["usual_mae_mm"] = round(float(np.abs(usual - seen)[ok].mean()), 3)
    with np.errstate(invalid="ignore"):
        moved = ok & (np.abs(seen) > apart_mm)
    out["moved_steps"] = int(moved.sum())
    if moved.any():
        out["moved_mae_mm"] = round(float(np.abs(say - seen)[moved].mean()), 3)
    if by_state is not None and state_cells:
        blind = by_state(np.column_stack([column(rows, c) for c in state_cells]))
        both = ok & np.isfinite(blind)
        if both.any():
            gain = (np.abs(blind - seen) - np.abs(say - seen))[both]
            again = np.random.default_rng(0).integers(0, len(gain), (RESAMPLES, len(gain)))
            out["state_mae_mm"] = round(float(np.abs(blind - seen)[both].mean()), 3)
            out["state_gain_mm"] = round(float(gain.mean()), 3)
            out["state_gain_low_mm"] = round(float(np.percentile(gain[again].mean(axis=1), 2.5)), 3)
            if (both & moved).any():
                out["moved_state_mae_mm"] = round(
                    float(np.abs(blind - seen)[both & moved].mean()), 3
                )
    if by_depth is not None:
        blind = by_depth(column(rows, "at_mm"))
        both = ok & np.isfinite(blind)
        if both.any():
            out["depth_mae_mm"] = round(float(np.abs(blind - seen)[both].mean()), 3)
    for way, head in (("swapped", ""), ("across", "across_")):
        other, swapped = column(rows, f"{way}_seen_{cell}"), column(rows, f"{way}_say_{cell}")
        with np.errstate(invalid="ignore"):
            pair = (
                ok & np.isfinite(other) & np.isfinite(swapped) & (np.abs(other - seen) > apart_mm)
            )
        if pair.any():
            truth, moved = (other - seen)[pair], (swapped - say)[pair]
            out[f"{head}follows"] = round(
                float((np.abs(swapped - other)[pair] < np.abs(say - other)[pair]).mean()), 3
            )
            out[f"{head}follows_of"] = int(pair.sum())
            out[f"{head}slope"] = round(float((truth * moved).sum() / (truth * truth).sum()), 3)
    return out


def judged_right(row: Row) -> bool:
    """그만과 밀기를 답과 같게 골랐는가 (뽑은 것의 절반 넘게 그만이면 그만이다)."""
    return (int(row["real_stop"]) == 0) == (float(row["stop_share"]) <= 0.5)


def paired(a: Sequence[Row], b: Sequence[Row]) -> dict[str, Any]:
    """두 모델의 표를 같은 걸음끼리 짝지어, 그만·밀기를 답과 같게 고른 걸음을 견준다.

    only_a, only_b는 한쪽만 맞힌 걸음 수이고, p는 "두 모델이 같다면 한쪽만 맞힌 걸음이 이만큼 한쪽에 몰릴 몫"이다 (두 쪽 부호 검정:
    한쪽만 맞힌 걸음이 없으면 1). 두 표의 걸음이 다르면 견주지 않는다."""

    def key(r: Row) -> tuple[str, str, int]:
        return (str(r.get("data", "")), str(r["push"]), int(r["k"]))

    right_a, right_b = ({key(r): judged_right(r) for r in rows} for rows in (a, b))
    if right_a.keys() != right_b.keys() or len(right_a) != len(a) or len(right_b) != len(b):
        raise ValueError(f"두 표의 걸음이 다르다 ({len(a)}걸음과 {len(b)}걸음)")
    only_a = sum(right_a[k] and not right_b[k] for k in right_a)
    only_b = sum(right_b[k] and not right_a[k] for k in right_a)
    n, few = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(few + 1)) / 2**n) if n else 1.0
    return {
        "steps": len(right_a),
        "right_a": round(sum(right_a.values()) / max(1, len(right_a)), 3),
        "right_b": round(sum(right_b.values()) / max(1, len(right_b)), 3),
        "only_a": only_a,
        "only_b": only_b,
        "p": p,
    }


def read_table(file: Path) -> list[dict[str, Any]]:
    """`vla_fit.py`가 쓴 표를 숫자로 읽는다 (이름 칸은 글 그대로, 빈 칸은 NaN)."""

    def value(name: str, text: str) -> Any:
        if name in NAMES:
            return text
        if text == "":
            return float("nan")
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return text

    with file.open(encoding="utf-8", newline="") as f:
        return [{k: value(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def compare(a: Path, b: Path) -> dict[str, Any]:
    """두 결과 폴더(hold-*)의 표를 짝지어 견준다: 빼 둔 트윈 걸음(held_sim.csv)과 빼 둔 실물 걸음(held.csv)."""
    out: dict[str, Any] = {"a": a.name, "b": b.name}
    for name in ("held_sim", "held"):
        files = [folder / f"{name}.csv" for folder in (a, b)]
        if all(f.exists() for f in files):
            out[name] = paired(read_table(files[0]), read_table(files[1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="SmolVLA의 표를 견준다")
    sub = ap.add_subparsers(dest="do", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    o = ap.parse_args()
    print(json.dumps(compare(o.a, o.b), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
