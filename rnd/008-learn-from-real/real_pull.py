"""실물 판 프로그램의 당기기에서, 문 블록을 어떻게 당길지를 배운 값 망이 고르게 하는 연결 (갈래 008).

판 프로그램(갈래 007 `tower_grip.pull_out`)은 블록을 문 뒤로 설 때마다 본 것을 `Puller.saw`에 넣고, `Puller.next`가 낸 움직임을 한다. 칸과
손짓은 트윈의 연습과 같은 한 벌이고 (`pull_cells.Pull`), 여기서는 망에 물어 고르기만 한다. torch도 물리도 쓰지 않는다.

    make = real_pull.puller(<값 망 파일>)                 # 판이 뜰 때 한 번 읽는다
    p = make(층, 자리, 나와 있던 양, 그 블록을 민 걸음들)      # 물 때마다
    p.saw(None, 뜬 양, 들린 각); p.next() → (이름, 움직임)

실물 당기기의 기록(`tool/pulls.jsonl`)에 값 망을 대 보기 (판에 넣기 전의 기록 시험): 걸음마다 그 자리에서 망이 무엇을 고르는지 적는다.

    python real_pull.py replay <q.npz> <pulls.jsonl>...
"""

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import senses as sn
from pull_cells import ACTS, CELLS, LET_GO, Order, Pull

MOST_STOPS = 40
"""이만큼 서고도 못 뺐으면 놓는다 (`pull_learn.MOST_STEPS`)"""


def from_push(steps: Sequence[Any], layer: int, ends: bool) -> tuple[float, float]:
    """그 블록을 밀 때 마지막 세 걸음(`tower_feel.PushStep`)의 가운데: (위층이 간 양, 끝의 휨) [mm]. 트윈의 연습과 같이 안 읽힌 위층은 0, 안 읽힌
    휨은 nan이다. ends면 위층은 끝면이 보이는 층만으로 읽는다 (밀기의 값 망이 보는 것과 같다)."""
    above, flex = [], []
    for st in steps[-3:]:
        seen = sn.seen_above(getattr(st, "faces", None), layer) if ends else st.above_mm
        above.append(math.nan if seen is None else float(seen))
        flex.append(math.nan if st.flex_mm is None else float(st.flex_mm))
    return (
        float(np.nanmedian(above)) if not all(map(math.isnan, above)) else 0.0,
        float(np.nanmedian(flex)) if not all(map(math.isnan, flex)) else math.nan,
    )


class Puller:
    """문 블록 하나의 손짓을 고르는 것 (갈래 007 `tower_grip.Puller`)."""

    def __init__(self, policy: sn.QPolicy, pull: Pull) -> None:
        self.policy, self.pull = policy, pull
        self.dice = np.random.default_rng(0)
        self.values: list[float] = []
        """마지막으로 고를 때 손짓마다의 값 (못 하는 손짓은 nan)"""

    @property
    def total(self) -> float:
        return self.pull.total

    def saw(self, faces: Mapping[str, float] | None, rise: float, tilt: float) -> None:
        self.pull.saw(faces, rise, tilt)

    def choose(self) -> int:
        """선 자리에서 고른 손짓."""
        x, mask = self.pull.cells(), self.pull.mask()
        q = self.policy.values(x[None]).mean(axis=0)[0]
        self.values = [
            round(float(v), 3) if ok else math.nan for v, ok in zip(q, mask, strict=True)
        ]
        return LET_GO if self.pull.stops >= MOST_STOPS else self.policy.pick(x, mask, self.dice)

    def next(self) -> tuple[str, Order]:
        act = self.choose()
        return ACTS[act], self.pull.order(act)


Make = Callable[[int, float, float, Sequence[Any]], Puller]


def puller(policy: Path | str, ends: bool = False) -> Make:
    """값 망 파일을 읽어, 물 때마다 (층, 자리, 물 때 나와 있던 양 [mm], 민 걸음들)에서 `Puller`를 만드는 것을 낸다."""
    net = sn.QPolicy(str(policy))
    with np.load(policy) as z:
        taught = json.loads(str(z["cells"])) if "cells" in z else []
    if tuple(taught) != CELLS:
        raise ValueError(f"지금 칸으로 배운 당기기의 값 망이 아니다: {policy}")

    def make(layer: int, side: float, bitten: float, steps: Sequence[Any]) -> Puller:
        return Puller(net, Pull(layer, side, bitten, *from_push(steps, layer, ends)))

    return make


# ---- 기록 시험 ----


def grips(rows: Iterable[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """당기기 기록의 줄들을 물기마다 묶는다."""
    out: list[list[Mapping[str, Any]]] = []
    for r in rows:
        if r["what"] == "grip":
            out.append([])
        if out:
            out[-1].append(r)
    return out


def replay(make: Make, rows: Sequence[Mapping[str, Any]]) -> list[tuple[float, str, str]]:
    """물기 하나의 기록을 그대로 따라가며, 선 자리마다 (당긴 양, 망이 고르는 손짓, 값이 큰 셋)을 낸다. 판이 한 움직임은 칸에 그대로 적는다."""
    first = rows[0]
    p = make(int(first["layer"]), float(first.get("side") or 0.0), 75.0 - first["inside_mm"], [])
    pull, told = p.pull, list[tuple[float, str, str]]()
    for r in rows:
        if r["what"] == "end":
            break
        if r["what"] == "back":
            pull.tries, pull.run = pull.tries + 1, 0.0
            pull.got, pull.sum = {}, dict.fromkeys(pull.sum, 0.0)
        elif r["what"] == "step":
            pull.run = float(r["at"]) - pull.sent
        pull.sent, pull.nudge = float(r["at"]), -float(r["low"])
        pull.rolled, pull.stops = float(r.get("rolled_all") or 0.0), len(told)
        pull.saw(r["faces"] if r["what"] == "step" else None, r["rise"], r["tilt"] or 0.0)
        act = p.choose()
        best = sorted((-v, a) for v, a in zip(p.values, ACTS, strict=True) if not math.isnan(v))
        told.append((pull.sent, ACTS[act], ", ".join(f"{a} {-v:+.2f}" for v, a in best[:3])))
    return told


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    r = sub.add_parser("replay")
    r.add_argument("policy")
    r.add_argument("pulls", nargs="+")
    o = a.parse_args(argv)
    make = puller(o.policy)
    for file in o.pulls:
        lines = Path(file).read_text(encoding="utf-8").splitlines()
        for rows in grips(json.loads(s) for s in lines if s.strip()):
            end = rows[-1].get("end") if rows[-1]["what"] == "end" else "?"
            print(f"\n{file}: {rows[0]['layer']}층 {rows[0]['index']:+d} (실제 끝: {end})")
            for at, name, best in replay(make, rows):
                print(f"  {at:4.0f} mm: {name}  ({best})")


if __name__ == "__main__":
    main(sys.argv[1:])
