"""실물 판 프로그램의 당기기에서, 문 블록을 어떻게 당길지를 배운 값 망이 고르게 하는 연결 (갈래 008).

판 프로그램(갈래 007 `tower_grip.pull_out`)은 블록을 문 뒤로 설 때마다 본 것을 `Puller.saw`에 넣고, `Puller.next`가 낸 움직임을 한다. 칸과
손짓은 트윈의 연습과 같은 한 벌이고 (`pull_cells.Pull`), 여기서는 망에 물어 고르기만 한다. torch도 물리도 쓰지 않는다.

    make = real_pull.puller(<값 망 파일>)                 # 판이 뜰 때 한 번 읽는다
    p = make(층, 자리, 나와 있던 양, 그 블록을 민 걸음들)      # 물 때마다
    p.saw(None, 뜬 양, 들린 각); p.next() → (이름, 움직임)

실물 당기기의 기록(`tool/pulls.jsonl`)에 값 망을 대 보기 (판에 넣기 전의 기록 시험): 걸음마다 그 자리에서 망이 무엇을 고르는지 적는다.

    python real_pull.py replay <q.npz> <pulls.jsonl>...

실물 당기기를 다음 바퀴의 연습으로 (`pull_learn.py fit <연습 폴더>... <이 폴더>`). 판 뒤에는 `cycle.py after`가 장부의 판들로 한다:

    python real_pull.py tries <pulls.jsonl>... --out <폴더>
"""

import argparse
import json
import math
import sys
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import senses as sn
from numpy.typing import NDArray
from pull_cells import (
    ACTS,
    BACK_HIGH,
    BACK_LOW,
    BACK_SQUARE,
    CELLS,
    LENGTH_MM,
    LET_GO,
    LOWER,
    REST,
    RULED,
    SQUARE,
    STRAIGHT,
    Order,
    Pull,
    chosen,
    gain_over,
)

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
        """선 자리에서 고른 손짓. 규칙에서 벗어날 이득을 배운 망이면 값은 그 이득에서 여유를 뺀 것이다 (규칙의 손짓은 0)."""
        pull = self.pull
        if self.policy.base:
            q = gain_over(self.policy, pull, pull.ruled(self.policy.base))
        else:
            q = self.policy.values(pull.cells()).mean(axis=0)
        can = pull.mask() & np.isfinite(q)
        self.values = [round(float(v), 3) if ok else math.nan for v, ok in zip(q, can, strict=True)]
        return LET_GO if pull.stops >= MOST_STOPS else chosen(self.policy, pull, self.dice)

    def next(self) -> tuple[str, Order]:
        act = self.choose()
        return ACTS[act], self.pull.order(act)


Make = Callable[[int, float, float, Sequence[Any]], Puller]


def puller(policy: Path | str, ends: bool = False) -> Make:
    """값 망 파일을 읽어, 물 때마다 (층, 자리, 물 때 나와 있던 양 [mm], 민 걸음들)에서 `Puller`를 만드는 것을 낸다."""
    net = sn.QPolicy(str(policy))
    with np.load(policy) as z:
        taught = json.loads(str(z["cells"])) if "cells" in z else []
    if tuple(taught) != ((*CELLS, *RULED) if net.base else CELLS):
        raise ValueError(f"지금 칸으로 배운 당기기의 값 망이 아니다: {policy}")

    def make(layer: int, side: float, bitten: float, steps: Sequence[Any]) -> Puller:
        return Puller(net, Pull(layer, side, bitten, *from_push(steps, layer, ends)))

    return make


# ---- 실물 기록을 되짚기 ----

Row = Mapping[str, Any]


def grips(rows: Iterable[Row]) -> list[list[Row]]:
    """당기기 기록의 줄들을 물기마다 묶는다: 문 줄에서 끝 줄까지다. 빼기 전에 해 본 연습은 뺀다 (`no_practice`).

    물지 못한 물기는 문 줄 없이 끝 줄만 남는다. 그것은 어느 물기에도 넣지 않는다: 앞 물기에 붙이면 그 물기의 끝이 바뀐다
    (12-28 리허설 k2에서 다 뺀 5층이 놓친 것으로 적혔다)."""
    out: list[list[Row]] = []
    biting = False
    for r in rows:
        if r["what"] == "grip":
            out.append([])
            biting = True
        if biting:
            out[-1].append(r)
            biting = r["what"] != "end"
    return [no_practice(g) for g in out]


HANDED = ("at", "rise", "low", "tilt", "rolled_all")
"""연습을 마치고 넘긴 줄에서 물기의 첫 줄로 옮길 것: 그때 블록이 있던 자리 (도로 넣다 걸리면 다 못 넣은 채 넘긴다), 블록이 뜬 양과 각,
손을 낮춘 양과 돌린 각"""


def no_practice(rows: Sequence[Row]) -> list[Row]:
    """물기 하나의 기록에서 빼기 전에 해 본 연습(`pull_practice`: `mode`가 practice인 줄)을 뺀 것. 연습을 마치고 넘긴 자리가 당기기의 처음이라, 첫
    줄은 그때의 손과 블록으로 고친다. 연습 중에 끝난 물기는 첫 줄만 남는다: 당기기의 시도가 아니다. 연습은 `pull_practice.table`이 따로 읽는다."""
    at = next((k for k, r in enumerate(rows) if r.get("what") == "handed"), None)
    if at is None:
        return [r for r in rows if r.get("mode") != "practice"]
    first = {**rows[0], **{k: rows[at][k] for k in HANDED if k in rows[at]}}
    return [first, *(r for r in rows[at + 1 :] if r.get("mode") != "practice")]


def moves(rows: Sequence[Row]) -> list[tuple[int | None, Row]]:
    """물기 하나의 기록에서 선 자리마다 (거기로 온 손짓, 그 자리의 줄). 첫 자리(문 뒤)의 손짓은 없다. 배운 망이 당긴 기록에는 손짓의 이름이 있고,
    규칙이 당긴 기록은 가장 가까운 손짓으로 옮긴다: 도로 넣고 낮춘 것은 하나로, 낮추고 당긴 것은 낮추며 당기기로."""
    out: list[tuple[int | None, Row]] = [(None, rows[0])]
    lowered = False
    for r in rows[1:]:
        what = r["what"]
        if what == "end":
            break
        if r.get("act") in ACTS:
            out.append((ACTS.index(r["act"]), r))
        elif what == "step":
            out.append((LOWER if lowered else STRAIGHT, r))
            lowered = False
        elif what == "back":
            out.append((BACK_LOW, r))
        elif what == "square":
            out.append((SQUARE, r))
        elif what == "lower" and out[-1][0] == BACK_LOW and r["at"] == 0.0:
            out[-1] = (BACK_LOW, r)
        elif what == "lower":
            lowered = lowered or r["by"] > 0.0
    return out


def follow(pull: Pull, rows: Sequence[Row]) -> Iterable[tuple[NDArray[np.float32], int]]:
    """선 자리마다 (망이 볼 칸, 거기까지 온 손짓 또는 -1). 칸의 셈은 고른 손짓이 아니라 판이 정말 한 움직임을 따른다."""
    for k, (act, r) in enumerate(moves(rows)):
        at = float(r["at"])
        if act in (BACK_LOW, BACK_HIGH, BACK_SQUARE):
            pull.put_back()
        elif r["what"] == "step":
            pull.run = at - pull.sent
        pull.sent, pull.nudge, pull.stops = at, -float(r["low"]), k
        pull.rolled = float(r.get("rolled_all") or 0.0)
        pull.saw(r["faces"] if r["what"] == "step" else None, r["rise"], r["tilt"] or 0.0)
        yield pull.cells(), -1 if act is None else act


def replay(make: Make, rows: Sequence[Row]) -> list[tuple[float, str, str]]:
    """물기 하나의 기록을 따라가며, 선 자리마다 (당긴 양, 망이 고르는 손짓, 값이 큰 셋)을 낸다."""
    first, told = rows[0], list[tuple[float, str, str]]()
    p = make(
        int(first["layer"]), float(first.get("side") or 0.0), LENGTH_MM - first["inside_mm"], []
    )
    for _ in follow(p.pull, rows):
        act = p.choose()
        best = sorted((-v, a) for v, a in zip(p.values, ACTS, strict=True) if not math.isnan(v))
        told.append((p.pull.sent, ACTS[act], ", ".join(f"{a} {-v:+.2f}" for v, a in best[:3])))
    return told


ENDS = {"held": "out", "left": "let-go", "stuck": "let-go", "missed": "slipped", "fell": "fell"}
"""판 프로그램이 적은 끝 → 연습의 끝"""


def taught(rows: Sequence[Row], name: str, fell: bool) -> dict[str, Any]:
    """물기 하나의 기록을 연습의 시도 하나로 (`pull_learn.keep`이 적는 꼴): 선 자리마다의 칸과, 거기서 한 손짓."""
    first, end = rows[0], str(rows[-1].get("end"))
    pull = Pull(
        int(first["layer"]),
        float(first.get("side") or 0.0),
        LENGTH_MM - first["inside_mm"],
        float(first.get("above") or 0.0),
        math.nan if first.get("flex") is None else float(first["flex"]),
    )
    xs, came, masks = [], [], []
    for x, act in follow(pull, rows):
        xs.append(x)
        came.append(act)
        masks.append(pull.mask())
    # 자리마다의 손짓은 다음 자리로 온 손짓이다. 마지막 자리의 것은 끝이 말한다
    last = LET_GO if end == "left" else REST if end != "None" else STRAIGHT
    acts = [*came[1:], last]
    if end == "held" and len(xs) > 1:
        xs, acts, masks = xs[:-1], acts[:-1], masks[:-1]  # 다 나온 자리에서는 고를 것이 없다
    for a, m in zip(acts, masks, strict=True):
        m[a] = True
    most = max(pull.sum[n] - pull.sum[f"-{n[1:]}"] for n in ("+1 out", "+1 mid"))
    return {
        "x": np.stack(xs),
        "a": acts,
        "mask": [sum(1 << i for i, ok in enumerate(m) if ok) for m in masks],
        "meta": {
            "seed": -1 - zlib.crc32(name.encode()) % 10**6,
            "attempt": 0,
            "key": name,
            "layer": int(first["layer"]),
            "place": int(first["index"]),
            "world": "real",
            "result": "fell" if fell else ENDS.get(end, "let-go"),
            "over_mm": round(max(most, 0.0), 2),
            "most_mm": round(max(most, 0.0), 2),
            "who": "real",
        },
    }


def collect(files: Iterable[tuple[Path, set[tuple[int, int]]]], out: Path) -> list[dict[str, Any]]:
    """실물 당기기의 기록들(파일, 그 판에서 당기다 탑을 무너뜨린 블록)을 연습 조각 하나로 적고, 시도들을 낸다. 블록의 각을 적지 않던 기록
    (12-27까지)과, 끝이 없는데 무너진 것도 아닌 물기는 건너뛴다."""
    import pull_learn

    got = []
    for file, fell in files:
        lines = file.read_text(encoding="utf-8").splitlines()
        for k, rows in enumerate(grips(json.loads(s) for s in lines if s.strip())):
            down = (int(rows[0]["layer"]), int(rows[0]["index"])) in fell
            if "tilt" in rows[0] and (down or rows[-1]["what"] == "end"):
                got.append(taught(rows, f"{file.as_posix()}#{k}", down))
    out.mkdir(parents=True, exist_ok=True)
    if got:
        pull_learn.keep(out / "part-real.npz", got)
    return got


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    r = sub.add_parser("replay")
    r.add_argument("policy")
    r.add_argument("pulls", nargs="+")
    t = sub.add_parser("tries")
    t.add_argument("pulls", nargs="+")
    t.add_argument("--out", required=True, help="연습 조각을 둘 폴더 (`pull_learn.py fit`에 준다)")
    o = a.parse_args(argv)
    if o.what == "tries":
        got = collect(((Path(f), set[tuple[int, int]]()) for f in o.pulls), Path(o.out))
        ends = ", ".join(f"{t['meta']['layer']}층 {t['meta']['result']}" for t in got)
        print(f"실물 물기 {len(got)}개 (걸음 {sum(len(t['a']) for t in got)}): {ends}")
        return
    make = puller(o.policy)
    for file in o.pulls:
        lines = Path(file).read_text(encoding="utf-8").splitlines()
        for rows in grips(json.loads(s) for s in lines if s.strip()):
            end = rows[-1].get("end", "없음")
            print(f"\n{file}: {rows[0]['layer']}층 {rows[0]['index']:+d} (실제 끝: {end})")
            for at, name, best in replay(make, rows):
                print(f"  {at:4.0f} mm: {name}  ({best})")


if __name__ == "__main__":
    main(sys.argv[1:])
