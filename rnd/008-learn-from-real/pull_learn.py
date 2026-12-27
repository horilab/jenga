"""당기기를 연습으로 배운다 (갈래 008).

12-27까지 당기기는 규칙이었다: 실물 판 프로그램(갈래 007 `tower_grip.pull_out`, 여기서는 `extract.Program`)은 위층이 따라오면 도로 넣고 손을
낮춰 다시 당긴다. 아래층이 끌려 나오는 것은 보지 않는다. 트윈의 견줌 48판에서 당기다 떨어뜨린 다섯 가운데 셋은 떨어진 것이 아래층 블록이었다.
언제 낮추고 높이고 흔들고 도로 넣고 놓을지를 규칙으로 적지 않고, 연습에서 배운다.

기록에서 물기를 고른 순간을 되살려 물고(`pull_ways.restored`), 설 때마다 손짓 아홉 가운데 하나를 골라 끝까지 당긴다. 고르는 버릇은 시도마다 새로
뽑아 골고루 해 본다 (`Habit`). 값 망이 보는 것은 실물 판이 당기다 서서 재는 것뿐이다 (`CELLS`): 위아래 두 층의 면마다 따라온 양과 읽혔는지,
블록이 뜬 양, 손을 낮춘 양, 당긴 길이. 배우는 법은 밀기의 값 망과 같다 (IQL, `extract_fit.learn`).

    python pull_learn.py play <물기 기록 폴더>... --out <연습 폴더> [--who mix|<q.npz>] [--eps 0.2] [--each 2] --jobs 12
    python pull_learn.py show <연습 폴더>...
    python pull_learn.py fit <연습 폴더>... --out <학습 폴더> --name pull-1     # 끝나면 MLflow에 올린다
    python pull_ways.py run <물기 기록 폴더> --ways "program,pull=<학습 폴더>/q.npz" ...   # 같은 물기에서 짝으로 견준다
"""

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import extract as ex
import extract_fit as ef
import numpy as np
import pull_ways as pw
import senses as sn
import tower_world as tw
import track
from numpy.typing import NDArray

ACTS = (
    "곧게",
    "맞추고",
    "낮추며",
    "높이며",
    "흔들며",
    "도로 넣고 낮추기",
    "도로 넣고 높이기",
    "끝까지 한 번에",
    "놓기",
    "각 되돌리기",
    "끝을 들며",
    "끝을 숙이며",
    "도로 넣고 각 되돌리기",
)
STRAIGHT, LEVEL, LOWER, HIGHER, SHAKE, BACK_LOW, BACK_HIGH, REST, LET_GO = range(9)
SQUARE, NOSE_UP, NOSE_DOWN, BACK_SQUARE = range(9, 13)
CELLS = (
    "sent",
    "left",
    "rise",
    "nudge",
    "tries",
    "run",
    *(f"now {n}" for n in ex.SEEN),
    *(f"saw {n}" for n in ex.SEEN),
    *(f"sum {n}" for n in ex.SEEN),
    "layer",
    "side",
    "bitten",
    "above",
    "flex",
    "saw flex",
    "stops",
    "tilt",
    "rolled",
)
"""값 망이 보는 칸 [mm]: 당긴 길이, 남은 길이, 블록의 나온 끝이 뜬 양, 손을 높인 양(낮추면 음수), 도로 넣은 횟수, 이번 걸음, 면마다 이번에 따라온
양·읽혔는지·도로 넣은 뒤로 따라온 합, 층, 자리(손 쪽 가장자리 −1, 가운데 0, 먼 가장자리 +1), 물 때 나와 있던 양, 밀며 위층이 간 양과 끝의 휨, 선 횟수, 블록의
나온 끝이 물기 전보다 들린 각과 손을 돌려 든 각 [°]. 면마다의 양에는 손이 셈한 만큼 가지 못한 양이 같이 들어 있다: 당기는 힘을 눈으로 재는 셈이다"""
STEP_MM, SHAKE_MM = 0.5, 2.0
NOSE_DEG, SQUARE_MOST_DEG, ROLLED_MOST_DEG = 0.5, 2.0, 4.0
"""손을 돌려 끝을 들거나 숙이는 한 번의 각, 한 번에 되돌리는 각의 끝, 손을 돌린 합의 끝 [°]"""
RISE_MOST_MM = 1.5
"""한 번에 맞추는 양의 끝 [mm] (실물 판 프로그램과 같다)"""
TRIES_MOST = 3
MOST_STEPS = 40
STEP_COST = 0.01
"""서서 보는 데 드는 값: 실물에서 한 번에 2 ~ 3초다"""
REWARD = sn.Reward()
EXPERIMENT = "pull-value"


class Hand:
    """문 블록 하나를 끝까지 당기는 손: 설 때마다 본 것을 칸으로 내고(`look`), 고른 손짓을 한다(`do`)."""

    def __init__(self, at: ex.Attempt) -> None:
        self.at = at
        self.eyes = ex.Around(at.rng.spawn(1)[0])
        self.level, self.rolled = ex.Tilt(at.rng.spawn(1)[0]), 0.0
        self.tilt = self.level(at)
        self.bitten = at.value("block")
        self.way = ex.Program()
        self.way.total = self.total = max(ex.FREE_MM - self.bitten + 1.0, ex.PULL_MM)
        self.tries, self.stops, self.run = 0, 0, 0.0
        self.got: dict[str, float] = {}
        self.sum = dict.fromkeys(ex.SEEN, 0.0)
        self.said = ""
        push = np.asarray(at.reads)
        push = push[push[:, sn.READ.index("phase")] == ex.PUSHING]
        above, flex = (push[-3:, sn.READ.index(c)] for c in ("above", "flex"))
        self.above = float(np.nanmedian(above)) if not np.isnan(above).all() else 0.0
        self.flex = float(np.nanmedian(flex)) if not np.isnan(flex).all() else math.nan
        ways = np.array([T[:3, 3] for T in at.start.values()]).mean(axis=0)
        off = float((at.start[at.slot][:3, 3] - ways) @ at.approach) * 1e3
        self.side = 0.0 if abs(off) < 12.5 else math.copysign(1.0, off)

    @property
    def result(self) -> str:
        """시도의 끝. 놓은 뒤에 다른 블록이 떨어졌으면 무너진 것이다."""
        at = self.at
        if at.result == "let-go" and tw.fallen(at.start, at.w.snapshot(), at.slot):
            return "fell"
        return at.result

    def look(self) -> NDArray[np.float32]:
        at = self.at
        return np.array(
            [
                at.sent,
                self.total - at.sent,
                ex.lift_mm(at.reads),
                at.nudge,
                self.tries,
                self.run,
                *(self.got.get(n, 0.0) for n in ex.SEEN),
                *(float(n in self.got) for n in ex.SEEN),
                *(self.sum[n] for n in ex.SEEN),
                at.layer,
                self.side,
                self.bitten,
                self.above,
                0.0 if math.isnan(self.flex) else self.flex,
                float(not math.isnan(self.flex)),
                self.stops,
                self.tilt,
                self.rolled,
            ],
            np.float32,
        )

    def mask(self) -> NDArray[np.bool_]:
        """할 수 있는 손짓. 도로 넣기는 9 mm 안에서 세 번까지, 낮추기와 높이기는 손이 견디는 데까지다."""
        at, m = self.at, np.ones(len(ACTS), dtype=np.bool_)
        m[LOWER] = at.nudge - STEP_MM >= -ex.DEEPEST_MM - 1e-9
        m[HIGHER] = at.nudge + STEP_MM <= ex.NUDGE_MOST_MM + 1e-9
        back = 0.0 < at.sent <= ex.BACK_FROM_MM and self.tries < TRIES_MOST
        m[BACK_LOW], m[BACK_HIGH] = back and m[LOWER], back and m[HIGHER]
        m[BACK_SQUARE] = back
        m[SQUARE] = abs(self.square()) > NOSE_DEG / 5
        m[NOSE_UP] = self.rolled + NOSE_DEG <= ROLLED_MOST_DEG + 1e-9
        m[NOSE_DOWN] = self.rolled - NOSE_DEG >= -ROLLED_MOST_DEG - 1e-9
        m[REST] = self.total - at.sent > self.way.step_mm(at.sent) + STEP_MM
        return m

    def within(self, dz: float) -> float:
        """손이 견디는 데까지만 높이거나 낮춘다."""
        return float(np.clip(self.at.nudge + dz, -ex.DEEPEST_MM, ex.NUDGE_MOST_MM)) - self.at.nudge

    def square(self) -> float:
        """읽은 만큼 각을 되돌리려면 손을 돌릴 각 [°]."""
        back = float(np.clip(-self.tilt, -SQUARE_MOST_DEG, SQUARE_MOST_DEG))
        return float(np.clip(self.rolled + back, -ROLLED_MOST_DEG, ROLLED_MOST_DEG)) - self.rolled

    def turn(self, deg: float) -> None:
        self.at.roll(deg)
        self.rolled += deg

    def do(self, act: int) -> None:
        self.stops += 1
        if act == LET_GO:
            self.at.step(ex.RELEASE)
            return
        self.move(act)
        if not self.at.done:
            self.tilt = self.level(self.at)

    def move(self, act: int) -> None:
        at = self.at
        at.k += 1
        rise = ex.lift_mm(at.reads)
        if act == SQUARE:  # 당기지 않고 각만 되돌린 뒤 다시 본다
            self.turn(self.square())
            at.after(ex.PULL)
            return
        if act in (BACK_LOW, BACK_HIGH, BACK_SQUARE):
            low = -max(STEP_MM, min(rise, RISE_MOST_MM) + ex.LOW_MM)
            at._pull(-at.sent, 0.0)
            if act == BACK_SQUARE:
                self.turn(self.square())
            else:
                at._pull(0.0, self.within(low if act == BACK_LOW else STEP_MM))
            at.after(ex.PULL_DOWN if act == BACK_LOW else ex.PULL_UP)
            self.tries, self.run, self.got = self.tries + 1, 0.0, {}
            self.sum = dict.fromkeys(ex.SEEN, 0.0)
            self.eyes.reset()
            self.said = ""
            return
        dz = {
            LEVEL: -float(np.clip(rise, -RISE_MOST_MM, RISE_MOST_MM)),
            LOWER: -STEP_MM,
            HIGHER: STEP_MM,
        }.get(act, 0.0)
        dz = self.within(dz)
        if act in (NOSE_UP, NOSE_DOWN):
            self.turn(NOSE_DEG if act == NOSE_UP else -NOSE_DEG)
        if dz and at.sent == 0.0:
            at._pull(0.0, dz)  # 당기기 전에는 제자리에서 맞춘다
            dz = 0.0
        run = self.total - at.sent if act == REST else self.way.step_mm(at.sent)
        run = run if run > STEP_MM else ex.PULL_MM  # 셈한 만큼 당겼는데 덜 나왔다
        if act == SHAKE:
            at.nudge += dz
            pw.pull_by(at, run, SHAKE_MM)
        else:
            at._pull(run, dz)
        at.after(ex.PULL if run <= ex.CLEAR_RUN_MM else ex.PULL_FAR)
        if at.done:
            return
        self.run, self.got, self.said = run, {}, ""
        if run <= ex.CLEAR_RUN_MM:
            self.got = self.eyes.faces(at)
            self.said = self.eyes.judge(self.got, run)
        for name, went in self.got.items():
            self.sum[name] += went

    def by_program(self) -> int:
        """실물 판 프로그램이라면 고를 손짓 (그 규칙에 가장 가까운 것): 연습의 절반은 이것을 바탕으로 흔든다."""
        if self.said and self.tries >= TRIES_MOST:
            return LET_GO if self.said == "all" else STRAIGHT
        if self.said:
            return BACK_LOW if self.mask()[BACK_LOW] else LOWER
        return LEVEL if ex.lift_mm(self.at.reads) > ex.RISE_MM else STRAIGHT

    def by_square(self) -> int:
        """오므리며 돈 각을 먼저 되돌리고, 위층이 따라오면 도로 넣고 되돌리는 법 (`pull_ways.Unroll`에 가깝다): 연습의 셋째 바탕이다."""
        m = self.mask()
        if self.said and self.tries >= TRIES_MOST:
            return LET_GO if self.said == "all" else STRAIGHT
        if self.said and m[BACK_SQUARE]:
            return BACK_SQUARE
        return SQUARE if abs(self.tilt) > pw.UNROLL_FROM_DEG and m[SQUARE] else STRAIGHT


@dataclass(frozen=True)
class Habit:
    """연습의 버릇: 시도마다 새로 뽑는다. 셋 가운데 하나는 실물 판 프로그램의 손짓을, 하나는 돈 각을 되돌리는 법을 바탕으로 하고, 나머지는 손짓마다의
    몫을 아무렇게나 뽑아 고른다."""

    follow: float
    """바탕이 고를 손짓을 그대로 두는 몫"""
    square: bool
    """바탕이 돈 각을 되돌리는 법인가 (아니면 실물 판 프로그램)"""
    share: tuple[float, ...]

    @staticmethod
    def draw(rng: np.random.Generator) -> "Habit":
        weight = np.array([4.0, 1.6, 1.2, 1.2, 1.0, 0.7, 0.7, 0.6, 0.2, 1.6, 1.2, 1.2, 0.7])
        share = rng.dirichlet(weight * 0.6)
        base = rng.random()
        return Habit(0.75 if base < 2 / 3 else 0.0, bool(base < 1 / 3), tuple(share))

    def pick(self, hand: Hand, mask: NDArray[np.bool_], rng: np.random.Generator) -> int:
        base = hand.by_square() if self.square else hand.by_program()
        if rng.random() < self.follow and mask[base]:
            return base
        share = np.where(mask, np.maximum(self.share, 5e-3), 0.0)
        share[LET_GO] = 0.03 * share.sum()  # 놓으면 끝난다: 드물게, 그래도 값을 알 만큼은 해 본다
        return int(rng.choice(len(ACTS), p=share / share.sum()))


class Taught:
    """배운 값 망으로 당기는 법 하나 (`pull_ways`의 법, `extract.Parts`의 pull). 시도마다 새로 만든다."""

    def __init__(self, policy: sn.QPolicy, eps: float = 0.0) -> None:
        self.policy, self.eps = policy, eps
        self.hand: Hand | None = None

    def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> None:
        if self.hand is None:
            self.hand = Hand(at)
        hand = self.hand
        mask = hand.mask()
        if hand.stops >= MOST_STEPS:
            hand.do(LET_GO)
            return
        if self.eps and dice.random() < self.eps:
            hand.do(int(dice.choice(np.flatnonzero(mask))))
            return
        hand.do(self.policy.pick(hand.look(), mask, dice))


_POLICY: dict[str, sn.QPolicy] = {}


def policy_of(path: str) -> sn.QPolicy:
    """파일은 프로세스마다 한 번만 읽는다."""
    if path not in _POLICY:
        _POLICY[path] = sn.QPolicy(path)
    return _POLICY[path]


# ---- 연습 ----


def practise(job: tuple[pw.Record, int, str, float, int]) -> list[dict[str, Any]]:
    """기록 하나의 물기를 되살려, 같은 순간에서 each번 다르게 끝까지 당긴다."""
    r, each, who, eps, seed = job
    base = pw.restored(r, ex._TRACES[0] if ex._TRACES else ex.Traces.load())
    base._turn()
    ex.carry(base.t, base.w)
    base._turn()
    if tw.fallen({s: r.held[s] for s in base.t.poses}, base.t.poses, r.slot):
        return []  # 되살려 돌리는 동안 무너졌다
    out = []
    for n in range(each):
        dice = np.random.default_rng([r.seed, r.attempt, 25, seed, n])
        at = pw.twin_of(base)
        at.rng = np.random.default_rng([r.seed, r.attempt, 26, seed, n])
        # 같은 물기라도 손이 블록에 맞은 정도는 해 볼 때마다 다르다
        at.hidden = at.hidden | ex.roll_of(np.random.default_rng([r.seed, r.attempt, 27, seed, n]))
        at.bite()
        if not at.done:
            at._note(ex.GRIP)
        if at.done or at.value("down") > 0:
            continue
        hand = Hand(at)
        habit = Habit.draw(dice)
        xs, acts, masks = [], [], []
        while not at.done and hand.stops < MOST_STEPS:
            x, mask = hand.look(), hand.mask()
            if who == "mix":
                act = habit.pick(hand, mask, dice)
            elif dice.random() < eps:
                act = int(dice.choice(np.flatnonzero(mask)))
            else:
                act = policy_of(who).pick(x, mask, dice)
            xs.append(x)
            acts.append(act)
            masks.append(sum(1 << i for i, ok in enumerate(mask) if ok))
            hand.do(act)
        if not at.done or hand.result == "broken":
            continue
        meta = {
            "seed": r.seed,
            "attempt": r.attempt,
            "key": r.key,
            "layer": r.slot[0],
            "place": r.slot[1],
            "world": r.world,
            "result": hand.result,
            "over_mm": round(at.value("over") - at.over_at_grip, 2),
            "most_mm": round(at.value("most"), 2),
            "who": who if who == "mix" else Path(who).parent.name,
        }
        out.append({"x": np.stack(xs), "a": acts, "mask": masks, "meta": meta})
    return out


def keep(file: Path, tries: list[dict[str, Any]]) -> None:
    first = np.cumsum([0, *(len(t["a"]) for t in tries)])
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        x=np.concatenate([t["x"] for t in tries]),
        a=np.concatenate([t["a"] for t in tries]).astype(np.int64),
        mask=np.concatenate([t["mask"] for t in tries]).astype(np.int64),
        first=first,
        meta=json.dumps([t["meta"] for t in tries], ensure_ascii=False),
        cells=json.dumps(CELLS),
    )
    tmp.replace(file)


def play(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    found = pw.bites(o.games)
    order = np.random.default_rng(o.seed).permutation(len(found))[o.at :: o.every][: o.most or None]
    print(
        f"물기 {len(found)}개 가운데 {len(order)}개를 {o.each}번씩, 고르는 쪽 {o.who}", flush=True
    )
    began, n, ends = time.time(), 0, Counter[str]()
    held: list[dict[str, Any]] = []
    part = len(list(out.glob(f"part-{o.tag}-*.npz")))
    jobs = [(found[i], o.each, o.who, o.eps, o.seed) for i in order]
    with ProcessPoolExecutor(o.jobs, initializer=ex._init, initargs=(False, "real")) as pool:
        for got in pool.map(practise, jobs):
            n += 1
            held += got
            ends.update(t["meta"]["result"] for t in got)
            if held and (n % 24 == 0 or n == len(order)):
                keep(out / f"part-{o.tag}-{part:04d}.npz", held)
                part, held = part + 1, []
                told = ", ".join(f"{k} {v}" for k, v in ends.most_common())
                print(f"{n}/{len(order)}, {time.time() - began:.0f} s | {told}", flush=True)


# ---- 배우기 ----


def dataset(folders: list[str]) -> dict[str, Any]:
    """연습 조각들에서 걸음마다 (본 것, 손짓, 점수, 다음에 본 것). 점수는 끝에서 나고, 설 때마다 조금 든다."""
    parts: list[dict[str, Any]] = []
    for file in sorted(p for f in folders for p in Path(f).rglob("part-*.npz")):
        if ".tmp" in file.name:
            continue
        with np.load(file) as z:
            assert tuple(json.loads(str(z["cells"]))) == CELLS, f"칸이 다른 연습이다: {file}"
            x, a, mask, first = z["x"], z["a"], z["mask"], z["first"]
            meta = json.loads(str(z["meta"]))
        for m, i, j in zip(meta, first[:-1], first[1:], strict=True):
            r = np.full(j - i, -STEP_COST)
            r[-1] += REWARD.end(m["result"], m["over_mm"])
            done = np.zeros(j - i, dtype=np.bool_)
            done[-1] = True
            parts.append(
                {
                    "x": x[i:j],
                    "nx": np.concatenate([x[i + 1 : j], np.zeros_like(x[:1])]),
                    "a": a[i:j],
                    "mask": mask[i:j],
                    "r": r,
                    "g": np.cumsum(r[::-1])[::-1],
                    "done": done,
                    "seed": np.full(j - i, m["seed"]),
                    "meta": m,
                }
            )
    data: dict[str, Any] = {
        k: np.concatenate([p[k] for p in parts])
        for k in ("x", "nx", "a", "mask", "r", "g", "done", "seed")
    }
    data["meta"] = [p["meta"] for p in parts]
    data["try"] = np.repeat(np.arange(len(parts)), [len(p["a"]) for p in parts])
    return data


def fit(o: argparse.Namespace) -> dict[str, Any]:
    began = time.time()
    d, out = dataset(o.data), Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(o.seed)
    towers = np.unique(d["seed"])
    apart = towers[rng.random(len(towers)) < o.hold]  # 같은 탑은 서로 닮았다: 탑째로 떼어 둔다
    test = np.isin(d["seed"], apart)
    mean, scale = d["x"][~test].mean(axis=0), np.maximum(d["x"][~test].std(axis=0), 1e-3)

    def cells(v: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.clip((v - mean) / scale, -sn.CLIP, sn.CLIP).astype(np.float32)

    train, held = np.flatnonzero(~test), np.flatnonzero(test)
    picks = []
    for _ in range(o.nets):  # 망마다 시도를 다시 뽑아 서로 다르게 배우게 한다
        times = rng.poisson(1.0, len(d["meta"]))[d["try"][train]]
        picks.append(np.repeat(train, times))
    steps = out / "steps"
    ef.put_steps(
        steps,
        {
            "x": cells(d["x"]),
            "nx": cells(d["nx"]),
            "a": d["a"],
            "r": d["r"].astype(np.float32),
            "g": d["g"].astype(np.float32),
            "done": d["done"].astype(np.float32),
            "known": np.ones(len(d["a"]), dtype=np.bool_),
            "test_idx": held,
        },
        picks,
    )
    flat = np.array(
        [d["g"][~test][d["a"][~test] == k].mean() if (d["a"][~test] == k).any() else 0.0
         for k in range(len(ACTS))]
    )  # fmt: skip
    gap = np.abs(flat[d["a"][held]] - d["g"][held])
    floor = float(np.where(gap < 1.0, 0.5 * gap * gap, gap - 0.5).mean())
    low, high = float(d["g"].min()), float(d["g"].max())
    got = ef.learn(o, steps, low, high, began, floor, len(ACTS))
    save: dict[str, Any] = {"nets": o.nets, "layers": len(got[0]["layers"]), "mean": mean}
    save |= {"scale": scale, "clip": sn.CLIP}
    for g in got:
        for i, (w, b) in enumerate(g["layers"]):
            save[f"w{g['k']}_{i}"], save[f"b{g['k']}_{i}"] = w, b
    np.savez(out / "q.npz", **save)
    for file in steps.glob("*.npy"):
        file.unlink()
    steps.rmdir()

    ends = Counter(m["result"] for m in d["meta"])
    best = [min(x["held_mc"] for x in g["log"]) for g in got]
    q = sn.QPolicy(out / "q.npz").values(d["x"][held]).mean(axis=0)
    can = (d["mask"][held][:, None] >> np.arange(len(ACTS))) & 1
    choice = np.where(can == 1, q, -np.inf).argmax(axis=1)
    told = Counter(int(c) for c in choice)
    metrics = {
        "held_mc": float(np.mean(best)),
        "held_floor": floor,
        "seconds": time.time() - began,
        **{f"chooses_{i}": told[i] / len(choice) for i in range(len(ACTS))},
    }
    digest = "+".join(f"{Path(f).name}" for f in o.data)
    note = {
        "args": {k: v for k, v in vars(o).items() if k != "what"},
        "tries": len(d["meta"]),
        "steps": len(d["a"]),
        "ends": dict(ends),
        "digest": f"{digest}:{len(d['a'])}",
        "started": began,
        "ended": time.time(),
        "metrics": metrics,
        "history": [
            [f"held_mc_net{x['net']}", x["held_mc"], x["epoch"]] for g in got for x in g["log"]
        ],
    }
    (out / "fit.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"연습 {len(d['meta'])}번 (걸음 {len(d['a'])}): "
        + ", ".join(f"{k} {v}" for k, v in ends.most_common())
    )
    print(
        "떼어 둔 걸음에서 고르는 손짓: "
        + ", ".join(f"{ACTS[a]} {n / len(choice):.0%}" for a, n in told.most_common())
    )
    if o.track:
        put(out, note, o.name or out.name)
    return note


def put(folder: Path, note: dict[str, Any], name: str) -> None:
    """학습 하나를 MLflow 실행 하나로 남긴다. 못 올리면 예외로 끝난다."""
    from horilab_learn.tracking import log_training

    args = {k: v for k, v in note["args"].items() if k not in ("data", "out", "name", "track")}
    run = log_training(
        track.uri(),
        experiment=EXPERIMENT,
        run_name=name,
        params={
            **args,
            "tries": note["tries"],
            "steps": note["steps"],
            **{f"end_{k}": v for k, v in note["ends"].items()},
        },
        metrics=note["metrics"],
        dataset=("pull/" + "+".join(Path(p).name for p in note["args"]["data"]), note["digest"]),
        files={"model": folder / "q.npz", "fit": folder / "fit.json"},
        tags=track.tags("pull-value-net"),
        history=[(str(k), float(v), int(i)) for k, v, i in note["history"]],
        window=(float(note["started"]), float(note["ended"])),
    )
    track.remember(folder, run)
    print(f"{EXPERIMENT}: {name} → 실행 {run}")


def show(o: argparse.Namespace) -> None:
    """손짓마다 몇 번 해 봤고, 그 뒤로 어떻게 끝났나."""
    d = dataset(o.folders)
    ends = Counter(m["result"] for m in d["meta"])
    print(
        f"연습 {len(d['meta'])}번, 걸음 {len(d['a'])}: "
        + ", ".join(f"{k} {v / len(d['meta']):.0%}" for k, v in ends.most_common())
    )
    result = np.array([m["result"] for m in d["meta"]])[d["try"]]
    print("| 손짓 | 한 번 | 끝에 빼냄 | 무너짐 | 놓음 |\n|---|---|---|---|---|")
    for a, name in enumerate(ACTS):
        mine = result[d["a"] == a]
        if len(mine):
            print(
                f"| {name} | {len(mine)} | {np.mean(mine == 'out'):.0%} | {np.mean(mine == 'fell'):.0%} | {np.mean(mine == 'let-go'):.0%} |"
            )


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    p = sub.add_parser("play")
    p.add_argument("games", nargs="+", help="물기를 되살릴 기록의 폴더")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="pc")
    p.add_argument("--who", default="mix", help="mix(버릇) 또는 배운 값 망의 q.npz")
    p.add_argument("--eps", type=float, default=0.2, help="값 망이 고를 때 아무거나 해 보는 몫")
    p.add_argument("--each", type=int, default=2, help="물기 하나를 몇 번 다르게 당기나")
    p.add_argument("--every", type=int, default=1, help="PC 여럿이 나눌 때: 이만큼마다 하나씩")
    p.add_argument("--at", type=int, default=0)
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="물기의 차례와 버릇. 바퀴마다 다르게 준다")
    p.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("show")
    s.add_argument("folders", nargs="+")
    f = sub.add_parser("fit")
    f.add_argument("data", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="")
    f.add_argument("--how", default="iql", choices=("iql", "mc"))
    f.add_argument("--tau", type=float, default=0.8)
    f.add_argument("--nets", type=int, default=5)
    f.add_argument("--width", type=int, default=96)
    f.add_argument("--epochs", type=int, default=40)
    f.add_argument("--patience", type=int, default=6)
    f.add_argument("--rounds", type=int, default=40)
    f.add_argument("--hold", type=float, default=0.15)
    f.add_argument("--decay", type=float, default=1e-4)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--threads", type=int, default=1)
    f.add_argument("--procs", type=int, default=5)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--cuda", action="store_true")
    f.add_argument("--no-track", dest="track", action="store_false")
    o = a.parse_args(argv)
    {"play": play, "show": show, "fit": fit}[o.what](o)


if __name__ == "__main__":
    main(sys.argv[1:])
