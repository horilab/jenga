"""당기기 규칙에서 한 번 벗어나면 얼마나 나아지나: 같은 순간을 갈라 재고, 그 이득을 배운다 (갈래 008).

`pull_learn.py`의 연습은 시도마다 끝 하나를 남긴다. 끝은 물기마다 크게 갈려(뺌 +1, 무너짐 -5) 손짓 하나의 값이 그 흔들림에 묻힌다: 시도
5,362번으로 배운 값 망 셋이 모두 되돌리기 규칙(`pull_cells.Pull.ruled`)을 넘지 못했다 (12-28).

트윈은 당기다 선 순간을 그대로 베낄 수 있다. 규칙이 선 자리마다 물리와 읽기의 틀림까지 베껴 다른 손짓 하나를 하고, 그 뒤는 다시 규칙으로 끝까지 당긴다.
같은 순간에서 갈랐으니 두 끝의 차이가 그 손짓의 이득이다. 망은 이 이득만 배우고, 이득이 여유를 넘을 때만 규칙을 벗어난다 (`pull_cells.chosen`,
실물 판의 연결 `real_pull.py`도 같은 것을 부른다).

    python pull_fork.py play <물기 기록 폴더>... --out <폴더> [--base unroll|<q.npz>] [--each 1] --jobs 12
    python pull_fork.py show <폴더>...
    python pull_fork.py fit <폴더>... --out <학습 폴더> --name fork-1        # 끝나면 MLflow에 올린다
    python pull_ways.py run <물기 기록 폴더> --ways "unroll-hand,pull=<학습 폴더>/q.npz" --out <견줌 폴더>
    python pull_learn.py judged <학습 폴더> <견줌 폴더>
"""

import argparse
import copy
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import extract as ex
import numpy as np
import pull_learn as pl
import pull_ways as pw
import senses as sn
import tower_world as tw
import track
from numpy.typing import NDArray
from pull_cells import ACTS, CELLS, FROM_PUSH, LET_GO, RULED, chosen, with_rule

SPOTS, EASY_SPOTS = 4, 1
"""물기 하나에서 갈라 볼 자리의 수와, 규칙이 도로 넣지 않고 깨끗이 뺀 물기에서의 수(벗어나 봐야 잃기만 한다). 자리는 고르게 뽑고, 배울 때는 뽑힐
확률만큼 무겁게 센다: 갈래 하나가 끝까지 가는 데 몇 초씩 들어, 한 물기를 파기보다 서로 다른 물기를 많이 해 본다"""
ENDS = ("out", "fell", "let-go", "slipped", "dropped")
DOUBTS, MARGINS = (1.0, 2.0, 3.0), (0.0, 0.1, 0.3)
"""규칙에서 벗어날 때의 의심(망들이 갈리는 만큼 이득을 낮춰 보는 배)과 여유의 후보: 떼어 둔 탑의 갈래로 잰 물기 하나의 이득에서 그 틀림을 뺀 것이
가장 큰 짝을 쓴다. 의심은 한 배를 밑돌지 않는다: 무너짐의 벌이 커서, 망들이 갈리는 데서 가장 큰 말을 믿으면 드물게 무너지는 손짓이 섞인다"""


def copied(hand: pl.Hand) -> pl.Hand:
    """선 자리의 사본: 물리와 눈과 난수까지 같아, 같은 손짓을 하면 같은 끝에 닿는다."""
    at = pw.twin_of(hand.at)
    at.w = copy.copy(hand.at.w)
    at.w.model, at.w.data = copy.copy(hand.at.w.model), copy.copy(hand.at.w.data)
    at.w.where, at.rng = hand.at.w.where.copy(), copy.deepcopy(hand.at.rng)
    new = copy.copy(hand)
    new.at = at
    new.eyes, new.level = copy.deepcopy(hand.eyes), copy.deepcopy(hand.level)
    new.pull = copy.deepcopy(hand.pull)
    return new


def basic(base: str, hand: pl.Hand, dice: np.random.Generator) -> int:
    """바탕이 고를 손짓: 되돌리기 규칙이나, 그 규칙에서 벗어날 이득을 앞서 배운 망."""
    return hand.pull.ruled() if base == "unroll" else chosen(pl.policy_of(base), hand.pull, dice)


def to_end(hand: pl.Hand, base: str, dice: np.random.Generator) -> float | None:
    """바탕대로 끝까지 당긴 점수 (`senses.Reward`에, 선 자리마다 서서 본 값을 뺐다). 물리가 깨졌으면 None."""
    while not hand.at.done:
        hand.do(LET_GO if hand.stops >= pl.MOST_STEPS else basic(base, hand, dice))
    if hand.result == "broken":
        return None
    over = hand.at.value("over") - hand.at.over_at_grip
    return pl.REWARD.end(hand.result, over) - pl.STEP_COST * hand.stops


def explored(
    hand: pl.Hand, base: str, each: int, dice: np.random.Generator
) -> dict[str, Any] | None:
    """문 블록 하나를 바탕대로 끝까지 당기고, 지나온 자리에서 고르게 뽑은 몇 곳에서 놓기와 다른 손짓 each개를 갈라 본다. 지나온 자리의 칸은 모두
    적는다: 배운 망이 어디서 처음 벗어날지는 갈라 보지 않은 자리까지 봐야 안다. 물리가 깨졌으면 None."""
    path: list[dict[str, Any]] = []
    held: list[tuple[int, pl.Hand]] = []
    while not hand.at.done and hand.stops < pl.MOST_STEPS:
        act, mask, k = basic(base, hand, dice), hand.mask(), len(path)
        path.append(
            {"x": hand.look(), "mask": sum(1 << i for i, ok in enumerate(mask) if ok), "rule": act}
        )
        # 몇 번 설지 모르는 채로 고르게 뽑는다: k째 자리는 SPOTS/(k + 1)의 확률로 앞서 들고 있던 하나와 바꾼다
        spot = k if k < SPOTS else int(dice.integers(k + 1))
        if spot < SPOTS:
            held[spot : spot + 1] = [(k, copied(hand))]
        hand.do(act)
    score = to_end(hand, base, dice)
    if score is None:
        return None
    over = hand.at.value("over") - hand.at.over_at_grip
    if hand.result == "out" and over < ex.CLEAN_MM and hand.pull.tries == 0:
        held = [held[i] for i in dice.permutation(len(held))[:EASY_SPOTS]]
    forks = []
    for k, spot_hand in held:
        act, mask = path[k]["rule"], spot_hand.mask()
        rest = [a for a in np.flatnonzero(mask) if a not in (act, LET_GO)]
        others = [int(a) for a in dice.permutation(rest)[:each]]
        for other in [*others, *([] if act == LET_GO else [LET_GO])]:
            two = copied(spot_hand)
            two.do(other)
            got = to_end(two, base, dice)
            if got is not None:
                fork = {"at": k, "act": other, "gain": got - score, "end": two.result}
                forks.append(fork | {"weight": len(path) / len(held)})
    return {"result": hand.result, "score": score, "path": path, "forks": forks}


def bitten(r: pw.Record, seed: int) -> pl.Hand | None:
    """기록의 물기를 되살려 물었다. 그 사이에 무너졌거나 손이 못 들어가면 None. 손이 블록에 맞은 정도는 씨앗마다 다르다."""
    at = pw.restored(r, ex._TRACES[0] if ex._TRACES else ex.Traces.load())
    at._turn()
    ex.carry(at.t, at.w)
    at._turn()
    if tw.fallen({s: r.held[s] for s in at.t.poses}, at.t.poses, r.slot):
        return None
    at.rng = np.random.default_rng([r.seed, r.attempt, 36, seed])
    at.hidden = at.hidden | ex.roll_of(np.random.default_rng([r.seed, r.attempt, 37, seed]))
    at.bite()
    if not at.done:
        at._note(ex.GRIP)
    return None if at.done or at.value("down") > 0 else pl.Hand(at)


def forked(job: tuple[pw.Record, str, int, int]) -> dict[str, Any] | None:
    r, base, each, seed = job
    hand = bitten(r, seed)
    if hand is None:
        return None
    got = explored(hand, base, each, np.random.default_rng([r.seed, r.attempt, 35, seed]))
    if got is None:
        return None
    meta = {
        "seed": r.seed,
        "attempt": r.attempt,
        "key": r.key,
        "layer": r.slot[0],
        "place": r.slot[1],
        "world": r.world,
        "result": got["result"],
        "score": round(got["score"], 4),
        "stops": len(got["path"]),
        "base": base if base == "unroll" else Path(base).parent.name,
    }
    return {"path": got["path"], "forks": got["forks"], "meta": meta}


def keep(file: Path, bites: list[dict[str, Any]]) -> None:
    """조각 하나: 자리 표(x, mask, rule, 물기마다의 끝 first)와 갈래 표(at: 자리 표의 줄, act, gain, end, weight)."""
    path = [p for b in bites for p in b["path"]]
    first = np.cumsum([0, *(len(b["path"]) for b in bites)])
    forks = [
        f | {"at": f["at"] + k} for b, k in zip(bites, first[:-1], strict=True) for f in b["forks"]
    ]
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        x=np.stack([p["x"] for p in path]),
        mask=np.array([p["mask"] for p in path], np.int64),
        rule=np.array([p["rule"] for p in path], np.int64),
        first=first,
        at=np.array([f["at"] for f in forks], np.int64),
        act=np.array([f["act"] for f in forks], np.int64),
        gain=np.array([f["gain"] for f in forks], np.float32),
        weight=np.array([f["weight"] for f in forks], np.float32),
        end=np.array([ENDS.index(f["end"]) for f in forks], np.int64),
        meta=json.dumps([b["meta"] for b in bites], ensure_ascii=False),
        cells=json.dumps(CELLS),
    )
    tmp.replace(file)


def todo(keys: list[str], out: Path, seed: int, every: int, at: list[int]) -> list[int]:
    """이번에 해 볼 물기의 번호: 섞은 차례에서 이 PC의 몫 가운데, out에 아직 없는 것. 나눈 뒤에 뺀다: 거꾸로 하면 누가 얼마나 했느냐에 따라 몫이
    달라져 같은 것을 둘이 한다."""
    done: set[str] = set()
    for file in out.glob("part-*.npz"):
        if ".tmp" not in file.name:
            with np.load(file) as z:
                done |= {m["key"] for m in json.loads(str(z["meta"]))}
    order = np.random.default_rng(seed).permutation(len(keys))
    return [int(i) for k, i in enumerate(order) if k % every in at and keys[i] not in done]


def play(o: argparse.Namespace) -> None:
    """물기마다 갈라 본다. 멈췄으면 같은 명령으로 잇는다 (바퀴마다 다른 --out과 --seed를 준다)."""
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    found = pw.bites(o.games)
    order = todo([r.key for r in found], out, o.seed, o.every, o.at)[: o.most or None]
    print(
        f"물기 {len(found)}개 가운데 {len(order)}개, 바탕 {o.base}, 뽑은 자리마다 놓기와 다른 손짓 {o.each}개",
        flush=True,
    )
    began, held, n, forks = time.time(), list[dict[str, Any]](), 0, 0
    ends: Counter[str] = Counter()
    part = len(list(out.glob(f"part-{o.tag}-*.npz")))
    jobs = [(found[i], o.base, o.each, o.seed) for i in order]
    with ProcessPoolExecutor(o.jobs, initializer=ex._init, initargs=(False, "real")) as pool:
        for got in pool.map(forked, jobs):
            n += 1
            if got is not None:
                held.append(got)
                ends[got["meta"]["result"]] += 1
                forks += len(got["forks"])
            if any(b["forks"] for b in held) and (n % 24 == 0 or n == len(order)):
                keep(out / f"part-{o.tag}-{part:04d}.npz", held)
                part, held = part + 1, []
                told = ", ".join(f"{k} {v}" for k, v in ends.most_common())
                print(
                    f"{n}/{len(order)}, {time.time() - began:.0f} s | 갈래 {forks}개 | 바탕의 끝: {told}",
                    flush=True,
                )


# ---- 배우기 ----


def dataset(folders: list[str]) -> dict[str, Any]:
    """조각들을 잇는다: 자리마다 (본 것 x, 할 수 있는 손짓 mask, 바탕의 손짓 rule, 물기 bite), 갈래마다 (자리 at, 해 본 손짓 act, 이득 gain, 무게
    weight, 끝 end, 탑 seed)."""
    parts: dict[str, list[Any]] = {}
    metas: list[dict[str, Any]] = []
    spots = 0
    for file in sorted(p for f in folders for p in Path(f).rglob("part-*.npz")):
        if ".tmp" in file.name:
            continue
        with np.load(file) as z:
            assert json.loads(str(z["cells"])) == list(CELLS), f"칸이 다른 갈래다: {file}"
            for k in ("x", "mask", "rule", "act", "gain", "weight", "end"):
                parts.setdefault(k, []).append(z[k])
            parts.setdefault("at", []).append(z["at"] + spots)
            many = np.diff(z["first"])
            parts.setdefault("bite", []).append(np.repeat(np.arange(len(many)) + len(metas), many))
            metas += json.loads(str(z["meta"]))
            spots += len(z["x"])
    data: dict[str, Any] = {k: np.concatenate(v) for k, v in parts.items()}
    data["meta"] = metas
    data["tower"] = np.array([m["seed"] for m in metas])
    data["seed"] = data["tower"][data["bite"][data["at"]]]
    return data


def taught(
    x: NDArray[np.float32],
    d: dict[str, Any],
    mine: NDArray[np.bool_],
    o: argparse.Namespace,
    k: int,
) -> tuple[list[tuple[NDArray[Any], NDArray[Any]]], list[dict[str, Any]]]:
    """망 하나: mine의 탑에서 다시 뽑아 배우고, 못 뽑힌 탑에 가장 잘 맞은 때의 것을 쓴다. 처음에는 어디서나 이득 0을 낸다. 차의 제곱은 손짓마다 그
    이득이 흩어진 크기로 나눠 센다: 배우는 것은 여전히 평균이고, 드물게 무너지는 손짓의 흔들림이 다른 손짓의 신호를 덮지 않는다."""
    import extract_fit as ef
    import torch
    from torch import nn

    torch.manual_seed(o.seed * 1000 + k)
    rng = np.random.default_rng([o.seed, k])
    towers = np.unique(d["seed"][mine])
    times = dict(zip(towers, rng.poisson(1.0, len(towers)), strict=True))
    many = np.array([times.get(s, 0) for s in d["seed"]]) * mine
    noise = np.ones(len(ACTS))
    for a in range(len(ACTS)):
        if (got := d["gain"][mine & (d["act"] == a)]).size > 1:
            noise[a] = max(float(got.var()), 0.05)
    every = d["weight"] / noise[d["act"]]
    weight = every * many
    learn, out_of_bag = np.flatnonzero(weight > 0), np.flatnonzero(mine & (many == 0))
    net = nn.Sequential(
        nn.Linear(x.shape[1], o.width), nn.ReLU(),
        nn.Linear(o.width, o.width), nn.ReLU(),
        nn.Linear(o.width, len(ACTS)),
    )  # fmt: skip
    last = net[-1]
    assert isinstance(last, nn.Linear)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    ef.quick()
    X, A = torch.as_tensor(x[d["at"]]), torch.as_tensor(d["act"])
    G, W = torch.as_tensor(d["gain"]), torch.as_tensor(weight, dtype=torch.float32)
    held_w = torch.as_tensor(every[out_of_bag], dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=o.lr, weight_decay=o.decay)

    def miss(i: Any, w: Any) -> Any:
        return (w * (net(X[i]).gather(1, A[i, None])[:, 0] - G[i]) ** 2).sum() / w.sum()

    log, best = [], (np.inf, 0, copy.deepcopy(net.state_dict()))
    for epoch in range(o.epochs):
        order = torch.as_tensor(rng.permutation(learn))
        for i in range(0, len(order), o.batch):
            part = order[i : i + o.batch]
            loss = miss(part, W[part])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            held = float(miss(torch.as_tensor(out_of_bag), held_w))
        log.append({"net": k, "epoch": epoch + 1, "held": held})
        if held < best[0]:
            best = (held, epoch, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[2])
    layers = [m for m in net if isinstance(m, nn.Linear)]
    return [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in layers], log


def told_by(nets: list[Any], x: NDArray[np.float32]) -> tuple[NDArray[Any], NDArray[Any]]:
    """망들이 말하는 이득의 평균과 흩어짐 (자리, 손짓)."""
    out = []
    for layers in nets:
        h = x.astype(np.float64)
        for i, (w, b) in enumerate(layers):
            h = h @ w.T + b
            h = np.maximum(h, 0.0) if i < len(layers) - 1 else h
        out.append(h)
    q = np.stack(out)
    return q.mean(axis=0), q.std(axis=0)


def worth(
    d: dict[str, Any], gain: NDArray[np.float64], margin: float, each: int
) -> tuple[float, float, float]:
    """이 망대로 벗어났으면 물기 하나에 얼마를 얻었나: (평균, 그 틀림, 벗어나는 물기의 몫).

    물기마다 망이 처음 벗어날 자리를 찾아, 거기서 그 손짓을 정말 해 본 갈래의 이득을 센다. 그 자리와 손짓을 해 볼 확률로 나누니 치우치지 않는다 (자리는
    고르게 뽑았고, 놓기는 늘, 나머지는 골고루 해 봤다). 벗어난 뒤에 또 벗어나 얻을 것은 세지 않는다."""
    acts = np.arange(len(ACTS))
    can = (d["mask"][:, None] >> acts) & 1 == 1
    spots = np.arange(len(gain))
    score = np.where(can, gain - margin, -np.inf)
    score[spots, d["rule"]] = 0.0
    pick = score.argmax(axis=1)
    away = np.flatnonzero(pick != d["rule"])
    leaves, k = np.unique(d["bite"][away], return_index=True)  # 자리는 차례대로 적혀 있다
    first = np.zeros(len(gain), np.bool_)
    first[away[k]] = True
    rest = can.sum(axis=1) - can[spots, LET_GO] - (d["rule"] != LET_GO)
    chance = np.where(pick == LET_GO, 1.0, np.minimum(each / np.maximum(rest, 1), 1.0))
    at = d["at"]
    mine = first[at] & (pick[at] == d["act"])
    per = np.zeros(len(d["meta"]))
    np.add.at(per, d["bite"][at[mine]], (d["gain"] * d["weight"])[mine] / chance[at[mine]])
    _, tower = np.unique(d["tower"], return_inverse=True)
    sums, many = np.bincount(tower, per), np.bincount(tower)
    dice = np.random.default_rng(0).integers(len(sums), size=(2000, len(sums)))
    spread = float((sums[dice].sum(axis=1) / many[dice].sum(axis=1)).std())
    return float(per.mean()), spread, len(leaves) / len(per)


def fit(o: argparse.Namespace) -> dict[str, Any]:
    import torch

    began = time.time()
    torch.set_num_threads(o.threads)
    d, out = dataset(o.data), Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(o.seed)
    gone = (
        rng.random(len(d["meta"])) < o.blind
    )  # 앞 판에서 밀어 둔 블록을 뺄 때는 밀 때 본 것이 없다
    d["x"][np.ix_(np.flatnonzero(gone[d["bite"]]), [CELLS.index(c) for c in FROM_PUSH])] = 0.0
    mean = np.concatenate([d["x"].mean(axis=0), np.zeros(len(RULED))])
    scale = np.concatenate([np.maximum(d["x"].std(axis=0), 1e-3), np.ones(len(RULED))])
    seen = np.stack([with_rule(x, int(r)) for x, r in zip(d["x"], d["rule"], strict=True)])
    x = np.clip((seen - mean) / scale, -sn.CLIP, sn.CLIP).astype(np.float32)

    towers = np.unique(d["tower"])
    fold = dict(zip(towers, rng.integers(o.folds, size=len(towers)), strict=True))
    of = np.array([fold[s] for s in d["tower"]])[d["bite"]]  # 자리마다
    of_fork = of[d["at"]]
    told, spread, logs = np.zeros((len(x), len(ACTS))), np.zeros((len(x), len(ACTS))), []
    for f in range(o.folds):  # 그 탑을 못 본 망들이 말하는 이득으로 의심과 여유를 정한다
        nets = [taught(x, d, of_fork != f, o, 100 * (f + 1) + k)[0] for k in range(o.nets)]
        told[of == f], spread[of == f] = told_by(nets, x[of == f])
    each = max(
        round(float(np.mean(d["act"] != LET_GO) / max(np.mean(d["act"] == LET_GO), 1e-9))), 1
    )
    table = {(u, m): worth(d, told - u * spread, m, each) for u in DOUBTS for m in MARGINS}
    best = max(table, key=lambda k: table[k][0] - table[k][1])
    doubt, margin = best

    nets = []
    for k in range(o.nets):
        layers, log = taught(x, d, np.ones(len(of_fork), np.bool_), o, k)
        nets.append(layers)
        logs += log
    save: dict[str, Any] = {"nets": o.nets, "layers": len(nets[0]), "mean": mean, "scale": scale}
    save |= {"clip": sn.CLIP, "cells": json.dumps([*CELLS, *RULED])}
    save |= {"base": "unroll", "margin": margin, "doubt": doubt}
    for k, layers in enumerate(nets):
        for i, (w, b) in enumerate(layers):
            save[f"w{k}_{i}"], save[f"b{k}_{i}"] = w, b
    np.savez(out / "q.npz", **save)

    ends = Counter(m["result"] for m in d["meta"])
    metrics = {
        "doubt": doubt,
        "margin": margin,
        "gain_per_bite": table[best][0],
        "gain_per_bite_std": table[best][1],
        "leaves_rule": table[best][2],
        "base_score": float(np.mean([m["score"] for m in d["meta"]])),
        "seconds": time.time() - began,
    }
    digest = "+".join(Path(f).name for f in o.data)
    note = {
        "kind": "pull-gain-net",
        "args": {k: v for k, v in vars(o).items() if k != "what"},
        "tries": len(d["meta"]),
        "steps": len(d["at"]),
        "ends": dict(ends),
        "digest": f"{digest}:{len(d['at'])}",
        "started": began,
        "ended": time.time(),
        "metrics": metrics,
        "table": [[*k, *v] for k, v in table.items()],
        "history": [[f"held_net{g['net']}", g["held"], g["epoch"]] for g in logs],
    }
    (out / "pull.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"물기 {len(d['meta'])}개의 갈래 {len(d['at'])}개로 배움, {metrics['seconds']:.0f}초")
    print("| 의심 | 여유 | 물기 하나의 이득 (못 본 탑) | 벗어나는 물기 |\n|---|---|---|---|")
    for k, (got, off, share) in table.items():
        mark = " ←" if k == best else ""
        print(f"| {k[0]} | {k[1]} | {got:+.3f} ± {off:.3f} | {share:.0%} |{mark}")
    if o.track:
        track.after_training("pull", out, o.name)
    return note


def show(o: argparse.Namespace) -> None:
    """손짓마다, 규칙 대신 그것을 했을 때의 이득. 규칙이 그 자리에서 고른 손짓별로도."""
    d = dataset(o.folders)
    score = [m["score"] for m in d["meta"]]
    ends = Counter(m["result"] for m in d["meta"])
    print(
        f"물기 {len(score)}개 (바탕의 점수 평균 {np.mean(score):+.3f}: "
        + ", ".join(f"{k} {v / len(score):.0%}" for k, v in ends.most_common())
        + f"), 갈래 {len(d['gain'])}개"
    )
    print(
        "| 규칙의 손짓 | 대신 한 손짓 | 갈래 | 나아짐 | 나빠짐 | 이득 평균 |\n|---|---|---|---|---|---|"
    )
    for r in range(len(ACTS)):
        for a in range(len(ACTS)):
            i = (d["rule"][d["at"]] == r) & (d["act"] == a)
            if i.sum() < o.least:
                continue
            g, w = d["gain"][i], d["weight"][i]
            mean = np.average(g, weights=w)
            off = np.sqrt((w**2 * (g - mean) ** 2).sum()) / w.sum()
            better, worse = (np.average(v, weights=w) for v in (g > 0.1, g < -0.1))
            print(
                f"| {ACTS[r]} | {ACTS[a]} | {i.sum()} | {better:.0%} | {worse:.0%} | {mean:+.2f} ± {off:.2f} |"
            )


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    p = sub.add_parser("play")
    p.add_argument("games", nargs="+", help="물기를 되살릴 기록의 폴더")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="pc")
    p.add_argument("--base", default="unroll", help="바탕: unroll(되돌리기 규칙), 앞서 배운 q.npz")
    p.add_argument("--each", type=int, default=1, help="자리마다 놓기 말고 해 볼 손짓의 수")
    p.add_argument("--every", type=int, default=1, help="PC 여럿이 나눌 때: 이만큼으로 나눠")
    p.add_argument("--at", type=int, nargs="+", default=[0], help="그 가운데 몇째 몫들인가")
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="물기의 차례와 난수. 바퀴마다 다르게 준다")
    p.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("show")
    s.add_argument("folders", nargs="+")
    s.add_argument("--least", type=int, default=20, help="갈래가 이보다 적은 줄은 뺀다")
    f = sub.add_parser("fit")
    f.add_argument("data", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="")
    f.add_argument("--nets", type=int, default=5)
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--width", type=int, default=64)
    f.add_argument("--epochs", type=int, default=40)
    f.add_argument("--batch", type=int, default=256)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--decay", type=float, default=1e-2)
    f.add_argument("--blind", type=float, default=0.33, help="밀 때 본 칸을 비울 물기의 몫")
    f.add_argument("--threads", type=int, default=4)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--no-track", dest="track", action="store_false")
    o = a.parse_args(argv)
    {"play": play, "show": show, "fit": fit}[o.what](o)


if __name__ == "__main__":
    main(sys.argv[1:])
