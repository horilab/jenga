"""놓기·쌓기 환경(`stack_env.py`)의 연습 기록에서 손짓의 값을 배운다 (갈래 008).

`extract_fit.py`의 iql과 같은 방식이다: 먼저 걸음마다 그 뒤로 실제로 받은 점수에 Q를 맞추고(mc), 그 뒤로 다음 걸음의 값 V를 이어
받는다. V는 기록에 있는 손짓에서 Q가 낸 값의 위쪽 기댓값(`--tau`)이라, 기록에 없는 손짓의 값을 과녁에 쓰지 않는다 (Kostrikov 2021).
기록에 드문 손짓의 값은 `--cql`만큼 눌러 둔다 (Kumar 2020): 이것이 없던 첫 학습(s0)은 한쪽 비틀기만 60°까지 되풀이했다.
읽기의 잡음은 기록의 참값에 여기서 새로 섞는다 (시도마다 `--draws`번).

    python stack_fit.py fit <기록 폴더>... --out <폴더> [--name v1]
    python stack_fit.py fit-pick <쌓기 판 폴더>... --out <폴더>   # 책상에서 집을 블록의 값
    python stack_fit.py eval <학습 폴더> <견준 판 폴더>...     # 견준 결과(summary.json)를 그 실행에 덧붙인다
"""

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import senses as sn
import stack_env as se
import track
from extract_fit import digest_of, quick, read_parts
from numpy.typing import NDArray

F = NDArray[np.float64]
EXPERIMENT = "stack-value"
ACTIONS = len(se.ACTIONS)


def one(job: tuple[F, dict[str, Any], int, int, se.Reward]) -> dict[str, Any]:
    """시도 하나에서 걸음들을 뽑는다: 읽기를 draws번 새로 뽑아 칸을 만든다."""
    rows, meta, draws, seed, reward = job
    # 손 자리가 없어 바로 끝난 시도에는 손짓이 없는 줄(-1)이 가운데에 하나 더 있다
    rows = rows[np.r_[True, rows[1:, se.COLS.index("action")] >= 0]]
    steps = len(rows) - 1
    acts = rows[1:, se.COLS.index("action")].astype(np.int64)
    masks = rows[:, se.COLS.index("mask")].astype(np.int64)
    # 마스크가 한 걸음 늦게 적힌 기록이 있다 (12-25 앞의 n3, g1): 실제로 고른 손짓은 고를 수 있던 것이다
    masks[:-1] |= np.int64(1) << acts
    r = np.full(steps, reward.look)
    r[-1] += reward.end(meta)
    done = np.zeros(steps, dtype=np.bool_)
    done[-1] = True
    x = []
    for d in range(draws):
        reads = se.Looks(np.random.default_rng([seed, d])).read(rows)
        x.append(np.stack([se.features(reads[: k + 1]) for k in range(steps + 1)]))
    return {
        "x": np.concatenate([f[:-1] for f in x]),
        "nx": np.concatenate([f[1:] for f in x]),
        "a": np.tile(acts, draws),
        "r": np.tile(r, draws),
        "g": np.tile(np.cumsum(r[::-1])[::-1], draws),
        "done": np.tile(done, draws),
        "mask": np.tile(masks[:-1], draws),
    }


def dataset(folders: list[str], draws: int, jobs: int, reward: se.Reward) -> dict[str, Any]:
    rows, meta, _ = read_parts(folders)
    keep = [
        i
        for i in range(len(rows))
        if len(rows[i]) > 1 and meta[i]["result"] != "broken" and not meta[i]["unstable"]
    ]
    work = [(rows[i], meta[i], draws, i, reward) for i in keep]
    with ProcessPoolExecutor(jobs) as pool:
        got = list(pool.map(one, work, chunksize=32))
    out: dict[str, Any] = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    out["group"] = np.repeat(np.arange(len(got)), [len(g["a"]) for g in got])
    out["meta"] = [meta[i] for i in keep]
    return out


def bits(mask: NDArray[np.int64]) -> NDArray[np.bool_]:
    return ((mask[:, None] >> np.arange(ACTIONS)[None, :]) & 1).astype(np.bool_)


def fit(o: argparse.Namespace) -> None:
    import torch
    from torch import nn

    began = time.time()
    torch.set_num_threads(o.threads)
    quick()
    reward = se.Reward(fell=o.fell, look=o.look)
    parts, digest = digest_of(o.data)
    d = dataset(o.data, o.draws, o.jobs, reward)
    meta = d["meta"]
    n_try = len(meta)
    ends = {k: sum(m["result"] == k for m in meta) for k in se.RESULTS}
    score = np.array([reward.end(m) for m in meta])
    print(
        f"시도 {n_try}, 걸음 {len(d['a']) // o.draws} × 읽기 {o.draws}, 칸 만들기 {time.time() - began:.0f}초 | "
        + ", ".join(f"{se.RESULTS[k]} {n / n_try:.0%}" for k, n in ends.items() if n)
        + f" | 점수 {score.mean():+.3f}",
        flush=True,
    )
    assert bits(d["mask"])[np.arange(len(d["a"])), d["a"]].all(), "고를 수 없는 손짓이 기록에 있다"

    rng = np.random.default_rng(o.seed)
    # 같은 탑의 시도는 서로 닮았다: 떼어 두는 것은 탑(씨앗)째로 한다
    towers = sorted({m["seed"] for m in meta})
    apart = {s for s, u in zip(towers, rng.random(len(towers)), strict=True) if u < o.hold}
    test = np.array([m["seed"] in apart for m in meta])[d["group"]]
    mean = d["x"][~test].mean(axis=0)
    scale = np.maximum(d["x"][~test].std(axis=0), 1e-2)

    def t(v: Any, kind: Any = torch.float32) -> Any:
        return torch.as_tensor(v, dtype=kind)

    x = t(np.clip((d["x"] - mean) / scale, -sn.CLIP, sn.CLIP))
    nx = t(np.clip((d["nx"] - mean) / scale, -sn.CLIP, sn.CLIP))
    low, high = float(d["g"].min()), float(d["g"].max())
    a, r, g, done = t(d["a"], torch.int64), t(d["r"]), t(d["g"]), t(d["done"])
    train_idx, test_idx = np.flatnonzero(~test), t(np.flatnonzero(test), torch.int64)

    def net(out: int) -> Any:
        return nn.Sequential(
            nn.Linear(se.SIZE, o.width),
            nn.ReLU(),
            nn.Linear(o.width, o.width),
            nn.ReLU(),
            nn.Linear(o.width, out),
        )

    huber = nn.SmoothL1Loss()
    able = torch.as_tensor(bits(d["mask"]))

    def quiet(v: Any, b: Any) -> Any:
        """고를 수 있는 손짓 모두의 값의 부드러운 최댓값 - 기록에 있는 손짓의 값."""
        top = torch.logsumexp(v.masked_fill(~able[b], -torch.inf), dim=1)
        return (top - v.gather(1, a[b, None])[:, 0]).mean()

    flat = torch.stack(
        [
            g[train_idx][a[train_idx] == k].mean() if bool((a[train_idx] == k).any()) else g.mean()
            for k in range(ACTIONS)
        ]
    )
    floor = float(huber(flat[a[test_idx]], g[test_idx]))
    log: list[dict[str, Any]] = []
    nets, picks = [], []
    for k in range(o.nets):
        torch.manual_seed(o.seed * 100 + k)
        q = net(ACTIONS)
        # 망마다 시도를 다시 뽑아(되풀이를 허락하고) 서로 다르게 배우게 한다
        weight = rng.poisson(1.0, n_try)[d["group"][train_idx]]
        idx = t(np.repeat(train_idx, weight), torch.int64)
        opt = torch.optim.Adam(q.parameters(), lr=o.lr, weight_decay=o.decay)
        best: tuple[float, int, Any] = (np.inf, 0, None)
        kept = np.inf
        for epoch in range(1, o.epochs + 1):
            perm = idx[torch.randperm(len(idx))]
            total = 0.0
            for i in range(0, len(perm), o.batch):
                b = perm[i : i + o.batch]
                v = q(x[b])
                loss = huber(v.gather(1, a[b, None])[:, 0], g[b]) + o.cql * quiet(v, b)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b)
            with torch.no_grad():
                v = q(x[test_idx])
                held = float(huber(v.gather(1, a[test_idx, None])[:, 0], g[test_idx]))
                both = held + o.cql * float(quiet(v, test_idx))
            log.append({"net": k, "epoch": epoch, "train": total / len(perm), "held_mc": held})
            if both < best[0]:
                best = (both, epoch, copy.deepcopy(q.state_dict()))
                kept = held
            if epoch - best[1] >= o.patience:
                break
        q.load_state_dict(best[2])
        nets.append(q)
        picks.append(idx)
        print(
            f"망 {k + 1}/{o.nets}: 쓴 때 {best[1]}번째, 떼어 둔 탑의 실제 점수와의 차 {kept:.4f}"
            f" (손짓 평균만 내면 {floor:.4f}), {time.time() - began:.0f}초",
            flush=True,
        )

    values, slow = [net(1) for _ in nets], [copy.deepcopy(q) for q in nets]
    opts_v = [torch.optim.Adam(v.parameters(), lr=o.lr, weight_decay=o.decay) for v in values]
    opts_q = [torch.optim.Adam(q.parameters(), lr=o.lr * 0.3, weight_decay=o.decay) for q in nets]
    worth = 0.0
    for rnd in range(-3, o.rounds):
        total = 0.0
        for q, qs, v, oq, ov, idx in zip(nets, slow, values, opts_q, opts_v, picks, strict=True):
            perm = idx[torch.randperm(len(idx))]
            for i in range(0, len(perm), o.batch):
                b = perm[i : i + o.batch]
                with torch.no_grad():
                    had = qs(x[b]).gather(1, a[b, None])[:, 0]
                u = had - v(x[b])[:, 0]
                loss_v = (torch.where(u > 0, o.tau, 1.0 - o.tau) * u * u).mean()
                ov.zero_grad()
                loss_v.backward()
                ov.step()
                if rnd < 0:
                    continue  # 처음 몇 바퀴는 V만 지금 Q에 맞춘다
                with torch.no_grad():
                    goal = r[b] + (1.0 - done[b]) * v(nx[b])[:, 0].clamp(low, high)
                got = q(x[b])
                loss = huber(got.gather(1, a[b, None])[:, 0], goal) + o.cql * quiet(got, b)
                oq.zero_grad()
                loss.backward()
                oq.step()
                total += float(loss.detach()) * len(b) / len(perm) / len(nets)
                with torch.no_grad():
                    for ps, pq in zip(qs.parameters(), q.parameters(), strict=True):
                        ps.lerp_(pq, 0.02)
        if rnd >= 0:
            with torch.no_grad():
                worth = float(torch.stack([v(x[test_idx])[:, 0] for v in values]).mean())
            log.append({"round": rnd + 1, "train": total, "held_value": worth})
    print(
        f"되풀이 {o.rounds}: 떼어 둔 탑의 걸음 값 평균 {worth:+.3f}, {time.time() - began:.0f}초",
        flush=True,
    )

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    save: dict[str, Any] = {
        "nets": o.nets,
        "layers": 3,
        "mean": mean,
        "scale": scale,
        "clip": sn.CLIP,
    }
    for k, q in enumerate(nets):
        for i, m in enumerate(m for m in q if isinstance(m, nn.Linear)):
            save[f"w{k}_{i}"] = m.weight.detach().numpy().astype(np.float64)
            save[f"b{k}_{i}"] = m.bias.detach().numpy().astype(np.float64)
    np.savez(out / "q.npz", **save)
    policy = sn.QPolicy(out / "q.npz")
    first = np.flatnonzero(test & (np.r_[True, np.diff(d["group"]) != 0]))
    ahead = []
    for i in first:
        v = policy.values(d["x"][i]).mean(axis=0)
        ahead.append(float(v[bits(d["mask"][i : i + 1])[0]].max()))
    note = {
        "args": {k: v for k, v in vars(o).items() if k != "cmd"},
        "started": began,
        "ended": time.time(),
        "seconds": round(time.time() - began),
        "parts": parts,
        "digest": digest,
        "towers": len(towers),
        "tries": n_try,
        "steps": len(d["a"]) // o.draws,
        "ends": ends,
        "behaviour_score": float(score.mean()),
        "held_floor": floor,
        "held_mc": float(
            np.mean([min(e["held_mc"] for e in log if e.get("net") == k) for k in range(o.nets)])
        ),
        "held_first_value": float(np.mean(ahead)),
        "log": log,
    }
    (out / "fit.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"떼어 둔 시도의 첫 걸음에서 내다본 값 {note['held_first_value']:+.3f} → {out / 'q.npz'}")
    upload(out, note, o.name or out.name)


def upload(folder: Path, note: dict[str, Any], name: str) -> None:
    """학습 하나를 MLflow 실행 하나로 올린다 (`track.value`와 같은 꼴, 실험 이름만 다르다)."""
    from horilab_learn.tracking import log_training

    data = [Path(p).name for p in note["args"]["data"]]
    keys = ("behaviour_score", "held_floor", "held_mc", "held_first_value", "seconds")
    metrics = {k: float(note[k]) for k in keys}
    metrics |= {
        f"data_{k.replace('-', '_')}_share": n / note["tries"] for k, n in note["ends"].items()
    }
    history: list[tuple[str, float, int]] = []
    for row in note["log"]:
        if "net" in row:
            history.append((f"mc_train_net{row['net']}", float(row["train"]), int(row["epoch"])))
            history.append((f"mc_held_net{row['net']}", float(row["held_mc"]), int(row["epoch"])))
        else:
            history += [
                (f"round_{k}", float(row[k]), int(row["round"])) for k in ("train", "held_value")
            ]
    params = {k: v for k, v in note["args"].items() if k not in ("data", "out")}
    params |= {k: note[k] for k in ("tries", "steps", "towers", "parts")} | {"data": ",".join(data)}
    run = log_training(
        track.uri(),
        experiment=EXPERIMENT,
        run_name=name,
        params=params,
        metrics=metrics,
        dataset=("stack/" + "+".join(data), note["digest"]),
        files={"model": folder / "q.npz", "fit": folder / "fit.json"},
        tags=track.tags("value-net"),
        history=history,
        window=(note["started"], note["ended"]),
    )
    track.remember(folder, run)
    print(f"{EXPERIMENT}: {name} → 실행 {run}")


def fit_pick(o: argparse.Namespace) -> None:
    """집을 블록의 값 망: 집기 하나하나가 받은 점수(`stack_env.pick_score`)에 맞춘다. 집기는 한 번에 끝나서 이어 받을 값이 없다."""
    import hashlib

    import torch
    from torch import nn

    from horilab_learn.tracking import log_training

    began = time.time()
    torch.set_num_threads(o.threads)
    quick()
    files = sorted(p for f in o.data for p in Path(f).rglob("build-*.json"))
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]
    picks = [p for f in o.data for p in se.read_builds(f)["picks"] if p["result"] != "broken"]
    x0 = np.stack([se.pick_features(np.asarray(p["read"], dtype=np.float32)) for p in picks])
    y0 = np.array([se.pick_score(p["result"], p["others_mm"]) for p in picks])
    rng = np.random.default_rng(o.seed)
    towers = sorted({p["seed"] for p in picks})
    apart = {s for s, u in zip(towers, rng.random(len(towers)), strict=True) if u < o.hold}
    test = np.array([p["seed"] in apart for p in picks])
    mean, scale = x0[~test].mean(axis=0), np.maximum(x0[~test].std(axis=0), 1e-2)
    x = torch.as_tensor(np.clip((x0 - mean) / scale, -sn.CLIP, sn.CLIP), dtype=torch.float32)
    y = torch.as_tensor(y0, dtype=torch.float32)
    train_idx, test_idx = np.flatnonzero(~test), torch.as_tensor(np.flatnonzero(test))
    huber = nn.SmoothL1Loss()
    floor = float(huber(y[train_idx].mean().expand(len(test_idx)), y[test_idx]))
    save: dict[str, Any] = {
        "nets": o.nets,
        "layers": 3,
        "mean": mean,
        "scale": scale,
        "clip": sn.CLIP,
    }
    held_all, history = [], []
    for k in range(o.nets):
        torch.manual_seed(o.seed * 100 + k)
        q = nn.Sequential(
            nn.Linear(x.shape[1], o.width),
            nn.ReLU(),
            nn.Linear(o.width, o.width),
            nn.ReLU(),
            nn.Linear(o.width, 1),
        )
        idx = torch.as_tensor(np.repeat(train_idx, rng.poisson(1.0, len(train_idx))))
        opt = torch.optim.Adam(q.parameters(), lr=o.lr, weight_decay=o.decay)
        best: tuple[float, int, Any] = (np.inf, 0, None)
        for epoch in range(1, o.epochs + 1):
            perm = idx[torch.randperm(len(idx))]
            for i in range(0, len(perm), o.batch):
                b = perm[i : i + o.batch]
                loss = huber(q(x[b])[:, 0], y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                held = float(huber(q(x[test_idx])[:, 0], y[test_idx]))
            history.append((f"held_net{k}", held, epoch))
            if held < best[0]:
                best = (held, epoch, copy.deepcopy(q.state_dict()))
            if epoch - best[1] >= o.patience:
                break
        state: Any = best[2]
        q.load_state_dict(state)
        held_all.append(best[0])
        for i, m in enumerate(m for m in q if isinstance(m, nn.Linear)):
            save[f"w{k}_{i}"] = m.weight.detach().numpy().astype(np.float64)
            save[f"b{k}_{i}"] = m.bias.detach().numpy().astype(np.float64)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pick.npz", **save)
    ended = time.time()
    metrics = {
        "picks": float(len(picks)),
        "score": float(y0.mean()),
        "held_floor": floor,
        "held": float(np.mean(held_all)),
        "seconds": ended - began,
    }
    note = {"args": {k: v for k, v in vars(o).items() if k != "cmd"}, "digest": digest, **metrics}
    (out / "fit.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"집기 {len(picks)}, 떼어 둔 탑의 차 {metrics['held']:.4f} (평균만 내면 {floor:.4f}) → {out / 'pick.npz'}"
    )
    data = [Path(p).name for p in o.data]
    run = log_training(
        track.uri(),
        experiment=EXPERIMENT,
        run_name=o.name or out.name,
        params={k: v for k, v in note["args"].items() if k not in ("data", "out")}
        | {"data": ",".join(data), "parts": len(files)},
        metrics=metrics,
        dataset=("stack-pick/" + "+".join(data), digest),
        files={"model": out / "pick.npz", "fit": out / "fit.json"},
        tags=track.tags("value-net"),
        history=history,
        window=(began, ended),
    )
    track.remember(out, run)
    print(f"{EXPERIMENT}: {o.name or out.name} → 실행 {run}")


def evaluated(o: argparse.Namespace) -> None:
    """처음 보는 씨앗에서 견준 결과를 그 학습의 실행에 덧붙인다."""
    c, run = track.client(), track.run_of(Path(o.folder))
    for folder in map(Path, o.evals):
        s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        key = folder.parent.name.replace("-", "_")
        for k, n in s["results"].items():
            c.log_metric(run, f"{key}_{k.replace('-', '_')}_share", n / s["tries"])
        for k in ("tries", "score", "off_v_mm", "stick_mm", "yaw_deg", "others_mm"):
            if s[k] is not None:
                c.log_metric(run, f"{key}_{k}", float(s[k]))
        c.log_artifact(run, str(folder / "summary.json"), f"eval/{key}")
        print(f"{folder.name}: 견준 결과를 실행 {run}에 덧붙임")


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("data", nargs="+")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="", help="MLflow 실행 이름 (없으면 out 폴더 이름)")
    f.add_argument("--tau", type=float, default=0.8)
    f.add_argument("--cql", type=float, default=0.1, help="기록에 드문 손짓의 값을 누르는 몫")
    f.add_argument("--draws", type=int, default=4)
    f.add_argument("--nets", type=int, default=5)
    f.add_argument("--width", type=int, default=128)
    f.add_argument("--epochs", type=int, default=40)
    f.add_argument("--patience", type=int, default=6)
    f.add_argument("--rounds", type=int, default=30)
    f.add_argument("--hold", type=float, default=0.15)
    f.add_argument("--decay", type=float, default=1e-4)
    f.add_argument("--batch", type=int, default=512)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--jobs", type=int, default=2)
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--fell", type=float, default=se.Reward().fell, help="탑을 떨어뜨린 끝의 점수")
    p = sub.add_parser("fit-pick")
    p.add_argument("data", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--nets", type=int, default=5)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--hold", type=float, default=0.2)
    p.add_argument("--decay", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    f.add_argument("--look", type=float, default=-0.015, help="걸음 하나의 값 (배울 때만)")
    e = sub.add_parser("eval")
    e.add_argument("folder")
    e.add_argument("evals", nargs="+")
    o = a.parse_args()
    {"fit": fit, "fit-pick": fit_pick, "eval": evaluated}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
