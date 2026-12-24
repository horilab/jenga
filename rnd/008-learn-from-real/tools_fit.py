"""도구까지 고르는 값 망을 모은 판에서 배운다 (갈래 008, IQL).

`extract_fit.py`의 iql과 같은 셈이고, 칸(`tools_env.features`)과 손짓(`tools_env.ACTIONS`)이 다르다. 앞서 실물 밀대로 모은 기록
(`extract.py run`)도 같이 배운다: 도구를 고르는 줄이 없으므로 "실물 밀대를 들었다"로 앞에 붙이되, 그 고르기 자체는 배우지 않는다.
도구를 고르는 값은 도구를 고르게 뽑아 모은 판(`tools_env.py run --who mix|…`)에서만 온다: 앞 기록은 고르는 쪽도 판 수도 달라, 섞으면
실물 밀대가 좋아서가 아니라 잘 두는 쪽이 들었기 때문에 값이 높아진다.

    python tools_fit.py fit <도구 판 폴더>... --old <앞 기록 폴더>... --out <폴더>
    python tools_fit.py eval <학습 폴더> <견준 판 폴더>...    # 견준 숫자를 같은 MLflow 실행에 덧붙인다
"""

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import extract as ex
import extract_fit as ef
import numpy as np
import senses as sn
import tools_env as te
import track
from numpy.typing import NDArray

EXPERIMENT = "tool-value"
REWARD = sn.Reward()


def read_tries(folders: list[str]) -> list[dict[str, Any]]:
    """시도마다 (참값 줄들, 처음 자세, 적어 둔 것). 블록 자세는 처음 줄만 쓴다."""
    out: list[dict[str, Any]] = []
    for p in ef.part_files(folders):
        with np.load(p) as z:
            rows, first, poses = z["rows"].astype(np.float64), z["first"], z["poses"]
            meta, cols = json.loads(str(z["meta"])), tuple(json.loads(str(z["cols"])))
        assert cols == ex.COLS, p
        for i, m in enumerate(meta):
            a, b = int(first[i]), int(first[i + 1])
            if b - a > 1 and m["result"] != "broken":
                out.append({"rows": rows[a:b], "pose": poses[a].copy(), "meta": m})
    return out


def one(job: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    """시도 하나에서 걸음들을 뽑는다: 읽기를 draws번 새로 뽑아 칸을 만든다."""
    book, draws, seed = job
    rows, meta = book["rows"], book["meta"]
    c = ex.COLS.index
    old = "tool" not in meta
    if old:
        rows = np.concatenate([np.zeros((1, rows.shape[1])), rows])
        rows[0, c("phase")], rows[0, c("action")] = te.CHOOSING, -1.0
        rows[1, c("action")] = te.TAKE[te.REAL]
        rows[0, c("mask")] = float(1 << te.TAKE[te.REAL])
        scene = te.scene_of(book["pose"], (meta["layer"], meta["place"]), np.array(meta["u"]))
    else:
        scene = np.array(meta["scene"])
    acts, masks = rows[:, c("action")].astype(np.int64), rows[:, c("mask")].astype(np.int64)
    steps = len(rows) - 1
    r = np.full(steps, REWARD.look)
    r[acts[1:] == te.TUCK] = te.TUCK_COST
    r[acts[1:] > te.TUCK] = te.SWAP_COST
    r[0] = 0.0  # 빈손으로 도구 하나를 드는 것은 어느 도구든 같다
    r[-1] += REWARD.end(meta["result"], meta["over_mm"])
    g = np.cumsum(r[::-1])[::-1]
    done = np.zeros(steps, dtype=np.bool_)
    done[-1] = True
    keep = np.ones(steps, dtype=np.bool_)
    keep[0] = not old
    xs: list[NDArray[np.float32]] = []
    nxt: list[NDArray[np.float32]] = []
    for d in range(draws):
        reads = sn.Senses(np.random.default_rng([seed, d])).read(rows[1:], ex.COLS)
        reads = np.concatenate([np.zeros((1, reads.shape[1])), reads])
        reads[0, sn.READ.index("phase")] = te.CHOOSING
        f = np.stack(
            [
                te.features(reads[: t + 1], acts[: t + 1], meta["layer"], meta["place"], scene)
                for t in range(steps + 1)
            ]
        )
        xs.append(f[:-1][keep])
        nxt.append(f[1:][keep])
    return {
        "x": np.concatenate(xs),
        "nx": np.concatenate(nxt),
        "a": np.tile(acts[1:][keep], draws),
        "r": np.tile(r[keep], draws),
        "g": np.tile(g[keep], draws),
        "done": np.tile(done[keep], draws),
        "mask": np.tile(masks[:-1][keep], draws),
    }


def fit(o: argparse.Namespace) -> None:
    import torch
    from torch import nn

    began = time.time()
    torch.set_num_threads(o.threads)
    ef.quick()
    fresh, past = read_tries(o.data), read_tries(o.old) if o.old else []
    tries = fresh + past
    with ProcessPoolExecutor(o.jobs, initializer=ex._init) as pool:
        got = list(pool.map(one, [(b, o.draws, i) for i, b in enumerate(tries)], chunksize=32))
    d = {k: np.concatenate([g[k] for g in got]) for k in got[0]}
    group = np.repeat(np.arange(len(got)), [len(g["a"]) for g in got])
    meta = [b["meta"] for b in tries]
    can = ((d["mask"][:, None] >> np.arange(te.ACTIONS)) & 1).astype(np.bool_)
    assert can[np.arange(len(d["a"])), d["a"]].all(), "고를 수 없는 손짓이 기록에 있다"
    print(
        f"도구 판의 시도 {len(fresh)}, 앞 기록의 시도 {len(past)}, 걸음 {len(d['a']) // o.draws} × 읽기"
        f" {o.draws}, 칸 만들기 {time.time() - began:.0f}초",
        flush=True,
    )

    rng = np.random.default_rng(o.seed)
    # 같은 탑의 시도는 서로 닮았다: 떼어 두는 것은 탑(씨앗)째로 한다
    towers = sorted({m["seed"] for m in meta})
    apart = {s for s, u in zip(towers, rng.random(len(towers)), strict=True) if u < o.hold}
    test = np.array([m["seed"] in apart for m in meta])[group]
    mean = d["x"][~test].mean(axis=0)
    scale = np.maximum(d["x"][~test].std(axis=0), 1e-3)
    # 도구 이름표와 횟수 칸은 고르게 펴지 않는다: 앞 기록이 거의 다 실물 밀대라 흩어짐이 작아, 펴면 다른 도구를 든 것이 평균에서
    # 몇 배나 떨어진 낯선 상황이 되고 값이 부푼다 (12-25 t1: 견줄 탑 20개 가운데 16개를 무너뜨렸다)
    plain = [*range(sn.SIZE, te.FORCE), *range(te.FORCE + 4, te.FORCE + 7)]
    mean[plain], scale[plain] = 0.0, 1.0

    def cells(v: NDArray[np.float32]) -> Any:
        return torch.as_tensor(np.clip((v - mean) / scale, -sn.CLIP, sn.CLIP), dtype=torch.float32)

    x, nx = cells(d["x"]), cells(d["nx"])
    a = torch.as_tensor(d["a"], dtype=torch.int64)
    r, g, done = (torch.as_tensor(d[k], dtype=torch.float32) for k in ("r", "g", "done"))
    low, high = float(d["g"].min()), float(d["g"].max())
    train_idx, test_idx = np.flatnonzero(~test), torch.as_tensor(np.flatnonzero(test))
    huber = nn.SmoothL1Loss()
    times = np.where(np.arange(len(tries)) < len(fresh), o.times, 1)
    """도구 판의 시도를 되풀이하는 횟수: 앞 기록이 스무 배 넘게 많아, 그대로 두면 다른 도구의 값이 거의 안 배워진다"""

    def net(outs: int) -> Any:
        return nn.Sequential(
            nn.Linear(te.SIZE, o.width),
            nn.ReLU(),
            nn.Linear(o.width, o.width),
            nn.ReLU(),
            nn.Linear(o.width, outs),
        )

    def chosen(q: Any, b: Any) -> Any:
        return q(x[b]).gather(1, a[b, None])[:, 0]

    # 견줄 바닥: 손짓마다 배운 쪽의 평균 점수만 내는 것
    flat = np.array(
        [
            d["g"][~test][d["a"][~test] == k].mean() if (d["a"][~test] == k).any() else 0.0
            for k in range(te.ACTIONS)
        ]
    )
    floor = float(huber(torch.as_tensor(flat[d["a"][test]], dtype=torch.float32), g[test_idx]))
    history: list[tuple[str, float, int]] = []
    nets, picks = [], []
    for k in range(o.nets):
        torch.manual_seed(o.seed * 100 + k)
        q = net(te.ACTIONS)
        # 망마다 시도를 다시 뽑아 서로 다르게 배우게 한다
        weight = (rng.poisson(1.0, len(tries)) * times)[group[train_idx]]
        idx = torch.as_tensor(np.repeat(train_idx, weight))
        opt = torch.optim.Adam(q.parameters(), lr=o.lr, weight_decay=o.decay)
        best: tuple[float, int, Any] = (np.inf, 0, None)
        for epoch in range(1, o.epochs + 1):
            total = 0.0
            for b in idx[torch.randperm(len(idx))].split(o.batch):
                loss = huber(chosen(q, b), g[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(b) / len(idx)
            with torch.no_grad():
                held = float(huber(chosen(q, test_idx), g[test_idx]))
            history += [(f"mc_train_net{k}", total, epoch), (f"mc_held_net{k}", held, epoch)]
            if held < best[0]:
                best = (held, epoch, copy.deepcopy(q.state_dict()))
            if epoch - best[1] >= o.patience:
                break
        q.load_state_dict(best[2])
        nets.append(q)
        picks.append(idx)
        print(
            f"망 {k + 1}/{o.nets}: 쓴 때 {best[1]}번째, 떼어 둔 탑의 실제 점수와의 차 {best[0]:.4f}"
            f" (손짓 평균만 내면 {floor:.4f}), {time.time() - began:.0f}초",
            flush=True,
        )

    def lean(u: Any) -> Any:
        return (torch.where(u > 0, o.tau, 1.0 - o.tau) * u * u).mean()

    values, slow = [net(1) for _ in nets], [copy.deepcopy(q) for q in nets]
    opts_v = [torch.optim.Adam(v.parameters(), lr=o.lr, weight_decay=o.decay) for v in values]
    opts_q = [torch.optim.Adam(q.parameters(), lr=o.lr * 0.3, weight_decay=o.decay) for q in nets]
    for rnd in range(-3, o.rounds):
        total = 0.0
        for q, qs, v, oq, ov, idx in zip(nets, slow, values, opts_q, opts_v, picks, strict=True):
            for b in idx[torch.randperm(len(idx))].split(o.batch):
                with torch.no_grad():
                    had = chosen(qs, b)
                loss_v = lean(had - v(x[b])[:, 0])
                ov.zero_grad()
                loss_v.backward()
                ov.step()
                if rnd < 0:
                    continue  # 처음 몇 바퀴는 V만 지금 Q에 맞춘다
                with torch.no_grad():
                    goal = r[b] + (1.0 - done[b]) * v(nx[b])[:, 0].clamp(low, high)
                loss = huber(chosen(q, b), goal)
                oq.zero_grad()
                loss.backward()
                oq.step()
                total += float(loss.detach()) * len(b) / len(idx) / len(nets)
                with torch.no_grad():
                    for ps, pq in zip(qs.parameters(), q.parameters(), strict=True):
                        ps.lerp_(pq, o.follow)
        if rnd >= 0:
            with torch.no_grad():
                worth = float(torch.stack([v(x[test_idx])[:, 0] for v in values]).mean())
            history += [("round_train", total, rnd + 1), ("round_held_value", worth, rnd + 1)]
            if rnd % 10 == 9 or rnd == o.rounds - 1:
                print(
                    f"되풀이 {rnd + 1}/{o.rounds}: 맞춤 {total:.4f}, 떼어 둔 걸음의 값 평균 {worth:+.3f},"
                    f" {time.time() - began:.0f}초",
                    flush=True,
                )

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    save: dict[str, Any] = {"nets": o.nets, "layers": 3, "mean": mean, "scale": scale}
    for k, q in enumerate(nets):
        for i, m in enumerate(q[j] for j in (0, 2, 4)):
            save[f"w{k}_{i}"] = m.weight.detach().numpy().astype(np.float64)
            save[f"b{k}_{i}"] = m.bias.detach().numpy().astype(np.float64)
    np.savez(out / "q.npz", **save, clip=sn.CLIP)

    # 떼어 둔 도구 판의 첫 결정에서 망이 매긴 도구의 값
    policy = sn.QPolicy(out / "q.npz")
    first = test & (d["x"][:, sn.SIZE] == 1.0)
    metrics: dict[str, float] = {"held_floor": floor}
    if first.any():
        q0 = policy.values(d["x"][first]).mean(axis=0)[:, list(te.TAKE.values())]
        for i, name in enumerate(te.TOOLS):
            metrics[f"first_value_{name}"] = float(q0[:, i].mean())
            metrics[f"first_pick_{name}"] = float((q0.argmax(axis=1) == i).mean())
        print(
            "떼어 둔 첫 결정에서 도구의 값(고른 몫): "
            + ", ".join(
                f"{te.LABEL[n]} {metrics[f'first_value_{n}']:+.3f} ({metrics[f'first_pick_{n}']:.0%})"
                for n in te.TOOLS
            )
        )
    parts, digest = ef.digest_of([*o.data, *o.old])
    metrics["seconds"] = time.time() - began
    note = {
        "args": {k: v for k, v in vars(o).items() if k != "cmd"},
        "tries": len(fresh),
        "old_tries": len(past),
        "steps": len(d["a"]) // o.draws,
        "parts": parts,
        "digest": digest,
        "started": began,
        "ended": time.time(),
        "metrics": metrics,
        "history": history,
    }
    (out / "fit.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    keep(out, note, o.name or out.name)


def keep(folder: Path, note: dict[str, Any], name: str) -> None:
    """학습 하나를 MLflow 실행 하나로 남긴다. 못 올리면 예외로 끝난다."""
    from horilab_learn.tracking import log_training

    args = {k: v for k, v in note["args"].items() if k not in ("data", "old", "out", "name")}
    run = log_training(
        track.uri(),
        experiment=EXPERIMENT,
        run_name=name,
        params={
            "how": "iql",
            **args,
            **{k: note[k] for k in ("tries", "old_tries", "steps", "parts")},
            "tools": ",".join(te.TOOLS),
        },
        metrics=note["metrics"],
        dataset=("tools/" + "+".join(Path(p).name for p in note["args"]["data"]), note["digest"]),
        files={"model": folder / "q.npz", "fit": folder / "fit.json"},
        tags=track.tags("tool-value-net"),
        history=[(str(k), float(v), int(i)) for k, v, i in note["history"]],
        window=(float(note["started"]), float(note["ended"])),
    )
    track.remember(folder, run)
    print(f"{EXPERIMENT}: {name} → 실행 {run}")


def evaluated(o: argparse.Namespace) -> None:
    """견준 판 폴더마다의 숫자를 그 학습의 실행에 덧붙인다."""
    client, run = track.client(), track.run_of(Path(o.folder))
    for folder in o.evals:
        b, name = te.tally(folder), Path(folder).name.replace("-", "_")
        for key in ("games", "attempts", "goal", "fell", "outs", "clean", "score"):
            client.log_metric(run, f"eval_{name}_{key}", float(b[key]))
    print(f"견준 결과 {len(o.evals)}묶음을 실행 {run}에 덧붙임")


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("data", nargs="+", help="도구를 고르게 뽑아 모은 판의 폴더")
    f.add_argument("--old", nargs="*", default=[], help="도구가 실물 밀대 하나이던 때의 기록")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="")
    f.add_argument("--tau", type=float, default=0.8, help="값의 위쪽 기댓값")
    f.add_argument("--draws", type=int, default=2)
    f.add_argument("--times", type=int, default=3, help="도구 판의 시도를 이만큼 되풀이해 넣는다")
    f.add_argument("--nets", type=int, default=4)
    f.add_argument("--width", type=int, default=128)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--patience", type=int, default=4)
    f.add_argument("--rounds", type=int, default=40)
    f.add_argument("--follow", type=float, default=0.02, help="천천히 따라가는 Q의 걸음")
    f.add_argument("--hold", type=float, default=0.15, help="떼어 두는 탑의 몫")
    f.add_argument("--decay", type=float, default=1e-4)
    f.add_argument("--batch", type=int, default=1024)
    f.add_argument("--lr", type=float, default=1e-3)
    f.add_argument("--jobs", type=int, default=2)
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("folder")
    e.add_argument("evals", nargs="+")
    o = a.parse_args()
    {"fit": fit, "eval": evaluated}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
