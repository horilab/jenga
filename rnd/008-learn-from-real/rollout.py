"""밀기 궤적을 물리에서 뽑아 책으로 쓴다 (갈래 008, 첫 바퀴).

탑 하나에서 블록 하나를 실물과 같은 걸음(1 mm, 3 mm/s, 선 뒤에 읽기)으로 끝까지 밀며, 걸음마다 블록 39개의 자세와
도구의 휨을 적는다. 밀기는 한쪽으로만 가므로 "더 밀기 / 그만"을 고르는 정책에게 이 책의 어느 걸음까지 가느냐가 곧
그 판이다. 그래서 강화학습은 물리를 다시 돌리지 않고 이 책 위에서 돌고(`push_env.py`), 같은 자세로 손목 카메라 그림을
그려 VLA를 가르친다.

걸음 k는 도구 밑동이 출발 자리에서 k mm 간 것이다. 출발 자리는 믿는 끝면의 3 mm 앞이고(갈래 007의 `CLOSE_MM`),
믿는 끝면은 참 끝면과 `gap_mm − 3`만큼 다르다.

    python rollout.py run --seeds 3000 --first 0 --jobs 16 --out build/008/push-train
    python rollout.py show build/008/push-train
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cover
import mujoco
import numpy as np
import tower_world as tw
from numpy.typing import NDArray
from tower_world import Slot

ORDER: list[Slot] = [(layer, i) for layer in range(1, 14) for i in (-1, 0, 1)]
"""자세를 적는 차례 (39칸)"""
STEPS = 43
"""걸음 수: 출발(믿는 끝면 3 mm 앞)에서 43 mm, 곧 믿는 끝면에서 40 mm 깊이까지"""
START_MM = 3.0
SPEED = 0.003
SETTLE_S = 0.12
COLLAPSE = 3
"""민 블록 말고 이만큼 넘어지거나 떨어지면 무너진 것이다 (replay.py와 같다)"""
MOVING_MM_S = 10.0
"""선 뒤에도 이보다 빠른 블록이 있으면, 거기서 그만뒀을 때 어떻게 되는지 1초 더 돌려 본다"""
LAYERS = (5, 12)
"""미는 층: 4층 아래는 팔이 못 가고 맨 위층은 밀지 않는다"""
MIX = ("base", "flat", "flat-bumpy")


def moving(w: tw.World, but: Slot) -> float:
    """민 블록 말고 가장 빠른 블록의 빠르기 [mm/s]. 도는 것은 블록 반 길이에서의 빠르기로 친다."""
    worst = 0.0
    for s, body in w.ids.items():
        if s == but:
            continue
        adr = int(w.model.jnt_dofadr[w.model.body_jntadr[body]])
        v = w.data.qvel[adr : adr + 6]
        worst = max(worst, float(np.linalg.norm(v[:3]) + np.linalg.norm(v[3:]) * tw.LENGTH / 2))
    return worst * 1e3


def poses(w: tw.World) -> NDArray[np.float32]:
    out = np.zeros((len(ORDER), 7), np.float32)
    for k, s in enumerate(ORDER):
        if s in w.ids:
            out[k, :3] = w.data.xpos[w.ids[s]]
            out[k, 3:] = w.data.xquat[w.ids[s]]
        else:
            T = w.tower.poses[s]
            out[k, :3] = T[:3, 3]
            out[k, 3:] = tw.quat(T[:3, :3])
    return out


def push_once(job: tuple[int, str]) -> dict[str, Any]:
    seed, mix = job
    rng = np.random.default_rng(seed)
    spread = mix if mix != "mix" else MIX[seed % len(MIX)]
    t = tw.draw(rng, cover.SPREADS[spread])
    layer = int(rng.integers(LAYERS[0], LAYERS[1] + 1))
    slot: Slot = (layer, int(rng.choice((-1, 0, 0, 1))))
    sign = float(rng.choice((-1.0, 1.0)))
    axis = sign * (np.array([1.0, 0.0, 0.0]) if layer % 2 else np.array([0.0, 1.0, 0.0]))
    gap_mm = float(np.clip(START_MM + rng.normal(0.0, 1.0), 0.5, 6.0))
    side_mm, up_mm = float(rng.normal(0.0, 0.7)), float(rng.normal(0.0, 0.7))
    face = t.poses[slot][:3, 3] - axis * tw.LENGTH / 2
    face = face + np.cross([0.0, 0.0, 1.0], axis) * side_mm * 1e-3
    face[2] += up_mm * 1e-3
    w = tw.World(
        t,
        frozen=[s for s in t.poses if s[0] <= layer - 3],
        tool=tw.Tool(face=face, axis=axis, gap=gap_mm * 1e-3),
    )
    w.run(0.4)
    start = w.snapshot()
    weight = tw.MASS * tw.G * sum(1 for s in t.poses if s[0] > layer)
    share = w.load_on(slot) / weight
    keep = mujoco.MjData(w.model)

    def later(seconds: float) -> int:
        """여기서 손을 멈추고 seconds 뒤에 넘어져 있는 블록 수. 물리는 도로 돌려놓는다."""
        mujoco.mj_copyData(keep, w.model, w.data)
        w.run(seconds)
        n = len(tw.fallen(start, w.snapshot(), slot))
        mujoco.mj_copyData(w.data, w.model, keep)
        return n

    book = np.zeros((STEPS + 1, len(ORDER), 7), np.float32)
    tip = np.zeros((STEPS + 1, 3), np.float32)
    down = np.zeros(STEPS + 1, np.int16)
    after = np.zeros(STEPS + 1, np.int16)
    speed = np.zeros(STEPS + 1, np.float32)
    end = STEPS
    for k in range(STEPS + 1):
        if k:
            w.push_to((k - gap_mm) * 1e-3, SPEED)
            w.run(SETTLE_S)
        book[k] = poses(w)
        tip[k] = [
            w.flex * 1e3,
            float(w.data.joint("side").qpos[0]) * 1e3,
            float(w.data.joint("lift").qpos[0]) * 1e3,
        ]
        down[k] = len(tw.fallen(start, w.snapshot(), slot))
        speed[k] = moving(w, slot)
        after[k] = down[k]
        if down[k] >= COLLAPSE:
            end = k
            break
        if speed[k] > MOVING_MM_S or k == STEPS:
            after[k] = later(1.0)
    book[end + 1 :] = book[end]
    tip[end + 1 :] = tip[end]
    down[end + 1 :] = down[end]
    after[end + 1 :] = after[end]
    return {
        "poses": book,
        "tip": tip,
        "down": down,
        "after": after,
        "speed": speed,
        "meta": {
            "seed": seed,
            "spread": spread,
            "layer": layer,
            "place": slot[1],
            "sign": sign,
            "gap_mm": gap_mm,
            "side_mm": side_mm,
            "up_mm": up_mm,
            "share": share,
            "mu": t.friction,
            "spring": t.spring,
            "sigma_mm": t.extra["sigma_mm"],
            "end": end,
        },
    }


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(o.first, o.first + o.seeds))
    began = time.time()
    with ProcessPoolExecutor(o.jobs) as pool:
        for a in range(0, len(seeds), o.chunk):
            part = out / f"part-{seeds[a]:07d}.npz"
            if part.exists():
                continue
            rows = list(
                pool.map(push_once, [(s, o.spread) for s in seeds[a : a + o.chunk]], chunksize=1)
            )
            np.savez_compressed(
                part,
                poses=np.stack([r["poses"] for r in rows]),
                tip=np.stack([r["tip"] for r in rows]),
                down=np.stack([r["down"] for r in rows]),
                after=np.stack([r["after"] for r in rows]),
                speed=np.stack([r["speed"] for r in rows]),
                meta=json.dumps([r["meta"] for r in rows]),
            )
            done = min(a + o.chunk, len(seeds))
            print(f"{done}/{len(seeds)} 판, {time.time() - began:.0f} s", flush=True)


def load(folder: str | Path) -> dict[str, Any]:
    """폴더의 조각을 이어 붙인다."""
    parts = sorted(Path(folder).glob("part-*.npz"))
    if not parts:
        raise FileNotFoundError(f"{folder}에 조각이 없다")
    got: dict[str, list[Any]] = {k: [] for k in ("poses", "tip", "down", "after", "speed")}
    meta: list[dict[str, Any]] = []
    for p in parts:
        with np.load(p) as z:
            for k in got:
                got[k].append(z[k])
            meta += json.loads(str(z["meta"]))
    return {**{k: np.concatenate(v) for k, v in got.items()}, "meta": meta}


def travel(book: dict[str, Any]) -> NDArray[np.float64]:
    """블록마다 처음 자리에서 미는 쪽으로 간 양 [mm]: (판, 걸음, 39)."""
    p = book["poses"][..., :3].astype(np.float64)
    out = np.zeros(p.shape[:3])
    for n, m in enumerate(book["meta"]):
        axis = int(m["layer"]) % 2 == 0
        out[n] = (p[n, :, :, int(axis)] - p[n, 0, :, int(axis)]) * float(m["sign"]) * 1e3
    return out


def show(o: argparse.Namespace) -> None:
    book = load(o.folder)
    meta, gone = book["meta"], travel(book)
    n = len(meta)
    me = np.array([ORDER.index((m["layer"], m["place"])) for m in meta])
    block = gone[np.arange(n), :, me]
    out = (block[:, -1] >= 30.0) & (book["after"][:, -1] < COLLAPSE)
    fell = book["after"][:, -1] >= COLLAPSE
    share = np.array([m["share"] for m in meta])
    print(
        f"판 {n}: 끝까지 밀면 빼냄 {out.mean():.0%}, 무너짐 {fell.mean():.0%}, 나머지 {1 - out.mean() - fell.mean():.0%}"
    )
    for a, b in ((0.0, 0.02), (0.02, 0.2), (0.2, 0.5), (0.5, 10.0)):
        pick = (share >= a) & (share < b)
        if pick.any():
            flex = book["tip"][pick, 6:12, 0].mean()
            print(
                f"  지는 몫 {a:g} ~ {b:g}: {pick.mean():.0%}, 닿은 뒤 휨 {flex:.2f} mm,"
                f" 빼냄 {out[pick].mean():.0%}, 무너짐 {fell[pick].mean():.0%}"
            )
    for layer in range(LAYERS[0], LAYERS[1] + 1):
        pick = np.array([m["layer"] == layer for m in meta])
        if pick.any():
            print(
                f"  {layer}층: {pick.sum()}판, 빼냄 {out[pick].mean():.0%}, 무너짐 {fell[pick].mean():.0%}"
            )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=64)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--jobs", type=int, default=16)
    r.add_argument("--chunk", type=int, default=128)
    r.add_argument("--spread", default="mix", choices=["mix", *cover.SPREADS])
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("folder")
    o = a.parse_args()
    if o.cmd == "run":
        run(o)
    else:
        show(o)


if __name__ == "__main__":
    sys.exit(main())
