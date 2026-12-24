"""실물의 밀기가 물리가 내는 범위 안에 드는지 잰다 (12-24, replay.py의 잣대를 바꾼 것).

replay.py는 처음 네 걸음의 휨이 실물과 비슷한 탑만 남겨 결과를 견줬다. 여기서는 탑을 버리지 않고 끝까지 민 뒤 둘을 본다.

- 신호: 실물의 휨(닿은 뒤 걸음들의 평균)이 물리 탑들의 휨 분포에서 어디쯤인가 (몇 % 자리인가).
- 결과: 휨이 실물과 비슷한 물리 탑들 가운데 실물과 같은 결과(위층이 통째로 끌려감 / 아님)가 몇 %인가.

    python cover.py run --seeds 128 --out build/cover.json
    python cover.py show build/cover.json
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import replay as rp
import tower_world as tw
from tower_world import Slot

NEAR_MM = 0.12
"""평균 휨이 실물과 이만큼 안이면 비슷한 탑이다. 실물에서 같은 블록의 걸음마다 휨은 0.1 ~ 0.2 mm 오르내린다"""

SPREADS: dict[str, tw.Spread] = {
    "base": tw.Spread(),
    # 블록마다 통째 두께 차를 줄이고 면의 굴곡을 그대로 둔다: 위 블록 셋이 저마다 다른 블록에 얹힌다
    "flat": replace(tw.Spread(), thickness_mm=(0.0, 0.04)),
    "flat-bumpy": replace(
        tw.Spread(), thickness_mm=(0.0, 0.04), bow_mm=0.05, twist_mm=0.05, rough_mm=0.02
    ),
    # 판마다 다른 일이 일어나는 세상 (12-24 낮): 면마다 마찰이 다르고, 블록 셋이 다 틀어져 놓이고, 셋에 하나는 맞닿는다
    "messy": replace(
        tw.Spread(),
        thickness_mm=(0.0, 0.12),
        bow_mm=0.04,
        twist_mm=0.04,
        rough_mm=0.015,
        yaw_all=True,
        yaw_deg=0.4,
        touch=0.3,
        grip_block=(0.05, 0.4),
        grip_point=0.1,
    ),
    # 실물 모양 블록의 탑 (`tower_world.draw_real`): 쌓인 꼴(틈, 어긋남, 틀어짐)만 여기서 온다. 실물 사진에서 뽑기 전이라 확인 필요
    "real": replace(tw.Spread(), yaw_all=True),
}


def real_summary(name: str) -> dict[str, float]:
    r = rp.real_push(name)
    return {
        "flex4": float(np.mean(r.flex[:4])),
        "flex_all": float(np.mean(r.flex)),
        "flex_max": float(np.max(r.flex)),
        "steps": float(len(r.flex)),
        "block_end": float(r.block[-1]),
    }


def push_once(args: tuple[str, int, str, float, int]) -> dict[str, Any]:
    name, seed, spread, contact_s, noslip = args
    p, real = rp.PUSHES[name], rp.real_push(name)
    rng = np.random.default_rng(seed)
    t = tw.draw(rng, SPREADS[spread])
    p.state(t)
    layer = p.slot[0]
    T = t.poses[p.slot]
    axis = np.array([1.0, 0.0, 0.0]) if layer % 2 else np.array([0.0, 1.0, 0.0])
    face = T[:3, 3] - axis * tw.LENGTH / 2
    face = face + np.cross([0.0, 0.0, 1.0], axis) * rng.normal(0.0, 0.7e-3)
    face[2] += rng.normal(0.0, 0.7e-3)
    w = tw.World(
        t,
        frozen=[s for s in t.poses if s[0] <= layer - 3],
        tool=tw.Tool(face=face, axis=axis),
        contact_s=contact_s,
    )
    w.model.opt.noslip_iterations = noslip
    w.run(0.4)
    start = w.snapshot()
    load = w.load_on(p.slot)
    weight = tw.MASS * tw.G * sum(1 for s in t.poses if s[0] > layer)
    upper = [s for s in w.free if s[0] == layer + 1]
    above = [s for s in w.free if s[0] > layer]

    def gone(s: Slot) -> float:
        return float((w.at(s)[:3, 3] - start[s][:3, 3]) @ axis) * 1e3

    flex, block, up = [], [], []
    for depth in real.base:
        w.push_to(float(depth) * 1e-3, 0.003)
        w.run(0.12)
        flex.append(w.flex * 1e3)
        block.append(gone(p.slot))
        up.append([gone(s) for s in upper])
    last = up[-1]
    return {
        "seed": seed,
        "share": load / weight,
        "mu": t.friction,
        "spring": t.spring,
        "sigma_mm": t.extra["sigma_mm"],
        "flex": [round(v, 3) for v in flex],
        "block": [round(v, 2) for v in block],
        "upper": [[round(v, 2) for v in row] for row in up],
        "dragged": bool(sum(v > rp.DRAG_MM for v in last) * 2 > len(upper)),
        "one_dragged": bool(any(v > rp.DRAG_MM for v in last)),
        "all_above_mm": float(np.median([gone(s) for s in above])) if above else 0.0,
        "fallen": len(tw.fallen(start, w.snapshot(), p.slot)),
    }


def run(o: argparse.Namespace) -> None:
    names = [n for n in rp.PUSHES if not o.only or n in o.only.split(",")]
    book: dict[str, Any] = {
        "spread": o.spread,
        "contact_s": o.contact_s,
        "noslip": o.noslip,
        "pushes": {},
        "real": {n: real_summary(n) for n in names},
    }
    with ProcessPoolExecutor(o.jobs) as pool:
        for n in names:
            jobs = [(n, s, o.spread, o.contact_s, o.noslip) for s in range(o.seeds)]
            book["pushes"][n] = list(pool.map(push_once, jobs, chunksize=2))
            print(n, "끝", flush=True)
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    Path(o.out).write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    show(book)


def show(book: dict[str, Any]) -> None:
    print(f"흩기 {book['spread']}, 닿음 {book['contact_s']} s, noslip {book['noslip']}")
    print(
        "밀기 | 실물 휨(평균) | 물리 휨 10·50·90 % | 실물의 자리 | 비슷한 탑 | 그 가운데 실물과 같은 결과 | 물리 전체에서 끌려감"
    )
    inside, same = 0, 0
    for n, rows in book["pushes"].items():
        real = book["real"][n]
        k = int(real["steps"])
        sim = np.array([np.mean(r["flex"][:k]) for r in rows])
        lo, mid, hi = np.percentile(sim, [10, 50, 90])
        place = float(np.mean(sim < real["flex_all"]))
        near = [r for r, v in zip(rows, sim, strict=True) if abs(v - real["flex_all"]) <= NEAR_MM]
        want = rp.PUSHES[n].dragged
        agree = [r for r in near if r["dragged"] == want]
        share = len(agree) / len(near) if near else float("nan")
        ok_in = 0.05 <= place <= 0.95
        inside += ok_in
        same += bool(near) and share > 0.5
        print(
            f"{n} | {real['flex_all']:.2f} | {lo:.2f} {mid:.2f} {hi:.2f} | {place:.0%}{'' if ok_in else ' (밖)'}"
            f" | {len(near)}/{len(rows)} | {len(agree)} ({share:.0%}), 실물 {'끌려감' if want else '아님'}"
            f" | {np.mean([r['dragged'] for r in rows]):.0%}"
        )
    print(
        f"실물 휨이 물리 범위(5 ~ 95 %) 안: {inside}/{len(book['pushes'])}, 비슷한 탑의 절반 넘게가 실물과 같은 결과: {same}/{len(book['pushes'])}"
    )
    shares = np.array([r["share"] for rows in book["pushes"].values() for r in rows])
    bins = [0.0, 0.02, 0.1, 0.2, 0.35, 0.5, 0.75, 10.0]
    hist = np.histogram(shares, bins)[0] / len(shares)
    print(
        "가운데 블록이 지는 몫의 분포:",
        ", ".join(f"{a:g}~{b:g}: {h:.0%}" for a, b, h in zip(bins, bins[1:], hist, strict=False)),
    )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, default=64)
    r.add_argument("--jobs", type=int, default=16)
    r.add_argument("--only", default="")
    r.add_argument("--spread", default="base", choices=list(SPREADS))
    r.add_argument("--contact-s", type=float, default=0.002)
    r.add_argument("--noslip", type=int, default=0)
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("file")
    o = a.parse_args()
    if o.cmd == "run":
        run(o)
    else:
        show(json.loads(Path(o.file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    sys.exit(main())
