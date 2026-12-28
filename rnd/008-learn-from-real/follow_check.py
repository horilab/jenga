"""실물 run13(12-28 밤)의 물음을 트윈에서 잰다 (갈래 008, 마일스톤 M2): 벌써 42 mm 나온 7층 가운데 블록을 곧게 3 mm씩 당기면 위층이 얼마나 따라오나.

실물에서 잰 것 (갈래 007 log.md의 맨 끝 절): 3 mm마다 위층이 1.3 ~ 3.1 mm 따라왔고, 위 여섯 층은 한 덩어리로 갔다. 후보 탑은 연습의 것
그대로이고(`tower_world.draw_real`, `extract.WORLD_MIX`) 실물의 숫자에 맞추지 않는다. 블록 하나만 42 mm 나온 채로 탑을 세우고 가라앉힌 뒤 문다: 트윈에서
42 mm를 밀면 위층이 38 mm 같이 가서 (12-29, 씨앗 0과 1) 실물의 시작 꼴이 되지 않는다. 실물 탑의 다른 자리(먼저 빠진 블록)는 다르다.

    python follow_check.py run --seeds 0 36 --jobs 3 --out <파일.jsonl>
    python follow_check.py show <파일.jsonl>
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import extract as ex
import numpy as np
import relive as rl
import tower_world as tw

SLOT = (7, 0)
OUT_MM = 42.0
"""실물에서 당기기 전에 블록이 나와 있던 양"""
STEP_MM, REAL_MM = 3.0, (1.3, 3.1)
"""한 번에 당긴 양과, 그때 실물의 위층이 따라온 양"""


def turned_deg(at: ex.Attempt, a: np.ndarray, b: np.ndarray) -> float:
    """자세 a에서 b로 위층 블록들이 한 덩어리로 돈 각 [°, 위에서 본 것]: 가운데 자리들에 맞춘 회전이다."""
    rows = [
        i for i, s in enumerate(ex.ORDER) if s[0] > at.layer and a[i, 3:].any() and b[i, 3:].any()
    ]
    if len(rows) < 3:
        return 0.0
    p, q = (v[rows, :2] - v[rows, :2].mean(axis=0) for v in (a, b))
    cross = float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum())
    return float(np.degrees(np.arctan2(cross, float((p * q).sum()))))


def one(seed: int) -> dict[str, Any]:
    ex._LOOK[0], ex._EYES[0], ex._ENDS[0], ex._BLIND_NOW[0] = False, "real", False, False
    if not ex._TRACES:
        ex._TRACES.append(ex.Traces.load())
    rng = np.random.default_rng([seed, 13])
    names, shares = zip(*ex.WORLD_MIX, strict=True)
    world = str(rng.choice(names, p=np.asarray(shares) / sum(shares)))
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    sign = 1.0 if seed % 2 else -1.0
    T = t.poses[SLOT]
    way = np.array([1.0, 0.0, 0.0]) if SLOT[0] % 2 else np.array([0.0, 1.0, 0.0])
    slid = sign * ex.flat(T[:3, 0] * np.sign(T[:3, 0] @ way)) * OUT_MM * 1e-3
    T[:3, 3] += slid
    at = ex.Attempt(t, SLOT, sign, rng, world, ex._TRACES[0])
    out: dict[str, Any] = {"seed": seed, "world": world, "share": round(at.share, 3), "steps": []}
    if at.done:
        return out | {"end": f"서 있지 못한 탑 ({at.result})"}
    at.start[SLOT][:3, 3] -= slid  # 간 양은 밀기 전 자리에서 잰다
    at._note(-1)
    at.step(ex.GRIP)
    while not at.done:
        at.k = 0
        was = {c: at.value(c) for c in ("block", "over", "slip")}
        at.step(ex.PULL)
        now = {c: at.value(c) for c in was}
        out["steps"].append(
            {
                "out_mm": round(was["block"], 1),
                "block_mm": round(now["block"] - was["block"], 2),
                "over_mm": round(now["over"] - was["over"], 2),
                "slip_mm": round(now["slip"] - was["slip"], 2),
                "turn_deg": round(turned_deg(at, at.poses[-2], at.poses[-1]), 2),
            }
        )
    return out | {"end": at.result}


def show(file: Path) -> None:
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    ends = [r["end"] for r in rows]
    print(
        f"후보 탑 {len(rows)}개. 끝: "
        + ", ".join(f"{e} {ends.count(e)}" for e in sorted(set(ends)))
    )
    pulled = [r for r in rows if len(r["steps"]) >= 3]
    if not pulled:
        return
    first = np.array([np.mean([s["over_mm"] for s in r["steps"][:3]]) for r in pulled])
    print(
        f"처음 세 걸음에 위층이 따라온 양 [{STEP_MM:.0f} mm마다] (탑마다 평균, 실물 {REAL_MM[0]} ~ {REAL_MM[1]}):"
    )
    print("  10·25·50·75·90번째 백분위", np.round(np.percentile(first, [10, 25, 50, 75, 90]), 2))
    print(
        f"  실물 안({REAL_MM[0]} mm 넘게)에 든 탑 {int((first >= REAL_MM[0]).sum())}/{len(pulled)}"
    )
    for lo, hi in ((0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 9.0)):
        at = [f for f, r in zip(first, pulled, strict=True) if lo <= r["share"] < hi]
        if at:
            print(f"  물기 전 진 몫 {lo} ~ {hi}: 탑 {len(at)}, 가운데 값 {np.median(at):.2f} mm")
    for lo, hi in ((40, 46), (46, 52), (52, 58), (58, 64), (64, 71)):
        at = [s["over_mm"] for r in pulled for s in r["steps"] if lo <= s["out_mm"] < hi]
        if at:
            print(
                f"  블록이 {lo} ~ {hi} mm 나온 데서: 걸음 {len(at)}, 가운데 {np.median(at):.2f}, 1.3 mm 넘은 몫 {np.mean(np.array(at) >= 1.3):.0%}"
            )
    turn = [abs(sum(s["turn_deg"] for s in r["steps"][:6])) for r in pulled]
    print(f"  여섯 걸음에 위층이 돈 각: 가운데 {np.median(turn):.1f}°, 가장 큰 {max(turn):.1f}°")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs=2, default=(0, 36))
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--out", type=Path, required=True)
    sub.add_parser("show").add_argument("file", type=Path)
    o = p.parse_args()
    if o.do == "show":
        return show(o.file)
    o.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(o.jobs) as pool, o.out.open("a", encoding="utf-8") as f:
        for done in as_completed([pool.submit(one, s) for s in range(*o.seeds)]):
            f.write(json.dumps(done.result(), ensure_ascii=False) + "\n")
            f.flush()
    show(o.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
