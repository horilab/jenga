"""실물 run13(12-28 밤)의 물음을 트윈에서 잰다 (갈래 008, 마일스톤 M2): 벌써 42 mm 나온 7층 가운데 블록을 곧게 3 mm씩 당기면 위층이 얼마나 따라오나.

실물에서 잰 것 (갈래 007 log.md의 맨 끝 절): 3 mm마다 위층이 1.3 ~ 3.1 mm 따라왔고, 위 여섯 층은 한 덩어리로 갔다. 후보 탑은 연습의 것
그대로이고(`tower_world.draw_real`, `extract.WORLD_MIX`) 실물의 숫자에 맞추지 않는다. 블록 하나만 42 mm 나온 채로 탑을 세우고 가라앉힌 뒤 문다: 트윈에서
42 mm를 밀면 위층이 38 mm 같이 가서 (12-29, 씨앗 0과 1) 실물의 시작 꼴이 되지 않는다. 실물 탑의 다른 자리(먼저 빠진 블록)는 다르다.

    python follow_check.py run --seeds 0 36 --jobs 3 --out <파일.jsonl>
    python follow_check.py run --back …      # 따라오면 놓고 위층을 되민 뒤 다시 문다 (실물 run13에서 통한 차례)
    python follow_check.py run --brace 0.3 … # 당기는 내내 위층 앞면을 받치는 판을 둔다 (0.3 mm 앞에. 새 손의 꼴을 견주는 자리)
    python follow_check.py show <파일.jsonl>
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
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
LED, BACKS = 3, 4
"""--back: 이만큼의 걸음 동안 위층이 평균 1.3 mm 넘게 따라오면 되민다. 되미는 횟수의 끝"""
BACK_TO_MM, BACK_MOST_MM = 0.5, 45.0
"""되밀기: 위층이 처음 자리에서 이 안에 들 때까지 민다. 가장 많이 보내는 양"""
PLATE_MM = (60.0, 8.0, 14.0)
"""--brace: 받치는 판의 폭, 두께, 높이. 그냥 두면 판을 세상에 붙여 둔다 (손이 꼼짝 않는 꼴)"""
RACK_K = 300.0
"""--arm-k: 손 몸통에 견준 집게의 단단함 [N·m/rad, 당기는 쪽으로 도는 축]. 톱니로 밀고 당기는 집게라 팔보다 훨씬 단단하다고 둔다 (가정)"""


class Braced(tw.World):
    """손이 든 탑에, 문 블록의 바로 위층(과 아래층) 앞면을 받치는 판을 더한 물리."""

    tried: ex.Attempt
    gap_mm: float
    layers: tuple[int, ...]
    arm_k: float | None
    """주면 판과 집게를 한 몸통에 달고, 그 몸통을 이만큼 [N/m] 무른 팔에 당기는 쪽으로 단다: 집게는 몸통에 견줘 당긴다"""

    def __init__(self, tower: tw.Tower, *, hand: tw.Hand | None = None, **more: Any) -> None:
        if hand is not None and self.arm_k is not None:
            hand = replace(hand, k_turn=(RACK_K, *hand.k_turn[1:]))
        super().__init__(tower, hand=hand, **more)

    def _hand(self, hand: tw.Hand) -> tuple[list[str], list[str]]:  # type: ignore[override]
        lines, tail = super()._hand(hand)
        out = self.tried.out
        side = np.cross([0.0, 0.0, 1.0], out)
        R = np.column_stack([out, side, [0.0, 0.0, 1.0]])
        wide, thick, high = (v * 1e-3 for v in PLATE_MM)
        middle = float(self.tower.poses[self.tried.slot][:3, 3] @ side)
        for n in self.layers:
            row = [T for s, T in self.tower.poses.items() if s[0] == self.tried.layer + n]
            if not row:
                continue
            # 판이 닿을 수 있는 가장 앞선 모서리 (층이 조금 돌아가 있으면 한쪽이 먼저 닿는다)
            half = (tw.LENGTH / 2, tw.WIDTH / 2)
            front = max(
                float((T[:3, 3] + a * half[0] * T[:3, 0] + b * half[1] * T[:3, 1]) @ out)
                for T in row
                for a in (-1, 1)
                for b in (-1, 1)
            )
            z = float(np.mean([T[2, 3] for T in row]))
            c = out * (front + self.gap_mm * 1e-3 + thick / 2) + side * middle
            lines.append(
                f'    <geom name="plate/{n}" type="box" pos="{tw._f((c[0], c[1], z))}" quat="{tw._f(tw.quat(R))}"'
                f' size="{tw._f((thick / 2, wide / 2, high / 2))}" contype="{tw.WORLD}" conaffinity="{tw.OUTER}"'
                ' rgba="0.9 0.5 0.1 1"/>'
            )
        if self.arm_k is not None:
            mass = 0.35
            lines = [
                '    <body name="frame" gravcomp="1">',
                f'      <joint name="arm" type="slide" axis="{tw._f(out)}" stiffness="{self.arm_k:.6g}"'
                f' damping="{2 * 0.7 * np.sqrt(self.arm_k * 2 * mass):.6g}"/>',
                f'      <inertial pos="{tw._f(hand.at)}" mass="{mass}" diaginertia="1e-3 1e-3 1e-3"/>',
                *lines,
                "    </body>",
            ]
        return lines, tail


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


def over_mm(at: ex.Attempt, w: tw.World) -> float:
    """위층 블록들이 처음 자리에서 당기는 쪽으로 간 양의 가운데 값 [mm]."""
    now = w.snapshot()
    gone = [
        float((now[s][:3, 3] - at.start[s][:3, 3]) @ at.u) * 1e3 for s in w.free if s[0] > at.layer
    ]
    return float(np.median(gone))


def push_back(at: ex.Attempt) -> tuple[ex.Attempt, dict[str, float]]:
    """블록을 놓고, 바로 위층의 앞면 가운데를 도구로 반대쪽으로 밀어 위층을 처음 자리로 되돌린 뒤 블록을 다시 문다. 무너졌으면 그 시도 그대로
    끝난다. 실물에서는 위층의 돈 각까지 보며 가운데에서 비켜 두 번 밀었다: 여기서는 가운데만 민다."""
    at._release()
    front = max(
        (s for s in at.t.poses if s[0] == at.layer + 1),
        key=lambda s: float(at.t.poses[s][:3, 3] @ at.u),
    )
    axis = -at.u
    face = at.t.poses[front][:3, 3] - axis * tw.WIDTH / 2
    w = tw.World(
        at.t,
        frozen=at.frozen,
        tool=tw.Tool(face=face, axis=axis, side_k=rl.ARMS["side"][1], damping=rl.ARMS["side"][2]),
        contact_s=at.contact_s,
    )
    was = {s: T[:3, 3].copy() for s, T in w.snapshot().items()}
    w.run(rl.SETTLE_S)
    first, home, sent = over_mm(at, w), w.where.copy(), 0.0
    while over_mm(at, w) > BACK_TO_MM and sent < BACK_MOST_MM:
        sent += 1.0
        w.move_base(home + axis * sent * 1e-3, ex.PUSH_SPEED)
        w.run(0.1)
    w.move_base(home - axis * 0.01, ex.AWAY_SPEED)
    w.run(ex.REST_S)
    now = w.snapshot()
    said = {
        "over_before_mm": round(first, 1),
        "over_after_mm": round(over_mm(at, w), 1),
        "block_mm": round(float((now[at.slot][:3, 3] - was[at.slot]) @ at.u) * 1e3, 1),
        "sent_mm": sent,
    }
    fell = tw.fallen(at.start, now, at.slot)
    ex.carry(at.t, w)
    if fell:
        at.result = "fell (되밀다가)"
        return at, said
    return at.once_more(at.rng.spawn(1)[0]), said


def one(
    seed: int,
    back: bool = False,
    brace: float | None = None,
    layers: tuple[int, ...] = (1,),
    arm_k: float | None = None,
) -> dict[str, Any]:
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
    out["backs"] = []
    fresh = 0
    if at.done:
        return out | {"end": f"서 있지 못한 탑 ({at.result})"}
    at.start[SLOT][:3, 3] -= slid  # 간 양은 밀기 전 자리에서 잰다
    at._note(-1)
    plain = tw.World
    if brace is not None:
        Braced.tried, Braced.gap_mm, Braced.layers, Braced.arm_k = at, brace, layers, arm_k
        tw.World = Braced  # type: ignore[misc]
    try:
        at.step(ex.GRIP)
    finally:
        tw.World = plain  # type: ignore[misc]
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
        fresh += 1
        led = [s["over_mm"] for s in out["steps"][-LED:]]
        if (
            back
            and not at.done
            and fresh >= LED
            and np.mean(led) >= REAL_MM[0]
            and at.value("block") < ex.FREE_MM - 2 * STEP_MM
            and len(out["backs"]) < BACKS
        ):
            at, said = push_back(at)
            out["backs"].append(said | {"at_step": len(out["steps"])})
            fresh = 0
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
    backs = [b for r in rows for b in r.get("backs", [])]
    if backs:
        print(
            f"  되밀기 {len(backs)}번 (탑 {sum(bool(r.get('backs')) for r in rows)}개): 위층이 가운데 값"
            f" {np.median([b['over_before_mm'] for b in backs]):.1f} → {np.median([b['over_after_mm'] for b in backs]):.1f} mm,"
            f" 그동안 블록이 같이 간 양 {np.median([b['block_mm'] for b in backs]):.1f} mm"
        )
    turn = [abs(sum(s["turn_deg"] for s in r["steps"][:6])) for r in pulled]
    print(f"  여섯 걸음에 위층이 돈 각: 가운데 {np.median(turn):.1f}°, 가장 큰 {max(turn):.1f}°")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", type=int, nargs=2, default=(0, 36))
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--back", action="store_true", help="따라오면 놓고 위층을 되민 뒤 다시 문다")
    r.add_argument("--brace", type=float, help="위층 앞면에서 이만큼 [mm] 떨어져 받치는 판을 둔다")
    r.add_argument("--below", action="store_true", help="--brace: 바로 아래층도 받친다")
    r.add_argument("--arm-k", type=float, help="--brace: 판과 집게를 이만큼 [N/m] 무른 팔에 단다")
    r.add_argument("--out", type=Path, required=True)
    sub.add_parser("show").add_argument("file", type=Path)
    o = p.parse_args()
    if o.do == "show":
        return show(o.file)
    o.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(o.jobs) as pool, o.out.open("a", encoding="utf-8") as f:
        layers = (1, -1) if o.below else (1,)
        jobs = [pool.submit(one, s, o.back, o.brace, layers, o.arm_k) for s in range(*o.seeds)]
        for done in as_completed(jobs):
            f.write(json.dumps(done.result(), ensure_ascii=False) + "\n")
            f.flush()
    show(o.out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
