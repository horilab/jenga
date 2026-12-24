"""12-23 실물 판 둘을 트윈에서 처음부터 차례대로 다시 한다: 밀기와 당기기를 잇달아, 앞 단계가 끝난 탑에서 다음 단계를 시작한다.

relive.py는 밀기마다 탑을 새로 짓고, 앞서 밀린 블록을 손으로 옮겨 놓은 데서 시작한다. 실물의 탑은 그렇게 되지 않는다: 9층을 밀
때 끌려간 것이 8층을 밀 때의 탑이고, 그 넷을 다 민 탑에서 9층을 당겼다. 여기서는 후보 탑 하나가 그 차례를 그대로 겪는다. 당기기는
`tower_world.Hand`(무는 손)의 밑동을 실물 손끝이 간 길(`real_pulls.json`, 관절 기록에서 셈한 것)로 보내고, 손가락은 실물과 같은 때에
같은 폭까지 오므린다.

모르는 값은 후보로 둔다 (확인 필요): 탑(씨앗과 `relive.WORLDS`), 팔의 무름(`relive.ARMS`, 손은 `PALMS`), run1 11층을 물 때 손의 높이.

    python chain.py run <길 파일> --seeds 48 --jobs 8 --out <폴더>
    python chain.py show <길 파일> <폴더>
"""

import argparse
import copy
import ctypes
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import relive as rl
import replay as rp
import tower_world as tw
from tower_world import F, Slot

HERE = Path(__file__).parent
GRIP_SHOTS = rp.ROOT / "build/wt/007-tools/rnd/007-tools/grip_shots.json"

RUNS: dict[str, list[tuple[str, str]]] = {
    "run1": [("push", "run1-12"), ("push", "run1-11"), ("pull", "run1-12"), ("pull", "run1-11")],
    "run2": [
        ("push", "run2-9"),
        ("push", "run2-8"),
        ("push", "run2-7"),
        ("push", "run2-10"),
        ("pull", "run2-9"),
    ],
}
"""실물 판의 차례 (갈래 007 log 12-23): 민 것들을 다 민 뒤에 당겼다"""
HIGH_MM: dict[str, tuple[float, float]] = {
    "run1-12": (0.3, 0.3),
    "run1-11": (1.0, 3.5),
    "run2-9": (2.6, 2.6),
}
"""오므리기 앞에 손가락 사이 가운데가 블록 가운데보다 높았던 양 [mm] (log 12-24 아침의 표, 장에서 잰 것). run1 11층은 못 재어 범위다"""
SIDE: dict[str, float] = {"run1-12": -1.0, "run1-11": 1.0, "run2-9": 1.0}
"""손이 다가온 쪽: 당기는 쪽에서 위에서 보아 이 부호로 돈 쪽 (`grip_shots.json`의 손끝 자세에서)"""
REAL: dict[str, dict[str, Any]] = {
    "run1-12": {
        "lift_mm": 0.24,
        "follow": 0.14,
        "end": "섬 (13층 바깥 블록 하나가 딸려 나와 떨어짐)",
    },
    "run1-11": {
        "lift_mm": None,
        "follow": 1.00,
        "end": "무너짐 (다섯). 앞서 11층을 밀 때 나가는 쪽 12층 바깥 블록이 19 mm 얹혀 나가 있었다",
    },
    "run2-9": {"lift_mm": 1.57, "follow": 0.51, "end": "무너짐 (여럿)"},
}
"""실물 당기기 셋에서 본 것 (갈래 007 log 12-23 밤, 영상에서 잰 것)"""
TOWARD_DEG = 10.0
"""다가가는 쪽이 당기는 쪽과 직각에서 탑 쪽으로 돌아 있던 각"""
BITE_MM = 9.5
"""손가락이 문 자리: 블록 바깥 끝에서 안쪽으로"""
PAST_MM = 3.0
"""손가락 사이 가운데 점이 블록 폭 가운데를 지나간 양: 손끝이 8 mm 지나가고, 손 모형의 끝은 그 점에서 5 mm 앞이다"""
OPEN_MM = 30.0
REF_S = 2.0
"""당기기를 다시 하기 시작하는 때 [오므리기 명령 뒤 s]. 명령 뒤 1.5초까지는 팔이 서고 나서 자리를 잡느라 손끝이 0.3 ~ 1.9 mm 오르내린다
(run1 12층은 +1.94 mm). 손의 높이를 잰 장(`HIGH_MM`)은 그 뒤에 찍혔고, 손가락은 2.5초 뒤에야 블록에 닿는다"""


@dataclass(frozen=True)
class Way:
    """당기는 법 하나."""

    level: bool
    """물기 전에 손 높이를 블록 가운데에 맞추나 (갈래 007이 12-24에 넣은 것). 아니면 실물에서 잰 높이(`HIGH_MM`)다"""
    z: float = 1.0
    """실물 손끝 길의 위아래 성분에 곱하는 값 (0이면 위아래로 흐르지 않는다)"""
    side: float = 1.0
    """옆 성분에 곱하는 값"""
    ramp_mm: float = 0.0
    """당기는 처음 `RAMP_OVER_MM` 동안 고르게 더 뜨는 양 [mm] (음수면 가라앉는다). 그 뒤로는 그 높이에 머문다"""


RAMP_OVER_MM = 5.0
"""실물 run1 12층에서 손이 뜬 꼴: 처음 5 mm에 +2.2 mm 뜨고 그 뒤로는 머물렀다"""
WAYS: dict[str, Way] = {
    "real": Way(False),
    "level": Way(True),
    "flat": Way(True, z=0.0),
    "inline": Way(True, side=0.0),
    "straight": Way(True, z=0.0, side=0.0),
    **{f"up{v:g}": Way(True, z=0.0, ramp_mm=v) for v in (0.1, 0.25, 0.5, 1.0, 2.0)},
    **{f"down{v:g}": Way(True, z=0.0, ramp_mm=-v) for v in (0.25, 0.5, 1.0)},
}
"""당기는 법. real은 어제 그대로: 손 높이도 손끝이 간 길도 실물 값이다. level은 물기 전에 손 높이만 블록 가운데에 맞춘 것. 거기에 더해
flat은 위아래로 흐르지 않게, inline은 옆으로 흐르지 않게, straight는 둘 다 없이 곧게 당긴 것이다. up·down은 flat에서 손이 정한 양만큼
뜨거나 가라앉는 것이다: 손이 얼마나 떠야 위 블록이 딸려 나오는지를 잰다"""
CUT = 40.0
"""밀기 한 단계가 실물과 이만큼 넘게 다르면(`unlike`) 그 후보는 거기서 그만둔다: 무게가 e^-20이라 세는 데 들어가지 않는다"""
RIDE_MM = 10.0
"""당긴 블록 말고 다른 블록이 당기는 쪽으로 이만큼 넘게 나왔으면 딸려 나온 것으로 센다"""
PALMS: dict[str, tuple[float, float, float]] = {
    "soft": (800.0, 500.0, 800.0),
    "stiff": (3000.0, 2000.0, 3000.0),
}
"""손목이 서보 센서 뒤에서 무른 정도 [N/m] (벌어지는 쪽, 당기는 쪽, 다가가는 쪽). 재지 않았다 (확인 필요)"""
REST_S = 0.5
AWAY_MM = (30.0, 50.0)
"""다 당긴 뒤 블록을 든 채 물러나는 양 [mm] (당기는 쪽으로, 그다음 위로)"""
AWAY_SPEED = 0.02


def pulls() -> dict[str, dict[str, Any]]:
    book = json.loads((HERE / "real_pulls.json").read_text(encoding="utf-8"))["pulls"]
    outs = {
        p["name"].split()[0]: p["out"]
        for p in json.loads(GRIP_SHOTS.read_text(encoding="utf-8"))["pulls"]
    }
    return {name: {**p, "out": outs[name]} for name, p in book.items()}


def pull(
    t: tw.Tower,
    slot: Slot,
    real: dict[str, Any],
    high_mm: float,
    side: float,
    world: str,
    palm: str,
    way: Way = WAYS["real"],
) -> tuple[dict[str, Any], tw.World]:
    """탑 t에서 나와 있는 slot 블록을 실물 당기기 real의 길로 당긴다. 길의 위아래·옆 성분은 way가 정한 만큼만 따른다."""
    _, contact_s, below = rl.WORLDS[world]
    layer = slot[0]
    a = np.array([1.0, 0.0, 0.0]) if layer % 2 else np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    T = t.poses[slot]
    own = T[:3, 0] * np.sign(T[:3, 0] @ a)
    own = np.array([own[0], own[1], 0.0]) / float(np.hypot(own[0], own[1]))
    approach = tw.rotz(np.radians(side * (90.0 + TOWARD_DEG))) @ own
    R = np.column_stack([up, np.cross(approach, up), approach])
    at = (
        T[:3, 3]
        + own * (tw.LENGTH / 2 - BITE_MM * 1e-3)
        + approach * PAST_MM * 1e-3
        + up * high_mm * 1e-3
    )
    ts, xyz = np.array(real["t"]), np.array(real["xyz"])
    ev = real["events"]
    width = real["width_mm"] * 1e-3

    # 손을 놓을 때는 손가락이 블록에 닿지 않을 만큼 벌려 둔다: 손이 높으면(1 ~ 3.5 mm) 아래 손가락이 먼저 닿아 블록을 민다
    clear = t.thick.get(slot, tw.THICK) + (2 * abs(high_mm) + 1.5) * 1e-3

    def fingers(when: float) -> float:
        """그때 손가락 사이의 목표 폭 [m]: 명령 때의 폭에서 다 오므린 때의 폭까지 고르게 좁힌다 (확인 필요: 실제 빠르기는 재지 않았다).

        다시 하기를 시작한 뒤 0.3초 동안은 놓을 때의 폭(`clear`)에서 그 폭까지 고르게 옮겨 간다."""
        plan = OPEN_MM * 1e-3 + (width - OPEN_MM * 1e-3) * min(1.0, when / ev["다 오므림"])
        first = max(
            clear, OPEN_MM * 1e-3 + (width - OPEN_MM * 1e-3) * min(1.0, REF_S / ev["다 오므림"])
        )
        return (
            plan
            if plan >= first
            else first + (plan - first) * min(1.0, max(0.0, when - REF_S) / 0.3)
        )

    w = tw.World(
        t,
        frozen=[s for s in t.poses if s[0] < layer - below],
        hand=tw.Hand(R=R, at=at, opening=fingers(REF_S), k_move=PALMS[palm]),
        contact_s=contact_s,
    )
    row: dict[str, Any] = {"high_mm": round(high_mm, 2), "palm": palm, "world": world}
    hit = w.hand_hits()
    if hit:
        # 손이 들어갈 자리에 다른 블록이 있다 (민 블록에 얹혀 같이 나온 위 블록 같은 것): 실물이라면 물러 가지 않는다
        return {**row, "blocked": [list(s) for s in hit], "out_mm": 0.0, "down": 0}, w
    w.run(0.3)
    start = w.snapshot()

    out = np.array(real["out"])
    out = out / float(np.linalg.norm(out))
    i0 = int(np.searchsorted(ts, REF_S))
    rel = (xyz - xyz[i0]) * 1e-3
    marks = {"closed": ev["다 오므림"], "tried": ev["첫 당김 끝"], "done": ev["당김 끝"]}
    along = rel @ out
    pulled = along - along[int(np.searchsorted(ts, marks["closed"]))]
    ramp = way.ramp_mm * 1e-3 * np.clip(pulled / (RAMP_OVER_MM * 1e-3), 0.0, 1.0)
    spots = at + np.outer(along, own)
    spots = spots + way.side * np.outer(rel @ np.cross(up, out), np.cross(up, own))
    spots = spots + np.outer(way.z * rel[:, 2] + ramp, up)
    assert w.hand is not None

    def tip() -> F:
        """블록 바깥 끝의 가운데."""
        now = w.at(slot)
        return now[:3, 3] + now[:3, 0] * float(np.sign(now[:3, 0] @ a)) * tw.LENGTH / 2

    def gone(now: dict[Slot, F], since: dict[Slot, F], layers: tuple[int, ...]) -> float:
        """그 층들에서 당기는 쪽으로 가장 많이 간 블록이 간 양 [mm]."""
        v = [
            float((now[s][:3, 3] - since[s][:3, 3]) @ own)
            for s in w.free
            if s[0] in layers and s != slot
        ]
        return max(v, default=0.0) * 1e3

    tip0 = tip()
    shut: dict[Slot, F] = start
    down = 0
    for j in range(i0 + 1, len(ts)):
        w.data.ctrl[0] = (fingers(float(ts[j])) - w.hand.opening) / 2
        w.data.ctrl[1] = -(fingers(float(ts[j])) - w.hand.opening) / 2
        w.glide(spots[j], float(ts[j] - ts[j - 1]))
        for key, when in marks.items():
            if ts[j - 1] < when <= ts[j]:
                snap = w.snapshot()
                if key == "closed":
                    shut = snap
                    row["lift_mm"] = round(float(tip()[2] - tip0[2]) * 1e3, 3)
                    row["hand_up_mm"] = round(float(w.data.body("palm").xpos[2] - at[2]) * 1e3, 3)
                elif key == "tried":
                    hand = (
                        float((spots[j] - spots[int(np.searchsorted(ts, marks["closed"]))]) @ own)
                        * 1e3
                    )
                    block = float((snap[slot][:3, 3] - shut[slot][:3, 3]) @ own) * 1e3
                    row["first_mm"] = round(block, 3)
                    row["first_hand_mm"] = round(hand, 3)
                    row["first_above_mm"] = round(gone(snap, shut, (layer + 1, layer + 2)), 3)
                    row["first_below_mm"] = round(gone(snap, shut, (layer - 1,)), 3)
                    row["follow"] = round(
                        (row["first_above_mm"] - row["first_below_mm"]) / max(hand, 0.5), 3
                    )
        down = len(tw.fallen(start, w.snapshot(), slot)) if j % 10 == 0 else down
        if down >= rl.COLLAPSE:
            break
    w.run(REST_S)
    end = w.snapshot()
    row["out_mm"] = round(float((end[slot][:3, 3] - start[slot][:3, 3]) @ own) * 1e3, 2)
    row["above_mm"] = round(gone(end, start, tuple(range(layer + 1, 15))), 2)
    row["beside_mm"] = round(gone(end, start, (layer,)), 2)
    row["held"] = bool(np.linalg.norm(end[slot][:3, 3] - w.data.body("palm").xpos) < 0.06)
    if down < rl.COLLAPSE and row["held"]:
        # 블록을 든 채 더 빼고 들어 올린다: 얹혀 나온 블록은 여기서 떨어진다 (실물은 이어서 탑 위에 놓으러 간다)
        w.move_base(w.where + own * AWAY_MM[0] * 1e-3, AWAY_SPEED)
        w.move_base(w.where + up * AWAY_MM[1] * 1e-3, AWAY_SPEED)
        w.run(REST_S)
    row["down"] = len(tw.fallen(start, w.snapshot(), slot))
    return row, w


def carry(t: tw.Tower, w: tw.World) -> None:
    """다 끝난 물리의 블록 자세를 탑에 옮긴다: 다음 단계가 여기서 시작한다."""
    for s, T in w.snapshot().items():
        t.poses[s] = T


def take(t: tw.Tower, slot: Slot) -> None:
    """빼낸 블록을 탑에서 치운다."""
    for book in (t.poses, t.thick, t.top, t.ends):
        book.pop(slot, None)


_PUSHES: dict[str, dict[str, Any]] = {}
_PULLS: dict[str, dict[str, Any]] = {}


def _init(path: str) -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    _PUSHES.update(rl.load(path))
    _PULLS.update(pulls())


def play(job: tuple[str, int, str, str, str, str, tuple[str, ...]]) -> dict[str, Any]:
    """판 하나를 차례대로. 밀기들은 한 번만 하고, 그 뒤의 당기기들은 당기는 법(`WAYS`)마다 같은 탑에서 따로 해 본다.

    밀기 단계에서 블록이 떨어졌거나 실물에서 본 것과 크게 다르면(`CUT`) 그 후보는 거기서 그만둔다: 실물에서 일어나지 않은 일이다."""
    run, seed, kind, world, way, palm, ways = job
    began = time.perf_counter()
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    plan = RUNS[run]
    pushes = [name for what, name in plan if what == "push"]
    stages: list[dict[str, Any]] = []
    alive = True
    for name in pushes:
        slot = rp.PUSHES[name].slot
        before = {s: T.copy() for s, T in t.poses.items()}
        row, w = rl.push(t, slot, _PUSHES[name], kind, world, way)
        w.run(REST_S)
        carry(t, w)
        row["fell"] = len(tw.fallen(before, t.poses))
        row["unlike"] = round(min(unlike(row, _PUSHES[name], slot), 1e6), 2)
        stages.append({"what": "push", "name": name, **row})
        if row["fell"] or row["unlike"] > CUT:
            alive = False
            break
    tried: dict[str, list[dict[str, Any]]] = {}
    for label in ways if alive else ():
        how = WAYS[label]
        tt = copy.deepcopy(t)
        heights = np.random.default_rng(seed + 10**6)
        tried[label] = []
        for name in (name for what, name in plan if what == "pull"):
            slot = rp.PUSHES[name].slot
            lo, hi = HIGH_MM[name]
            h = 0.0 if how.level else float(heights.uniform(lo, hi))
            row, w = pull(tt, slot, _PULLS[name], h, SIDE[name], world, palm, how)
            tried[label].append({"what": "pull", "name": name, **row})
            if row.get("blocked") or row["down"] >= rl.COLLAPSE:
                break
            w.run(REST_S)
            carry(tt, w)
            if row["out_mm"] > 30.0:
                take(tt, slot)
    return {
        "run": run,
        "seed": seed,
        "arm": kind,
        "world": world,
        "way": way,
        "palm": palm,
        "stages": stages,
        "pulls": tried,
        "cpu_s": round(time.perf_counter() - began, 1),
    }


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = (
        [int(v) for v in o.seed_list.split(",")]
        if o.seed_list
        else list(range(o.first, o.first + o.seeds))
    )
    jobs = [
        (r, s, o.arm, v, o.way, p, tuple(o.ways.split(",")))
        for r in o.runs.split(",")
        for v in o.worlds.split(",")
        for p in o.palms.split(",")
        for s in seeds
    ]
    began = time.perf_counter()
    with (
        ProcessPoolExecutor(o.jobs, initializer=_init, initargs=(o.drive,)) as pool,
        open(out / f"chain-{o.first:05d}.jsonl", "a", encoding="utf-8") as f,
    ):
        for n, r in enumerate(pool.map(play, jobs, chunksize=1), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} ({time.perf_counter() - began:.0f}초)", flush=True)


SIGMA_MOVE_MM = 2.0
"""밀기 단계가 실물과 닮은 정도를 볼 때, 위 탑과 옆 블록이 끝에 간 양의 차를 나누는 값 [mm]. 내가 둔 값이다 (확인 필요):
끝면이 보이는 층은 ±0.2 mm, 옆면만 보이는 층은 ±3 mm로 읽히고(갈래 007), 그 사이에 모형의 틀림을 얹었다"""


def unlike(stage: dict[str, Any], real: dict[str, Any], slot: Slot) -> float:
    """밀기 한 단계가 실물에서 본 것과 다른 정도 (0이면 같다): 위 탑이 간 양, 옆 블록이 간 양, 휨.

    끝까지 못 간 후보(밀다가 무너짐)는 실물과 다르므로 무한대다."""
    steps = real["steps"]
    if len(stage["rows"]) < len(steps):
        return float("inf")
    x = rl.series(stage, slot)
    seen_move = rl.upper(rl.seen_faces(real), slot[0])[0]
    seen_beside = np.array([np.nan if v["beside_mm"] is None else v["beside_mm"] for v in steps])
    seen_flex = np.array([v["flex_mm"] for v in steps])

    def end(v: F) -> float:
        ok = v[~np.isnan(v)]
        return float(np.median(ok[-3:])) if len(ok) else 0.0

    d_move = (end(x["move"]) - end(seen_move)) / SIGMA_MOVE_MM
    d_beside = (end(x["beside"]) - end(seen_beside)) / SIGMA_MOVE_MM
    d_flex = float(np.sqrt(np.mean((x["flex"] - seen_flex) ** 2))) / rl.SIGMA_FLEX
    return d_move**2 + d_beside**2 + d_flex**2


def weight(r: dict[str, Any]) -> float:
    """후보 하나의 무게 (정규화 전): 밀기들이 실물에서 본 것과 닮은 만큼. 밀다가 블록이 떨어진 후보는 0이다."""
    if any(st["fell"] for st in r["stages"]):
        return 0.0
    return float(np.exp(-0.5 * sum(st["unlike"] for st in r["stages"])))


def outcome(g: dict[str, Any]) -> str:
    """당기기 하나의 끝."""
    if g.get("blocked"):
        return "손 자리 없음"
    if g["down"] >= rl.COLLAPSE:
        return "무너짐"
    if g["down"] > 0 or max(g.get("above_mm", 0.0), g.get("beside_mm", 0.0)) > RIDE_MM:
        return "딸려 나옴·한둘 떨어짐"
    return "깨끗이 빼냄" if g["out_mm"] > 30.0 else "못 빼냄"


OUTCOMES = ("깨끗이 빼냄", "딸려 나옴·한둘 떨어짐", "무너짐", "못 빼냄", "손 자리 없음")


def show(o: argparse.Namespace) -> None:
    """당기는 법마다 후보 탑들이 낸 끝을 실물과 나란히. 후보는 앞의 밀기들이 실물에서 본 것과 닮은 만큼 무게를 달아 센다."""
    rows = [
        json.loads(line)
        for f in sorted(Path(o.folder).glob("chain-*.jsonl"))
        for line in f.read_text(encoding="utf-8").splitlines()
    ]
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["run"], r["world"], r["arm"], r["palm"], r["way"]), []).append(r)
    for (name, world, kind, palm, way), rs in groups.items():
        pushes = [n for what, n in RUNS[name] if what == "push"]
        pulls_ = [n for what, n in RUNS[name] if what == "pull"]
        w = np.array([weight(r) if len(r["stages"]) == len(pushes) else 0.0 for r in rs])
        fell = sum(any(st["fell"] for st in r["stages"]) for r in rs)
        print(
            f"\n=== {name}, 탑 {world}, 팔 {kind}, 손 {palm}, 길 {way}: 후보 탑 {len(rs)}개"
            f" | 밀다가 블록이 떨어진 후보 {fell}, 밀기가 실물과 크게 달라 그만둔 후보 {sum(len(r['stages']) < len(pushes) or r['stages'][-1]['unlike'] > CUT for r in rs) - fell}"
            f" | 남은 후보 {int((w > 0).sum())}, 무게 실린 수 {(w.sum() ** 2 / (w**2).sum()) if w.sum() > 0 else 0:.1f}"
        )
        if w.sum() <= 0:
            continue
        ways = sorted({k for r in rs for k in r["pulls"]}, key=list(WAYS).index)
        for k, stage in enumerate(pulls_):
            real = REAL[stage]
            print(
                f"  당기기 {stage} | 실물: {real['end']} | 들린 양 {real['lift_mm']} mm, 처음 따라온 몫 {real['follow']:.2f}"
            )
            for label in ways:
                got = [
                    (w[i], r["pulls"][label][k])
                    for i, r in enumerate(rs)
                    if w[i] > 0 and len(r["pulls"].get(label, [])) > k
                ]
                if not got:
                    print(f"    {label:8s}: 여기까지 온 후보가 없다")
                    continue
                ww = np.array([x for x, _ in got])
                gs = [g for _, g in got]
                share = {
                    o_: float(ww[[outcome(g) == o_ for g in gs]].sum() / ww.sum())
                    for o_ in OUTCOMES
                }
                ok = np.array(["lift_mm" in g and "follow" in g for g in gs])
                extra = ""
                if ww[ok].sum() > 0:
                    wk = ww[ok] / ww[ok].sum()
                    lift = np.array([g["lift_mm"] for g, f in zip(gs, ok, strict=True) if f])
                    fol = np.clip(
                        np.array([g["follow"] for g, f in zip(gs, ok, strict=True) if f]), -1.0, 2.0
                    )
                    side = np.array(
                        [g.get("beside_mm", 0.0) for g, f in zip(gs, ok, strict=True) if f]
                    )
                    extra = (
                        f" | 들린 양 {rl.quantile(lift, wk, 0.5):.2f} ({rl.quantile(lift, wk, 0.05):.2f} ~ {rl.quantile(lift, wk, 0.95):.2f})"
                        f", 처음 따라온 몫 {rl.quantile(fol, wk, 0.5):.2f} ({rl.quantile(fol, wk, 0.05):.2f} ~ {rl.quantile(fol, wk, 0.95):.2f})"
                        f", 옆 블록 끝 {rl.quantile(side, wk, 0.5):.1f} ({rl.quantile(side, wk, 0.05):.1f} ~ {rl.quantile(side, wk, 0.95):.1f}) mm"
                    )
                print(
                    f"    {label:8s} (온 후보 {len(gs)}, 무게 실린 수 {ww.sum() ** 2 / (ww**2).sum():.1f}): "
                    + ", ".join(f"{o_} {share[o_]:.0%}" for o_ in OUTCOMES if share[o_] > 0)
                    + extra
                )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run")
    r.add_argument("drive")
    r.add_argument("--runs", default="run1,run2")
    r.add_argument("--seeds", type=int, default=16)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--seed-list", default="", help="씨앗을 골라 돌린다 (쉼표로 여럿)")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--arm", default="side")
    r.add_argument("--worlds", default="flat")
    r.add_argument("--way", default="block", choices=["block", "seen", "servo"])
    r.add_argument("--palms", default="soft")
    r.add_argument(
        "--ways", default="real,level,straight", help="당기는 법 (WAYS의 이름, 쉼표로 여럿)"
    )
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("drive")
    s.add_argument("folder")
    o = a.parse_args()
    {"run": run, "show": show}[o.what](o)


if __name__ == "__main__":
    sys.exit(main())
