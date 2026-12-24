"""12-23 실물 밀기를 트윈에서 다시 한다: 밀대 밑동을 실물 팔이 실제로 간 길(100 Hz 관절 기록)로 보낸다.

rollout.py의 밀기는 밑동이 1 mm씩 곧게 간다. 실물 팔은 그렇게 가지 않는다 (`arm_steps.py`): 걸음이 0.4 ~ 1.6 mm로 흩어지고, 걸음
안에서 옆으로 0.9 mm, 위아래로 0.5 mm 오가고, 사진을 찍은 뒤에도 더 간다. 여기서는 그 길을 지어내지 않고 기록에서 그대로 가져온다.
탑은 실물 모양 블록(`tower_world.draw_real`)의 후보 탑이고, 밀 때마다의 탑 상태(앞서 밀려 나온 블록)는 replay.py의 것이다. 걸음마다
실물과 같은 때(명령 뒤 `PHOTO_S`)에 휨과 블록들이 간 양을 적어 실물의 걸음 기록과 나란히 놓는다.

모르는 값은 후보로 둔다 (확인 필요): 블록마다의 두께와 얇은 블록의 자리(탑 씨앗), 팔이 서보 센서 뒤에서 무른 정도(`ARMS`).

    python relive.py extract <판 폴더> <판 폴더> --out <길 파일>     # mcap을 읽는다 (뿌리 가상환경)
    python relive.py run <길 파일> --seeds 64 --jobs 8 --out <폴더>
    python relive.py show <길 파일> <폴더>
"""

import argparse
import ctypes
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import arm_steps as arm
import numpy as np
import replay as rp
import tower_world as tw
from tower_world import F, Slot

PHOTO_S = 1.4
"""휨 사진을 찍은 때를 기록에서 못 찾은 걸음에 쓰는 값: 명령 뒤 1.3 ~ 1.5초에 찍힌다 (`build/008/arm/report.md`의 2)"""
TOUCH_MM = 0.12
"""휨이 이만큼 넘으면 닿은 것이다 (belief.py와 같다)"""
IDLE_S = 0.25
"""밑동이 이만큼 가만히 있고 블록도 서 있으면, 다음에 움직일 때까지 물리를 건너뛴다"""
SLOW = 2e-4
"""서 있다고 보는 빠르기 [m/s, rad/s]"""
SETTLE_S = 0.4
COLLAPSE = 3
SIGMA_FLEX = 0.15
"""같은 탑을 같은 길로 밀어도 한 걸음의 휨이 이만큼은 다르다고 친다 [mm]: 읽기 잡음 0.02에, 휨을 읽은 때와 사진을 찍은 때가 달라
생기는 차(걸음 넷에 하나가 0.15 mm 넘게 더 간다, `build/008/arm/report.md`)와 미끄러졌다 붙었다 하는 흔들림을 더한 것이다 (확인 필요)"""
SEEN = (0, 2, 3, 5)
"""닿은 뒤 이만큼의 걸음을 보고 나머지를 미리 낸다"""
JUMP_MM = 2.0
FOLLOWS = {"move": 0.3, "beside": 0.2}
"""따라왔다고 치는 몫: 블록이 1 mm 갈 때 위층이 0.3 mm, 옆 블록이 0.2 mm 넘게 따라온다"""
KEEP = (
    "k",
    "sent_mm",
    "at_mm",
    "flex_mm",
    "block_mm",
    "above_mm",
    "beside_mm",
    "base_mm",
    "below_mm",
    "verdict",
)

ARMS: dict[str, tuple[float | None, float, float]] = {
    "rigid": (None, 3000.0, 0.4),
    "side": (None, 204.0, 0.4),
    "side-ring": (None, 204.0, 0.05),
    "soft": (1e3 / arm.PUSH_MM_PER_N, 204.0, 0.4),
    "soft-ring": (1e3 / arm.PUSH_MM_PER_N, 204.0, 0.05),
    "softer-ring": (1e3 / arm.PUSH_MM_PER_N, arm.SIDE_N_PER_M, 0.05),
}
"""팔과 도구의 후보: (팔이 미는 쪽으로 무른 정도 [N/m], 옆과 위 [N/m], 용수철들의 감쇠비). rigid는 지금까지 쓴 값, side는 손가락
끝에서 셈한 옆 무름, soft는 거기에 미는 쪽 무름(1 N에 1.7 mm)을 더한 것, softer는 옆 무름을 밀대 끝에서 셈한 값으로 바꾼 것이다.
ring은 덜 잦아드는 용수철(감쇠비 0.05)이다: 밑동이 튀듯 가면 블록이 용수철에 튕겨 더 나간다. 모두 실물로 재지 않았다 (확인 필요)"""

WORLDS: dict[str, tuple[tw.Spread, float, int]] = {
    "flat": (tw.Spread(yaw_all=True), 0.002, 2),
    "grip": (replace(tw.Spread(yaw_all=True), grip_block=(0.05, 0.25)), 0.002, 2),
    "ends": (replace(tw.Spread(yaw_all=True), ends_mm=(0.0, 0.08)), 0.002, 2),
    "ends-grip": (
        replace(tw.Spread(yaw_all=True), ends_mm=(0.0, 0.08), grip_block=(0.05, 0.25)),
        0.002,
        2,
    ),
    "ends-grip-deep": (
        replace(tw.Spread(yaw_all=True), ends_mm=(0.0, 0.08), grip_block=(0.05, 0.25)),
        0.002,
        99,
    ),
    "shape": (
        replace(
            tw.Spread(yaw_all=True),
            ends_mm=(0.0, 0.08),
            ends_bias_mm=(-0.10, 0.10),
            grip_block=(0.05, 0.25),
        ),
        0.002,
        2,
    ),
    "slope": (
        replace(tw.Spread(yaw_all=True), ends_mm=(0.0, 0.08), slope=True, grip_block=(0.05, 0.25)),
        0.002,
        2,
    ),
    "wedge": (
        replace(
            tw.Spread(yaw_all=True),
            ends_mm=(0.04, 0.12),
            slope=True,
            thick_scale=0.3,
            grip_block=(0.05, 0.25),
        ),
        0.002,
        2,
    ),
    "slope-deep": (
        replace(tw.Spread(yaw_all=True), ends_mm=(0.0, 0.08), slope=True, grip_block=(0.05, 0.25)),
        0.002,
        99,
    ),
}
"""탑 세계의 후보: (흩는 폭, 닿음의 시간 상수 [s]). 같은 씨앗이면 두께와 놓인 자리가 같은 탑이다.

- flat: 설계 모양 그대로에 마찰 하나.
- grip: 블록마다 윗면의 마찰이 다르다 (로그 표준편차를 탑마다 0.05 ~ 0.25에서 뽑는다. 실물에서 거꾸로 셈한 마찰 0.145, 0.181과 손
  시험 0.176 셋뿐이라 확인 필요).
- ends: 블록마다 양 끝의 윗면 높이가 가운데와 다르다 (표준편차를 탑마다 0 ~ 0.08 mm에서 뽑는다. 잰 적 없다: 확인 필요).
- shape: ends-grip에 더해, 모든 블록의 양 끝 윗면이 가운데보다 같은 쪽으로 높거나 낮다 (탑마다 −0.10 ~ +0.10 mm에서 뽑는다.
  음수면 가운데가 볼록하다. 잰 적 없다: 어느 쪽이 실물의 일(반대쪽 위 블록만 얹혀 나감)을 내는지 보려는 것이다).
- deep: 아래층을 묶어 두지 않는다. 셋째 값은 민 층 아래로 몇 층까지 풀어 두는가이고, 지금까지는 둘이었다. 12-23 실물 8층 밀기에서는
  두 층 아래(6층) 가운데 블록이 맨 아래층에 견주어 2 mm쯤 같이 갔다."""


# ---- 기록에서 길 뽑기 ----


def extract(o: argparse.Namespace) -> None:
    from mcap.reader import make_reader

    pushes: list[dict[str, Any]] = []
    for n, game in enumerate(map(Path, o.games), 1):
        t: list[float] = []
        q: list[list[float]] = []
        moves: list[tuple[float, bool, F]] = []
        with open(game / "bus/bus.mcap", "rb") as f:
            for _, ch, m in make_reader(f).iter_messages(
                topics=["robot/horibot/state", "robot/horibot/record"]
            ):
                d: dict[str, Any] = json.loads(m.data)
                if ch.topic.endswith("state"):
                    c = d["body"].get("controller")
                    if c:
                        t.append(d["t"] / 1e3)
                        q.append(c["q_deg"])
                    continue
                req, reply = d["body"].get("request"), d["body"].get("reply")
                if not isinstance(req, dict) or req.get("type") != "move" or reply["code"] != "ok":
                    continue
                way = np.array(reply["result"]["plan"]["waypoints_deg"][-1], float)
                moves.append(
                    (
                        d["body"]["reply_t"] / 1e3,
                        bool(req["body"]["motion"].get("guard")),
                        arm.tip_pose(way)[0],
                    )
                )
        times, Q = np.array(t), np.array(q, float)
        rows = [
            json.loads(s)
            for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        summary = json.loads((game / "tool/summary.json").read_text(encoding="utf-8"))
        shots = (
            np.array(
                sorted(
                    {int(f.name.split("_")[0]) for f in (game / "camera/wrist").glob("*_color.png")}
                )
            )
            / 1e3
        )
        tried = [a for a in summary["attempts"] if a["steps"]]
        starts = np.array([m[0] for m in moves])
        guarded = [m for m in moves if m[1]]
        first = [i for i, r in enumerate(rows) if r["k"] == 1] + [len(rows)]
        for (a, b), attempt in zip(itertools.pairwise(first), tried, strict=True):
            part, steps = rows[a:b], guarded[a:b]
            d3 = steps[-1][2] - steps[0][2]
            d3[2] = 0.0
            d3 /= np.linalg.norm(d3)
            up = np.array([0.0, 0.0, 1.0])
            axes = np.stack([d3, np.cross(up, d3), up])
            zero = steps[0][2] - d3 * part[0]["sent_mm"] * 1e-3
            later = starts[starts > steps[-1][0] + 0.01]
            end = min(float(later[0]) if len(later) else np.inf, steps[-1][0] + 3.4)
            i, k = np.searchsorted(times, [steps[0][0], end])
            path = np.array([axes @ (arm.tip_pose(Q[j])[0] - zero) for j in range(i, k)]) * 1e3
            ends = [m[0] for m in steps[1:]] + [end]
            taken = [
                shots[(shots > m[0] + 0.3) & (shots < e)] for m, e in zip(steps, ends, strict=True)
            ]
            pushes.append(
                {
                    "name": f"run{n}-{part[0]['layer']}",
                    "game": game.name,
                    "layer": part[0]["layer"],
                    "index": part[0]["index"],
                    "twist_deg": attempt["twist_deg"],
                    "off_mm": attempt["off_mm"],
                    "verdict": attempt["verdict"],
                    "t": (times[i:k] - steps[0][0]).round(3).tolist(),
                    "path_mm": path.round(4).tolist(),
                    "steps": [
                        {
                            "t0": round(m[0] - steps[0][0], 3),
                            "shot": round(
                                float(f.mean() if len(f) else m[0] + PHOTO_S) - steps[0][0], 3
                            ),
                            **{key: r[key] for key in KEEP},
                            "faces": r["faces"],
                        }
                        for m, r, f in zip(steps, part, taken, strict=True)
                    ],
                }
            )
            print(
                f"{pushes[-1]['name']}: 걸음 {len(part)}, 표본 {k - i}, {times[k - 1] - times[i]:.1f}초",
                flush=True,
            )
    Path(o.out).write_text(json.dumps({"pushes": pushes}, ensure_ascii=False), encoding="utf-8")


def load(path: str | Path) -> dict[str, dict[str, Any]]:
    return {p["name"]: p for p in json.loads(Path(path).read_text(encoding="utf-8"))["pushes"]}


def photos(real: dict[str, Any]) -> list[int]:
    """걸음마다 휨 사진을 찍은 때의 표본 번호."""
    ts = np.array(real["t"])
    return [int(min(np.searchsorted(ts, s["shot"]), len(ts) - 1)) for s in real["steps"]]


def lag(real: dict[str, Any]) -> F:
    """표본마다 팔이 서보 값보다 덜 나간 양 [mm]: 카메라가 본 아래층들이 팔 셈에 견주어 간 양(`base_mm`)이다.

    아래층은 가만히 있으니, 그것이 미는 쪽으로 가 보인 만큼 손(카메라)이 덜 나간 것이다. 걸음마다의 값은 ±0.5 mm쯤 튀어 이웃한 세
    걸음의 가운데 값을 쓰고, 걸음 사이는 곧게 잇는다. 탑의 아래쪽이 정말 밀려 간 것과는 가려지지 않는다: 어느 쪽이든 밀대와 아래층
    사이의 거리는 이 값만큼 줄어든다."""
    base = np.array([s["base_mm"] if s["base_mm"] is not None else np.nan for s in real["steps"]])
    base = np.where(np.isnan(base), np.nanmedian(base), base)
    wide = np.concatenate([base[:1], base, base[-1:]])
    smooth = np.median(np.stack([wide[:-2], wide[1:-1], wide[2:]]), axis=0)
    return np.interp(np.arange(len(real["t"])), photos(real), smooth)


def along_mm(real: dict[str, Any], seen: bool) -> F:
    """표본마다 밑동이 미는 쪽으로 간 자리 [mm]. seen이면 카메라가 본 것으로 고친 값이다."""
    return np.array(real["path_mm"])[:, 0] - (lag(real) if seen else 0.0)


def touch(real: dict[str, Any], seen: bool) -> float:
    """블록 끝면이 있던 자리 [mm, 길의 미는 쪽 좌표]: 처음 닿은 걸음의 밑동 자리 − 휨 − 그때까지 블록이 간 양."""
    along = along_mm(real, seen)[photos(real)]
    steps = real["steps"]
    k = next((i for i, s in enumerate(steps) if s["flex_mm"] >= TOUCH_MM), len(steps) - 1)
    before = [s["block_mm"] for s in steps[:k] if s["block_mm"] is not None]
    zero = float(np.median(before)) if before else 0.0
    gone = max(0.0, (steps[k]["block_mm"] or zero) - zero)
    return float(along[k] - max(0.0, steps[k]["flex_mm"]) - gone)


def ahead_mm(real: dict[str, Any], way: str) -> F:
    """표본마다 밑동이 블록 끝면의 처음 자리에서 나아간 양 [mm].

    way가 block이면 걸음마다 카메라가 본 것에 맞춘다: 닿아 있는 동안 밑동은 블록이 간 양 + 휨만큼 나아가 있다 (도구 끝이 끝면에 붙어
    있으므로). 팔 셈으로 낸 길(seen)은 끝에서 이것과 1 mm 넘게 어긋나는 판이 있고(run1 12층: 블록이 37.0 mm 갔는데 길은 38.4 mm),
    반쯤 나온 블록은 무게중심이 받침 끝(37.5 mm)에 걸쳐 있어 그 차가 넘어가고 안 넘어가고를 가른다. 걸음마다의 차는 ±0.2 mm씩 튀어
    이웃한 다섯 걸음의 가운데 값을 쓰고, 걸음 사이는 곧게 잇는다. 닿기 전에는 고치지 않는다."""
    base = along_mm(real, way != "servo") - touch(real, way != "servo")
    if way != "block":
        return base
    steps, marks = real["steps"], photos(real)
    k = next((i for i, s in enumerate(steps) if s["flex_mm"] >= TOUCH_MM), len(steps) - 1)
    before = [s["block_mm"] for s in steps[:k] if s["block_mm"] is not None]
    zero = float(np.median(before)) if before else 0.0
    idx = [i for i in range(k, len(steps)) if steps[i]["block_mm"] is not None]
    if len(idx) < 2:
        return base
    diff = np.array(
        [
            max(0.0, steps[i]["block_mm"] - zero) + max(0.0, steps[i]["flex_mm"]) - base[marks[i]]
            for i in idx
        ]
    )
    wide = np.concatenate([diff[:1], diff[:1], diff, diff[-1:], diff[-1:]])
    smooth = np.median(np.stack([wide[i : i + len(diff)] for i in range(5)]), axis=0)
    smooth[0] = 0.0
    return base + np.interp(np.arange(len(base)), [marks[i] for i in idx], smooth, left=0.0)


# ---- 다시 하기 ----

_BOOK: dict[str, dict[str, Any]] = {}


def _init(path: str) -> None:
    if sys.platform == "win32":
        # 낮은 우선순위: 다른 일(원격, 편집기)이 늘 먼저 CPU를 받는다
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
    _BOOK.update(load(path))


def relive_once(job: tuple[str, int, str, str, str]) -> dict[str, Any]:
    name, seed, kind, world, way = job
    began = time.perf_counter()
    t = tw.draw_real(np.random.default_rng(seed), WORLDS[world][0])
    rp.PUSHES[name].state(t)
    row, _ = push(t, rp.PUSHES[name].slot, _BOOK[name], kind, world, way)
    return {"name": name, "seed": seed, **row, "cpu_s": round(time.perf_counter() - began, 1)}


def push(
    t: tw.Tower, slot: Slot, real: dict[str, Any], kind: str, world: str, way: str
) -> tuple[dict[str, Any], tw.World]:
    """탑 t의 slot 블록을 실물 밀기 real의 길로 민다. 돌려주는 것은 걸음마다 적은 것과, 다 민 뒤의 물리다."""
    give_k, side_k, damping = ARMS[kind]
    _, contact_s, below = WORLDS[world]
    layer = slot[0]
    a = np.array([1.0, 0.0, 0.0]) if layer % 2 else np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, a)
    T = t.poses[slot]
    own = T[:3, 0] * np.sign(T[:3, 0] @ a)
    face = T[:3, 3] - own * tw.LENGTH / 2

    ts, path = np.array(real["t"]), np.array(real["path_mm"])
    face0 = touch(real, way != "servo")
    off = real["off_mm"] or (0.0, 0.0)
    ahead = ahead_mm(real, way)
    rel = np.column_stack(
        [ahead, off[0] + path[:, 1] - path[0, 1], off[1] + path[:, 2] - path[0, 2]]
    )
    axis = tw.rotz(np.radians(real["twist_deg"])) @ a
    spots = face + rel * 1e-3 @ np.stack([a, left, up]) - axis * tw.TIP

    w = tw.World(
        t,
        frozen=[s for s in t.poses if s[0] < layer - below],
        tool=tw.Tool(
            face=spots[0] + axis * tw.TIP,
            axis=axis,
            gap=0.0,
            side_k=side_k,
            give_k=give_k,
            damping=damping,
        ),
        contact_s=contact_s,
    )
    w.run(SETTLE_S)
    start = w.snapshot()
    weight = tw.MASS * tw.G * sum(1 for s in t.poses if s[0] > layer)
    share = w.load_on(slot) / weight
    watch = list(w.free)
    marks = photos(real)
    rows: list[dict[str, Any]] = []
    still, stepped, nxt, down = 0, 0.0, 0, 0
    for j in range(1, len(ts)):
        still = 0 if float(np.abs(spots[j] - spots[j - 1]).max()) > 1e-7 else still + 1
        dt = float(ts[j] - ts[j - 1])
        if still * 0.01 < IDLE_S or float(np.abs(w.data.qvel).max()) > SLOW:
            w.glide(spots[j], dt)
            stepped += dt
        while nxt < len(marks) and j >= marks[nxt]:
            now = w.snapshot()
            down = len(tw.fallen(start, now, slot))
            rows.append(
                {
                    "k": real["steps"][nxt]["k"],
                    "flex": round(w.flex * 1e3, 4),
                    "give": round(-w.bend("give") * 1e3, 4) if give_k is not None else 0.0,
                    "side": round(w.bend("side") * 1e3, 4),
                    "lift": round(w.bend("lift") * 1e3, 4),
                    "gone": [
                        [
                            round(float(v), 3)
                            for v in ((now[s][:3, 3] - start[s][:3, 3]) @ np.stack([a, left]).T)
                            * 1e3
                        ]
                        for s in watch
                    ],
                    "down": down,
                }
            )
            nxt += 1
        if down >= COLLAPSE:
            break
    end = w.at(slot)
    return {
        "tilt_deg": round(
            float(np.degrees(np.arccos(np.clip(end[:3, 2] @ start[slot][:3, 2], -1.0, 1.0)))), 2
        ),
        "sank_mm": round(float(start[slot][2, 3] - end[2, 3]) * 1e3, 2),
        "arm": kind,
        "world": world,
        "way": way,
        "grip_sigma": round(t.extra.get("grip_sigma", 0.0), 3),
        "ends_sigma_mm": round(t.extra.get("ends_sigma_mm", 0.0), 4),
        "ends_bias_mm": round(t.extra.get("ends_bias_mm", 0.0), 4),
        "ends_um": {
            tw.name(s): [round(v * 1e6) for v in e]
            for s, e in t.ends.items()
            if abs(s[0] - layer) <= 1
        },
        "top": {tw.name(s): round(v, 3) for s, v in t.top.items() if abs(s[0] - layer) <= 1},
        "share": round(float(share), 4),
        "face0": round(face0, 3),
        "thick_um": {
            tw.name(s): round(t.thick[s] * 1e6) for s in t.poses if abs(s[0] - layer) <= 1
        },
        "watch": [list(s) for s in watch],
        "rows": rows,
        "still": len(t.poses) - len(w.free),
        "sim_s": round(stepped, 2),
    }, w


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in rp.PUSHES if not o.only or n in o.only.split(",")]
    kinds = o.arms.split(",")
    jobs = [
        (n, s, k, v, o.way)
        for n in names
        for k in kinds
        for v in o.worlds.split(",")
        for s in range(o.first, o.first + o.seeds)
    ]
    began = time.perf_counter()
    with (
        ProcessPoolExecutor(o.jobs, initializer=_init, initargs=(o.drive,)) as pool,
        open(out / f"part-{o.first:05d}.jsonl", "a", encoding="utf-8") as f,
    ):
        for n, r in enumerate(pool.map(relive_once, jobs, chunksize=1), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} ({time.perf_counter() - began:.0f}초)", flush=True)


# ---- 실물과 나란히 놓기 ----


def upper(faces: dict[Slot, F], layer: int) -> tuple[F, F]:
    """민 층 위의 탑이 걸음마다 미는 쪽으로 간 양 [mm]과 위에서 보아 돈 각 [°, 크기].

    끝면이 카메라를 보는 층(민 층과 홀짝이 같은 층)만 쓴다: 긴 옆면만 보이는 층은 실물에서 몇 mm씩 틀리게 읽힌다 (갈래 007
    `tower_feel.SIDE_MOVED_MM`). 자리(−1, 0, +1)마다 층들의 가운데 값을 내고, 자리에 곧은 줄을 맞춰 가운데 자리의 값과 기울기를 낸다.
    실물과 트윈에 같이 쓴다."""
    keys = [s for s in faces if s[0] > layer and (s[0] - layer) % 2 == 0]
    if not keys:
        # 끝면이 보이는 위층이 없다 (맨 위에서 둘째 층을 밀 때): 바로 위층에서 카메라 쪽 블록 하나의 긴 옆면을 쓴다
        keys = [s for s in faces if s == (layer + 1, -1 if layer % 2 == 0 else 1)]
    n = len(next(iter(faces.values())))
    move, turn = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        spots = [
            (j, float(np.nanmedian(v)))
            for j in (-1, 0, 1)
            if not np.isnan(
                v := np.array([faces[s][k] for s in keys if s[1] == j] or [np.nan])
            ).all()
        ]
        if len(spots) >= 2:
            slope, mid = np.polyfit(
                [j * tw.WIDTH * 1e3 for j, _ in spots], [v for _, v in spots], 1
            )
            move[k], turn[k] = mid, abs(np.degrees(np.arctan(slope)))
        elif spots:
            move[k] = spots[0][1]
    return move, turn


def seen_faces(real: dict[str, Any]) -> dict[Slot, F]:
    """실물의 면마다 걸음마다 간 양 [mm]: 첫 걸음의 장에 견주고, 아래층들의 가운데 값을 뺀다. 안 읽힌 걸음은 nan이다."""
    steps, layer = real["steps"], real["layer"]
    first = steps[0]["faces"]
    out: dict[Slot, F] = {}
    for key in first:
        m, j = (int(v) for v in key.split("/"))
        out[(m, j)] = np.array(
            [s["faces"][key] - first[key] if key in s["faces"] else np.nan for s in steps]
        )
    low = np.array([v for (m, _), v in out.items() if m < layer])
    base = np.nanmedian(low, axis=0) if len(low) else np.zeros(len(steps))
    out = {s: v - base for s, v in out.items()}
    # 닿기도 전에 몇 mm 간 것으로 읽힌 면은 다른 모서리를 잡은 것이다 (run1-11의 13층 한 면이 둘째 장부터 −14 mm)
    touched = next((i for i, s in enumerate(steps) if s["flex_mm"] >= TOUCH_MM), len(steps))
    return {
        s: v
        for s, v in out.items()
        if touched < 3 or not np.nanmedian(np.abs(v[1:touched])) > JUMP_MM
    }


def series(r: dict[str, Any], slot: Slot) -> dict[str, F]:
    """한 판의 걸음마다: 휨, 민 블록·옆 블록·위층이 미는 쪽으로 간 양 [mm]. 실물처럼 아래층들의 가운데 값을 뺀다."""
    watch = [tuple(s) for s in r["watch"]]
    gone = np.array([[g[0] for g in row["gone"]] for row in r["rows"]])
    layer = slot[0]
    lower = [i for i, s in enumerate(watch) if s[0] < layer]
    frozen = r.get("still", 3 * max(0, layer - 3))
    base = np.median(np.column_stack([gone[:, lower], np.zeros((len(gone), frozen))]), axis=1)
    beside = [i for i, s in enumerate(watch) if s[0] == layer and s != slot]
    above = sorted({s[0] for s in watch if s[0] > layer})
    tops = [
        np.median(gone[:, [i for i, s in enumerate(watch) if s[0] == m]], axis=1) for m in above
    ]
    move, turn = upper(
        {(int(s[0]), int(s[1])): gone[:, i] - base for i, s in enumerate(watch)}, layer
    )
    return {
        "flex": np.array([row["flex"] for row in r["rows"]]),
        "block": gone[:, watch.index(slot)] - base,
        "beside": (gone[:, beside].max(axis=1) if beside else np.zeros(len(gone))) - base,
        "above": (np.max(tops, axis=0) if tops else np.zeros(len(gone))) - base,
        "base": base,
        "move": np.nan_to_num(move),
        "turn": np.nan_to_num(turn),
    }


def last(v: F) -> float:
    """읽힌 마지막 값."""
    ok = v[~np.isnan(v)]
    return float(ok[-1]) if len(ok) else float("nan")


def follow(other: F, block: F) -> float:
    """블록이 1 mm 갈 때 다른 블록이 따라온 양: 걸음 짝마다의 기울기의 가운데 값 (Theil–Sen). 몇 mm씩 튀는 값에 덜 흔들린다."""
    ok = ~(np.isnan(other) | np.isnan(block))
    x, y = block[ok], other[ok]
    i, j = np.triu_indices(len(x), 1)
    far = np.abs(x[j] - x[i]) > 1.0
    return float(np.median((y[j] - y[i])[far] / (x[j] - x[i])[far])) if far.any() else float("nan")


def wobble(flex: F) -> float:
    """닿은 뒤 걸음 사이에 휨이 오르내린 크기 [mm]: 이웃 걸음 차의 절댓값 평균."""
    return float(np.mean(np.abs(np.diff(flex)))) if len(flex) > 1 else float("nan")


def show(o: argparse.Namespace) -> None:
    book = load(o.drive)
    runs: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for f in sorted(Path(o.folder).glob("part-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            runs.setdefault(
                (r["name"], r["arm"], r.get("world", "flat"), r.get("way", "servo")), []
            ).append(r)
    for (name, kind, world, way), rs in runs.items():
        real, slot = book[name], rp.PUSHES[name].slot
        steps = real["steps"]
        along = along_mm(real, way == "seen")[photos(real)]
        first = next((i for i, s in enumerate(steps) if s["flex_mm"] >= TOUCH_MM), 0)
        full = [r for r in rs if len(r["rows"]) == len(steps)]
        print(
            f"\n=== {name} ({real['verdict']}) 팔 {kind}, 탑 {world}, 길 {way}: 후보 탑 {len(rs)}개 (끝까지 간 것 {len(full)}), 한 판 {np.median([r['cpu_s'] for r in rs]):.0f}초"
        )
        if not full:
            continue
        S = [series(r, slot) for r in full]
        if o.verbose:
            print(
                "   k  밑동 | 휨: 실물  후보 5/50/95 %      | 블록: 실물  후보 | 옆: 실물  후보 50/95 | 위: 실물  후보 50/95"
            )
            for i, s in enumerate(steps):
                fx = np.percentile([x["flex"][i] for x in S], [5, 50, 95])
                bl = np.median([x["block"][i] for x in S])
                be = np.percentile([x["beside"][i] for x in S], [50, 95])
                ab = np.percentile([x["above"][i] for x in S], [50, 95])
                mark = " " if fx[0] - 0.05 <= s["flex_mm"] <= fx[2] + 0.05 else "✗"
                print(
                    f"  {s['k']:2d} {along[i]:5.1f} | {s['flex_mm']:5.2f} {mark} {fx[0]:5.2f} {fx[1]:5.2f} {fx[2]:5.2f}"
                    f" | {s['block_mm'] or 0:6.2f} {bl:6.2f} | {s['beside_mm'] or 0:5.2f} {be[0]:5.2f} {be[1]:5.2f}"
                    f" | {s['above_mm'] or 0:5.2f} {ab[0]:5.2f} {ab[1]:5.2f}"
                )
        rf = np.array([s["flex_mm"] for s in steps])[first:]
        inside = np.mean(
            [
                np.percentile([x["flex"][i] for x in S], 5) - 0.05
                <= steps[i]["flex_mm"]
                <= np.percentile([x["flex"][i] for x in S], 95) + 0.05
                for i in range(first, len(steps))
            ]
        )
        for label, pick in (
            ("휨 평균", np.mean),
            ("휨 오르내림", wobble),
            ("휨 가장 큰 값", np.max),
        ):
            sim = [float(pick(x["flex"][first:])) for x in S]
            lo, mid, hi = np.percentile(sim, [5, 50, 95])
            print(
                f"  {label:10s} 실물 {float(pick(rf)):5.2f} | 후보 {mid:5.2f} ({lo:.2f} ~ {hi:.2f}) {'' if lo <= float(pick(rf)) <= hi else '✗'}"
            )
        for label, key in (("옆 블록 끝", "beside_mm"), ("민 블록 끝", "block_mm")):
            sim = [float(x[key.removesuffix("_mm")][-1]) for x in S]
            lo, mid, hi = np.percentile(sim, [5, 50, 95])
            v = float(steps[-1][key] or 0.0)
            print(
                f"  {label:10s} 실물 {v:5.2f} | 후보 {mid:5.2f} ({lo:.2f} ~ {hi:.2f}) {'' if lo - 0.5 <= v <= hi + 0.5 else '✗'}"
            )
        seen = {
            key: np.array([np.nan if s[key + "_mm"] is None else s[key + "_mm"] for s in steps])[
                first:
            ]
            for key in ("block", "beside")
        }
        move, turn = upper(seen_faces(real), slot[0])
        seen["move"] = move[first:]
        for label, key in (("위 탑이 따라온 몫", "move"), ("옆 블록이 따라온 몫", "beside")):
            sim = [follow(x[key][first:], x["block"][first:]) for x in S]
            lo, mid, hi = np.nanpercentile(sim, [5, 50, 95])
            v = follow(seen[key], seen["block"])
            print(
                f"  {label:10s} 실물 {v:5.2f} | 후보 {mid:5.2f} ({lo:.2f} ~ {hi:.2f}) {'' if lo - 0.1 <= v <= hi + 0.1 else '✗'}"
            )
        sim = [float(x["turn"][-1]) for x in S]
        lo, mid, hi = np.percentile(sim, [5, 50, 95])
        print(
            f"  {'위 탑이 돈 각':10s} 실물 {last(turn):5.2f} | 후보 {mid:5.2f} ({lo:.2f} ~ {hi:.2f}) {'' if lo - 0.5 <= last(turn) <= hi + 0.5 else '✗'}"
        )
        print(
            f"  닿은 뒤 걸음 {len(steps) - first}개 가운데 실물 휨이 후보 5 ~ 95 % 안: {inside:.0%} | 지는 몫 가운데 {np.median([r['share'] for r in full]):.2f}"
        )


def quantile(v: F, w: F, q: float) -> float:
    """가중치를 단 분위수."""
    order = np.argsort(v)
    return float(np.interp(q, np.cumsum(w[order]) - w[order] / 2, v[order]))


def predict(o: argparse.Namespace) -> None:
    """밀기마다: 닿은 뒤 처음 몇 걸음의 휨만 보고 후보 탑에 무게를 달아, 그 뒤에 일어날 일을 미리 내고 실물과 맞춰 본다.

    미리 내는 것은 셋이다: 위층이 따라오나, 옆 블록이 따라오나, 뒤 걸음들의 휨이 어느 범위인가. 실물의 뒤 걸음은 무게를 다는 데 쓰지
    않는다. 판 전에 이 코드를 묶어 두고(커밋) 판 뒤의 기록에 돌리면, 예측을 먼저 적고 채점한 것과 같다."""
    book = load(o.drive)
    runs: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for f in sorted(Path(o.folder).glob("part-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            runs.setdefault(
                (r["name"], r["arm"], r.get("world", "flat"), r.get("way", "servo")), []
            ).append(r)
    score: dict[tuple[str, str, str, int], list[tuple[float, float]]] = {}
    cover: dict[tuple[str, str, str, int], list[tuple[bool, float]]] = {}
    for (name, kind, world, way), rs in runs.items():
        real, slot = book[name], rp.PUSHES[name].slot
        steps = real["steps"]
        first = next((i for i, s in enumerate(steps) if s["flex_mm"] >= TOUCH_MM), 0)
        full = [r for r in rs if len(r["rows"]) == len(steps)]
        if len(full) < 8:
            continue
        S = [series(r, slot) for r in full]
        flex = np.array([x["flex"] for x in S])
        seen = np.array([s["flex_mm"] for s in steps])
        got = {
            key: np.array([np.nan if s[key + "_mm"] is None else s[key + "_mm"] for s in steps])[
                first:
            ]
            for key in ("block", "beside")
        }
        got["move"] = upper(seen_faces(real), slot[0])[0][first:]
        truth = {key: follow(got[key], got["block"]) for key in FOLLOWS}
        sims = {
            key: np.nan_to_num(np.array([follow(x[key][first:], x["block"][first:]) for x in S]))
            for key in FOLLOWS
        }
        print(
            f"\n=== {name} ({real['verdict']}) 팔 {kind}, 탑 {world}, 길 {way}: 후보 {len(full)}개 | 실물: 위 탑이 따라온 몫 {truth['move']:.2f}, 옆 블록 {truth['beside']:.2f}"
        )
        for n in SEEN:
            use = np.arange(first, min(first + n, len(steps)))
            w = np.exp(-0.5 * ((flex[:, use] - seen[use]) ** 2).sum(1) / SIGMA_FLEX**2)
            w = w / w.sum() if w.sum() > 0 else np.full(len(full), 1.0 / len(full))
            rest = np.arange(first + n, len(steps))
            inside = [
                quantile(flex[:, i], w, 0.05) - 0.05
                <= seen[i]
                <= quantile(flex[:, i], w, 0.95) + 0.05
                for i in rest
            ]
            width = [quantile(flex[:, i], w, 0.95) - quantile(flex[:, i], w, 0.05) for i in rest]
            says = {key: float(w[sims[key] > cut].sum()) for key, cut in FOLLOWS.items()}
            for key, cut in FOLLOWS.items():
                if not np.isnan(truth[key]):
                    score.setdefault((kind, world, way, n), []).append(
                        (says[key], float(truth[key] > cut))
                    )
            cover.setdefault((kind, world, way, n), []).extend(zip(inside, width, strict=True))
            extra = "".join(
                f", {label} {float((w * np.array([r[key] for r in full])).sum()):.3f}"
                for label, key in (
                    ("끝 높이 흩어짐", "ends_sigma_mm"),
                    ("면 마찰 흩어짐", "grip_sigma"),
                )
                if any(r.get(key) for r in full)
            )
            print(
                f"  {n}걸음 보고: 위 탑이 따라온다 {says['move']:4.0%}, 옆 블록이 따라온다 {says['beside']:4.0%}"
                f" | 뒤 걸음 {len(rest)}개의 휨이 미리 낸 범위 안 {np.mean(inside) if inside else float('nan'):4.0%}"
                f" (범위 폭 {np.mean(width) if width else float('nan'):.2f} mm) | 무게가 실린 후보 {1 / (w**2).sum():.1f}개{extra}"
            )
    print("\n=== 모두 모아서 (Brier는 0이 가장 좋고, 늘 50 %라고 하면 0.25다)")
    for key in sorted(score):
        pairs = np.array(score[key])
        c = np.array(cover[key], float)
        print(
            f"  팔 {key[0]}, 탑 {key[1]}, 길 {key[2]}, {key[3]}걸음 보고: 따라온다 예측 {len(pairs)}개의 Brier {np.mean((pairs[:, 0] - pairs[:, 1]) ** 2):.3f}"
            f" | 뒤 걸음 {len(c)}개의 휨이 범위 안 {c[:, 0].mean():.0%} (폭 {c[:, 1].mean():.2f} mm)"
        )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    e = sub.add_parser("extract")
    e.add_argument("games", nargs="+")
    e.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("drive")
    r.add_argument("--seeds", type=int, default=16)
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--only", default="")
    r.add_argument("--arms", default="side")
    r.add_argument("--worlds", default="flat")
    r.add_argument(
        "--way",
        default="seen",
        choices=["block", "seen", "servo"],
        help="밑동의 길: 카메라가 본 것으로 고친 것, 서보 값 그대로",
    )
    r.add_argument("--out", required=True)
    s = sub.add_parser("show")
    s.add_argument("drive")
    s.add_argument("folder")
    s.add_argument("--verbose", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("drive")
    p.add_argument("folder")
    o = a.parse_args()
    {"extract": extract, "run": run, "show": show, "predict": predict}[o.what](o)


if __name__ == "__main__":
    sys.exit(main())
