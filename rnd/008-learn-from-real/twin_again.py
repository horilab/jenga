"""실물 판의 시도를 트윈에서 같은 명령으로 다시 한다 (갈래 008, 마일스톤 M2의 첫 토막).

실물 판이 걸음마다 로봇에 시킨 것을 시도 기록(`episode.py`)에서 꺼내, 후보 탑 여럿에서 그 판의 차례대로 그대로 한다: 톡과 밀기는 보낸 길이와 밑동이
실제로 간 자리, 당기기는 당긴 길이·도로 넣기·낮추기다. 손짓을 고르는 쪽이 없다. 트윈의 판 고리(`extract.play`)에서 고르는 자리에 실물의 명령을 넣은
것이다. 당기기의 걸음마다 실물이 읽은 값(위층과 아래층이 따라온 양, 손이 간 양과 올라간 양)과 후보 탑들이 낸 값을 같은 것끼리 나란히 적는다.

- 후보 탑은 연습의 것과 같다: 실물 블록의 모양·무게·잰 마찰로 쌓은 탑(`tower_world.draw_real`)을 탑 세계 여섯(`extract.WORLD_MIX`)에서 씨앗마다
  뽑는다. 실물의 결과를 보고 고르거나 맞추지 않는다.
- 실물에서 잰 것으로 정하는 숨은 값은 둘뿐이다: 도구가 블록에 닿은 자리(`touch_mm`)와 손가락을 다 오므린 폭. 나머지(손 높이, 무는 자리, 팔의 무름,
  블록마다의 두께)는 후보마다 뽑는다.
- 실물이 읽은 값은 견주는 데만 쓴다. 후보 탑이 낸 값은 둘을 적는다: 참값(블록마다 그 걸음에 간 양)과, 실물처럼 읽은 값(읽힌 면만, 읽기의 잡음과
  손이 셈한 만큼 못 간 양이 섞인다. `extract.Around`).

- 손짓의 차례와 때는 실물 프로그램(갈래 007 `tower_grip.pull_out`)과 같다: 낮추는 걸음에는 그 자리에서 손을 낮추라고 시키고, 멀리 물러난
  걸음에는 면을 읽지 않는다.

아직 못 하는 것: 앞 판에서 밀어 둔 블록의 당기기, 한 판의 둘째 당기기(앞 당기기가 탑을 바꾼다), 손을 돌리거나 흔드는 손짓.

    python twin_again.py run <시도 기록 폴더> <판> --pull <당기기 시도의 이름> --seeds 16 --jobs 8 --out <폴더> [--sink back|stay]
    python twin_again.py show <폴더>
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import episode as ep
import extract as ex
import numpy as np
import pull_cells as pc
import relive as rl
import tower_world as tw

FACES = pc.FACES
GAP_MM = (0.5, 8.0)
"""도구가 떠나는 자리에서 블록의 끝면까지: 실물에서 잰 닿은 자리로 정하되 이 안에 둔다"""
SAID = ("upper_mm", "lower_mm", "most_mm", "rise_mm")
"""실물과 나란히 놓는 칸 (`episode.READS`의 이름)"""


@dataclass(frozen=True)
class Order:
    """실물 걸음 하나가 로봇에 시킨 것."""

    what: str
    """push(밀기), pull(당기기), back(도로 넣기), lower(제자리에서 손 낮추기)"""
    mm: float
    """밀거나 당긴 길이 (도로 넣기는 음수), 낮춘 양"""
    went: float | None = None
    """밀기: 밑동이 실제로 간 자리 (믿는 끝면에서, 실물 팔이 읽은 것)"""
    k: int = 0
    """실물 걸음의 번호"""
    up: float | None = None
    """당기기와 낮추기: 그 걸음에 손이 탑에 견줘 올라간 양 (실물이 장에서 읽은 것. 아래층이 안 읽힌 걸음과 멀리 물러난 걸음은 없다)"""


def orders(e: ep.Episode) -> list[Order]:
    """시도 하나의 걸음들이 시킨 것. 떠나는 자리(밀기의 영점)와 물기는 명령이 아니다."""
    out: list[Order] = []
    low = 0.0
    for s in e.steps:
        d = s.did
        if d.action == "push":
            if d.step_mm is not None:
                out.append(Order("push", float(d.step_mm), d.went_mm, s.k))
        elif d.action in ("pull", "back", "lower"):
            read = d.action != "back" and s.read.get("lower_mm") is not None
            up = s.read.get("raised_mm") if read else None
            mm = (
                round(float(d.low_mm or 0.0) - low, 3)
                if d.action == "lower"
                else float(d.step_mm or 0.0)
            )
            out.append(Order(d.action, mm, None, s.k, up))
        elif d.action != "grip":
            raise ValueError(f"{e.id} 걸음 {s.k}: 트윈에서 다시 할 줄 모르는 손짓이다 ({d.action})")
        low = float(d.low_mm) if d.low_mm is not None else low
    return out


SINKS = ("back", "stay")
"""실물에서 잰 손의 위아래 길을 후보 탑의 손에 그대로 줄 때, 실물이 재지 않은 걸음(도로 넣기)을 어떻게 두나: back은 그 묶음에서 내려간 만큼
도로 올라온다, stay는 내려간 채로 있다 (실물 프로그램이 셈한 `rise`와 같다)"""


def heights(todo: Sequence[Order], sink: str) -> list[float]:
    """당기기 명령마다, 그 걸음 뒤에 손이 문 자리보다 올라가 있는 양 [mm]: 실물이 걸음마다 읽은 양을 더한 것 (`SINKS`)."""
    out, high, cycle = [], 0.0, 0.0
    for o in todo:
        if o.what == "pull":
            high += o.up or 0.0
            cycle += o.up or 0.0
        elif o.what == "lower":
            high += o.up or 0.0
        elif o.what == "back":
            high -= cycle if sink == "back" else 0.0
            cycle = 0.0
        out.append(round(high, 3))
    return out


def name_of(e: ep.Episode) -> str:
    return e.id.split("#")[-1]


def planned(episodes: Sequence[ep.Episode], pull: str) -> list[tuple[str, ep.Episode, list[Order]]]:
    """그 당기기까지 판의 차례대로 다시 할 것: (시도의 이름, 시도, 시킨 것들). 걸음이 없던 시도(길이 막혔다)는 뺀다."""
    plan: list[tuple[str, ep.Episode, list[Order]]] = []
    for e in episodes:
        name = name_of(e)
        if name == pull:
            slot = (e.layer, e.index)
            if not any(p.kind == "push" and (p.layer, p.index) == slot for _, p, _ in plan):
                raise ValueError(
                    f"{pull}: 이 판에 그 블록을 밀어 둔 시도가 없다 (앞 판에서 민 블록은 아직 다시 하지 못한다)"
                )
            return [*plan, (name, e, orders(e))]
        if e.kind in ("pull", "place"):
            raise ValueError(
                f"{pull} 앞에 {name}이 있다: 탑을 바꾼 당기기·놓기 뒤의 시도는 아직 다시 하지 못한다"
            )
        if e.kind in ("tap", "push") and (todo := orders(e)):
            plan.append((name, e, todo))
    raise ValueError(f"{pull}: 이 판에 그런 시도가 없다")


def summed(faces: Mapping[str, float]) -> dict[str, float | None]:
    """읽힌 면들을 실물 판 프로그램이 적는 칸으로 (갈래 007 `tower_grip.Step`): 위층은 가운데 값이고 둘뿐이면 덜 온 쪽, 아래층은 가운데 값,
    위층에서 가장 많이 온 블록, 읽힌 위층 면의 수."""
    above = sorted(v for n, v in faces.items() if n[0] == "+")
    below = [v for n, v in faces.items() if n[0] == "-"]
    return {
        "upper_mm": round(above[(len(above) - 1) // 2], 3) if above else None,
        "lower_mm": round(float(np.median(below)), 3) if below else None,
        "most_mm": round(max(above, default=0.0), 3),
        "seen": float(len(above)),
    }


def ready() -> ex.Traces:
    """이 프로세스의 빼기 환경을 실물 판처럼 둔다: 물기 전에 옆에서 보지 않고, 당기기는 실물의 눈으로 읽는다."""
    ex._LOOK[0], ex._EYES[0], ex._ENDS[0], ex._BLIND_NOW[0] = False, "real", False, False
    if not ex._TRACES:
        ex._TRACES.append(ex.Traces.load())
    return ex._TRACES[0]


def push(at: ex.Attempt, o: Order) -> None:
    """밀기 한 걸음. 보낸 길이는 실물과 같고, 밑동이 간 자리는 실물 팔이 읽은 것이다 (없으면 트윈의 팔 틀림). 옆과 위로 흐른 양은 실물에 없어
    트윈의 것을 쓴다."""
    at.sent += o.mm
    at.pushes += 1
    err, side, up = at.arm.push(at.pushes)
    at.went = at.sent + err if o.went is None else o.went + ex.START_MM
    left = np.cross(at.up, at.axis)
    at.w.move_base(at.home + (at.axis * at.went + left * side + at.up * up) * 1e-3, ex.PUSH_SPEED)
    at._settle()
    at.k = 0  # 걸음 수의 끝(`MOST_DECISIONS`)은 고르는 쪽을 막는 것이다: 실물이 한 만큼은 다 한다
    at.after(ex.PUSH1 if o.mm <= 1.0 else ex.PUSH4)


def told(at: ex.Attempt, around: ex.Around, o: Order, ends0: float) -> dict[str, Any]:
    """당기기 한 걸음 뒤에 그 후보 탑에서 일어난 일."""
    a, b = at.poses[-2], at.poses[-1]
    col = ex.COLS.index

    def gone(layer: int) -> list[float]:
        return [
            float((b[i, :3] - a[i, :3]) @ at.out) * 1e3
            for i, s in enumerate(ex.ORDER)
            if s[0] == layer and a[i, 3:].any() and b[i, 3:].any()
        ]

    above, below = gone(at.layer + 1), gone(at.layer - 1)
    faces = around.faces(at) if abs(o.mm) <= ex.CLEAR_RUN_MM or o.what == "lower" else {}
    return {
        "k": o.k,
        "what": o.what,
        "mm": o.mm,
        "sent_mm": round(at.sent, 3),
        "low_mm": round(-at.nudge, 3),
        "block_mm": round(at.rows[-1][col("block")] - at.rows[-2][col("block")], 3),
        "hand_mm": round(float((at.hands[-1][:3] - at.hands[-2][:3]) @ at.out) * 1e3, 3),
        "slip_mm": round(at.value("slip"), 3),
        "upper_true_mm": round(float(np.median(above)), 3) if above else None,
        "most_true_mm": round(max(above, default=0.0), 3),
        "lower_true_mm": round(float(np.median(below)), 3) if below else None,
        "rise_mm": round((at._ends() - ends0) * 1e3, 3),
        "raised_mm": round(float(at.hands[-1][2] - at.hands[-2][2]) * 1e3, 3),
        "tilt_deg": round(at.pitch, 3),
        "down": int(at.value("down")),
        "faces": {n: round(v, 3) for n, v in faces.items()},
        **summed(faces),
    }


def again(
    episodes: Sequence[ep.Episode], pull: str, seed: int, keep: Path | None = None, sink: str = ""
) -> dict[str, Any]:
    """후보 탑 하나(씨앗)에서 그 당기기까지를 실물의 명령대로 다시 한다. keep을 주면 당기기 동안의 블록·손 자세를 거기에 적는다 (다시 보기용).
    sink(`SINKS`)를 주면 당기는 동안 손의 위아래 길을 실물에서 잰 것으로 준다: 트윈 팔이 당기며 뜨는 양과 시킨 낮춤 대신이다."""
    plan = planned(episodes, pull)
    traces = ready()
    rng = np.random.default_rng([seed, 8])
    names, shares = zip(*ex.WORLD_MIX, strict=True)
    world = str(rng.choice(names, p=np.asarray(shares) / sum(shares)))
    t = tw.draw_real(np.random.default_rng(seed), rl.WORLDS[world][0])
    foot = np.mean([T[:2, 3] for s, T in t.poses.items() if s[0] == 1], axis=0)
    off = np.random.default_rng([seed, 10]).normal(0.0, ex.AXIS_OFF_MM * 1e-3, 2)
    axis = (float(foot[0] + off[0]), float(foot[1] + off[1]))
    target = plan[-1][1]
    slot = (target.layer, target.index)
    last = max(i for i, (_, e, _) in enumerate(plan[:-1]) if (e.layer, e.index) == slot)
    out: dict[str, Any] = {"seed": seed, "world": world, "before": [], "steps": [], "end": ""}
    held: ex.Attempt | None = None
    for i, (name, e, todo) in enumerate(plan[:-1]):
        spot = (e.layer, e.index)
        if spot not in t.poses:
            out["before"].append({"name": name, "end": "gone"})
            continue
        touch = e.measured.get("touch_mm")
        known = {} if touch is None else {"gap_mm": float(np.clip(ex.START_MM + touch, *GAP_MM))}
        at = ex.Attempt(t, spot, float(e.sign or 1), rng, world, traces, axis, known=known)
        for o in todo:
            if at.done:
                break
            push(at, o)
        if not at.done:
            if i == last:
                at.park()
                held = at
            else:
                at.step(ex.LEAVE)
        out["before"].append(
            {
                "name": name,
                "end": "parked" if at is held else at.result,
                "block_mm": round(at.value("block"), 2),
                "above_mm": round(at.value("above"), 2),
                "flex_mm": round(at.value("flex"), 3),
            }
        )
        if at.done and at.result in ("fell", "broken", "dropped"):
            return out | {"end": f"{at.result} before"}  # 당기기 전에 그 후보 탑이 무너졌다
    if held is None:
        return out | {"end": "not pushed"}
    at = held
    at.resume()
    if at.value("block") < ex.GRIP_FROM_MM:
        return out | {"end": "not out"}  # 그 후보 탑에서는 블록이 물 만큼 나오지 않았다
    width = target.steps[0].did.width_mm if target.steps else None
    if width is not None:
        at.hidden["width_mm"] = float(width)
    at.look_first = False
    at.k = 0
    at.step(ex.GRIP)
    out["grip"] = {
        "width_mm": round(at.value("width"), 2),
        "rise_mm": round(at.at_grip.get("lift", 0.0), 3),
        "tilt_deg": round(at.pitch, 3) if not at.done else None,
        "block_mm": round(at.at_grip.get("block", 0.0), 2),
        "high_mm": round(at.hidden["high_mm"], 2),
        "palm": round(at.hidden["palm"], 2),
    }
    if at.done:
        return out | {"end": at.result}  # 손이 들어갈 자리가 없었다
    around = ex.Around(at.rng.spawn(1)[0])
    ends0 = at._ends() - at.at_grip.get("lift", 0.0) * 1e-3
    todo = plan[-1][2]
    high = heights(todo, sink) if sink else None
    for i, o in enumerate(todo):
        # 낮추는 걸음: 실물 프로그램은 낮춘 높이로 그 자리에 가라고 바로 시킨다 (`tower_grip.pull_out`의 `go(at)`)
        ahead = 0.0 if o.what == "lower" else o.mm
        if high is None:
            at._pull(ahead, -o.mm if o.what == "lower" else 0.0)
        else:
            at.nudge = high[i] - at.arm.pull(at.sent + ahead)[1]
            at._pull(ahead, 0.0)
        at.k = 0
        at.after(ex.PULL_DOWN if o.what == "lower" else ex.PULL)
        out["steps"].append(told(at, around, o, ends0))
        if at.done:
            break
    out["end"] = at.result if at.done else "held"
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        got = at.pack()
        np.savez_compressed(
            keep / f"seed-{seed}.npz",
            rows=got["rows"],
            poses=got["poses"],
            hands=got["hands"],
            cols=json.dumps(ex.COLS),
            meta=json.dumps(got["meta"], ensure_ascii=False),
        )
    return out


# ---- 판 하나의 당기기를 후보 탑 여럿에서 ----


def real_of(e: ep.Episode) -> list[dict[str, Any]]:
    """실물 당기기의 걸음마다 시킨 것과 읽은 것."""
    return [
        {
            "k": s.k,
            "what": s.did.action,
            "sent_mm": s.did.sent_mm,
            "step_mm": s.did.step_mm,
            "low_mm": s.did.low_mm,
            "width_mm": s.did.width_mm,
            **{n: s.read.get(n) for n in ("run_mm", *SAID, "seen", "raised_mm")},
        }
        for s in e.steps
    ]


def go(job: tuple[str, str, str, int, str, str]) -> dict[str, Any]:
    data, run_name, pull, seed, keep, sink = job
    began = time.perf_counter()
    episodes = list(ep.read_episodes(Path(data) / "real" / run_name))
    got = again(episodes, pull, seed, Path(keep) if keep else None, sink)
    return got | {"cpu_s": round(time.perf_counter() - began, 1)}


def run(o: argparse.Namespace) -> None:
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = list(ep.read_episodes(Path(o.data) / "real" / o.run))
    plan = planned(episodes, o.pull)  # 못 하는 손짓이 있으면 일꾼을 띄우기 전에 선다
    target = plan[-1][1]
    note = {
        "run": o.run,
        "pull": o.pull,
        "layer": target.layer,
        "index": target.index,
        "real_end": target.end,
        "sink": o.sink,
        "real": real_of(target),
        "before": [
            {"name": name, "kind": e.kind, "layer": e.layer, "index": e.index, "orders": len(todo)}
            | {n: e.measured.get(n) for n in ("touch_mm", "block_mm", "above_mm")}
            for name, e, todo in plan[:-1]
        ],
    }
    (out / "real.json").write_text(json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8")
    done = {json.loads(line)["seed"] for line in lines_of(out / "twin.jsonl")}
    jobs = [
        (o.data, o.run, o.pull, seed, str(out / "twin"), o.sink)
        for seed in range(o.first, o.first + o.seeds)
        if seed not in done
    ]
    began = time.time()
    with (
        ProcessPoolExecutor(
            max_workers=o.jobs, initializer=ex._init, initargs=(False, "real")
        ) as pool,
        (out / "twin.jsonl").open("a", encoding="utf-8") as f,
    ):
        for got in pool.map(go, jobs):
            f.write(json.dumps(got, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"씨앗 {got['seed']} ({got['world']}): 끝 {got['end']}, 걸음 {len(got['steps'])},"
                f" {got['cpu_s']:.0f} s",
                flush=True,
            )
    print(f"후보 탑 {len(jobs)}개, {time.time() - began:.0f} s")
    print("\n".join(shown(out)))


def lines_of(file: Path) -> list[str]:
    if not file.exists():
        return []
    return [line for line in file.read_text(encoding="utf-8").splitlines() if line.endswith("}")]


def band(values: Sequence[float | None]) -> str:
    """후보 탑들이 낸 값의 띠: 가운데 값 [가장 작은 것 ~ 가장 큰 것]."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return "-"
    return f"{np.median(v):+.1f} [{min(v):+.1f} ~ {max(v):+.1f}]"


def where(real: float | None, values: Sequence[float | None]) -> str:
    """실물 값이 후보 탑들의 띠 어디에 있나: 띠 안, 띠 위, 띠 아래."""
    v = [float(x) for x in values if x is not None]
    if real is None or not v:
        return ""
    return "띠 안" if min(v) <= real <= max(v) else ("띠 위" if real > max(v) else "띠 아래")


TABLES = (
    (
        "lead",
        "위층이 아래층보다 더 따라온 양",
        "두 층이 다 읽힌 걸음만. 손이 셈한 만큼 못 간 양은 두 층에 똑같이 나와 여기서는 빠진다",
    ),
    (
        "travel",
        "손이 탑에 견줘 실제로 간 양",
        "팔이 갔다고 한 길이에서 아래층이 따라온 것처럼 읽힌 양을 뺀 것. 후보 탑의 참값은 손이 간 길이다",
    ),
    (
        "raised",
        "그 걸음에 손이 탑에 견줘 올라간 양",
        "당긴 걸음과 낮춘 걸음. 실물은 장에서 읽은 값이고, 후보 탑은 손의 높이가 바뀐 양(참값)이다",
    ),
    ("upper", "위층이 따라온 양", "읽은 그대로: 손이 덜 간 양이 섞여 있다"),
    ("lower", "아래층이 따라온 양", "읽은 그대로: 아래층이 안 움직였으면 손이 덜 간 양이다"),
    ("most", "위층에서 가장 많이 온 블록", "읽은 그대로"),
)
"""걸음마다 견주는 칸: 이름, 제목, 재는 법"""


def less(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def real_said(r: Mapping[str, Any]) -> dict[str, float | None]:
    """실물의 한 걸음에서 견줄 값들. 멀리 물러난 걸음은 면을 읽지 않아 아무것도 없다."""
    pulled = r["what"] == "pull"
    return {
        "lead": less(r.get("upper_mm"), r.get("lower_mm")),
        "travel": less(r.get("run_mm"), r.get("lower_mm")) if pulled else None,
        "raised": r.get("raised_mm")
        if r["what"] != "back" and r.get("lower_mm") is not None
        else None,
        "upper": r.get("upper_mm"),
        "lower": r.get("lower_mm"),
        "most": r.get("most_mm") if r.get("seen") else None,
    }


def twin_said(s: Mapping[str, Any]) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """후보 탑의 한 걸음에서 견줄 값들: 실물처럼 읽은 것과 참값."""
    pulled = s["what"] == "pull"
    read = {
        "lead": less(s.get("upper_mm"), s.get("lower_mm")),
        "travel": less(s["mm"], s.get("lower_mm")) if pulled else None,
        "raised": None,
        "upper": s.get("upper_mm"),
        "lower": s.get("lower_mm"),
        "most": s.get("most_mm") if s.get("seen") else None,
    }
    true = {
        "lead": less(s.get("upper_true_mm"), s.get("lower_true_mm")),
        "travel": s.get("hand_mm") if pulled else None,
        "raised": s.get("raised_mm") if s["what"] != "back" else None,
        "upper": s.get("upper_true_mm"),
        "lower": s.get("lower_true_mm"),
        "most": s.get("most_true_mm"),
    }
    return read, true


def mm(x: float | None) -> str:
    return "-" if x is None else f"{x:+.1f}"


def shown(folder: Path) -> list[str]:
    """실물 당기기의 걸음마다, 실물이 읽은 값과 후보 탑들이 낸 값을 같은 것끼리 나란히."""
    note = json.loads((folder / "real.json").read_text(encoding="utf-8"))
    twins = sorted(
        (json.loads(line) for line in lines_of(folder / "twin.jsonl")), key=lambda t: t["seed"]
    )
    ends = Counter(t["end"] for t in twins)
    lines = [
        f"## {note['run']} {note['pull']}: 실물의 명령을 후보 탑 {len(twins)}개에서 다시 한 것",
        "",
        f"- 실물의 끝: {note['real_end']}. 후보 탑의 끝: "
        + ", ".join(f"{k} {n}" for k, n in ends.most_common()),
    ]
    if note.get("sink"):
        how = (
            "그 묶음에서 내려간 만큼 도로 올라온다"
            if note["sink"] == "back"
            else "내려간 채로 있다"
        )
        lines.append(
            "- 당기는 동안 손의 위아래 길은 실물에서 잰 것을 후보 탑의 손(밑동)에 그대로 주었다. 실물이 재지 않은 도로 넣는 걸음은"
            f" {how}고 두었다 (`--sink {note['sink']}`)"
        )
    for b in note["before"]:
        if (b["layer"], b["index"]) != (note["layer"], note["index"]):
            continue
        lines.append(
            f"- 그 블록의 {'톡' if b['kind'] == 'tap' else '밀기'} {b['name']}: 실물은 블록"
            f" {mm(b.get('block_mm'))} mm에 위층 {mm(b.get('above_mm'))} mm"
        )
        for end, n in ends.most_common():
            got = [
                a for t in twins if t["end"] == end for a in t["before"] if a["name"] == b["name"]
            ]
            lines.append(
                f"  - 끝이 {end}인 후보 탑 {n}개: 블록 {band([a.get('block_mm') for a in got])} mm,"
                f" 위층 {band([a.get('above_mm') for a in got])} mm (참값)"
            )
    grips = [t["grip"] for t in twins if t.get("grip") and t["steps"]]  # 물지 못한 후보 탑은 뺀다
    closed = [r.get("width_mm") for r in note["real"] if r["what"] == "grip"]
    if grips and closed and closed[0] is not None:
        lines.append(
            f"- 문 폭: 실물은 {closed[0]:.1f} mm에서 섰다. 후보 탑은 그 폭까지 오므리라고 시켰고 손가락이"
            f" {band([g.get('width_mm') for g in grips])} mm에서 섰다"
        )
    real = [(r, real_said(r)) for r in note["real"] if r["what"] != "grip"]

    def did(r: Mapping[str, Any]) -> str:
        return (
            f"낮춤 (모두 {r['low_mm']} mm)"
            if r["what"] == "lower"
            else f"{r['what']} {r['step_mm']:+g} mm"
        )

    for key, title, how in TABLES:
        rows = []
        for r, said in real:
            if said[key] is None:
                continue
            steps = [twin_said(s) for t in twins for s in t["steps"] if s["k"] == r["k"]]
            read, true = [a[key] for a, _ in steps], [b[key] for _, b in steps]
            against = read if any(v is not None for v in read) else true
            rows.append(
                f"| {r['k']} | {did(r)} | {mm(said[key])} | {band(read)} | {where(said[key], against)} |"
                f" {band(true)} |"
            )
        if rows:
            lines += [
                "",
                f"### {title} [mm]",
                "",
                f"{how}.",
                "",
                "| 걸음 | 시킨 것 | 실물 | 후보 탑이 읽은 값 | 실물은 띠의 | 후보 탑의 참값 |",
                "|---|---|---|---|---|---|",
                *rows,
            ]
    pulls = [r for r, said in real if r["what"] == "pull" and said["lead"] is not None]
    if pulls:
        lines += [
            "",
            "### 후보 탑마다: 위층이 아래층보다 더 따라온 양 [mm]",
            "",
            "당긴 걸음 가운데 실물에서 두 층이 다 읽힌 걸음만. 칸은 읽은 값 (참값)이다.",
            "",
            "| 탑 | 끝 | " + " | ".join(f"{r['k']}: {did(r)}" for r in pulls) + " |",
            "|---|---|" + "---|" * len(pulls),
            "| 실물 | "
            + note["real_end"]
            + " | "
            + " | ".join(mm(real_said(r)["lead"]) for r in pulls)
            + " |",
        ]
        for t in twins:
            by = {s["k"]: twin_said(s) for s in t["steps"]}
            if not by:
                continue
            cells = [
                f"{mm(by[r['k']][0]['lead'])} ({mm(by[r['k']][1]['lead'])})"
                if r["k"] in by
                else "-"
                for r in pulls
            ]
            lines.append(
                f"| 씨앗 {t['seed']} ({t['world']}) | {t['end']} | " + " | ".join(cells) + " |"
            )
    lines += [
        "",
        f"후보 탑 {len(twins)}개 가운데 그 걸음까지 간 것만 센다. 띠는 가운데 값 [가장 작은 것 ~ 가장 큰 것]이다. '실물은 띠의'는 후보 탑이"
        " 읽은 값의 띠에 견준 것이고, 읽은 값이 없는 칸(손이 올라간 양)은 참값의 띠에 견준 것이다. 후보 탑이 읽은 값에는 읽기의 잡음이 들어 있고,"
        " 안 읽힌 면은 빠진다.",
    ]
    return lines


def show(o: argparse.Namespace) -> None:
    print("\n".join(shown(Path(o.folder))))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("data")
    a.add_argument("run")
    a.add_argument("--pull", required=True)
    a.add_argument("--seeds", type=int, default=16)
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--jobs", type=int, default=8)
    a.add_argument("--out", required=True)
    a.add_argument(
        "--sink",
        choices=("", *SINKS),
        default="",
        help="당기는 동안 손의 위아래 길을 실물에서 잰 것으로 준다. 도로 넣는 걸음에: back은 도로 올라온다, stay는 내려간 채로",
    )
    a = sub.add_parser("show")
    a.add_argument("folder")
    o = p.parse_args(argv)
    {"run": run, "show": show}[o.cmd](o)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main()
