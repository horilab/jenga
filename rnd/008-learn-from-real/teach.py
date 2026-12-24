"""밀기 교사를 PPO로 가르치고, 지금 규칙과 같은 탑·같은 읽기로 견준다 (갈래 008, 첫 바퀴).

    python teach.py train --book build/008/push-train --out build/008/teacher
    python teach.py compare --book build/008/push-test --policy build/008/teacher/policy.npz
    python teach.py real --policy build/008/teacher/policy.npz

견주는 것: 지금 규칙(갈래 007의 `tower_feel.Judge`), 늘 끝까지 밀기, 교사, 참값을 다 알 때의 위 한계.
"""

import argparse
import functools
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import push_env as pe
import rollout
import track
from numpy.typing import NDArray

from horilab_learn import rl

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "build" / "wt" / "007-tools").is_dir())
TOOLS = ROOT / "build/wt/007-tools/rnd/007-tools"
sys.path.insert(0, str(TOOLS))
import tower_feel as tf  # noqa: E402  # pyright: ignore[reportMissingImports]

Choose = Callable[[NDArray[np.float32], NDArray[np.bool_]], int]
End = tuple[str, float, int, int, float]
"""(결과, 점수, 끝난 걸음, 결정 수, 위층이 끌려간 양)"""
REPEATS = 2
"""견줄 때 밀기마다 읽기 잡음을 이만큼 다르게 뽑는다"""


def play(table: pe.Table, i: int, read: pe.F, choose: Choose, reward: pe.Reward) -> End:
    layer, place = int(table.layer[i]), int(table.place[i])
    k, looks, seen = 0, 0, [0]
    while True:
        mask = np.array([True, k + 1 <= pe.GOAL_K, k + 4 <= pe.GOAL_K])
        action = choose(pe.features(read[seen], layer, place), mask)
        looks += 1
        stopped = action == pe.STOP
        if not stopped:
            k = min(k + pe.JUMP[action], pe.GOAL_K)
            seen.append(k)
        if stopped or table.down[i, k] >= rollout.COLLAPSE or k >= pe.GOAL_K:
            what, score = table.score(i, k, stopped, looks, reward)
            return what, score, k, looks, table.result(i, k, stopped)[1]


def step_of(row: pe.F) -> tf.PushStep:
    v = [None if np.isnan(x) else float(x) for x in row]
    return tf.PushStep(
        at_mm=float(row[0]),
        flex_mm=v[1],
        block_mm=v[2],
        above_mm=v[3],
        beside_mm=v[4],
        base_mm=v[5],
        below_mm=v[6],
    )


def play_rule(table: pe.Table, i: int, read: pe.F, reward: pe.Reward) -> End:
    """지금 규칙: 걸음마다 `Judge`에 읽기를 넣고, go면 `next_mm`만큼 간다."""
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    last = read.shape[0] - 1
    k, looks = 0, 0
    while True:
        verdict = judge.add(step_of(read[k]))
        looks += 1
        if verdict == "out" or (verdict == "go" and k >= last):
            k = max(k, pe.GOAL_K)
            what, score = table.score(i, k, False, looks, reward)
            return what, score, k, looks, table.result(i, k, False)[1]
        if verdict != "go":
            what, score = table.score(i, k, True, looks, reward)
            return what, score, k, looks, table.result(i, k, True)[1]
        k = min(k + round(judge.next_mm(float(read[k, 0]))), last)
        if table.down[i, k] >= rollout.COLLAPSE:
            what, score = table.score(i, k, False, looks, reward)
            return what, score, k, looks, table.result(i, k, False)[1]


def always(obs: NDArray[np.float32], mask: NDArray[np.bool_]) -> int:
    return pe.STEP


def tally(name: str, ends: list[End]) -> dict[str, Any]:
    what = np.array([e[0] for e in ends])
    stop = what == "stop"
    return {
        "name": name,
        "out": float(np.mean(what == "out")),
        "dragged": float(np.mean(what == "dragged")),
        "fell": float(np.mean(what == "fell")),
        "stop": float(np.mean(stop)),
        "stop_drag_mm": float(np.mean([e[4] for e in ends if e[0] == "stop"]))
        if stop.any()
        else 0.0,
        "looks": float(np.mean([e[3] for e in ends])),
        "score": float(np.mean([e[1] for e in ends])),
    }


def show(rows: list[dict[str, Any]]) -> None:
    print("누가 | 깨끗이 빼냄 | 끌고 빼냄 | 무너짐 | 그만둠 (그때 위층 끌림) | 결정 수 | 점수")
    for r in rows:
        print(
            f"{r['name']} | {r['out']:.1%} | {r['dragged']:.1%} | {r['fell']:.1%} | {r['stop']:.1%}"
            f" ({r['stop_drag_mm']:.1f} mm) | {r['looks']:.1f} | {r['score']:+.3f}"
        )


def compare(o: argparse.Namespace) -> None:
    table = pe.Table.load(o.book)
    reward = pe.Reward()
    policies: dict[str, Choose] = {"늘 끝까지": always}
    for path in o.policy:
        policies[f"교사 {Path(path).parent.name}"] = rl.numpy_policy(Path(path))
    ends: dict[str, list[End]] = {name: [] for name in ("규칙", *policies, "위 한계")}
    for i in range(table.n):
        for rep in range(REPEATS):
            read = table.readings(i, np.random.default_rng([o.seed, i, rep]))
            ends["규칙"].append(play_rule(table, i, read, reward))
            for name, choose in policies.items():
                ends[name].append(play(table, i, read, choose, reward))
            what, score = table.best(i, reward)
            ends["위 한계"].append((what, score, 0, 0, 0.0))
    rows = [tally(name, e) for name, e in ends.items()]
    print(f"밀기 {table.n} × 읽기 {REPEATS}")
    show(rows)
    if o.out:
        Path(o.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def real(o: argparse.Namespace) -> None:
    """12-23 실물 밀기 여섯의 걸음을 차례로 넣어, 정책이 처음 그만이라고 한 걸음을 본다. 실물의 걸음은 그때의 규칙이 정한
    것이라 정책이 고른 걸음 폭은 쓰이지 않는다."""
    book = json.loads((TOOLS / "push_steps.json").read_text(encoding="utf-8"))
    want = {
        "run1-12": False,
        "run1-11": False,
        "run2-9": False,
        "run2-8": True,
        "run2-7": True,
        "run2-10": True,
    }
    for path in o.policy:
        choose = rl.numpy_policy(Path(path))
        right = 0
        print(f"정책 {Path(path).parent.name}")
        for p in book["pushes"]:
            rows = np.array(
                [[np.nan if v is None else v for v in r] for r in p["steps"]], dtype=np.float64
            )
            stop_at = None
            for j in range(len(rows)):
                obs = pe.features(rows[: j + 1], int(p["layer"]), int(p["index"]))
                if choose(obs, np.array([True, True, True])) == pe.STOP:
                    stop_at = j
                    break
            stopped = stop_at is not None
            right += stopped == want[p["name"]]
            where = (
                f"{rows[stop_at, 0]:.1f} mm에서 그만 (걸음 {stop_at + 1}/{len(rows)})"
                if stop_at is not None
                else "끝까지"
            )
            print(
                f"  {p['name']}: 실물은 {'위층이 끌려가 ' + format(rows[-1, 0], '.1f') + ' mm에서 그만둠' if want[p['name']] else '끝까지 밀림'}"
                f" → 정책은 {where}"
            )
        print(f"  여섯 가운데 맞은 것: {right}")


def train(o: argparse.Namespace) -> None:
    reward = replace(pe.Reward(), stop=o.stop, fell=o.fell)
    config = rl.PPOConfig(
        envs=o.envs,
        steps=o.steps,
        iterations=o.iterations,
        gamma=0.995,
        lr=3e-4,
        lr_end=3e-5,
        entropy=o.entropy,
        hidden=64,
        seed=o.seed,
    )
    last = [0.0]

    def log(row: dict[str, Any]) -> None:
        if row["iteration"] % 10 == 0 or row["iteration"] == 1:
            print(
                f"{row['iteration']:4d} 판 {row.get('episodes', 0):4d} 점수 {row.get('reward', last[0]):+.3f}"
                f" 깨끗이 {row.get('out', 0):.2f} 끌고 {row.get('dragged', 0):.2f} 무너짐 {row.get('fell', 0):.3f}"
                f" 그만 {row.get('stopped', 0):.2f} 결정 {row.get('looks', 0):.1f} | {row['decisions_per_s']:.0f}/s",
                flush=True,
            )

    factory = functools.partial(pe.make, folder=str(Path(o.book).resolve()), reward=reward)
    path = rl.train(factory, config, Path(o.out), {"reward": reward.__dict__, "book": o.book}, log)
    print("정책", path)
    track.after_training("teacher", Path(o.out), o.name)


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--book", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--name", default="", help="MLflow 실행 이름 (없으면 out 폴더 이름)")
    t.add_argument("--envs", type=int, default=16)
    t.add_argument("--steps", type=int, default=128)
    t.add_argument("--iterations", type=int, default=300)
    t.add_argument("--entropy", type=float, default=0.01)
    t.add_argument("--stop", type=float, default=pe.Reward().stop)
    t.add_argument("--fell", type=float, default=pe.Reward().fell)
    t.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("--book", required=True)
    c.add_argument("--policy", action="append", default=[])
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--out", default="")
    r = sub.add_parser("real")
    r.add_argument("--policy", action="append", required=True)
    o = a.parse_args()
    {"train": train, "compare": compare, "real": real}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
