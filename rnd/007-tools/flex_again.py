"""실물 판의 기록 장에서 휨을 다시 읽는다 (갈래 007, 2026-12-27).

판이 남긴 장(`camera/wrist/<ms>_infrared.png`)과 카메라 물음 기록(`bus/bus.mcap`)으로, 밀기마다 앞 장(영점)과 걸음 장을 지금의
읽개(`flex_read`)로 읽는다. 읽개를 고치면 옛 판의 밀기에 휨이 얼마나 되살아나는지 이것으로 재고, 되살린 휨은 배우는 기록에
쓴다. 판의 기록(`steps.jsonl`)은 고치지 않고 따로 적는다.

    python flex_again.py <판 폴더> [<판 폴더> ...] --out <폴더>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

RECORD = "camera/wrist/record"
STATE = "robot/horibot/state"
STEP = re.compile(r"^tool/(?P<push>\d+-.+)/(?P<k>\d+)$")
"""밀기의 걸음 장: tool/<밀기>/<걸음>"""
ZERO = re.compile(r"^tool/(?P<push>\d+-.+)/zero(-again)?$")
"""밀기 앞의 영점 장. 다시 맞추어 서면 밀기 이름 뒤에 -1, -2, -said가 붙는다"""


@dataclass
class Look:
    """카메라 물음 하나: 꼬리표, 장 이름들, 그때의 J6 [°]와 노출 [µs]."""

    tag: str
    files: list[str]
    j6: float
    us: float


@dataclass
class Push:
    """밀기 하나의 장들."""

    name: str
    zeros: list[Look] = field(default_factory=list)
    steps: list[tuple[int, Look]] = field(default_factory=list)


def looks(game: Path) -> list[Look]:
    """판의 카메라 물음들 (왼쪽 눈 장이 남아 있는 것만)."""
    from mcap.reader import make_reader

    asked: list[tuple[str, float, list[str], float]] = []
    times: list[float] = []
    turns: list[float] = []
    with (game / "bus" / "bus.mcap").open("rb") as f:
        for _, channel, message in make_reader(f).iter_messages(topics=[RECORD, STATE]):
            doc = json.loads(message.data)
            body = doc["body"]
            if channel.topic == STATE:
                controller = body.get("controller") or {}
                if controller.get("q_deg"):
                    times.append(float(doc["t"]))
                    turns.append(float(controller["q_deg"][5]))
                continue
            tag = body["request"]["body"].get("tag") or ""
            planes = [p for p in body["planes"] if p["stream"] == "left"]
            if tag and planes:
                files = [str(int(p["captured_source_s"] * 1000)) for p in planes]
                us = float(planes[0]["exposure"]["exposure_us"])
                asked.append((tag, float(planes[-1]["captured_ms"]), files, us))
    t = np.asarray(times)
    out: list[Look] = []
    for tag, at, files, us in asked:
        have = [n for name in files if (n := _name_of(game, name)) is not None]
        if have and len(t):
            out.append(Look(tag, have, turns[int(np.argmin(np.abs(t - at)))], us))
    return out


def _name_of(game: Path, ms: str) -> str | None:
    """장 이름: 밀리초로 자르거나 반올림한 것 가운데 있는 것."""
    for n in (int(ms), int(ms) + 1, int(ms) - 1):
        if (game / "camera" / "wrist" / f"{n}_infrared.png").exists():
            return str(n)
    return None


def pushes(found: Iterable[Look]) -> list[Push]:
    """물음들을 밀기로 묶는다. 영점 장은 바로 뒤에 오는 걸음의 밀기 것이다."""
    out: list[Push] = []
    zeros: list[Look] = []
    for look in found:
        step = STEP.match(look.tag)
        if ZERO.match(look.tag):
            zeros.append(look)
        elif step is not None:
            name = step["push"]
            if not out or out[-1].name != name or int(step["k"]) <= out[-1].steps[-1][0]:
                out.append(Push(name, zeros))
                zeros = []
            out[-1].steps.append((int(step["k"]), look))
    return out


def read_push(game: Path, push: Push) -> dict[str, Any]:
    """밀기 하나의 휨: 영점은 마지막 앞 장들(가장 나중에 선 자리)로 잡는다."""

    def images(look: Look) -> list[Any]:
        names = [game / "camera" / "wrist" / f"{n}_infrared.png" for n in look.files]
        return [im for n in names if (im := cv2.imread(str(n), cv2.IMREAD_COLOR)) is not None]

    out: dict[str, Any] = {"push": push.name, "steps": []}
    if not push.zeros:
        return {**out, "why": "영점 장이 없다"}
    rest = push.zeros[-1]
    reader = fr.Reader(fr.load_priors(rest.j6))
    readings = [reader.read(im) for im in images(rest)]
    good = [r for r in readings if r.ok]
    out |= {
        "j6": round(rest.j6, 2),
        "us": rest.us,
        "zero_read": {f: sum(r.sets[f].ok for r in readings) for f in reader.faces},
        "zero_frames": len(readings),
    }
    if len(good) * 2 < len(readings):
        return {
            **out,
            "why": f"영점 장에서 표식이 안 읽힌다: {readings[-1].why if readings else ''}",
        }
    zero = fr.zero_of(reader, good)
    still = [m for r in good if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
    at = reader.placing
    out |= {
        "placing": None if at is None else [round(x, 2) for x in (at.u, at.v, at.turn_deg)],
        "ruler_ratio": {f: round(v, 3) for f, v in zero.ruler_ratio.items()},
        "zero_std_mm": round(float(np.std(still)), 4),
    }
    for k, look in push.steps:
        got = [fr.deflection(reader.read(im), zero) for im in images(look)]
        means = [m for d in got if (m := fr.mean_mm(d)) is not None]
        apart = [abs(d["+x"] - d["-x"]) for d in got if len(d) == 2]
        out["steps"].append(
            {
                "k": k,
                "flex_mm": round(float(np.median(means)), 3) if means else None,
                "sets": max((len(d) for d in got), default=0),
                "apart_mm": round(float(np.median(apart)), 3) if apart else None,
            }
        )
    return out


def read_game(game: Path, jobs: int = 1) -> dict[str, Any]:
    """판 하나의 모든 밀기."""
    found = pushes(looks(game))
    if jobs <= 1:
        read = [read_push(game, p) for p in found]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            read = list(pool.map(read_push, [game] * len(found), found))
    return {"game": game.name, "pushes": read}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="실물 판의 기록 장에서 휨을 다시 읽는다")
    ap.add_argument("games", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True, help="<판 이름>.json을 쓸 폴더")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for game in args.games:
        got = read_game(game, args.jobs)
        path = args.out / f"{game.name}.json"
        path.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
        steps = [s for p in got["pushes"] for s in p["steps"]]
        read = sum(s["flex_mm"] is not None for s in steps)
        print(
            f"{game.name}: 밀기 {len(got['pushes'])}번, 걸음 {len(steps)}개 가운데 휨을 읽은 것 {read} → {path}"
        )
        for p in got["pushes"]:
            flex = [s["flex_mm"] for s in p["steps"]]
            print(
                f"  {p['push']:12s} 영점 {p.get('zero_read')}/{p.get('zero_frames')} "
                f"놓임 {p.get('placing')} 자 {p.get('ruler_ratio')} 흔들림 {p.get('zero_std_mm')} "
                f"휨 {flex} {p.get('why', '')}"
            )


if __name__ == "__main__":
    main()
