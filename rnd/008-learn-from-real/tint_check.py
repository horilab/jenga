"""깊이를 입힌 그림(`vla_data.tinted`)이 실물에서 끌림을 보여 주는지, 트윈의 그림이 실물의 그림과 닮았는지 잰다 (모델 없이).

    python -X utf8 tint_check.py back --data <실물 데이터셋> [--out <json>]
    python -X utf8 tint_check.py paint --data <데이터셋> [<데이터셋> ...] [--most 200]

back: 실물 밀기마다(meta의 game과 frames로 판 폴더의 원본 장을 찾는다) 걸음마다

    back    밀기의 첫 장과 견줘 `OVER_MM` 넘게 뒤로 물러난 면의 몫 (`vla_data.moved_since`: 그림이 칠하는 양과 같은 셈이다.
            시작 때 탑의 옆면이던 자리만 센다: 밀대, 처음부터 있던 구멍, 탑 옆으로 나와 있는 블록, 책상은 빠진다)
    above   규칙 프로그램의 눈이 그 걸음에서 읽은 위층이 간 양 [mm] (데이터셋의 상태. 견줄 바탕)

  밀기는 위층이 끌려와 그만둔 것(dragged)과 끝까지 빠진 것(out)으로 끝난다. 끌려온 밀기에서만 back이 오르면 그 양은 그림에 있다:
  SmolVLA에 이 그림을 주는 까닭이고, 판의 눈이 읽는 숫자를 이 셈으로 바꿀 수 있는지의 근거다. 판 폴더(records/games)가 이 PC에
  있을 때만 돈다.

paint: 데이터셋의 깊이 그림에서 칠해진 양을 되읽어 (색의 짙기가 양이다) 잡음의 꼴을 낸다. 이웃이 안 움직인 걸음(위층·옆·아래층이
  `STILL_MM` 안: 트윈은 참값, 실물은 눈의 읽기)만 본다: 그 걸음에서 칠해진 것은 미는 블록의 구멍과 깊이의 잡음이다. 실물 데이터셋과
  트윈 데이터셋에 같이 돌려 견준다 (트윈의 깊이는 `vla_twin.like_d405`가 실물처럼 망친 것이다).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import vla_data as vd
from numpy.typing import NDArray

OVER_MM = 3.0
"""이만큼 넘게 물러난 곳을 센다: 실물 깊이는 면 위에서 1 mm쯤 오르내리고, 끌려온 위층은 3 ~ 7 mm 물러난다"""
STILL_MM = 1.0
BLOCK_PX = 16
"""잡음이 이웃 화소와 같이 오르내리는 정도를 볼 덩이의 크기 (그림의 화소)"""


def push_marks(e: vd.Episode, games: Path, cams: vd.Cams) -> dict[str, Any] | None:
    """밀기 하나의 걸음마다의 back과 above. 판 폴더나 깊이 장이 없으면 None."""
    game = games / str(e.meta.get("game", ""))
    if not (game / "camera/wrist").is_dir():
        return None
    by_color = {row["color"]: row for rows in vd.real_frames(game).values() for row in rows}
    start: vd.Face | None = None
    back: list[float | None] = []
    for t, name in enumerate(e.meta["frames"]):
        got = vd.seen_of(game, by_color[name], cams) if name in by_color else None
        if got is None:
            return None
        eye, mm, lens = got
        if t == 0:
            start = vd.face_of(eye, mm, lens)
        moved = None if start is None else vd.moved_since(eye, mm, lens, start)
        if moved is None:
            back.append(None)
            continue
        amount, usable = moved
        back.append(round(float((amount[usable] > OVER_MM).mean()), 3) if usable.any() else None)
    above = [
        None if np.isnan(v) else round(float(v), 1) for v in e.state[:, vd.STATE.index("above_mm")]
    ]
    return {
        "push": e.folder.name,
        "end": e.meta["end"],
        "steps": len(e),
        "back": back,
        "above": above,
    }


def back(o: argparse.Namespace) -> None:
    cams: vd.Cams = {}
    rows = []
    for e in vd.read_dataset(o.data[0]):
        got = push_marks(e, o.games, cams)
        if got is None:
            print(f"{e.folder.name}: 판 폴더나 깊이 장이 없다")
            continue
        rows.append(got)
        known = [v for v in got["back"] if v is not None]
        print(f"{got['push']} (끝 {got['end']}, {got['steps']}걸음) 가장 큰 back {max(known):.2f}")
        print("  back  " + " ".join("  - " if v is None else f"{v:.2f}" for v in got["back"]))
        print("  above " + " ".join("  - " if v is None else f"{v:4.1f}" for v in got["above"]))
    for end in sorted({r["end"] for r in rows}):
        tops = [max(v for v in r["back"] if v is not None) for r in rows if r["end"] == end]
        print(f"끝 {end}: 밀기 {len(tops)}개, 밀기마다 가장 큰 back {sorted(tops)}")
    if o.out:
        o.out.write_text(
            json.dumps({"over_mm": OVER_MM, "pushes": rows}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )


def painted(image: NDArray[np.uint8]) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """깊이 그림 (H, W, 3)에서 화소마다 칠해진 양 [mm, 뒤로 물러난 쪽이 +]과 칠해진 화소. `vla_data.tinted`가 칠한 것을 거꾸로
    푼다: 뒤로 물러난 곳은 빨강이 그대로이고 파랑이 줄고, 앞으로 나온 곳은 그 반대다 (줄어든 몫 / 0.9가 짙기, 짙기 x
    `TINT_FULL_MM`이 양)."""
    red, blue = image[..., 0].astype(np.float32), image[..., 2].astype(np.float32)
    high, low = np.maximum(red, blue), np.minimum(red, blue)
    deep = np.where(high > 0, (1 - low / np.maximum(high, 1)) / (1 - vd.RED[2]), 0)
    amount = np.where(red >= blue, 1, -1) * vd.TINT_FULL_MM * deep
    return amount.astype(np.float32), red != blue


def still_steps(e: vd.Episode) -> list[int]:
    """이웃(위층, 옆 블록, 아래층)이 안 움직인 걸음 (첫 걸음은 뺀다: 그 장이 기준이라 칠해진 것이 없다)."""
    seen = vd.seen_truly(e)[:, [vd.STATE.index(c) for c in ("above_mm", "beside_mm", "below_mm")]]
    quiet = np.all(np.isnan(seen) | (np.abs(seen) < STILL_MM), axis=1)
    return [t for t in range(1, len(e)) if quiet[t]]


def paint_marks(frames: list[NDArray[np.uint8]]) -> dict[str, Any]:
    """깊이 그림들에서 칠해진 양의 꼴: 칠해진 화소의 몫, 양의 크기(가운데 값, 1·2·3 mm를 넘는 몫), 덩이 평균의 표준편차."""
    amounts, shares, blocks = [], [], []
    for image in frames:
        amount, on = painted(image)
        if int(on.sum()) < 2000:
            continue
        amounts.append(np.abs(amount[on]))
        shares.append(float(on.mean()))
        h = image.shape[0] // BLOCK_PX * BLOCK_PX
        w = image.shape[1] // BLOCK_PX * BLOCK_PX
        cut = (h // BLOCK_PX, BLOCK_PX, w // BLOCK_PX, BLOCK_PX)
        count = on[:h, :w].reshape(cut).sum(axis=(1, 3))
        total = np.where(on, amount, 0)[:h, :w].reshape(cut).sum(axis=(1, 3))
        full = count > BLOCK_PX * BLOCK_PX / 2  # 반 넘게 칠해진 덩이만
        blocks.append(total[full] / count[full])
    if not amounts:
        return {"frames": 0}
    a, b = np.concatenate(amounts), np.concatenate(blocks)
    return {
        "frames": len(amounts),
        "painted": round(float(np.median(shares)), 3),
        "median_mm": round(float(np.median(a)), 2),
        "over_1": round(float((a > 1).mean()), 3),
        "over_2": round(float((a > 2).mean()), 3),
        "over_3": round(float((a > 3).mean()), 3),
        "block_std_mm": round(float(b.std()), 2) if b.size else None,
    }


def paint(o: argparse.Namespace) -> None:
    rng = np.random.default_rng(0)
    for folder in o.data:
        steps = [(e, t) for e in vd.read_dataset(folder) for t in still_steps(e)]
        steps = [(e, t) for e, t in steps if vd.TINT in e.meta["views"]]
        if len(steps) > o.most:
            steps = [steps[i] for i in np.sort(rng.choice(len(steps), o.most, replace=False))]
        marks = paint_marks([e.image(t, vd.TINT) for e, t in steps])
        print(f"{folder.name}: 이웃이 안 움직인 걸음 {len(steps)} → {json.dumps(marks)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="깊이를 입힌 그림을 실물 기록과 트윈에서 잰다")
    sub = ap.add_subparsers(dest="do", required=True)
    for name, run in (("back", back), ("paint", paint)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--data", type=Path, nargs="+", required=True)
        if name == "back":
            p.add_argument("--games", type=Path, default=vd.GAMES, help="판 폴더들이 든 곳")
            p.add_argument("--out", type=Path, help="걸음마다의 값을 쓸 json")
        else:
            p.add_argument("--most", type=int, default=200, help="데이터셋마다 볼 걸음 수")
    o = ap.parse_args()
    o.run(o)


if __name__ == "__main__":
    main()
