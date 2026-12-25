"""기록된 먼 보기를 판 중 인식 그대로 다시 돌려, 인식 모델마다 낸 블록을 그때의 탑 트윈과 견준다.

    python -X utf8 vision_seen.py <판 폴더…> --model <모델 폴더> [--model <모델 폴더> …] [--bundles <정답 묶음들의 폴더>]
        [--split <split.json>] [--out <파일>]

`vision_again.py score`는 모델이 낸 조각을 정답 면과 견준다 (모델만의 몫). 이것은 그 조각이 판 중 인식의 나머지(장 사이 묶기, 깊이
평면, 블록 상자, 블록 꼴 검사, 믿음: `jenga_perception.far.see_far`)를 지나 판 프로그램이 받는 블록이 되었을 때를 잰다. 판에 쓰는
모델을 바꿔도 되는지는 이 숫자로 본다: 조각을 더 내도 블록 꼴의 상자가 안 되면 판에는 없는 것과 같고, 없는 블록을 내면 판을
막는다 (12-12 판: 위팔을 블록으로 내, 팔이 설 자리가 막혔다).

판 폴더에 남은 것만 쓴다: 보기의 물음(`Look`)과 답(`Seen`: 쓴 장들, 책상 평면으로 고친 카메라 자세), 그 장들, 그 판의 값 파일
(`settings/params/jenga.toml`). 인식 모듈의 `Looker`에 기록된 버티기를 꽂아 물음마다 답을 다시 낸다: 볼 곳, 자름, 점수 문턱,
조각을 묶는 장들이 판과 같다. 판에 쓴 모델로 다시 돌린 블록 수가 기록의 블록 수와 같은지도 찍는다 (다시 돌리기가 판과 같은지).

보기마다, 모델마다 세는 것:
- 낸 블록 수와 그 가운데 믿음이 `SURE`를 넘는 수.
- 트윈과 짝지은 수: 낸 블록의 가운데가 트윈의 선 블록 가운데와 `NEAR_M` 안이면 그 블록을 본 것이다 (가까운 짝부터 하나씩).
  짝이 없는 블록은 "트윈에 없는 블록"으로 센다. 판 프로그램이 답에 적은 카메라 자세는 장마다 몇 mm, 1도쯤 틀려 있어 (log 12-25)
  진짜 블록도 짝을 못 찾을 수 있다: 그 틀림은 두 모델에 똑같이 든다.
- 보이는 트윈 블록 수 (그 카메라 자세로 그렸을 때 면이 정답 그리기의 잣대만큼 보이는 블록): 견줄 때의 바탕이다.
- 낸 블록으로 푼 탑 자리 (`jenga_tower.locate.locate_tower`: 판이 첫 보기에서 하는 일이다). 풀었는지와 쓴 블록 수.

`--bundles`(판마다의 정답 묶음이 든 폴더)를 주면 견줄 트윈을 그 장의 깊이에 맞춘다. 정답 그리기(`vision_again.py labels`)가 장마다
트윈을 깊이에 맞춰 움직인 양(`settle_mm`, `settle_deg`)이 정답 묶음에 있다. 답에 적힌 카메라 자세가 틀린 만큼 낸 블록도 옮겨져
있으므로, 그만큼 움직인 트윈과 견줘야 남는 거리가 인식의 틀림이다. 판의 트윈은 그 판이 쓴 모델의 블록으로 푼 것이라 그 모델에
치우쳐 있기도 하다 (12-23 두 판: 판에 쓴 모델의 블록으로 푼 자리가 판의 트윈과 0.0 mm로 같았다). 깊이에 맞춘 장에서는 낸 블록으로
푼 탑 자리가 깊이로 맞춘 트윈의 자리와 얼마나 다른지도 잰다 (가운데 mm, 방향 도). 정답 묶음에 없는 장(옆면이 안 보이는 장, 깊이가
덜 맞은 장)은 판의 트윈 그대로 견주고 자리의 차는 재지 않는다.
모델이 여럿이면 준 차례로 이웃한 둘마다, 같은 보기의 같은 트윈 블록끼리 짝지어 한쪽만 본 블록을 센다 (`pairs.sign_p`).

돌림판 위에서 둔 판 (판 폴더에 `table.json`이 있다): 판의 기록은 탑에 붙은 좌표다 (갈래 007 `tower_table`: 탑은 돌지 않고
판의 윗면이 높이 0이다). 인식 모듈은 셀 좌표로 보고 답했고, 그 답을 버스에 다시 낸 것이 판 폴더의 버스 기록(`bus/bus.mcap`)에
남는다. 쓴 장이 같은 답을 거기서 찾아 그 카메라 자세(셀)로 다시 돌린다. 판 프로그램이 인식에 알려 준 볼 곳(탑 둘레의 자리들:
`tower_table.to_look_at`)도 같은 셈으로 다시 만들고, 낸 블록은 탑 좌표로 되돌려 트윈과 견준다. 판의 윗면보다 낮은 블록(책상에
떨어진 것)은 판 프로그램처럼 뺀다 (뺀 수를 적는다). 버스 기록에 그 답이 없는 보기는 견주지 않는다.

트윈에 "떨어진" 블록이 있던 때의 보기는 견주지 않는다 (트윈이 그 장의 탑과 어긋나 있다: `vision_again.py`의 머리말).
`--split`을 주면 판을 무리로 나눠 찍는다: 가르칠 때 넣지 않은 판(test), 가르치는 동안 재는 데만 쓴 판(hold), 가르친 판. 새
모델은 가르친 판의 장을 이미 봤으므로, 그 무리의 숫자는 견줌으로 치지 않는다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from vision_again import (
    FALLEN,
    Look,
    frame_rows,
    lens_of,
    looks_of,
    matrix_of,
    shift_of,
    twin_box,
)

from jenga_learn.render import MIN_PIXELS, MIN_VISIBLE, Block, Camera, render

SURE = 0.3
"""판 프로그램이 첫 보기에서 노출을 고를 때 세는 믿음의 문턱 (갈래 007 `push_tower.SURE`)"""
NEAR_M = 0.012
"""낸 블록의 가운데와 트윈 블록의 가운데가 이 안이면 같은 블록으로 본다: 한 층에서 이웃한 블록 사이(25 mm)의 반보다 작다"""
GROUPS = {"test": "넣지 않은 판", "hold": "재는 데만 쓴 판", "train": "가르친 판"}
TABLE_FILE = "table.json"
"""돌림판 위에서 둔 판의 폴더에 있는 파일 (갈래 007 `table_run.KEPT`)"""
AROUND_M = 0.055
"""돌림판 위의 판에서 인식에 알려 주는 볼 곳: 탑 가운데에서 이만큼 벗어난 자리까지 (갈래 007 `tower_table.AROUND_MM`과 같게 둔다)"""
TALLEST = 17
"""그 볼 곳의 높이: 이 층 수에서 셋을 뺀 높이까지 (갈래 007 `tower_table.TALLEST`)"""

Predict = Callable[[np.ndarray, float], list[Any]]
"""자른 장(BGR), 점수 문턱 → 조각들 (`horilab_vision.models.Piece`)"""


@dataclass(frozen=True)
class Twin:
    """보기 하나의 탑 트윈: 선 블록의 이름과 가운데, 그 카메라에서 보이는 블록."""

    names: list[str]
    centers: np.ndarray
    """(블록 수, 3) m, 셀 좌표"""
    visible: set[str]
    poses: list[np.ndarray]
    """블록마다의 자세 (4 × 4, m)"""


def settles_of(bundle: Path | None) -> dict[tuple[str, int], np.ndarray]:
    """정답 묶음의 장마다 정답 그리기가 그 장의 깊이에 맞춰 트윈을 움직인 양. (보기, 장 번호) → (옮김 셋 m, 돌림 벡터 셋 rad)."""
    if bundle is None or not (bundle / "index.json").exists():
        return {}
    out: dict[tuple[str, int], np.ndarray] = {}
    for item in json.loads((bundle / "index.json").read_text(encoding="utf-8"))["images"]:
        if item.get("settle_mm") is None or item.get("settle_deg") is None:
            continue
        frame = int(str(item["name"]).rsplit("_", 1)[1])
        out[(str(item["view"]), frame)] = np.concatenate(
            [np.array(item["settle_mm"], float) / 1e3, np.radians(item["settle_deg"])]
        )
    return out


def twin_of(
    look: Look, K: np.ndarray, shape: tuple[int, int], moved: np.ndarray | None = None
) -> Twin | None:
    """보기의 트윈에서 선 블록들. moved를 주면 그만큼 움직인 트윈이다 (`vision_again.settle`이 그 장의 깊이에 맞춘 양: 돌림은
    트윈 상자의 가운데 둘레). 블록 크기가 하나가 아니면 None이다."""
    stands = {k: v for k, v in look.boxes.items() if FALLEN not in k}
    sizes = {tuple(v["size_mm"]) for v in stands.values()}
    if len(sizes) != 1:
        return None
    half = np.array(sizes.pop(), float) / 2000.0
    names = list(stands)
    poses = [matrix_of(v["pose"]) for v in stands.values()]
    if moved is not None:
        lo, hi = twin_box(poses, half)
        shift = shift_of((lo + hi) / 2, moved)
        poses = [shift @ T for T in poses]
    drawn = render([Block(T[:3, 3], T[:3, :3]) for T in poses], half, Camera(look.camera, K), shape)
    visible = {
        names[face["block"]]
        for n, face in enumerate(drawn.faces, start=1)
        if (count := int((drawn.ids == n).sum())) >= MIN_PIXELS
        and count >= MIN_VISIBLE * face["area"]
    }
    return Twin(names, np.array([T[:3, 3] for T in poses]).reshape(-1, 3), visible, poses)


def bus_cameras(game: Path) -> dict[tuple[int, ...], np.ndarray]:
    """판 폴더의 버스 기록에서 인식 모듈이 낸 답마다: 쓴 장들 → 그 답의 카메라 자세 (셀 좌표, 4 × 4, m)."""
    from mcap.reader import make_reader

    from jenga_msgs.look import seen_key

    path = game / "bus/bus.mcap"
    out: dict[tuple[int, ...], np.ndarray] = {}
    if not path.exists():
        return out
    with path.open("rb") as f:
        for _, _, message in make_reader(f).iter_messages(topics=[seen_key("jenga")]):
            body = json.loads(message.data).get("body") or {}
            if body.get("camera") and body.get("frames"):
                out[tuple(int(v) for v in body["frames"])] = matrix_of(body["camera"])
    return out


def scene_around(look: Look, out_of: np.ndarray, thick: float) -> Any:
    """돌림판 위의 판에서 판 프로그램이 인식에 알려 준 볼 곳 (`jenga_msgs.SceneState`, 셀 좌표): 탑 가운데 둘레의 네 자리를 맨
    아래층 높이와 `TALLEST`에서 세 층 낮은 높이에 둔 것 (갈래 007 `tower_table.to_look_at`). 탑 가운데는 그 보기의 트윈에서 잡는다
    (판 프로그램은 보기 앞에 믿던 탑 자리를 쓴다: 몇 mm 다를 수 있다). out_of는 탑 좌표 → 셀이다."""
    from horilab_msgs import Pose
    from jenga_msgs import SceneState
    from jenga_msgs.scene import SceneBlock

    at = np.array(
        [matrix_of(v["pose"])[:2, 3] for k, v in look.boxes.items() if FALLEN not in k]
    ).reshape(-1, 2)
    x, y = (at.min(axis=0) + at.max(axis=0)) / 2
    blocks = []
    for z in (0.5 * thick, (TALLEST - 3) * thick):
        for dx, dy in ((AROUND_M, 0.0), (-AROUND_M, 0.0), (0.0, AROUND_M), (0.0, -AROUND_M)):
            T = np.eye(4)
            T[:3, 3] = (x + dx, y + dy, z)
            blocks.append(
                SceneBlock(
                    id=len(blocks),
                    pose=Pose.from_matrix(out_of @ T),
                    sigma_mm=10.0,
                    sigma_deg=10.0,
                    shape="unknown",
                    shape_from="none",
                    seen=0,
                    last_seen_ms=0,
                )
            )
    return SceneState(t_ms=0, blocks=blocks)


def match(
    found: np.ndarray, twin: np.ndarray, near: float = NEAR_M
) -> dict[int, tuple[int, float]]:
    """낸 블록 → (트윈 블록, 가운데 사이 거리 m). 가까운 짝부터 하나씩 잇고, `near`보다 먼 짝은 잇지 않는다."""
    if not len(found) or not len(twin):
        return {}
    gaps = np.linalg.norm(found[:, None, :] - twin[None, :, :], axis=2)
    out: dict[int, tuple[int, float]] = {}
    used: set[int] = set()
    for flat in np.argsort(gaps, axis=None):
        i, j = divmod(int(flat), gaps.shape[1])
        if gaps[i, j] > near:
            break
        if i in out or j in used:
            continue
        out[i] = (j, float(gaps[i, j]))
        used.add(j)
    return out


def hold_of(
    game: Path,
    look: Look,
    rows: dict[int, dict[str, str]],
    scale: float,
    camera: np.ndarray | None = None,
) -> Any | None:
    """보기 하나가 쓴 장들로 버티기를 다시 만든다 (`jenga_perception.hold.Hold`). 장이 기록에 없으면 None이다. camera는 인식이
    본 카메라 자세(셀)이고, 안 주면 판의 기록에 적힌 것이다 (책상에서 둔 판은 둘이 같다)."""
    from jenga_perception.hold import Hold

    folder = game / "camera/wrist"
    images, depths = [], []
    for frame in look.frames:
        row = rows.get(frame)
        if row is None:
            return None
        image = cv2.imread(str(folder / row["infrared"]), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(folder / row["depth"]), cv2.IMREAD_UNCHANGED)
        if image is None or raw is None:
            return None
        images.append(image)
        depths.append(raw.astype(np.float32) * np.float32(scale))
    if not images:
        return None
    middle = rows[look.frame]
    return Hold(
        images=tuple(images),
        depths=tuple(depths),
        K=lens_of(game, middle["mode"]),
        T_cam=look.camera if camera is None else camera,
        t_ms=round(float(middle.get("captured_ms") or 0.0)),
        frames=tuple(str(f) for f in look.frames),
    )


def replay(
    game: Path, models: Sequence[tuple[str, Predict]], params: Path, bundle: Path | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """판 하나의 먼 보기마다 모델마다 판 중 인식의 답을 다시 내어 트윈과 견준다. (보기마다의 기록, 견주지 않은 보기의 까닭).

    bundle은 그 판의 정답 묶음이다: 거기에 있는 장은 트윈을 그 장의 깊이에 맞춰 움직여 견준다 (머리말)."""
    from horilab_msgs import Pose
    from jenga_msgs import Block as Stone
    from jenga_msgs import Look as Ask
    from jenga_perception.module import Held, Looker
    from jenga_tower import load_params
    from jenga_tower.locate import locate_tower, moved_by

    looks, left = looks_of(game)
    settles = settles_of(bundle)
    on_table = (game / TABLE_FILE).exists()
    cameras = bus_cameras(game) if on_table else {}
    rows = frame_rows(game)
    meta = json.loads((game / "camera/wrist/meta.json").read_text(encoding="utf-8"))
    scale = float(meta["depth_scale"])
    own = game / "settings/params/jenga.toml"
    p = load_params(own if own.exists() else params / "jenga.toml")
    out: list[dict[str, Any]] = []
    for look in looks:
        fallen = sum(FALLEN in k for k in look.boxes)
        if fallen:
            left.append(f"{look.view} (장 {look.frame}): 트윈에 떨어진 블록 {fallen}개가 있던 때다")
            continue
        out_of = np.eye(4)
        """판의 기록 좌표 → 인식이 본 셀 좌표 (책상에서 둔 판은 같은 좌표다)"""
        if on_table:
            cell = cameras.get(tuple(look.frames))
            if cell is None:
                left.append(
                    f"{look.view} (장 {look.frame}): 돌림판 위의 판인데 버스 기록에 이 보기의 답이 없다"
                )
                continue
            out_of = cell @ np.linalg.inv(look.camera)
        hold = None
        if look.ask is not None:
            hold = hold_of(game, look, rows, scale, out_of @ look.camera)
        if hold is None:
            left.append(f"{look.view} (장 {look.frame}): 물음이나 쓴 장이 기록에 없다")
            continue
        moved = settles.get((look.view, look.frame))
        twin = twin_of(look, hold.K, hold.depths[0].shape, moved)
        if twin is None:
            left.append(f"{look.view} (장 {look.frame}): 트윈의 블록 크기가 하나가 아니다")
            continue
        ask = Ask.model_validate(look.ask)
        if on_table:
            ask = ask.model_copy(update={"scene": scene_around(look, out_of, p.block.thickness)})
        back = np.linalg.inv(out_of)
        truth = (
            None
            if moved is None
            else locate_tower(p, [Stone(pose=Pose.from_matrix(T)) for T in twin.poses])
        )
        record: dict[str, Any] = {
            "game": game.name,
            "view": look.view,
            "frame": look.frame,
            "settled": moved is not None,
            "on_table": on_table,
            "twin": len(twin.names),
            "visible": sorted(twin.visible),
            "recorded": look.seen,
            "recorded_model": look.model,
            "models": {},
        }
        for version, predict in models:

            def segment(image: np.ndarray, predict: Predict = predict) -> list[Any]:
                return predict(image, p.look.min_score)

            def taker(tag: str, count: int, hold: Any = hold) -> Any:
                return Held(hold, False)

            seen = Looker(p, taker, segment, cast(Any, None), model=version).answer(ask)
            blocks = list(seen.blocks)
            below = 0
            if (
                on_table
            ):  # 탑 좌표로 되돌리고, 판의 윗면보다 낮은 블록은 뺀다 (갈래 007 `in_tower_frame`)
                turned = [
                    b.model_copy(update={"pose": Pose.from_matrix(back @ b.pose.to_matrix())})
                    for b in blocks
                ]
                blocks = [b for b in turned if b.pose.xyz_mm[2] > 0.0]
                below = len(turned) - len(blocks)
            centers = np.array([b.pose.xyz_mm for b in blocks], float).reshape(-1, 3) / 1e3
            pairs = match(centers, twin.centers)
            sure = [i for i, b in enumerate(blocks) if b.confidence > SURE]
            found = locate_tower(p, blocks)
            place: dict[str, Any] | None = None if found is None else {"used": found.used}
            if place is not None and found is not None and truth is not None:
                off, turn = moved_by(truth.place, found.place)
                place |= {"off_mm": round(off * 1e3, 1), "off_deg": round(math.degrees(turn), 2)}
            record["models"][version] = {
                "blocks": len(blocks),
                "below": below,
                "sure": len(sure),
                "matched": sorted(twin.names[j] for j, _ in pairs.values()),
                "matched_sure": sorted(twin.names[pairs[i][0]] for i in sure if i in pairs),
                "alone": len(blocks) - len(pairs),
                "alone_sure": sum(i not in pairs for i in sure),
                "gap_mm": [round(gap * 1e3, 1) for _, gap in pairs.values()],
                "place": place,
                "warnings": list(seen.warnings),
                "washed": None if seen.quality is None else round(seen.quality.washed, 3),
            }
        out.append(record)
    return out, left


def total_of(records: Sequence[dict[str, Any]], version: str) -> dict[str, Any]:
    """보기마다의 기록을 모델 하나에 대해 더한다."""
    rows = [r["models"][version] for r in records]
    gaps = [g for row in rows for g in row["gap_mm"]]
    same = [r for r in records if r["recorded_model"] == version]
    settled = [r["models"][version] for r in records if r["settled"]]
    near = [g for row in settled for g in row["gap_mm"]]
    offs = [row["place"] for row in settled if row["place"] and "off_mm" in row["place"]]
    return {
        "looks": len(records),
        "visible": sum(len(r["visible"]) for r in records),
        "blocks": sum(row["blocks"] for row in rows),
        "below": sum(row["below"] for row in rows),
        "sure": sum(row["sure"] for row in rows),
        "matched": sum(len(row["matched"]) for row in rows),
        "matched_sure": sum(len(row["matched_sure"]) for row in rows),
        "alone": sum(row["alone"] for row in rows),
        "alone_sure": sum(row["alone_sure"] for row in rows),
        "gap_mm_median": round(float(np.median(gaps)), 1) if gaps else None,
        "settled_looks": len(settled),
        "gap_settled_mm_median": round(float(np.median(near)), 1) if near else None,
        "placed": sum(row["place"] is not None for row in rows),
        "placed_settled": len(offs),
        "place_off_mm_median": (
            round(float(np.median([o["off_mm"] for o in offs])), 1) if offs else None
        ),
        "place_off_deg_median": (
            round(float(np.median([o["off_deg"] for o in offs])), 2) if offs else None
        ),
        "replayed": len(same),
        "replayed_same": sum(r["models"][version]["blocks"] == r["recorded"] for r in same),
        "recorded": sum(r["recorded"] for r in same),
        "replayed_blocks": sum(r["models"][version]["blocks"] for r in same),
    }


def told(name: str, version: str, total: dict[str, Any]) -> str:
    again = ""
    if total["replayed"]:
        again = (
            f" | 판의 기록과 견줌: 보기 {total['replayed']}개 가운데 블록 수가 같은 것 {total['replayed_same']}"
            f" (기록 {total['recorded']}개, 다시 돌린 것 {total['replayed_blocks']}개)"
        )
    gap = (
        ""
        if total["gap_mm_median"] is None
        else f", 가운데 사이 거리의 가운데 값 {total['gap_mm_median']} mm"
    )
    place = f" | 탑 자리를 푼 보기 {total['placed']}"
    if total["below"]:
        place = f", 돌림판 윗면보다 낮아 뺀 블록 {total['below']}{place}"
    if total["settled_looks"]:
        near = (
            ""
            if total["gap_settled_mm_median"] is None
            else f": 가운데 사이 거리의 가운데 값 {total['gap_settled_mm_median']} mm"
        )
        off = (
            ""
            if total["place_off_mm_median"] is None
            else (
                f", 푼 탑 자리의 차는 보기 {total['placed_settled']}개의 가운데 값"
                f" {total['place_off_mm_median']} mm·{total['place_off_deg_median']}도"
            )
        )
        place += f" | 깊이로 맞춘 트윈과 견준 보기 {total['settled_looks']}개{near}{off}"
    return (
        f"{name}: {version}이 먼 보기 {total['looks']}개에서 블록 {total['blocks']}개를 냄"
        f" (믿음 {SURE} 넘는 것 {total['sure']}). 트윈과 짝지은 것 {total['matched']}"
        f" (믿음 넘는 것 {total['matched_sure']}) / 보이는 트윈 블록 {total['visible']},"
        f" 트윈에 없는 블록 {total['alone']} (믿음 넘는 것 {total['alone_sure']}){gap}{place}{again}"
    )


def paired(records: Sequence[dict[str, Any]], one: str, other: str) -> tuple[int, int, float]:
    """같은 보기의 같은 트윈 블록끼리: 한쪽 모델만 본 블록의 수 둘과 우연히 그만큼 갈릴 확률."""
    from pairs import sign_p

    only_one = only_other = 0
    for r in records:
        a, b = set(r["models"][one]["matched"]), set(r["models"][other]["matched"])
        only_one += len(a - b)
        only_other += len(b - a)
    return only_one, only_other, sign_p(only_one, only_other)


def group_of(game: str, split: dict[str, list[str]]) -> str:
    return (
        "test"
        if game in split.get("test", [])
        else "hold"
        if game in split.get("hold", [])
        else "train"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="기록된 먼 보기를 판 중 인식 그대로 다시 돌려, 모델마다 낸 블록을 탑 트윈과 견준다"
    )
    parser.add_argument("games", nargs="+", type=Path, help="판 폴더")
    parser.add_argument(
        "--model",
        action="append",
        type=Path,
        required=True,
        help="모델 폴더 (여럿이면 이웃한 둘끼리 견준다)",
    )
    parser.add_argument(
        "--split", type=Path, help="판을 무리로 나눈 파일 (`vision_again.py train`의 split.json)"
    )
    parser.add_argument(
        "--bundles",
        type=Path,
        help="판마다의 정답 묶음이 든 폴더 (<폴더>/<판 이름>): 있는 장은 깊이로 맞춘 트윈과 견준다",
    )
    parser.add_argument(
        "--params", type=Path, default=Path("params"), help="판 폴더에 값 파일이 없을 때 쓸 폴더"
    )
    parser.add_argument("--out", type=Path, help="보기마다의 기록을 쓸 파일 (json)")
    a = parser.parse_args()

    from horilab_vision.models import load_seg

    split = json.loads(a.split.read_text(encoding="utf-8")) if a.split else {}
    models: list[tuple[str, Predict]] = []
    for folder in a.model:
        spec, model = load_seg(folder)

        def predict(image: np.ndarray, floor: float, model: Any = model) -> list[Any]:
            return list(model.predict(image, threshold=floor))

        models.append((spec.version, predict))
    records: list[dict[str, Any]] = []
    for game in a.games:
        if not (game / "moves.jsonl").exists():
            print(f"{game.name}: 판 폴더가 아니다 (moves.jsonl이 없다)")
            continue
        done, left = replay(game, models, a.params, a.bundles / game.name if a.bundles else None)
        for r in done:
            r["group"] = group_of(game.name, split)
        records += done
        for version, _ in models:
            if done:
                print(told(game.name, version, total_of(done, version)))
        print(f"{game.name}: 견준 보기 {len(done)}개, 견주지 않은 보기 {len(left)}개")
        sys.stdout.flush()
    totals: dict[str, Any] = {}
    for group, word in GROUPS.items():
        part = [r for r in records if r["group"] == group]
        if not part or not a.split:
            continue
        totals[group] = {version: total_of(part, version) for version, _ in models}
        for version, _ in models:
            print(
                told(
                    f"{word} ({len({r['game'] for r in part})}판)", version, totals[group][version]
                )
            )
        totals[group]["paired"] = []
        for (one, _), (other, _) in itertools.pairwise(models):
            only_one, only_other, p = paired(part, one, other)
            totals[group]["paired"].append(
                {
                    "first": one,
                    "second": other,
                    "only_first": only_one,
                    "only_second": only_other,
                    "p": round(p, 4),
                }
            )
            print(
                f"{word}, 같은 트윈 블록끼리: {one}만 본 블록 {only_one}, {other}만 본 블록 {only_other}"
                f" | 우연히 이만큼 갈릴 확률 {p:.3f}"
            )
    if not a.split and records:
        for version, _ in models:
            print(
                told(
                    f"판 {len({r['game'] for r in records})}개 모두",
                    version,
                    total_of(records, version),
                )
            )
        for (one, _), (other, _) in itertools.pairwise(models):
            only_one, only_other, p = paired(records, one, other)
            print(
                f"같은 트윈 블록끼리: {one}만 본 블록 {only_one}, {other}만 본 블록 {only_other}"
                f" | 우연히 이만큼 갈릴 확률 {p:.3f}"
            )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_bytes(
            json.dumps(
                {
                    "models": [v for v, _ in models],
                    "sure": SURE,
                    "near_m": NEAR_M,
                    "totals": totals,
                    "looks": records,
                },
                ensure_ascii=False,
                indent=1,
            ).encode("utf-8")
        )


if __name__ == "__main__":
    main()
