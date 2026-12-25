"""실물 판의 먼 보기 장에 그 판의 탑 트윈으로 정답을 그린다: 인식 모델(먼 보기 분할, RF-DETR)을 실물 판의 장으로 다시 가르칠 재료다.

판 뒤 순환의 인식 쪽이다 (갈래 008): 값 망은 `loop.sh`, SmolVLA는 `vla_again.sh`가 다시 가르치고, 이것은 판이 남긴 장을 인식
모델의 학습 재료로 바꾼다. 학습은 있는 파이프라인(`dataset` → `train-seg`, jenga 0008의 2)이 한다.

    python -X utf8 vision_again.py labels <판 폴더…> --out <폴더>     # 판마다 <폴더>/<판 이름>/에 정답 묶음을 쓴다
    python -X utf8 vision_again.py labels --book <real-runs.json> --out <폴더>   # 장부의 판 가운데 아직 안 그린 판만
    python -X utf8 vision_again.py score <정답 묶음…> --model <모델 폴더>   # 그 모델이 그 장들에서 정답 면을 몇 개 찾나
    python -X utf8 vision_again.py train --bundles <폴더> --hold <판…> --test <판…>   # 다시 가르치는 일을 파이프라인에 넣는다
    python -X utf8 vision_again.py take --bundles <폴더> --base <판에 쓰는 모델 폴더>   # 가르친 모델을 받아 견주고 후보로 적는다
    python -X utf8 vision_again.py use [<모델 폴더>] --bundles <폴더> --live <판에 쓰는 모델 폴더>   # 판에 쓰는 모델을 바꾼다 (--back: 되돌린다)

`train`은 정답 묶음들을 NAS에 올리고, 사진 판의 정답으로 만든 데이터셋 판에 그것을 더한 새 판을 만들어(`dataset` 단계의 셈
그대로) `train-seg` 일을 넣는다. 집 PC의 일꾼이 가르치고 MLflow `far-view-games`에 올린다 (`far-view`와 따로 둔다: 판에 쓰는
모델은 `pull-model far-view`가 가장 새 실행에서 받으므로, 견줘 보기 전의 모델이 거기 섞이지 않게). `--hold`의 판은 가르치는
동안 재는 데만 쓰고, `--test`의 판은 아예 넣지 않는다: 끝난 뒤 지금 모델과 견주는 장이다. 나눔은 `<폴더>/split.json`에 적어 두어,
다음부터는 `--hold`와 `--test` 없이 치면 같은 나눔에 새 판의 장만 더해진다 (더한 장이 없으면 일을 넣지 않는다).

`take`는 그 일이 끝난 모델을 `<폴더>/models/<데이터셋 지문>/`에 받아, `--test`의 판의 장에서 판에 쓰는 모델과 같은 정답 면끼리
견준다 (`<폴더>/take.json`). 더 많이 찾았으면 `<폴더>/candidate.txt`에 그 폴더를 적는다: 다음 판 뒤에 `after.sh`가 그 판의 장(둘 다
본 적 없는 장)에서 둘을 나란히 잰다. 판에 쓰는 모델을 바꾸는 것은 그 숫자를 보고 사람이 정한다.

`score`는 모델을 판 중과 같은 꼴(같은 자름, 같은 점수 문턱)로 장마다 돌려, 정답 면마다 같은 부류로 IoU 0.5 넘게 겹치는 조각이
있는지 센다 (판 중 인식이 장 사이의 조각을 묶는 잣대와 같다). 다시 가르친 모델을 지금 모델과 견줄 때도 이 숫자를 쓴다: 같은
장에서 더 많이 찾아야 판에 쓴다.

정답 묶음의 꼴은 `jenga_learn.label`(사진 판의 정답 그리기)이 NAS에 쓰는 것과 같다: images/<이름>.png (탑 둘레로 자른 왼쪽 눈
영상), labels/<이름>.txt (YOLO 분할 꼴), index.json (장마다 무리, 맞은 정도, 지문), checks/ (겹친 그림). 그래서 `dataset` 단계가
사진 판의 정답 묶음과 섞어 쓸 수 있다.

재료는 판 폴더에 이미 있다 (판 프로그램을 고치지 않는다):
- `moves.jsonl`의 보기(`Look`, what이 whole)와 그 답(`Seen`): 쓴 장의 번호, 찍은 때의 카메라 자세(셀 좌표, 책상 평면으로 고친 것),
  장이 잘 보였나(`quality`), 그때의 모델이 본 블록 수.
- 같은 파일의 `SceneSet`(무리 `jenga/탑`): 판 프로그램이 그때 알던 탑 트윈(블록마다 자세와 크기). 보기 묶음 바로 뒤에 다시 잰
  탑으로 놓는 것을 쓴다 (없으면 보기 앞의 것). 그 사이에 블록을 움직이는 물음(밀기, 물기)이 있으면 쓰지 않는다.
- `camera/wrist/`의 장(왼쪽 눈 영상, 깊이)과 `calibration/`의 렌즈 값.

정답은 모델이 본 것이 아니라 트윈을 그린 것이다: 트윈은 깊이와 여러 보기로 맞춘 탑이라, 모델이 한 장에서 못 본 블록(하얗게 날아간
장, 처음 보는 조명)에도 정답이 붙는다. 그린 윤곽이 깊이의 탑 윤곽과 맞은 정도(`fit`)가 낮은 장은 `dataset` 단계가 뺀다
(`min_fit`). 트윈이 틀린 판(밀 블록을 잘못 짚은 판)은 판의 결과에서 드러나므로, 장부에 든 판만 쓴다.

트윈에 "떨어진" 블록이 있던 때의 장은 쓰지 않는다 (까닭과 함께 `summary.left`에 적는다). 12-23 20:48 판에서 블록 일곱이 떨어진
뒤의 아홉 장을 겹친 그림으로 보니, 트윈의 위쪽 블록들이 장의 블록과 10 ~ 20화소씩 어긋나고 이미 떨어진 블록 자리에도 정답이
그려졌다. 윤곽이 맞은 정도는 0.82 ~ 0.89로 `min_fit`(0.72)을 넘어, 그 숫자로는 걸러지지 않는다. 떨어진 블록은 장에 찍혀도
정답이 없어서, 그것만으로도 가르치는 데 해롭다.

판마다 남기는 숫자 (`summary`): 장 수, 맞은 정도의 가운데 값, 그리고 판 중 인식이 그 장들에서 낸 블록 수(`seen`: 모델의 조각에 깊이
평면과 블록 상자가 맞은 것만 남은 수)와 트윈에 그려진 블록 수. 모델만의 몫은 `score`가 잰다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from jenga_learn.render import (
    CLASSES,
    MIN_PIXELS,
    MIN_VISIBLE,
    Block,
    Camera,
    crop_box,
    label_lines,
    render,
)

TOWER = "jenga/탑"
FALLEN = "떨어진"
"""트윈에서 탑 밖에 떨어진 블록의 이름: 자리를 믿을 수 없어 그리지 않는다 (그런 블록이 있던 때의 장은 index에 적어 둔다)"""
MOVERS = ("Line", "GuardedLine", "Grip")
"""블록을 움직일 수 있는 물음: 보기와 트윈 사이에 이것이 있으면 그 트윈은 그 장의 탑이 아니다"""
BURST_MS = 3000.0
"""보기 뒤에 탑을 다시 놓는 물음들이 이 안에 이어진다 (12-23 판에서 1.4초)"""
MATCH_M = 0.005
"""그린 면과 잰 깊이가 이 안이면 맞은 화소다"""
SETTLE_UNIT = (0.003, 0.8)
"""카메라 자세를 그 장의 깊이에 맞춰 고칠 때 한 걸음으로 치는 크기 (m, 도): 찾기는 이 단위로 센 여섯 값에서 한다"""
SETTLE_MOST = (0.02, 6.0)
"""그 고침의 끝 (m, 도). 끝을 넘은 장은 팔이 다르게 섰거나 트윈이 그 장의 탑이 아닌 것이라 쓰지 않는다"""
MATCH_LEAST = 0.7
"""고친 뒤에도 그린 면과 잰 깊이가 맞은 몫이 이보다 낮은 장은 쓰지 않는다: 트윈이 그 장의 탑과 크게 다를 때의 그물이다.
12-13·12-23 판의 온전한 탑의 장 68개는 가장 낮은 것이 0.745였고, 블록 일곱이 떨어진 뒤의 장 아홉(트윈이 장과 10 ~ 20화소
어긋난 것을 눈으로 본 장들)은 0.54 ~ 0.79였다: 이 값으로 다 갈리지는 않는다 (떨어진 블록이 있던 때의 장은 따로 뺀다)"""
COLORS = [(0, 255, 0), (0, 160, 255), (255, 80, 80)]
"""확인 그림의 부류 색 (BGR): 끝면 초록, 긴 옆면 주황, 윗면 파랑"""
CHECK_SCALE = 2
IOU = 0.5
"""정답 면과 모델 조각이 같은 면이라고 보는 겹침: 판 중 인식이 장 사이의 조각을 묶는 값(`jenga_perception.far.IOU`)과 같다"""
NAS_LABELS = "jenga/datasets/labels/games"
"""실물 판의 정답 묶음을 두는 NAS 자리 (판마다 폴더)"""
BASE_DATASET = "jenga/datasets/far-view/5ffc6f72e6df.json"
"""사진 판의 정답으로 만든 가장 새 데이터셋 판 (12-08): 그 정답 묶음과 빼 둔 무리에 실물 판의 것을 더한다"""
EXPERIMENT = "far-view-games"
"""다시 가르친 모델의 MLflow 실험: 판에 쓰는 모델의 실험(far-view)과 따로 둔다"""
DATASETS = f"jenga/datasets/{EXPERIMENT}"
"""실물 판의 장을 더한 데이터셋 판을 두는 NAS 자리. 폴더 이름이 실험 이름과 같아야 `pull-model`이 그 실행을 받는다
(`horilab_learn.tracking.latest_run`)"""
TRAIN = {"model": "rfdetr-seg-medium", "resolution": 576, "epochs": 60, "patience": 10}
"""지금 판에 쓰는 모델을 가르친 값 그대로 (MLflow far-view의 실행들)"""


@dataclass(frozen=True)
class Look:
    """먼 보기 하나: 쓴 장, 카메라, 그때의 트윈."""

    view: str
    frame: int
    """쓴 장들의 가운데 장 번호"""
    camera: np.ndarray
    """카메라 → 셀 (4 × 4, m)"""
    quality: dict[str, Any]
    seen: int
    """그때의 모델이 본 블록 수"""
    model: str
    boxes: dict[str, dict[str, Any]]
    """트윈: 이름 → 자세와 크기 (`SceneSet`의 boxes)"""
    twin: str
    """트윈을 어디서 가져왔나: after(보기 뒤에 다시 잰 것), before(보기 앞의 것)"""
    frames: tuple[int, ...] = ()
    """쓴 장들의 번호 (판 중 인식이 조각을 묶고 깊이를 겹친 장들)"""
    ask: dict[str, Any] | None = None
    """보기의 물음 (`jenga_msgs.Look`의 꼴): 판 중 인식을 그대로 다시 돌릴 때 쓴다 (`vision_seen.py`)"""


def matrix_of(pose: dict[str, Any]) -> np.ndarray:
    """자세(xyz_mm, quat_xyzw) → 4 × 4 (m)."""
    x, y, z, w = (float(v) for v in pose["quat_xyzw"])
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    x, y, z, w = x / n, y / n, z / n, w / n
    out = np.eye(4)
    out[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    out[:3, 3] = np.array(pose["xyz_mm"], float) / 1000.0
    return out


def tower_boxes(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in body.get("boxes", {}).items() if k.startswith(TOWER + "/")}


def twin_for(
    moves: Sequence[dict[str, Any]], asked: int, answered: int
) -> tuple[dict[str, dict[str, Any]], str] | None:
    """보기(물음은 moves[asked], 답은 moves[answered])의 장에 찍힌 탑의 트윈.

    뒤쪽부터 찾는다: 답 뒤에 블록을 움직이는 물음이 나오기 전까지의 탑 `SceneSet`들 가운데, 첫 것에서 `BURST_MS` 안에 이어진 것들.
    그 가운데 블록이 가장 많은 것을 쓴다 (길을 셈하려고 밀 블록을 뺀 장면이 섞인다: 같으면 마지막 것). 없으면 보기 앞에서 블록을
    움직이는 물음 없이 닿는 가장 가까운 것."""

    def stands(body: dict[str, Any]) -> int:
        return sum(FALLEN not in k for k in tower_boxes(body))

    after: list[dict[str, Any]] = []
    for m in moves[answered + 1 :]:
        if m["phase"] == "ask" and m["type"] in MOVERS:
            break
        if m["type"] == "SceneSet" and m["body"].get("group") == TOWER:
            if after and m["t"] - after[0]["t"] > BURST_MS:
                break
            after.append(m)
    if after:
        most = max(stands(m["body"]) for m in after)
        pick = [m for m in after if stands(m["body"]) == most][-1]
        return tower_boxes(pick["body"]), "after"
    for m in reversed(moves[:asked]):
        if m["phase"] == "ask" and m["type"] in MOVERS:
            break
        if m["type"] == "SceneSet" and m["body"].get("group") == TOWER:
            return tower_boxes(m["body"]), "before"
    return None


def looks_of(game: Path) -> tuple[list[Look], list[str]]:
    """판 하나의 먼 보기들과, 쓰지 못한 보기의 까닭."""
    moves = [
        json.loads(s)
        for s in (game / "moves.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    asks = {
        m["n"]: i
        for i, m in enumerate(moves)
        if m["phase"] == "ask" and m["type"] == "Look" and m["body"].get("what") == "whole"
    }
    out: list[Look] = []
    left: list[str] = []
    for i, m in enumerate(moves):
        if m["phase"] != "reply" or m["type"] != "Seen" or m["n"] not in asks:
            continue
        body, view = m["body"], str(moves[asks[m["n"]]]["body"]["view"])
        if not body.get("camera") or not body.get("frames"):
            left.append(f"{view}: 카메라 자세나 장이 없다 (가짜 인식)")
            continue
        twin = twin_for(moves, asks[m["n"]], i)
        if twin is None:
            left.append(f"{view}: 그때의 트윈을 못 찾았다")
            continue
        frames = [int(f) for f in body["frames"]]
        out.append(
            Look(
                view=view,
                frame=frames[len(frames) // 2],
                camera=matrix_of(body["camera"]),
                quality=dict(body.get("quality") or {}),
                seen=len(body.get("blocks", [])),
                model=str(body.get("model") or ""),
                boxes=twin[0],
                twin=twin[1],
                frames=tuple(frames),
                ask=dict(moves[asks[m["n"]]]["body"]),
            )
        )
    return out, left


def frame_rows(game: Path) -> dict[int, dict[str, str]]:
    """장 번호 → 그 장의 줄 (`camera/wrist/*.csv`)."""
    rows: dict[int, dict[str, str]] = {}
    for table in sorted((game / "camera/wrist").glob("*.csv")):
        with table.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("frame"):
                    rows[int(row["frame"])] = row
    return rows


def lens_of(game: Path, mode: str) -> np.ndarray:
    """깊이 흐름의 렌즈 값 (그 판의 보정 묶음, 그 모드). 깊이와 왼쪽 눈 영상은 같은 렌즈다."""
    for file in sorted((game / "calibration").glob("*.json")):
        for lens in json.loads(file.read_text(encoding="utf-8")).get("lenses", []):
            if lens["mode"] == mode and lens["stream"] == "depth":
                v = lens["lens"]
                return np.array([[v["fx"], 0.0, v["cx"]], [0.0, v["fy"], v["cy"]], [0.0, 0.0, 1.0]])
    raise ValueError(f"{game.name}: {mode}의 깊이 렌즈 값이 없다")


def tower_outline(
    depth_m: np.ndarray, camera: Camera, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """깊이에서 탑의 윤곽: 셀 좌표로 옮긴 점이 탑 상자(lo ~ hi, 옆으로 10 mm 더, 바닥에서 6 mm 위부터) 안인 화소.

    `jenga_learn.render.foreground`와 같은 셈인데 높이의 끝을 탑에서 받는다 (그쪽은 20 cm로 박혀 있다: 18 mm 블록 13층은
    23 cm다. 돌림판 위의 탑은 바닥도 책상보다 높다)."""
    h, w = depth_m.shape
    K = camera.K
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m
    points = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    cell = points @ camera.pose[:3, :3].T + camera.pose[:3, 3]
    inside = np.all(cell[..., :2] > lo[:2] - 0.01, axis=-1) & np.all(
        cell[..., :2] < hi[:2] + 0.01, axis=-1
    )
    return (z > 0.05) & (cell[..., 2] > lo[2] + 0.006) & (cell[..., 2] < hi[2] + 0.01) & inside


def twin_box(poses: Sequence[np.ndarray], half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """트윈 블록들의 모서리를 다 싸는 상자의 두 끝 (셀 좌표, m)."""
    corners = np.concatenate(
        [T[:3, 3] + (T[:3, :3] * half) @ np.array(s) for T in poses for s in SIGNS]
    ).reshape(-1, 3)
    return corners.min(axis=0), corners.max(axis=0)


def shift_of(about: np.ndarray, x: np.ndarray) -> np.ndarray:
    """탑을 x만큼 움직이는 변환 (4 × 4, 셀 → 셀). x는 (옮김 셋 m, 돌림 벡터 셋 rad)이고 돌림은 about 둘레다."""
    R = cv2.Rodrigues(np.asarray(x[3:], float))[0]
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = about - R @ about + x[:3]
    return M


def moved_camera(camera: Camera, about: np.ndarray, x: np.ndarray) -> Camera:
    """탑을 x만큼 움직인 것(`shift_of`)과 같게 카메라를 거꾸로 움직인다."""
    return Camera(np.linalg.inv(shift_of(about, x)) @ camera.pose, camera.K)


def agreement(
    blocks: list[Block],
    half: np.ndarray,
    camera: Camera,
    depth_m: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[float, float, float]:
    """그 카메라 자세로 그린 트윈이 잰 깊이와 얼마나 겹치나.

    (겹침, 윤곽 IoU, 깊이 맞은 몫). 겹침은 그린 화소마다 잰 깊이와의 차가 0이면 1, `MATCH_M`이면 0으로 매긴 점수를 더해, 그린
    윤곽과 깊이의 탑 윤곽을 합친 넓이로 나눈 것이다: 윤곽이 맞아도 면의 깊이가 다르면 낮고, 차가 줄수록 커져서 가장 잘 맞는
    자세에서 가장 크다. 윤곽 IoU는 `jenga_learn.render.fit`과 같은 셈이고, 깊이 맞은 몫은 깊이가 읽힌 그린 화소 가운데 차가
    `MATCH_M` 안인 몫이다."""
    drawn = render(blocks, half, camera, depth_m.shape)
    assert drawn.depth is not None
    mask = drawn.ids > 0
    fg = tower_outline(depth_m, camera, lo, hi)
    union = max(1, int((mask | fg).sum()))
    read = mask & (depth_m > 0.05)
    gap = np.abs(depth_m[read] - drawn.depth[read])
    valid = cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return (
        float(np.clip(1.0 - gap / MATCH_M, 0.0, 1.0).sum() / union),
        float((mask & valid).sum() / union),
        float((gap < MATCH_M).sum() / max(1, int(read.sum()))),
    )


def settle(
    blocks: list[Block],
    half: np.ndarray,
    camera: Camera,
    depth_m: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[Camera, np.ndarray, bool]:
    """카메라 자세를 그 장의 깊이에 맞춰 조금 고친다 (옮김 셋, 돌림 셋). (고친 카메라, 고친 양, 끝을 넘었나).

    팔의 셈으로 얻은 카메라 자세는 장마다 몇 mm, 1도쯤 틀린다. 탑을 책상 위에서 옮기는 것만으로는(`fit`) 돌림의 틀림이 남아,
    가까운 윗면은 맞아도 먼 아래층의 면이 5 ~ 10화소 어긋난다 (12-13 판의 둘레/02에서 봄). 여섯 값을 한꺼번에 찾는다
    (Powell: 기울기 없이, 찾은 방향들을 따라 줄마다 가장 좋은 자리를 찾는다). 한 방향씩 걸음을 줄여 가는 찾기는 덜 맞는
    자리에 멈췄다 (12-23 21:13 판의 둘레/03에서 깊이 맞은 몫이 0.67, 이 찾기는 0.87)."""
    from scipy.optimize import minimize

    about = (lo + hi) / 2
    unit = np.array([SETTLE_UNIT[0]] * 3 + [np.radians(SETTLE_UNIT[1])] * 3)
    most = np.array([SETTLE_MOST[0]] * 3 + [np.radians(SETTLE_MOST[1])] * 3)
    # 찾는 동안은 화소를 하나 걸러 쓴다 (셈이 서너 배 빠르고, 고친 양은 같다)
    K = camera.K.copy()
    K[:2] /= 2
    coarse, small = Camera(camera.pose, K), depth_m[::2, ::2]

    def cost(u: np.ndarray) -> float:
        return -agreement(blocks, half, moved_camera(coarse, about, u * unit), small, lo, hi)[0]

    start = np.zeros(6)
    found = minimize(
        cost, start, method="Powell", options={"xtol": 0.05, "ftol": 1e-4, "maxfev": 600}
    )
    # 처음보다 나아진 것이 없으면 고치지 않는다 (맞는 자세에서 화소 잡음을 따라 움직이지 않게)
    u = np.asarray(found.x, float) if float(found.fun) < cost(start) - 1e-4 else start
    x = u * unit
    return moved_camera(camera, about, x), x, bool(np.any(np.abs(x) > most))


def outlines(lines: Iterable[str], width: int, height: int) -> list[tuple[int, np.ndarray]]:
    """정답 줄(YOLO 분할 꼴: "부류 x1 y1 …", 0 ~ 1) → (부류, 그 크기의 그림에서의 화소 점들)."""
    out: list[tuple[int, np.ndarray]] = []
    for line in lines:
        parts = line.split()
        if len(parts) < 7:
            continue
        points = np.array(parts[1:], float).reshape(-1, 2) * [width, height]
        out.append((int(parts[0]), points.round().astype(np.int32)))
    return out


def face_masks(lines: Iterable[str], width: int, height: int) -> list[tuple[int, np.ndarray]]:
    """정답 줄 → (부류, 그 면의 마스크)."""
    out: list[tuple[int, np.ndarray]] = []
    for cls, points in outlines(lines, width, height):
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [points], 1)
        out.append((cls, mask.astype(bool)))
    return out


def check_sheet(image: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    """자른 장에 정답 줄을 그대로 그린 그림 (두 배로 키움): 모델이 배울 것이 이 그림에 보이는 그대로다."""
    h, w = image.shape[:2]
    big = cv2.resize(image, None, fx=CHECK_SCALE, fy=CHECK_SCALE, interpolation=cv2.INTER_CUBIC)
    gain = 255.0 / max(1, int(np.percentile(big, 99.5)))
    big = np.clip(big * gain, 0, 255).astype(np.uint8)
    for cls, points in outlines(lines, w * CHECK_SCALE, h * CHECK_SCALE):
        cv2.polylines(big, [points], True, COLORS[cls], 1)
    return big


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short(game: str) -> str:
    """판 폴더 이름의 날짜와 시각: 2026-12-23_20-48-22_real-… → 1223-2048 (그 꼴이 아니면 이름 그대로)."""
    m = re.match(r"^\d{4}-(\d\d)-(\d\d)_(\d\d)-(\d\d)-\d\d_", game)
    return f"{m[1]}{m[2]}-{m[3]}{m[4]}" if m else game


KINDS = {"둘레": "around", "위": "top", "옆": "side"}


def view_code(view: str) -> str:
    """보기 이름을 파일 이름에 쓸 글로: jenga/보기/둘레/03 → around03 (cv2는 윈도에서 한글 길에 쓰지 못한다)."""
    parts = view.split("/")
    kind = next((KINDS[p] for p in parts if p in KINDS), "view")
    return kind + re.sub(r"\W", "", parts[-1].encode("ascii", "ignore").decode())


def sideways(lines: Iterable[str]) -> bool:
    """정답 줄에 옆을 향한 면(끝면, 긴 옆면)이 하나라도 있나.

    윗면만 보이는 장은 깊이가 탑의 돌림(세로축 둘레)과 옆 옮김을 가장자리에서만 잡는다. 12-13 06:47 판의 둘레/04에서 고친
    뒤의 테두리가 그림의 블록과 4도쯤 어긋난 것을 봤다 (깊이 맞은 몫은 0.91이었다: 평평한 면은 돌려도 깊이가 같다)."""
    top = str(CLASSES.index("top"))
    return any(line.split()[0] != top for line in lines if line.strip())


def label_look(
    game: Path, out: Path, look: Look, row: dict[str, str], scale: float
) -> tuple[dict[str, Any] | None, str | None]:
    """보기 하나의 장에 정답을 그려 out에 쓴다. (index의 항목, None)이나 (None, 쓰지 않은 까닭)."""
    cv2.setNumThreads(1)  # 여러 프로세스로 나눠 돌 때 프로세스마다 스레드를 여럿 쓰지 않게
    folder = game / "camera/wrist"
    image = cv2.imread(str(folder / row["infrared"]), cv2.IMREAD_COLOR)
    raw = cv2.imread(str(folder / row["depth"]), cv2.IMREAD_UNCHANGED)
    if image is None or raw is None:
        return None, f"{look.view}: 장 {look.frame}의 왼쪽 눈 영상이나 깊이를 못 읽었다"
    depth = raw.astype(np.float32) * scale
    said = Camera(look.camera, lens_of(game, row["mode"]))
    stands = {k: v for k, v in look.boxes.items() if FALLEN not in k}
    sizes = {tuple(v["size_mm"]) for v in stands.values()}
    if len(sizes) != 1:
        return None, f"{look.view}: 트윈의 블록 크기가 하나가 아니다 ({sorted(sizes)})"
    half = np.array(sizes.pop(), float) / 2000.0
    poses = [matrix_of(v["pose"]) for v in stands.values()]
    blocks = [Block(T[:3, 3], T[:3, :3]) for T in poses]
    lo, hi = twin_box(poses, half)
    name = f"g{short(game.name)}_{view_code(look.view)}_{look.frame:06d}"

    def drawn_by(camera: Camera) -> tuple[Any, tuple[int, int, int, int], list[str]] | None:
        """그 카메라로 그린 것, 자를 상자, 정답 줄. 탑이 너무 작게 보이면 None."""
        drawn = render(blocks, half, camera, depth.shape)
        crop = crop_box(drawn)
        return None if crop is None else (drawn, crop, label_lines(drawn, crop))

    def left(lines: Sequence[str], crop: tuple[int, int, int, int], why: str) -> tuple[None, str]:
        """쓰지 않는 장도 겹친 그림은 남긴다 (이름 앞에 left-): 왜 안 쓰는지 눈으로 볼 수 있게."""
        x0, y0, x1, y1 = crop
        sheet = check_sheet(image[y0:y1, x0:x1], lines)
        cv2.imwrite(str(out / "checks" / f"left-{name}.jpg"), sheet)
        return None, f"{look.view} (장 {look.frame}): {why}"

    flat = "옆을 향한 면(끝면, 긴 옆면)이 안 보인다: 깊이로는 탑의 돌림을 잡지 못한다"
    first = drawn_by(said)
    if first is None:
        return None, f"{look.view}: 탑이 장에 너무 작게 보인다"
    if not sideways(first[2]):  # 고치는 데 한 장에 20초 넘게 든다: 쓰지 않을 장은 그 전에 가른다
        return left(first[2], first[1], flat)
    before = agreement(blocks, half, said, depth, lo, hi)
    camera, moved, edge = settle(blocks, half, said, depth, lo, hi)
    if edge:
        return left(
            first[2],
            first[1],
            f"카메라 자세를 고친 양이 끝({SETTLE_MOST[0] * 1000:.0f} mm, {SETTLE_MOST[1]:.0f}도)을 넘었다",
        )
    agree, iou, match = agreement(blocks, half, camera, depth, lo, hi)
    final = drawn_by(camera)
    if final is None:
        return None, f"{look.view}: 탑이 장에 너무 작게 보인다"
    drawn, crop, lines = final
    x0, y0, x1, y1 = crop
    if not sideways(lines):
        return left(lines, crop, flat)
    if match < MATCH_LEAST:
        return left(
            lines,
            crop,
            f"고친 뒤에도 그린 면과 잰 깊이가 맞은 몫이 {match:.2f}다 ({MATCH_LEAST}보다 낮다)",
        )
    sheet = check_sheet(image[y0:y1, x0:x1], lines)
    kept = {
        face["block"]
        for n, face in enumerate(drawn.faces, start=1)
        if (count := int((drawn.ids == n).sum())) >= MIN_PIXELS
        and count >= MIN_VISIBLE * face["area"]
    }
    cv2.imwrite(str(out / "images" / f"{name}.png"), image[y0:y1, x0:x1])
    (out / "labels" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    cv2.imwrite(str(out / "checks" / f"{name}.jpg"), sheet)
    return {
        "name": name,
        "group": f"g{short(game.name)}",
        "view": look.view,
        "run": game.name,
        "fit": round(iou, 3),
        "faces": len(lines),
        "crop": [int(x0), int(y0), int(x1), int(y1)],
        "image_sha256": sha256_file(out / "images" / f"{name}.png"),
        "label_sha256": sha256_file(out / "labels" / f"{name}.txt"),
        # 아래는 판 기록에서 온 것: 사진 판의 정답 묶음에는 없다
        "blocks": len(kept),
        "seen": look.seen,
        "model": look.model,
        "twin": look.twin,
        "agree": round(agree, 3),
        "depth_match": round(match, 3),
        "said_agree": round(before[0], 3),
        "said_depth_match": round(before[2], 3),
        "settle_mm": [round(float(v) * 1000, 1) for v in moved[:3]],
        "settle_deg": [round(float(np.degrees(v)), 2) for v in moved[3:]],
        "washed": look.quality.get("washed"),
        "depth_read": look.quality.get("depth_read"),
        "exposure_us": float(row["exposure_us"]) if row.get("exposure_us") else None,
    }, None


def label_game(game: Path, out: Path, pool: Executor | None = None) -> dict[str, Any]:
    """판 하나의 먼 보기 장마다 정답을 그려 out에 정답 묶음으로 쓴다. 요약을 돌려준다.

    pool을 주면 장마다의 일(카메라 자세 고치기가 한 장에 20초쯤 든다)을 거기에 나눠 맡긴다."""
    looks, left = looks_of(game)
    rows = frame_rows(game)
    meta = json.loads((game / "camera/wrist/meta.json").read_text(encoding="utf-8"))
    scale = float(meta["depth_scale"])
    for part in ("images", "labels", "checks"):
        (out / part).mkdir(parents=True, exist_ok=True)
        for old in (out / part).iterdir():  # 다시 그릴 때 앞 것의 장이 남지 않게
            if old.is_file():
                old.unlink()
    for old in out.glob("score-*.json"):  # 앞 정답으로 잰 것
        old.unlink()
    todo: list[tuple[Look, dict[str, str]]] = []
    for look in looks:
        fallen = sum(FALLEN in k for k in look.boxes)
        row = rows.get(look.frame)
        if fallen:
            left.append(f"{look.view} (장 {look.frame}): 트윈에 떨어진 블록 {fallen}개가 있던 때다")
        elif row is None:
            left.append(f"{look.view}: 장 {look.frame}이 기록에 없다")
        else:
            todo.append((look, row))
    if pool is None:
        done = [label_look(game, out, look, row, scale) for look, row in todo]
    else:
        waits = [pool.submit(label_look, game, out, look, row, scale) for look, row in todo]
        done = [wait.result() for wait in waits]
    index = [item for item, _ in done if item is not None]
    left += [why for _, why in done if why is not None]
    fits = np.array([item["fit"] for item in index]) if index else np.zeros(1)
    agrees = np.array([item["agree"] for item in index]) if index else np.zeros(1)
    summary = {
        "game": game.name,
        "images": len(index),
        "faces": sum(item["faces"] for item in index),
        "fit_median": round(float(np.median(fits)), 3),
        "fit_p10": round(float(np.percentile(fits, 10)), 3),
        "agree_median": round(float(np.median(agrees)), 3),
        "agree_min": round(float(agrees.min()), 3),
        "blocks": sum(item["blocks"] for item in index),
        "seen": sum(item["seen"] for item in index),
        "left": left,
    }
    (out / "index.json").write_text(
        json.dumps(
            {"classes": list(CLASSES), "images": index, "summary": summary},
            ensure_ascii=False,
            indent=0,
        ),
        encoding="utf-8",
    )
    return summary


SIGNS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else 0.0


def meet(
    truth: Sequence[tuple[int, np.ndarray]], found: Sequence[tuple[int, np.ndarray]]
) -> dict[str, Any]:
    """한 장의 정답 면들과 모델 조각들을 견준다.

    faces: 부류마다 [정답 수, 같은 부류의 조각이 `IOU` 넘게 겹친 수]. hits: 정답 면마다 찾았나 (정답 줄의 차례). any_class:
    부류와 상관없이 겹친 조각이 있는 정답 수. found: 모델이 낸 조각 수. alone: 어느 정답과도 겹치지 않은 조각 수 (틀린 조각일
    수도, 너무 작게 보여 정답에서 뺀 면일 수도 있다)."""
    faces = {name: [0, 0] for name in CLASSES}
    hits: list[int] = []
    any_class = 0
    for cls, mask in truth:
        same = max((overlap(mask, m) for c, m in found if c == cls), default=0.0)
        either = max((overlap(mask, m) for _, m in found), default=0.0)
        faces[CLASSES[cls]][0] += 1
        faces[CLASSES[cls]][1] += int(same > IOU)
        hits.append(int(same > IOU))
        any_class += int(either > IOU)
    alone = sum(max((overlap(m, t) for _, t in truth), default=0.0) <= IOU for _, m in found)
    return {
        "faces": faces,
        "hits": hits,
        "any_class": any_class,
        "found": len(found),
        "alone": int(alone),
    }


def total_of(scores: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """장마다의 견줌을 더한다. hit는 같은 부류로 찾은 정답 면 수, share는 그 몫이다."""
    out: dict[str, Any] = {
        "faces": {name: [0, 0] for name in CLASSES},
        "any_class": 0,
        "found": 0,
        "alone": 0,
    }
    for one in scores:
        for name in CLASSES:
            out["faces"][name][0] += one["faces"][name][0]
            out["faces"][name][1] += one["faces"][name][1]
        for key in ("any_class", "found", "alone"):
            out[key] += one[key]
    out["truth"] = sum(v[0] for v in out["faces"].values())
    out["hit"] = sum(v[1] for v in out["faces"].values())
    out["share"] = round(out["hit"] / out["truth"], 3) if out["truth"] else None
    return out


Predict = Callable[[np.ndarray], Sequence[tuple[int, np.ndarray]]]
"""자른 장(BGR) → 모델이 낸 조각들 (부류, 마스크)."""


def score_bundle(bundle: Path, predict: Predict) -> dict[str, Any]:
    """정답 묶음 하나의 장마다 모델을 돌려 정답과 견준다."""
    index = json.loads((bundle / "index.json").read_text(encoding="utf-8"))
    images: dict[str, dict[str, Any]] = {}
    for item in index["images"]:
        name = item["name"]
        image = cv2.imread(str(bundle / "images" / f"{name}.png"), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"{bundle.name}: {name}.png를 못 읽었다")
        h, w = image.shape[:2]
        lines = (bundle / "labels" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        images[name] = meet(face_masks(lines, w, h), predict(image))
    return {
        "images": images,
        "total": total_of(images.values()),
        "blocks": sum(int(item.get("blocks", 0)) for item in index["images"]),
        "seen": sum(int(item.get("seen", 0)) for item in index["images"]),
    }


def told(name: str, version: str, done: dict[str, Any]) -> str:
    total = done["total"]
    each = ", ".join(
        f"{word} {total['faces'][cls][1]}/{total['faces'][cls][0]}"
        for cls, word in zip(CLASSES, ("끝면", "긴 옆면", "윗면"), strict=True)
    )
    return (
        f"{name}: {version}이 먼 보기 {len(done['images'])}장의 정답 면 {total['truth']}개 가운데"
        f" {total['hit']}개를 찾음 ({each}. 부류와 상관없이 겹친 것 {total['any_class']},"
        f" 정답과 안 겹친 조각 {total['alone']}/{total['found']})."
        f" 판 중 인식이 낸 블록 {done['seen']} / 정답이 붙은 블록 {done['blocks']}"
    )


def paired(
    one: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]]
) -> tuple[int, int, float]:
    """같은 장의 같은 정답 면끼리 짝지어, 한쪽만 찾은 면의 수 둘과 우연히 그만큼 갈릴 확률 (`pairs.sign_p`)."""
    from pairs import sign_p

    only_one = only_other = 0
    for name in sorted(set(one) & set(other)):
        for a, b in zip(one[name]["hits"], other[name]["hits"], strict=True):
            only_one += int(a and not b)
            only_other += int(b and not a)
    return only_one, only_other, sign_p(only_one, only_other)


def compare(
    given: Sequence[Path], models: Sequence[Path], params: Path
) -> list[tuple[str, dict[str, dict[str, Any]]]]:
    """정답 묶음들의 장에서 모델마다 정답 면을 몇 개 찾나 재서 찍는다. 모델마다 (판 이름, 장마다의 견줌)을 돌려준다."""
    from horilab_vision.models import load_seg
    from jenga_tower import load_params

    floor = load_params(params / "jenga.toml").look.min_score
    bundles = [b for b in given if (b / "index.json").exists()]
    for bundle in given:
        if bundle not in bundles:
            print(f"{bundle.name}: 정답 묶음이 아니다 (index.json이 없다)")
    every: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for folder in models:
        spec, model = load_seg(folder)

        def predict(image: np.ndarray, model: Any = model) -> list[tuple[int, np.ndarray]]:
            pieces = model.predict(image, threshold=floor)
            return [(p.cls, p.mask) for p in pieces if p.score >= floor]

        images: dict[str, dict[str, Any]] = {}
        blocks = seen = 0
        for bundle in bundles:
            done = score_bundle(bundle, predict)
            record = {"model": spec.version, "min_score": floor, "iou": IOU, **done}
            (bundle / f"score-{spec.sha256[:12]}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=0), encoding="utf-8"
            )
            images |= {f"{bundle.name}/{k}": v for k, v in done["images"].items()}
            blocks, seen = blocks + done["blocks"], seen + done["seen"]
            print(told(bundle.name, spec.version, done))
        if len(bundles) > 1:
            both = {
                "images": images,
                "total": total_of(images.values()),
                "blocks": blocks,
                "seen": seen,
            }
            print(told(f"판 {len(bundles)}개 모두", spec.version, both))
        every.append((spec.version, images))
        del model
    for (name_a, one), (name_b, other) in itertools.pairwise(every):
        only_a, only_b, p = paired(one, other)
        print(
            f"같은 면끼리: {name_a}만 찾은 면 {only_a}, {name_b}만 찾은 면 {only_b}"
            f" | 우연히 이만큼 갈릴 확률 {p:.3f}"
        )
    return every


def score(a: argparse.Namespace) -> None:
    compare(a.bundles, a.model, a.params)


def take(a: argparse.Namespace) -> None:
    """다시 가르친 모델을 받아, 가르칠 때 넣지 않은 판의 장에서 판에 쓰는 모델과 같은 면끼리 견준다.

    더 많이 찾으면 후보로 적는다 (`candidate.txt`: 다음 판 뒤에 `after.sh`가 그 판의 처음 보는 장에서 둘을 나란히 잰다).
    판에 쓰는 모델(`models/far-view`)은 바꾸지 않는다: 그것은 사람이 정한다."""
    record_file = a.bundles / "train.json"
    if not record_file.exists():
        raise SystemExit(f"다시 가르치는 일을 넣은 적이 없다: {record_file}")
    record = json.loads(record_file.read_text(encoding="utf-8"))
    taken_file = a.bundles / "take.json"
    taken = json.loads(taken_file.read_text(encoding="utf-8")) if taken_file.exists() else {}
    if taken.get("dataset") == record["dataset"] and not a.again:
        print(
            f"이 모델은 이미 받아 견줬다 ({taken['at']}): {taken['base']}만 찾은 면 {taken['only_base']},"
            f" {taken['new']}만 찾은 면 {taken['only_new']}"
        )
        return
    dest = a.bundles / "models" / str(record["fingerprint"])[:12]
    pulled = subprocess.run(
        [sys.executable, "-m", "horilab_pipeline", "pull-model", EXPERIMENT, "--to", str(dest)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    # 받는 명령의 글에는 집 안 주소가 찍힐 수 있어 화면에 그대로 내지 않는다
    (a.bundles / "take-pull.log").write_text(pulled.stdout + pulled.stderr, encoding="utf-8")
    spec_file = dest / "spec.json"
    if pulled.returncode != 0 or not spec_file.exists():
        raise SystemExit(
            f"모델을 받지 못했다 (가르치는 일이 아직 안 끝났을 수 있다): {a.bundles / 'take-pull.log'}"
        )
    source = json.loads(spec_file.read_text(encoding="utf-8")).get("source", {})
    if source.get("dataset") != record["dataset"]:
        raise SystemExit(
            f"받은 모델은 다른 데이터셋 판({source.get('dataset')})으로 가르친 것이다:"
            f" 이번 일({record['dataset']})이 아직 안 끝났다"
        )
    tests = [a.bundles / name for name in record["test"]]
    tests = [b for b in tests if (b / "index.json").exists()]
    if not tests:
        raise SystemExit("견줄 판(가르칠 때 넣지 않은 판)의 정답 묶음이 없다")
    (base, one), (new, other) = compare(tests, [a.base, dest], a.params)
    only_base, only_new, p = paired(one, other)
    total_base, total_new = total_of(one.values()), total_of(other.values())
    better = only_new > only_base
    done = {
        "base": base,
        "new": new,
        "folder": str(dest),
        "mlflow_run": source.get("mlflow_run"),
        "dataset": record["dataset"],
        "tests": [b.name for b in tests],
        "images": len(one),
        "faces": total_base["truth"],
        "hit_base": total_base["hit"],
        "hit_new": total_new["hit"],
        "only_base": only_base,
        "only_new": only_new,
        "p": round(p, 4),
        "candidate": better,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    taken_file.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    if better:
        (a.bundles / "candidate.txt").write_text(dest.as_posix(), encoding="utf-8")
        print(f"후보로 적음: {dest} (다음 판 뒤에 그 판의 장에서 판에 쓰는 모델과 나란히 잰다)")
    else:
        print("후보로 적지 않음: 넣지 않은 판의 장에서 판에 쓰는 모델보다 더 찾지 못했다")


def use(a: argparse.Namespace) -> None:
    """판에 쓰는 모델 폴더(`models/far-view`)의 모델을 바꾼다. 바꿀지는 견준 숫자를 보고 사람이 정하고, 그 뒤에 친다.

    모델 폴더를 안 주면 후보(`candidate.txt`)를, `--back`이면 앞서 쓰던 것(`previous.txt`)을 넣는다. 쓰던 것은 옆에 지문 이름의
    폴더(`far-view-<지문 12자>`)로 남기고 `previous.txt`에 적는다: 되돌릴 때와, 판 뒤에 그 판의 새 장에서 둘을 나란히 잴 때
    쓴다 (`after.sh`). 바꾼 때와 앞뒤 모델은 `used.json`에 쌓인다. 판이 도는 동안에는 치지 않는다 (인식 모듈은 뜰 때 한 번 읽는다)."""
    import shutil

    from horilab_vision.spec import checked_weights

    previous_file, candidate_file = a.bundles / "previous.txt", a.bundles / "candidate.txt"
    if a.back:
        if not previous_file.exists():
            raise SystemExit(f"되돌릴 모델이 없다 ({previous_file}이 없다)")
        chosen = Path(previous_file.read_text(encoding="utf-8").strip())
    elif a.model is not None:
        chosen = a.model
    elif candidate_file.exists():
        chosen = Path(candidate_file.read_text(encoding="utf-8").strip())
    else:
        raise SystemExit(
            "넣을 모델이 없다: 모델 폴더를 주거나, take가 후보(candidate.txt)를 적은 뒤에 친다"
        )
    try:
        new, _ = checked_weights(chosen)
        old, _ = checked_weights(a.live)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"모델을 바꾸지 않았다: {error}") from error
    if new.sha256 == old.sha256:
        print(f"이미 판에 쓰는 모델이다: {old.version}")
        return
    kept = a.live.with_name(f"{a.live.name}-{old.sha256[:12]}")
    if not kept.exists():
        shutil.copytree(a.live, kept)
    coming, going = (
        a.live.with_name(a.live.name + ".coming"),
        a.live.with_name(a.live.name + ".going"),
    )
    for stale in (coming, going):
        if stale.exists():
            shutil.rmtree(stale)
    shutil.copytree(chosen, coming)
    checked_weights(coming)  # 옮긴 것의 지문을 다시 본 뒤에 갈아 끼운다
    a.live.rename(going)
    coming.rename(a.live)
    shutil.rmtree(going)
    previous_file.write_text(kept.as_posix(), encoding="utf-8")
    if candidate_file.exists():
        named = Path(candidate_file.read_text(encoding="utf-8").strip())
        if named.resolve() == chosen.resolve():
            candidate_file.unlink()  # 후보가 판에 쓰는 모델이 됐다
    used_file = a.bundles / "used.json"
    used = json.loads(used_file.read_text(encoding="utf-8")) if used_file.exists() else []
    used.append(
        {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "from": old.version,
            "to": new.version,
            "experiment": new.source.get("experiment"),
            "folder": chosen.as_posix(),
        }
    )
    used_file.write_text(json.dumps(used, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"판에 쓰는 모델을 바꿈: {old.version} → {new.version} ({a.live})."
        f" 앞의 것은 {kept}에 있다 (되돌리기: vision.sh back)"
    )


def train(a: argparse.Namespace) -> None:
    from horilab_archive.nas import Nas
    from horilab_archive.settings import Settings
    from horilab_pipeline.learn_steps import dataset_step
    from horilab_pipeline.steps import StepContext

    # 나눔(재는 데만 쓸 판, 넣지 않을 판)은 명령에 안 주면 지난번에 적어 둔 것을 쓴다: 판 뒤에는 인자 없이 친다
    kept_file = a.bundles / "split.json"
    kept = json.loads(kept_file.read_text(encoding="utf-8")) if kept_file.exists() else {}
    held = list(a.hold if a.hold is not None else kept.get("hold", []))
    tests = list(a.test if a.test is not None else kept.get("test", []))
    nas = Nas.from_settings(Settings.load())
    base = json.loads(nas.read_text(BASE_DATASET))
    others = {i.get("labels") or base["labels"] for i in base["train"] + base["val"]}
    sources = [base["labels"], *sorted(others - {base["labels"]})]
    hold = list(base["hold_out"])
    used: list[str] = []
    images = 0
    for bundle in sorted(b for b in a.bundles.iterdir() if (b / "index.json").exists()):
        index = json.loads((bundle / "index.json").read_text(encoding="utf-8"))
        if not index["images"] or bundle.name in tests:
            continue
        if not a.dry:
            nas.copy_up(bundle, f"{NAS_LABELS}/{bundle.name}")
        sources.append(f"{NAS_LABELS}/{bundle.name}")
        used.append(bundle.name)
        images += len(index["images"])
        if bundle.name in held:
            hold += sorted({str(item["group"]) for item in index["images"]})
    missing = sorted(set(held) - set(used))
    if missing:
        raise SystemExit(f"빼 두려는 판의 정답 묶음이 없다: {missing}")
    print(
        f"실물 판 {len(used)}개의 먼 보기 {images}장을 더한다 (재는 데만 쓰는 판 {len(held)}, 넣지 않는 판 {len(tests)})"
    )
    if a.dry:
        print("정답 묶음:", sources)
        print("빼 둔 무리:", hold)
        return
    kept_file.write_text(
        json.dumps({"hold": held, "test": tests}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    made = dataset_step(
        {"labels": sources, "hold_out": hold, "name": DATASETS, "min_fit": base["min_fit"]},
        StepContext(0, 1, "vision_again"),
    )
    print(f"데이터셋 판 {made['dataset']}: 가르칠 장 {made['train']}, 재는 장 {made['val']}")
    record_file = a.bundles / "train.json"
    last = json.loads(record_file.read_text(encoding="utf-8")) if record_file.exists() else {}
    if last.get("fingerprint") == made["fingerprint"] and last.get("queued") and not a.again:
        print(f"이 데이터셋 판으로 가르치는 일은 이미 넣었다 ({last['at']}): 새로 더한 장이 없다")
        return
    job = {"dataset": made["dataset"], **TRAIN, "experiment": EXPERIMENT}
    queued = subprocess.run(
        [
            sys.executable,
            "-m",
            "horilab_pipeline",
            "enqueue",
            "train-seg",
            "--nas-files",
            "--gpu-mem-gb",
            "8",
            "--max-attempts",
            "1",
            "--args",
            json.dumps(job),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    said = (queued.stdout + queued.stderr).strip().splitlines()
    done = [line for line in said if "넣었다" in line]
    # 넣는 명령의 글에는 집 안 주소가 찍힐 수 있어 화면에 그대로 내지 않는다 (build/ 안의 파일에만 둔다)
    (a.bundles / "train-enqueue.log").write_text("\n".join(said), encoding="utf-8")
    print(
        "\n".join(done)
        or f"일을 넣지 못했다 (코드 {queued.returncode}): {a.bundles / 'train-enqueue.log'}"
    )
    record = {
        **made,
        "games": used,
        "hold": held,
        "test": tests,
        "job": job,
        "queued": done,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    record_file.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    if queued.returncode != 0 or not done:
        raise SystemExit(queued.returncode or 1)


def labels(a: argparse.Namespace) -> None:
    games = list(a.games)
    if a.book:
        games += [Path(r["game"]) for r in json.loads(a.book.read_text(encoding="utf-8"))]
    todo: list[tuple[Path, Path]] = []
    for game in games:
        out = a.out / game.name
        if (out / "index.json").exists() and not a.again:
            continue
        if not (game / "moves.jsonl").exists() or not (game / "camera/wrist").is_dir():
            print(f"{game.name}: 판 기록이나 손목 카메라 장이 없다")
            continue
        todo.append((game, out))
    if a.jobs <= 1 or not todo:
        for game, out in todo:
            told_game(game, out, label_game(game, out))
        return
    # 판마다 스레드 하나가 그 판의 장들을 프로세스들에 맡기고 기다린다: 판이 여럿이어도 프로세스가 쉬지 않는다
    with (
        ProcessPoolExecutor(max_workers=a.jobs) as pool,
        ThreadPoolExecutor(max_workers=len(todo)) as threads,
    ):
        waits = [threads.submit(label_game, game, out, pool) for game, out in todo]
        for (game, out), wait in zip(todo, waits, strict=True):
            told_game(game, out, wait.result())


def told_game(game: Path, out: Path, done: dict[str, Any]) -> None:
    for line in done["left"][:3]:
        print(f"  뺌: {game.name} {line}")
    if len(done["left"]) > 3:
        print(f"  뺌: {game.name} … 모두 {len(done['left'])}장 (index.json의 summary.left)")
    print(
        f"{game.name}: 먼 보기 {done['images']}장에 정답을 그림 (면 {done['faces']}개,"
        f" 윤곽이 맞은 정도의 가운데 값 {done['fit_median']}, 깊이와 겹친 몫의 가운데 값"
        f" {done['agree_median']}, 가장 낮은 장 {done['agree_min']})."
        f" 판 중 인식이 낸 블록 {done['seen']} / 정답이 붙은 블록 {done['blocks']} → {out}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="실물 판의 먼 보기 장에 탑 트윈으로 정답을 그린다")
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("labels")
    p.set_defaults(run=labels)
    p.add_argument("games", type=Path, nargs="*", help="판 폴더들")
    p.add_argument("--book", type=Path, help="실물 판의 장부 (real-runs.json): 거기 적힌 판들")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--again", action="store_true", help="이미 그린 판도 다시 그린다")
    p.add_argument(
        "--jobs",
        type=int,
        default=6,
        help="장들을 나눠 맡을 프로세스 수 (한 장에 20초쯤 든다. 1이면 나누지 않는다)",
    )
    p = sub.add_parser("score")
    p.set_defaults(run=score)
    p.add_argument("bundles", type=Path, nargs="+", help="정답 묶음 폴더들 (labels가 쓴 것)")
    p.add_argument(
        "--model",
        type=Path,
        action="append",
        required=True,
        help="분할 모델 폴더 (가중치와 spec.json). 둘을 주면 같은 정답 면끼리 짝지어 견준다",
    )
    p.add_argument(
        "--params",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "params",
        help="값 파일 폴더",
    )
    p = sub.add_parser("train")
    p.set_defaults(run=train)
    p.add_argument(
        "--bundles", type=Path, required=True, help="판마다 정답 묶음이 든 폴더 (labels의 --out)"
    )
    p.add_argument(
        "--hold",
        nargs="*",
        help="가르치는 동안 재는 데만 쓸 판 이름들 (안 주면 지난번에 <bundles>/split.json에 적어 둔 것)",
    )
    p.add_argument(
        "--test",
        nargs="*",
        help="넣지 않을 판 이름들: 끝난 뒤 score로 견줄 장 (안 주면 지난번에 적어 둔 것)",
    )
    p.add_argument("--dry", action="store_true", help="올리지도 넣지도 않고 무엇을 할지만 찍는다")
    p.add_argument(
        "--again", action="store_true", help="같은 데이터셋 판으로 이미 넣었어도 다시 넣는다"
    )
    p = sub.add_parser("take")
    p.set_defaults(run=take)
    p.add_argument(
        "--bundles", type=Path, required=True, help="판마다 정답 묶음이 든 폴더 (train에 준 것)"
    )
    p.add_argument("--base", type=Path, required=True, help="판에 쓰는 모델 폴더 (models/far-view)")
    p.add_argument("--again", action="store_true", help="이미 받아 견준 모델도 다시 받아 견준다")
    p.add_argument(
        "--params",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "params",
        help="값 파일 폴더",
    )
    p = sub.add_parser("use")
    p.set_defaults(run=use)
    p.add_argument(
        "model", type=Path, nargs="?", help="넣을 모델 폴더 (안 주면 후보: candidate.txt)"
    )
    p.add_argument(
        "--bundles", type=Path, required=True, help="판마다 정답 묶음이 든 폴더 (train에 준 것)"
    )
    p.add_argument("--live", type=Path, required=True, help="판에 쓰는 모델 폴더 (models/far-view)")
    p.add_argument("--back", action="store_true", help="앞서 쓰던 모델로 되돌린다 (previous.txt)")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
