"""정답 그리기 단계 label-table (jenga 0006의 6, 0008의 2의 2): 책상에 놓인 블록을 찍은 버티기마다 깊이로 상자를 맞춰
정답을 그려 NAS에 남긴다 (셈은 jenga_learn.table).

재료(args.source, NAS 폴더): poses/<장면>.json. 버티기마다 note("<장면>-<보기>"), frames(그 버티기 장들의 컬러 파일 NAS
경로, 왼쪽 눈 영상과 깊이는 이름의 _color를 바꾼 것), T_cam(팔이 아는 카메라 → 셀)과, 장면의 lens, depth_scale.
나가는 것(args.out, NAS 폴더): label-tower와 같은 꼴. images/<이름>.png(설명 못 한 곳을 덮은 왼쪽 눈 영상 전체),
labels/<이름>.txt, index.json(장마다 무리, 맞은 정도, 지문, 덮은 몫), checks/(겹친 그림).
무리: 집는 자리 보기는 장면(args.prefix-장면), 탑 자리 보기는 장면과 상관없이 args.prefix-tower다. 탑 자리 블록은
장면마다 같은 자리에 두어 장이 거의 같으므로, 장면을 통째로 빼 두어도 평가에 새지 않게 한다.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from horilab_archive.db import Conn
from horilab_archive.nas import Nas
from horilab_archive.settings import Settings
from horilab_learn.datasets import sha256_file
from horilab_pipeline.flow import NextJob
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import StepContext
from horilab_vision.table import stacked_depth
from jenga_learn.render import CLASSES
from jenga_learn.table import View, gripper_mask, label_view

BLOCK_MM = (75.0, 25.0, 18.17)  # 길이, 폭, 두께 (잰 두께, jenga 0006의 배경)
CHECK_EVERY = 5


def frame_files(color: str) -> tuple[str, str, str]:
    """(NAS 폴더, 왼쪽 눈 영상, 깊이) 파일 이름."""
    folder, _, name = color.rpartition("/")
    return folder, name.replace("_color", "_infrared"), name.replace("_color", "_depth")


def table_holds(poses: dict[str, Any]) -> list[dict[str, Any]]:
    """장이 있는 버티기 가운데 집는 자리와 탑 자리를 본 것 (준비 자세는 방을 본다)."""
    return [
        h
        for h in poses["holds"]
        if h["frames"] and ("-pick-" in h["note"] or "-tower-" in h["note"])
    ]


def load(frames_dir: Path, hold: dict[str, Any], K: np.ndarray, scale: float) -> View | None:
    depths = []
    for color in hold["frames"]:
        folder, _, depth_name = frame_files(color)
        raw = cv2.imread(str(frames_dir / folder / depth_name), cv2.IMREAD_UNCHANGED)
        if raw is not None:
            depths.append(raw.astype(np.float32) * scale)
    folder, ir_name, _ = frame_files(hold["frames"][len(hold["frames"]) // 2])
    ir = cv2.imread(str(frames_dir / folder / ir_name), cv2.IMREAD_GRAYSCALE)
    if ir is None or not depths:
        return None
    return View(ir, stacked_depth(depths), K, np.array(hold["T_cam"], float))


def _label(job: tuple[str, View, np.ndarray, tuple[float, float, float]]) -> tuple[str, Any]:
    name, view, gripper, block = job
    try:
        return name, label_view(view, gripper, block)
    except ValueError as error:  # 책상 평면을 못 찾은 장
        return name, str(error)


def overlay(image: np.ndarray, labeled: Any) -> np.ndarray:
    """면 가장자리를 부류 색으로 (끝면 초록, 긴 옆면 주황, 윗면 파랑), 덮은 곳은 붉게."""
    out = image.copy()
    gain = 255.0 / max(1, int(np.percentile(out, 99.5)))
    out = np.clip(out * gain, 0, 255).astype(np.uint8)
    out[labeled.holes] = (0.5 * out[labeled.holes] + np.array([0, 0, 127])).astype(np.uint8)
    colors = [(0, 255, 0), (0, 160, 255), (255, 80, 80)]
    kernel = np.ones((3, 3), np.uint8)
    ids = labeled.drawn.ids
    for number, face in enumerate(labeled.drawn.faces, start=1):
        edge = cv2.morphologyEx((ids == number).astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
        out[edge > 0] = colors[face["cls"]]
    return out


def label_table_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    nas = Nas.from_settings(Settings.load())
    source, target = str(args["source"]), str(args["out"])
    prefix = str(args.get("prefix") or source.rstrip("/").rpartition("/")[2])
    wanted_scenes = set(args.get("scenes") or [])
    block = tuple(v / 1000 for v in args.get("block_mm", BLOCK_MM))
    assert len(block) == 3
    with tempfile.TemporaryDirectory(prefix=f"horilab-label-table-{ctx.job_id}-") as tmp:
        work = Path(tmp)
        nas.copy_down(source, work / "source")
        out = work / "out"
        for part in ("images", "labels", "checks"):
            (out / part).mkdir(parents=True)
        index: list[dict[str, Any]] = []
        skipped: list[str] = []
        for pose_file in sorted((work / "source" / "poses").glob("*.json")):
            scene = pose_file.stem
            if wanted_scenes and scene not in wanted_scenes:
                continue
            poses = json.loads(pose_file.read_text(encoding="utf-8"))
            K = np.array(poses["lens"]["1280x720"]["Kd"], float)
            scale = float(poses["depth_scale"])
            holds = table_holds(poses)
            files: dict[str, list[str]] = defaultdict(list)
            for hold in holds:
                for color in hold["frames"]:
                    folder, ir, depth = frame_files(color)
                    files[folder] += [ir, depth]
            for folder, names in files.items():
                nas.copy_down(folder, work / "frames" / folder, sorted(set(names)))
            views = {h["note"]: load(work / "frames", h, K, scale) for h in holds}
            views = {k: v for k, v in views.items() if v is not None}
            if not views:
                continue
            gripper = gripper_mask([v.ir for v in views.values()])
            jobs = [(note, v, gripper, block) for note, v in views.items()]
            with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
                results = list(pool.map(_label, jobs))
            for note, labeled in results:
                if isinstance(labeled, str):
                    skipped.append(f"{note}: {labeled}")
                    continue
                view = note.removeprefix(f"{scene}-")
                name = f"{prefix}_{scene}_{view}"
                group = f"{prefix}-tower" if view.startswith("tower") else f"{prefix}-{scene}"
                cv2.imwrite(str(out / "images" / f"{name}.png"), labeled.image)
                (out / "labels" / f"{name}.txt").write_text(
                    "\n".join(labeled.lines), encoding="utf-8"
                )
                index.append(
                    {
                        "name": name,
                        "group": group,
                        "view": view,
                        "run": scene,
                        "fit": round(labeled.fit, 3),
                        "faces": len(labeled.lines),
                        "blocks": labeled.blocks,
                        "masked": round(labeled.masked, 3),
                        "agree": round(labeled.agree, 3),
                        "image_sha256": sha256_file(out / "images" / f"{name}.png"),
                        "label_sha256": sha256_file(out / "labels" / f"{name}.txt"),
                    }
                )
                if len(index) % CHECK_EVERY == 1 or labeled.fit == 0.0:
                    cv2.imwrite(
                        str(out / "checks" / f"{name}.jpg"), overlay(labeled.image, labeled)
                    )
        fits = np.array([item["fit"] for item in index]) if index else np.zeros(1)
        summary = {
            "images": len(index),
            "faces": sum(item["faces"] for item in index),
            "fit_median": float(np.median(fits)),
            "fit_p10": float(np.percentile(fits, 10)),
            "unusable": int((fits == 0).sum()),
            "skipped": skipped,
        }
        (out / "index.json").write_text(
            json.dumps(
                {"classes": list(CLASSES), "images": index, "summary": summary},
                ensure_ascii=False,
                indent=0,
            ),
            encoding="utf-8",
        )
        nas.copy_up(out, target)
    return {"labels": target} | summary


def after_label_table(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """정답 묶음마다 데이터셋 판을 하나 만든다. args.dataset의 with에 적은 정답 묶음(탑 정답 등)과 합친다."""
    settings = dict(job.args.get("dataset") or {})
    if not settings:
        return []
    also = [str(path) for path in settings.pop("with", [])]
    return [
        NextJob(
            "dataset", {"labels": [*also, result["labels"]], **settings}, needs={"nas_files": 1}
        )
    ]
