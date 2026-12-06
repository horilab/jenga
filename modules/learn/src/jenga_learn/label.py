"""정답 그리기 단계 label-tower (jenga 0006의 6, 0008의 2의 2): NAS의 사진 판에서 먼 보기 장마다 정답을 그려 NAS에 남긴다.

재료(args.source, NAS 폴더):
- layout.json: 단계마다 블록 자리 (2026-12-05 사진 판은 build/photo-session.json 그대로: steps[n].blocks의 center_mm, R).
- poses/*.json: 버티기마다 카메라 자세와 장 (그날 horibot 쪽 도구가 관절 각과 보정으로 셈한 것. note는 "<단계>단계 <보기>",
  frames는 NAS 경로). 가까운 보기(C)는 손가락이 화면을 가려 쓰지 않는다.
나가는 것(args.out, NAS 폴더): images/<이름>.png(탑 둘레로 자른 왼쪽 눈 영상), labels/<이름>.txt(YOLO 분할 꼴),
index.json(장마다 무리, 맞은 정도, 지문), checks/(사람이 볼 겹친 그림 몇 장).
"""

from __future__ import annotations

import json
import re
import tempfile
from collections import defaultdict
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
from jenga_learn.render import (
    CLASSES,
    Block,
    Camera,
    crop_box,
    fit,
    foreground,
    label_lines,
    render,
)

NOTE = re.compile(r"(\d+)단계 ([A-Z])(\d)$")
# 블록 가운데가 탑 가운데에서 이 안이면 탑 안의 블록이다 (밖의 블록은 손으로 놓은 자리를 믿을 수 없어 그리지 않는다)
TOWER_HALF = 0.078
CHECK_EVERY = 30  # 겹친 그림을 남길 간격 (장 수)


def blocks_of(layout: dict[str, Any], stage: int) -> list[Block]:
    step = next(s for s in layout["steps"] if s["n"] == stage)
    center = np.array(layout["tower"]["center_mm"], float) / 1000
    out = []
    for b in step["blocks"]:
        c = np.array(b["center_mm"], float) / 1000
        if np.all(np.abs(c[:2] - center) < TOWER_HALF):
            out.append(Block(c, np.array(b["R"], float).reshape(3, 3)))
    return out


def far_holds(poses: dict[str, Any]) -> list[tuple[int, str, dict[str, Any]]]:
    """(단계, 보기, 버티기). 가까운 보기(C)와 장이 없는 버티기는 뺀다."""
    out = []
    for hold in poses["holds"]:
        found = NOTE.match(hold["note"])
        if found and found.group(2) != "C" and hold["frames"]:
            out.append((int(found.group(1)), found.group(2) + found.group(3), hold))
    return out


def frame_files(color: str) -> tuple[str, str, str]:
    """가운데 장의 (NAS 폴더, 왼쪽 눈 영상 파일, 깊이 파일)."""
    folder, _, name = color.rpartition("/")
    return folder, name.replace("_color", "_infrared"), name.replace("_color", "_depth")


def overlay(image: np.ndarray, ids: np.ndarray, faces: list[dict]) -> np.ndarray:
    """면 가장자리를 부류 색으로 그린 그림 (끝면 초록, 긴 옆면 주황, 윗면 파랑)."""
    out = image.copy()
    colors = [(0, 255, 0), (0, 160, 255), (255, 80, 80)]
    kernel = np.ones((3, 3), np.uint8)
    for number, face in enumerate(faces, start=1):
        edge = cv2.morphologyEx((ids == number).astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
        out[edge > 0] = colors[face["cls"]]
    gain = 255.0 / max(1, int(np.percentile(out, 99.5)))
    return np.clip(out * gain, 0, 255).astype(np.uint8)


def label_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    nas = Nas.from_settings(Settings.load())
    source, target = str(args["source"]), str(args["out"])
    with tempfile.TemporaryDirectory(prefix=f"horilab-label-{ctx.job_id}-") as tmp:
        work = Path(tmp)
        nas.copy_down(source, work / "source")
        layout = json.loads((work / "source" / "layout.json").read_text(encoding="utf-8"))
        half = np.array(layout["block_size_mm"], float) / 1000 / 2
        out = work / "out"
        for part in ("images", "labels", "checks"):
            (out / part).mkdir(parents=True)
        index: list[dict[str, Any]] = []
        for pose_file in sorted((work / "source" / "poses").glob("*.json")):
            poses = json.loads(pose_file.read_text(encoding="utf-8"))
            K = np.array(poses["lens"]["1280x720"]["Kd"], float)
            holds = far_holds(poses)
            wanted: dict[str, list[str]] = defaultdict(list)
            for _, _, hold in holds:
                folder, ir, depth = frame_files(hold["frames"][len(hold["frames"]) // 2])
                wanted[folder] += [ir, depth]
            for folder, files in wanted.items():
                nas.copy_down(folder, work / "frames" / folder, files)
            for number, (stage, view, hold) in enumerate(holds):
                folder, ir, depth_name = frame_files(hold["frames"][len(hold["frames"]) // 2])
                image = cv2.imread(str(work / "frames" / folder / ir), cv2.IMREAD_COLOR)
                raw = cv2.imread(str(work / "frames" / folder / depth_name), cv2.IMREAD_UNCHANGED)
                if image is None or raw is None:
                    continue
                depth = raw.astype(np.float32) * float(poses["depth_scale"])
                camera = Camera(np.array(hold["T_cam"], float), K)
                blocks = blocks_of(layout, stage)
                center = np.array(layout["tower"]["center_mm"], float) / 1000
                fg = foreground(depth, camera, center - TOWER_HALF, center + TOWER_HALF)
                shift, iou = fit(blocks, half, camera, fg)
                drawn = render(blocks, half, camera, depth.shape, shift)
                crop = crop_box(drawn)
                if crop is None:
                    continue
                x0, y0, x1, y1 = crop
                clock = re.search(r"_(\d{6})_", pose_file.stem)
                name = f"s{stage:02d}_{view}_{clock.group(1) if clock else pose_file.stem}_{number:03d}"
                lines = label_lines(drawn, crop)
                cv2.imwrite(str(out / "images" / f"{name}.png"), image[y0:y1, x0:x1])
                (out / "labels" / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
                index.append(
                    {
                        "name": name,
                        "group": f"s{stage:02d}",
                        "view": view,
                        "run": pose_file.stem,
                        "fit": round(iou, 3),
                        "shift_mm": [round(s * 1000, 1) for s in shift],
                        "faces": len(lines),
                        "image_sha256": sha256_file(out / "images" / f"{name}.png"),
                        "label_sha256": sha256_file(out / "labels" / f"{name}.txt"),
                    }
                )
                if len(index) % CHECK_EVERY == 1:
                    sheet = overlay(image, drawn.ids, drawn.faces)[y0:y1, x0:x1]
                    cv2.imwrite(str(out / "checks" / f"{name}.png"), sheet)
        fits = np.array([item["fit"] for item in index]) if index else np.zeros(1)
        summary = {
            "images": len(index),
            "faces": sum(item["faces"] for item in index),
            "fit_median": float(np.median(fits)),
            "fit_p10": float(np.percentile(fits, 10)),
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


def after_label(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """정답 묶음마다 데이터셋 판을 하나 만든다. 판의 설정은 label 일의 args.dataset에 적어 둔다."""
    settings = dict(job.args.get("dataset") or {})
    if not settings:
        return []
    return [NextJob("dataset", {"labels": result["labels"], **settings}, needs={"nas_files": 1})]
