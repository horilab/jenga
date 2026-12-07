"""정답 고치기 단계 (jenga 0010의 6): cvat-send, cvat-receive와 그 단계 잇기.

cvat-send (args): labels(정답 묶음의 NAS 자리), project(CVAT 프로젝트 이름), count(고칠 장 수, 맞은 정도가 낮은 차례,
기본 20) 또는 names(장 이름 목록), colors(부류 → "#rrggbb", 프로젝트를 처음 만들 때만), brighten(보일 장만 밝게).
NAS의 원본은 건드리지 않고, 일감이 끝나면 cvat-receive가 단계 잇기로 들어간다.

cvat-receive: 끝낸 장을 하나씩 받아 새 정답 묶음 <labels>-fix-<보낸 일 번호>에 더한다 (images/, labels/,
index.json). 목록 줄은 정답 묶음과 같은 꼴(name, group, fit, image_sha256, label_sha256)에 저절로 그린 정답과의
차이(diff)와 그때의 맞은 정도(auto_fit)를 더한다. 사람이 고친 장의 fit은 1이다. 남은 장이 있거나 CVAT에 못 붙으면
기다린다 (steps.Wait). 다 받으면 CVAT 일감을 지운다. 사용자가 CVAT에서 일감을 지웠으면 받은 장까지로 끝낸다.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import urllib3
from cvat_sdk.api_client.exceptions import ApiException, NotFoundException

from horilab_annotate import cvat
from horilab_annotate.convert import (
    difference,
    polygons_to_yolo,
    shapes_to_polygons,
    yolo_to_polygons,
)
from horilab_archive.db import Conn
from horilab_archive.nas import Nas, RcloneError
from horilab_archive.settings import Settings
from horilab_pipeline.flow import NextJob
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import StepContext, Wait

# 받기가 CVAT를 다시 보는 간격 (사람이 장을 끝내면 이 안에 NAS로 간다)
RECEIVE_EVERY_S = 300.0
# CVAT 서버가 잠깐 없을 때(다시 켜는 중 등) 받는 답
SERVER_DOWN = {502, 503, 504}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle_name(labels: str) -> str:
    return labels.rstrip("/").rsplit("/", 1)[-1]


def choose(images: Sequence[dict[str, Any]], count: int, names: Sequence[str] | None) -> list[str]:
    """고칠 장: 이름을 주면 그 장들, 아니면 맞은 정도가 낮은 차례로 count장 (같으면 이름 차례)."""
    known = {str(item["name"]) for item in images}
    if names:
        missing = [n for n in names if n not in known]
        if missing:
            raise ValueError(f"정답 묶음에 없는 장: {missing[:5]}")
        return list(dict.fromkeys(names))
    ordered = sorted(images, key=lambda item: (float(item.get("fit", 0.0)), str(item["name"])))
    return [str(item["name"]) for item in ordered[:count]]


def brighter(source: Path, target: Path) -> Path:
    """보일 장만 밝게 (어두운 적외선 장). 크기는 그대로라 좌표가 바뀌지 않는다. NAS의 원본은 그대로다."""
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"장을 읽지 못했다: {source}")
    gain = 255.0 / max(1, int(np.percentile(image, 99.5)))
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), np.clip(image * gain, 0, 255).astype(np.uint8))
    return target


def _setup() -> tuple[Settings, Nas]:
    settings = Settings.load()
    return settings, Nas.from_settings(settings)


def send_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    settings, nas = _setup()
    labels = str(args["labels"]).rstrip("/")
    project = str(args["project"])
    index = json.loads(nas.read_text(f"{labels}/index.json"))
    classes = [str(c) for c in index["classes"]]
    chosen = choose(index["images"], int(args.get("count", 20)), args.get("names"))
    if not chosen:
        raise ValueError("보낼 장이 없다")
    name = f"{bundle_name(labels)} 고치기 {len(chosen)}장 (일 {ctx.job_id})"
    with tempfile.TemporaryDirectory(prefix=f"horilab-cvat-{ctx.job_id}-") as tmp:
        work = Path(tmp)
        files = [f"images/{n}.png" for n in chosen] + [f"labels/{n}.txt" for n in chosen]
        nas.copy_down(labels, work, files)
        images = [work / "images" / f"{n}.png" for n in chosen]
        if args.get("brighten"):
            images = [brighter(path, work / "show" / path.name) for path in images]
        with cvat.connect(settings) as client:
            project_id, label_ids = cvat.project_labels(
                client, project, classes, dict(args.get("colors") or {})
            )
            cvat.remove_tasks(client, project_id, name)  # 앞 시도가 만들다 만 것
            task = cvat.create_task(client, project_id, name, images)
            found = cvat.frames(task)
            if sorted(f.name for f in found) != sorted(chosen):
                raise RuntimeError(
                    f"CVAT 일감의 장 이름이 보낸 장과 다르다: {[f.name for f in found][:5]}"
                )
            polygons = {
                f.number: yolo_to_polygons(
                    (work / "labels" / f"{f.name}.txt").read_text(encoding="utf-8"),
                    f.width,
                    f.height,
                )
                for f in found
            }
            cvat.put_polygons(task, polygons, [label_ids[c] for c in classes])
            task_id = int(task.id)
    return {
        "task": task_id,
        "task_name": name,
        "project": project,
        "labels": labels,
        "out": f"{labels}-fix-{ctx.job_id}",
        "classes": classes,
        "images": chosen,
    }


def after_send(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """보낸 일감의 받기를 넣는다. 받기는 사람을 기다리는 동안 시도 수를 쓰지 않는다 (기다리기)."""
    keys = ("task", "labels", "out", "classes", "project")
    return [
        NextJob(
            "cvat-receive",
            {key: result[key] for key in keys} | {"send": job.id},
            needs={"nas_files": 1, "cvat": 1},
        )
    ]


def summarize(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    px = [float(e["diff"]["px"]) for e in entries]
    return {
        "images": len(entries),
        "changed": sum(1 for e in entries if not e["diff"]["same"]),
        "px_median": round(statistics.median(px), 2) if px else 0.0,
        "px_max": round(max(px), 2) if px else 0.0,
    }


def receive_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    settings, nas = _setup()
    labels, out = str(args["labels"]), str(args["out"])
    classes = [str(c) for c in args["classes"]]
    source = {
        str(item["name"]): item
        for item in json.loads(nas.read_text(f"{labels}/index.json"))["images"]
    }
    try:
        got = json.loads(nas.read_text(f"{out}/index.json"))
    except RcloneError:
        got = {"classes": classes, "fixes": labels, "task": args["task"], "images": []}
    try:
        with cvat.connect(settings) as client:
            try:
                task = client.tasks.retrieve(int(args["task"]))
            except NotFoundException:
                return {"out": out, "note": "CVAT 일감이 없어 받은 장까지로 끝냈다"} | summarize(
                    got["images"]
                )
            done, total = cvat.finished(task)
            by_number = {f.number: f for f in cvat.frames(task)}
            have = {str(e["name"]) for e in got["images"]}
            new = [
                (job, by_number[number])
                for job, number in done
                if by_number[number].name not in have
            ]
            if new:
                label_class = {
                    int(label.id): classes.index(label.name)
                    for label in task.get_labels()
                    if label.name in classes
                }
                _take(nas, labels, out, got, new, label_class, classes, source, ctx.job_id)
            left = total - len(got["images"])
            if left > 0:
                raise Wait(
                    RECEIVE_EVERY_S,
                    f"CVAT에서 고칠 장 {left}장이 남았다 (받은 장 {len(got['images'])})",
                )
            task.remove()
    except urllib3.exceptions.HTTPError as error:
        raise Wait(RECEIVE_EVERY_S, f"CVAT에 못 붙었다 ({type(error).__name__})") from error
    except ApiException as error:
        if error.status in SERVER_DOWN:
            raise Wait(RECEIVE_EVERY_S, f"CVAT 서버가 답하지 않는다 ({error.status})") from error
        raise
    return {"out": out} | summarize(got["images"])


def _take(
    nas: Nas,
    labels: str,
    out: str,
    got: dict[str, Any],
    new: Sequence[tuple[Any, cvat.Frame]],
    label_class: dict[int, int],
    classes: Sequence[str],
    source: dict[str, dict[str, Any]],
    job_id: int,
) -> None:
    """끝낸 장들을 받아 새 정답 묶음(NAS)에 더한다. 목록(got)은 그 자리에서 고친다."""
    with tempfile.TemporaryDirectory(prefix=f"horilab-cvat-{job_id}-") as tmp:
        work = Path(tmp)
        names = [frame.name for _, frame in new]
        nas.copy_down(
            labels,
            work / "source",
            [f"images/{n}.png" for n in names] + [f"labels/{n}.txt" for n in names],
        )
        for part in ("images", "labels"):
            (work / "out" / part).mkdir(parents=True)
        for job, frame in new:
            polygons, skipped = shapes_to_polygons(
                cvat.job_shapes(job), label_class, frame.width, frame.height
            )
            fixed = polygons_to_yolo(polygons, frame.width, frame.height)
            auto = (work / "source" / "labels" / f"{frame.name}.txt").read_text(encoding="utf-8")
            image = work / "out" / "images" / f"{frame.name}.png"
            label = work / "out" / "labels" / f"{frame.name}.txt"
            shutil.copy2(work / "source" / "images" / f"{frame.name}.png", image)
            label.write_text(fixed, encoding="utf-8")
            before = source.get(frame.name, {})
            got["images"].append(
                {
                    "name": frame.name,
                    "group": before.get("group", ""),
                    "fit": 1.0,
                    "auto_fit": before.get("fit"),
                    "image_sha256": sha256_file(image),
                    "label_sha256": sha256_file(label),
                    "diff": difference(auto, fixed, frame.width, frame.height, classes),
                    "skipped_shapes": skipped,
                    "cvat_job": int(job.id),
                }
            )
        got["summary"] = summarize(got["images"])
        (work / "out" / "index.json").write_text(
            json.dumps(got, ensure_ascii=False, indent=0), encoding="utf-8"
        )
        nas.copy_up(work / "out", out)
