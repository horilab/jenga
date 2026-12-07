"""분할 모델 단계 (jenga 0006의 6, 0008의 2): 데이터셋 판 → 학습 (RF-DETR 하나).

NAS를 오가는 것은 여기서 하고, 셈은 horilab_learn과 horilab_vision이 한다. 무거운 꾸러미(torch, 모델 꾸러미)는
단계 안에서 부른다: 스케줄러가 다음 단계 함수(after_*)만 읽을 때 GPU 꾸러미를 띄우지 않게.

- dataset: 정답 묶음(NAS, 하나나 여럿)의 index.json에서 장을 골라 데이터셋 판(JSON)을 NAS에 쓴다.
- train-seg: 데이터셋 판의 장을 PC로 받아 가르치고, 빼 둔 장으로 재고, NAS의 MLflow에 남긴다. 이 일의 작업 폴더에서
  가르쳐, 그래픽카드를 비켜 주거나 PC를 다시 켜서 끊겼다 같은 PC가 다시 잡으면 마지막 돌림부터 잇는다 (0008의 3).
  MLflow 실행의 시작은 이 일이 처음 가르치기 시작한 때(작업 폴더의 started.txt, 이어서 가르쳐도 그대로)이고 끝은
  가르치기와 재기가 끝난 때다. 그래픽카드를 비켜 준 동안도 시간에 든다. 돌림마다의 지표(학습 폴더의 metrics.csv)를
  곡선으로 남긴다.
  쓸 모델은 pull-model이 실험 이름의 데이터셋 줄로 가장 새로 가르친 실행에서 받는다 (horilab_learn.tracking).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from horilab_archive.db import Conn
from horilab_archive.nas import Nas
from horilab_archive.settings import Settings
from horilab_pipeline.flow import NextJob
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import StepContext

# 학습은 12 GB 그래픽카드 일이다 (노트북 4 GB에는 안 간다). 사진과 데이터셋은 NAS에 있다
TRAIN_NEEDS = {"gpu_mem_gb": 8, "nas_files": 1}
NAS_NEEDS = {"nas_files": 1}


def _nas() -> tuple[Settings, Nas]:
    settings = Settings.load()
    return settings, Nas.from_settings(settings)


def dataset_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    from horilab_learn.datasets import build

    _, nas = _nas()
    sources = args["labels"] if isinstance(args["labels"], list) else [args["labels"]]
    images: list[dict[str, Any]] = []
    classes: list[str] | None = None
    for labels in map(str, sources):
        index = json.loads(nas.read_text(f"{labels}/index.json"))
        if classes is not None and list(index["classes"]) != classes:
            raise ValueError(f"부류가 다른 정답 묶음: {labels}")
        classes = list(index["classes"])
        images += [item | {"labels": labels} for item in index["images"]]
    assert classes is not None
    version = build(
        str(sources[0]),
        images,
        classes,
        min_fit=float(args.get("min_fit", 0.72)),
        hold_out=[str(group) for group in args["hold_out"]],
    )
    folder = str(args["name"])
    name = f"{version.fingerprint[:12]}.json"
    with tempfile.TemporaryDirectory(prefix="horilab-dataset-") as tmp:
        (Path(tmp) / name).write_text(
            json.dumps(version.to_json(), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        nas.copy_up(Path(tmp), folder)
    return {
        "dataset": f"{folder}/{name}",
        "fingerprint": version.fingerprint,
        "train": len(version.train),
        "val": len(version.val),
    }


def after_dataset(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """데이터셋 판마다 args의 train에 적은 모델을 하나씩 가르친다 (같은 판, 같은 입력 크기)."""
    common = {key: job.args[key] for key in ("resolution", "epochs", "patience") if key in job.args}
    return [
        NextJob(
            "train-seg",
            {"dataset": result["dataset"], "model": str(model), **common},
            needs=TRAIN_NEEDS,
        )
        for model in job.args.get("train") or []
    ]


def train_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    from horilab_learn.datasets import DatasetVersion
    from horilab_learn.segment import train_and_evaluate
    from horilab_learn.tracking import epoch_history, flat_metrics, log_training

    settings, nas = _nas()
    version = DatasetVersion.from_json(json.loads(nas.read_text(str(args["dataset"]))))
    model = str(args["model"])
    resolution, epochs = int(args.get("resolution", 576)), int(args.get("epochs", 60))
    patience = int(args.get("patience", 10))
    work = ctx.work_folder()
    stamp = work / "started.txt"
    if not stamp.exists():
        stamp.write_text(f"{time.time():.3f}", encoding="utf-8")
    started = float(stamp.read_text(encoding="utf-8"))
    for labels, names in version.sources().items():
        files = [f"images/{n}.png" for n in names] + [f"labels/{n}.txt" for n in names]
        nas.copy_down(labels, work / "source", files)
    best, summary = train_and_evaluate(
        version,
        work / "source",
        work,
        model,
        resolution=resolution,
        epochs=epochs,
        patience=patience,
    )
    run_id = log_training(
        settings.mlflow_uri,
        experiment=str(args.get("experiment", "far-view")),
        run_name=f"{model}-{version.fingerprint[:8]}",
        params={
            "model": model,
            "resolution": resolution,
            "epochs": epochs,
            "patience": patience,
            "train_images": len(version.train),
            "val_images": len(version.val),
            "hold_out": ",".join(version.hold_out),
        },
        metrics=flat_metrics(summary),
        dataset=(str(args["dataset"]), version.fingerprint),
        files={"model": best},
        tags={"job": str(ctx.job_id), "worker": ctx.worker},
        history=epoch_history(work / "run" / "metrics.csv"),
        window=(started, time.time()),
    )
    return {"model": model, "dataset": args["dataset"], "mlflow_run": run_id, "eval": summary}
