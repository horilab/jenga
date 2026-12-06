"""분할 모델 단계 (jenga 0006의 6, 0008의 2): 데이터셋 판 → 학습 → 견주기.

NAS를 오가는 것은 여기서 하고, 셈은 horilab_learn과 horilab_vision이 한다. 무거운 꾸러미(torch, 모델 꾸러미)는
단계 안에서 부른다: 스케줄러가 다음 단계 함수(after_*)만 읽을 때 GPU 꾸러미를 띄우지 않게.

- dataset: 정답 묶음(NAS, 하나나 여럿)의 index.json에서 장을 골라 데이터셋 판(JSON)을 NAS에 쓴다.
- train-seg: 데이터셋 판의 장을 PC로 받아 가르치고, 빼 둔 장으로 재고, NAS의 MLflow에 남긴다.
- compare-seg: 같은 데이터셋 판으로 가르친 모델들을 견줘 고른다 (끝면 찾음, 0.05 안이면 RF-DETR, 0006의 6).
"""

from __future__ import annotations

import json
import tempfile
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
    from horilab_learn.tracking import flat_metrics, log_training

    settings, nas = _nas()
    version = DatasetVersion.from_json(json.loads(nas.read_text(str(args["dataset"]))))
    model = str(args["model"])
    resolution, epochs = int(args.get("resolution", 576)), int(args.get("epochs", 60))
    patience = int(args.get("patience", 10))
    with tempfile.TemporaryDirectory(prefix=f"horilab-train-{ctx.job_id}-") as tmp:
        work = Path(tmp)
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
        )
    return {"model": model, "dataset": args["dataset"], "mlflow_run": run_id, "eval": summary}


def after_train(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """같은 데이터셋 판에서 나온 학습이 다 끝나면 견주기를 한 번 넣는다 (마지막에 끝난 학습이 넣는다)."""
    row = conn.execute("select parent from jobs where id = %s", (job.id,)).fetchone()
    if row is None or row["parent"] is None:
        return []
    siblings = conn.execute(
        "select id, state, result from jobs where parent = %s and kind = 'train-seg' order by id",
        (row["parent"],),
    ).fetchall()
    if any(s["state"] not in ("done", "failed", "cancelled") for s in siblings):
        return []
    ids = [s["id"] for s in siblings]
    if conn.execute(
        "select 1 from jobs where kind = 'compare-seg' and parent = any(%s)", (ids,)
    ).fetchone():
        return []
    done = [s for s in siblings if s["state"] == "done" and s["result"]]
    if len(done) < 2:
        return []
    runs = {s["result"]["model"]: s["result"] for s in done}
    return [NextJob("compare-seg", {"runs": runs}, needs={})]


def compare_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    from horilab_learn.evaluate import choose
    from horilab_learn.tracking import tag_runs

    settings = Settings.load()
    runs: dict[str, dict[str, Any]] = args["runs"]
    chosen, why = choose({name: run["eval"] for name, run in runs.items()})
    tag_runs(
        settings.mlflow_uri,
        {
            run["mlflow_run"]: {"compare.chosen": str(name == chosen).lower(), "compare.why": why}
            for name, run in runs.items()
        },
    )
    return {
        "chosen": chosen,
        "why": why,
        "mlflow_run": runs[chosen]["mlflow_run"],
        "end_recall": {
            name: run["eval"]["by_class"]["end"]["recall"] for name, run in runs.items()
        },
    }
