"""실험 기록 (jenga 0008의 1): 학습 하나를 NAS의 MLflow에 실행 하나로 남긴다.

데이터셋은 이름(NAS 경로)과 지문만 붙인다 (mlflow.log_input, 자료 자체는 올리지 않는다). 가르친 가중치는 실행의
파일로 올린다 (NAS의 /mlartifacts). 사진은 바깥 서비스에 올리지 않는다: MLflow도 NAS에 있다.
실행의 시작·끝은 학습의 시작·끝이고, 학습 기록의 지표는 돌림(epoch)마다 단계로 남긴다 (곡선).
쓸 모델은 pull_latest가 PC의 모델 폴더(가중치와 spec.json)로 받는다. 대결 중에는 그 파일만 읽는다.
"""

from __future__ import annotations

import csv
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from horilab_vision.models import SegSpec
from horilab_vision.spec import ModelSpec, sha256_file

BATCH = 1000  # MLflow가 한 번에 받는 지표 수의 상한


def _mlflow(uri: str) -> Any:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(uri)
    return mlflow


def flat_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """평가 요약을 MLflow 숫자로: precision, merged, <부류>_recall, <부류>_class_ok, <부류>_iou_median."""
    out = {"precision": float(summary["precision"]), "merged": float(summary["merged"])}
    for name, values in summary["by_class"].items():
        for key in ("recall", "class_ok", "iou_median"):
            if values.get(key) is not None:
                out[f"{name}_{key}"] = float(values[key])
    return out


def epoch_history(csv_path: Path) -> list[tuple[str, float, int]]:
    """학습 기록(RF-DETR이 쓰는 Lightning CSVLogger의 metrics.csv)에서 지표마다 돌림의 마지막 값:
    (지표 이름, 값, 돌림). 걸음마다 남는 지표(train/lr 등)도 그 돌림의 마지막 값 하나다. 파일이 없으면 빈 목록."""
    if not csv_path.exists():
        return []
    last: dict[tuple[str, int], float] = {}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            epoch = row.get("epoch")
            if not epoch:
                continue
            step = int(float(epoch))
            for key, text in row.items():
                if key in ("epoch", "step") or not text:
                    continue
                try:
                    value = float(text)
                except ValueError:
                    continue
                if math.isfinite(value):
                    last[(key, step)] = value
    return [
        (key, value, step)
        for (key, step), value in sorted(last.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    ]


def log_training(
    uri: str,
    *,
    experiment: str,
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    dataset: tuple[str, str],
    files: Mapping[str, Path],
    tags: Mapping[str, str],
    history: Sequence[tuple[str, float, int]] = (),
    window: tuple[float, float] | None = None,
) -> str:
    """실행 하나를 남기고 그 id를 돌려준다. dataset은 (NAS 경로, 지문), files는 실행 안의 폴더 이름 → 파일.
    history는 돌림마다의 지표(epoch_history), window는 학습의 (시작, 끝) 유닉스 초다: 실행의 시작·끝이 되고,
    train_minutes로도 남는다."""
    mlflow = _mlflow(uri)
    from mlflow.data.code_dataset_source import CodeDatasetSource
    from mlflow.data.meta_dataset import MetaDataset
    from mlflow.entities import Metric
    from mlflow.tracking.context.registry import resolve_tags

    found = mlflow.set_experiment(experiment)
    client = mlflow.MlflowClient()
    # 실행을 학습 시작 시각으로 만든다. 꼬리표는 start_run처럼 맥락(코드 커밋 등)까지 붙인다
    created = client.create_run(
        found.experiment_id,
        start_time=int(window[0] * 1000) if window else None,
        tags=resolve_tags({**tags, "mlflow.runName": run_name}),
        run_name=run_name,
    )
    run_id = created.info.run_id
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(dict(metrics))
        if window:
            mlflow.log_metric("train_minutes", (window[1] - window[0]) / 60)
        path, digest = dataset
        source = CodeDatasetSource({"nas": path})
        mlflow.log_input(MetaDataset(source, name=path, digest=digest[:16]), context="training")
        for folder, file in files.items():
            mlflow.log_artifact(str(file), artifact_path=folder)
        now = int(time.time() * 1000)
        points = [Metric(key, value, now, step) for key, value, step in history]
        for i in range(0, len(points), BATCH):
            client.log_batch(run_id, metrics=points[i : i + BATCH])
    if window:
        client.set_terminated(run_id, "FINISHED", end_time=int(window[1] * 1000))
    return run_id


def latest_run(runs: Sequence[Any], experiment: str) -> Any | None:
    """새것부터 놓인 실행들에서 받을 실행: 데이터셋 판이 실험 이름의 폴더(`<자리>/<실험>/<지문>.json`)에 있고 읽을 수
    있는 모델인 첫 실행. 같은 실험에 다른 데이터셋으로 해 본 실행(깊이를 넣은 정답, 2026-12-07)과 더 가르치지 않는
    YOLO26s 실행이 섞여 있다 (jenga 0006의 6)."""
    for run in runs:
        inputs = run.inputs.dataset_inputs
        if not inputs or PurePosixPath(inputs[0].dataset.name).parent.name != experiment:
            continue
        try:
            SegSpec.parse(str(run.data.params.get("model", "")))
        except ValueError:
            continue
        return run
    return None


def pull_latest(
    uri: str,
    experiment: str,
    dest: Path,
    classes_of: Callable[[str], Sequence[str]],
) -> ModelSpec:
    """실험에서 실험 이름의 데이터셋 줄로 가장 새로 가르친 실행(latest_run)의 가중치를 dest 폴더에 받고 명세(spec.json)를
    쓴다 (0008의 2의 단계 8의 받아 두기). 부류는 그 실행의 데이터셋 판에서 읽는다: classes_of(데이터셋 NAS 경로)."""
    mlflow = _mlflow(uri)
    client = mlflow.MlflowClient()
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise LookupError(f"실험이 없다: {experiment}")
    runs = client.search_runs(
        [found.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=500,
    )
    run = latest_run(runs, experiment)
    if run is None:
        raise LookupError(f"{experiment}에 그 이름의 데이터셋 줄로 가르친 실행이 없다")
    dataset = run.inputs.dataset_inputs[0].dataset.name
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(
            mlflow.artifacts.download_artifacts(
                run_id=run.info.run_id, artifact_path="model", dst_path=tmp
            )
        )
        files = [p for p in local.iterdir() if p.is_file()]
        if len(files) != 1:
            raise LookupError(
                f"실행 {run.info.run_id}의 model/에 파일이 하나가 아니다: {len(files)}"
            )
        weights = dest / files[0].name
        shutil.copyfile(files[0], weights)
    spec = ModelSpec(
        name=run.data.params["model"],
        file=weights.name,
        sha256=sha256_file(weights),
        classes=tuple(classes_of(dataset)),
        resolution=int(run.data.params["resolution"]),
        source={"mlflow_run": run.info.run_id, "experiment": experiment, "dataset": dataset},
    )
    spec.write(dest)
    return spec
