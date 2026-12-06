"""실험 기록 (jenga 0008의 1): 학습 하나를 NAS의 MLflow에 실행 하나로 남긴다.

데이터셋은 이름(NAS 경로)과 지문만 붙인다 (mlflow.log_input, 자료 자체는 올리지 않는다). 가르친 가중치는 실행의
파일로 올린다 (NAS의 /mlartifacts). 사진은 바깥 서비스에 올리지 않는다: MLflow도 NAS에 있다.
견주기가 고른 모델은 pull_chosen이 PC의 모델 폴더(가중치와 spec.json)로 받는다. 대결 중에는 그 파일만 읽는다.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from horilab_vision.spec import ModelSpec, sha256_file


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
) -> str:
    """실행 하나를 남기고 그 id를 돌려준다. dataset은 (NAS 경로, 지문), files는 실행 안의 폴더 이름 → 파일."""
    mlflow = _mlflow(uri)
    from mlflow.data.code_dataset_source import CodeDatasetSource
    from mlflow.data.meta_dataset import MetaDataset

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(dict(tags))
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(dict(metrics))
        path, digest = dataset
        source = CodeDatasetSource({"nas": path})
        mlflow.log_input(MetaDataset(source, name=path, digest=digest[:16]), context="training")
        for folder, file in files.items():
            mlflow.log_artifact(str(file), artifact_path=folder)
        return run.info.run_id


def tag_runs(uri: str, tags: Mapping[str, Mapping[str, str]]) -> None:
    """실행 id → 붙일 꼬리표 (견주기의 결과)."""
    mlflow = _mlflow(uri)
    client = mlflow.MlflowClient()
    for run_id, pairs in tags.items():
        for key, value in pairs.items():
            client.set_tag(run_id, key, value)


def pull_chosen(
    uri: str,
    experiment: str,
    dest: Path,
    classes_of: Callable[[str], Sequence[str]],
) -> ModelSpec:
    """실험에서 견주기가 고른 가장 새 실행(꼬리표 compare.chosen = true)의 가중치를 dest 폴더에 받고 명세(spec.json)를
    쓴다 (0008의 2의 단계 8의 받아 두기). 부류는 그 실행의 데이터셋 판에서 읽는다: classes_of(데이터셋 NAS 경로)."""
    mlflow = _mlflow(uri)
    client = mlflow.MlflowClient()
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise LookupError(f"실험이 없다: {experiment}")
    runs = client.search_runs(
        [found.experiment_id],
        filter_string="tags.`compare.chosen` = 'true'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise LookupError(f"{experiment}에 견주기가 고른 실행이 없다")
    run = runs[0]
    inputs = run.inputs.dataset_inputs
    if not inputs:
        raise LookupError(f"실행 {run.info.run_id}에 데이터셋 판이 없다")
    dataset = inputs[0].dataset.name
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
