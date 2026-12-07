"""실험 기록 (jenga 0008의 1, 2): 모델 받기가 고르는 실행(실험 이름의 데이터셋 줄로 가장 새로 가르친, 읽을 수 있는
모델), 돌림마다의 지표, 학습 시간대로 남는 실행."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from horilab_learn.tracking import epoch_history, latest_run, log_training


def run(name: str, model: str, dataset: str | None) -> SimpleNamespace:
    inputs = [SimpleNamespace(dataset=SimpleNamespace(name=dataset))] if dataset else []
    return SimpleNamespace(
        name=name,
        inputs=SimpleNamespace(dataset_inputs=inputs),
        data=SimpleNamespace(params={"model": model}),
    )


def test_the_newest_run_on_the_experiments_own_dataset_line_is_pulled() -> None:
    # NAS의 far-view 실험에 실제로 섞인 꼴 (2026-12-07): 깊이를 넣은 정답의 실험, 더 가르치지 않는 YOLO26s
    runs = [
        run("depth", "rfdetr-seg-medium", "jenga/datasets/far-view-depth/3de324f0c6bb.json"),
        run("yolo", "yolo26s-seg", "jenga/datasets/far-view/5aa83cd2ea41.json"),
        run("no-dataset", "rfdetr-seg-medium", None),
        run("newest", "rfdetr-seg-medium", "jenga/datasets/far-view/5aa83cd2ea41.json"),
        run("older", "rfdetr-seg-medium", "jenga/datasets/far-view/4690e7a53519.json"),
    ]
    found = latest_run(runs, "far-view")
    assert found is not None and found.name == "newest"
    assert latest_run(runs[:3], "far-view") is None


# Lightning CSVLogger 꼴: 걸음마다의 학습 지표 줄과 돌림 끝의 평가 줄이 섞이고, 빈칸은 그 줄에 없는 지표다
METRICS_CSV = """epoch,step,train/lr,train/loss,val/loss,val/segm_mAP_50_95
0,9,0.0001,2.5,,
0,19,0.0001,2.1,,
0,19,,,1.9,0.31
1,29,0.00009,1.7,,
1,39,0.00009,1.5,,
1,39,,,1.4,0.42
"""


def test_epoch_history_keeps_the_last_value_of_each_metric_per_epoch(tmp_path: Path) -> None:
    path = tmp_path / "metrics.csv"
    path.write_text(METRICS_CSV, encoding="utf-8")
    got = {(key, step): value for key, value, step in epoch_history(path)}
    assert got[("train/loss", 0)] == 2.1 and got[("train/loss", 1)] == 1.5
    assert got[("val/loss", 1)] == 1.4 and got[("val/segm_mAP_50_95", 0)] == 0.31
    assert got[("train/lr", 1)] == 0.00009
    assert not any(key in ("epoch", "step") for key, _ in got)
    assert epoch_history(tmp_path / "없음.csv") == []


def test_the_run_spans_the_training_and_keeps_the_curves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    # 시험만 PC 폴더 저장소를 쓴다 (MLflow 3은 막아 두었다). 실제 기록은 NAS의 MLflow 서버다
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    uri = (tmp_path / "mlruns").as_uri()
    weights = tmp_path / "best.pth"
    weights.write_bytes(b"weights")
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(METRICS_CSV, encoding="utf-8")
    window = (1_796_600_000.0, 1_796_603_000.0)  # 50분
    run_id = log_training(
        uri,
        experiment="far-view",
        run_name="rfdetr-seg-medium-0123abcd",
        params={"model": "rfdetr-seg-medium", "epochs": 60},
        metrics={"precision": 0.9},
        dataset=("jenga/datasets/far-view/0123abcd.json", "0123abcd" * 8),
        files={"model": weights},
        tags={"job": "99", "worker": "home-pc"},
        history=epoch_history(csv_path),
        window=window,
    )
    import mlflow

    client = mlflow.MlflowClient(uri)
    run = client.get_run(run_id)
    assert run.info.start_time == 1_796_600_000_000 and run.info.end_time == 1_796_603_000_000
    assert run.info.status == "FINISHED"
    assert run.data.metrics["train_minutes"] == pytest.approx(50.0)
    assert (
        run.data.tags["job"] == "99"
        and run.data.tags["mlflow.runName"] == "rfdetr-seg-medium-0123abcd"
    )
    assert [m.step for m in client.get_metric_history(run_id, "val/loss")] == [0, 1]
    assert [a.path for a in client.list_artifacts(run_id)] == ["model"]
