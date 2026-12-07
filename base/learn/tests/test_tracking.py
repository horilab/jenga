"""모델 받기가 고르는 실행: 실험 이름의 데이터셋 줄로 가장 새로 가르친, 읽을 수 있는 모델 (jenga 0008의 2)."""

from types import SimpleNamespace

from horilab_learn.tracking import latest_run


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
