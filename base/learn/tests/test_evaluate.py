import numpy as np

from horilab_learn.evaluate import Tally, choose, polygons_to_masks
from horilab_learn.tracking import flat_metrics

CLASSES = ["end", "side", "top"]


def box(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    mask = np.zeros((40, 40), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def test_faces_are_matched_one_to_one_and_merges_are_counted() -> None:
    tally = Tally(CLASSES)
    truth = [(0, box(0, 0, 10, 10)), (1, box(20, 0, 30, 10)), (2, box(0, 20, 10, 30))]
    found = [
        (0, box(0, 0, 10, 9)),  # 끝면을 찾았다
        (2, box(20, 0, 30, 10)),  # 옆면을 찾았지만 부류가 틀렸다
        (1, box(0, 15, 40, 40)),  # 윗면과 빈 곳을 한 덩어리로 (IoU < 0.5)
    ]
    tally.add(truth, found)
    summary = tally.summary()
    by_class = summary["by_class"]
    assert isinstance(by_class, dict)
    assert by_class["end"]["recall"] == 1.0 and by_class["end"]["class_ok"] == 1.0
    assert by_class["side"]["recall"] == 1.0 and by_class["side"]["class_ok"] == 0.0
    assert by_class["top"]["recall"] == 0.0
    assert summary["precision"] == 2 / 3
    merged = Tally(CLASSES)
    merged.add(truth[:2], [(0, box(0, 0, 30, 10))])  # 정답 둘을 절반 넘게 덮은 한 조각
    assert merged.summary()["merged"] == 1


def test_label_text_becomes_masks() -> None:
    [(cls, mask)] = polygons_to_masks("2 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75", (40, 40))
    assert cls == 2 and 350 < int(mask.sum()) < 450


def result(end: float) -> dict[str, object]:
    return {"by_class": {"end": {"recall": end}}}


def test_rfdetr_wins_ties_within_the_margin() -> None:
    # 0006의 6: 끝면 찾음이 높은 쪽, 차가 0.05 안이면 RF-DETR
    assert (
        choose({"rfdetr-seg-medium": result(0.80), "yolo26s-seg": result(0.84)})[0]
        == "rfdetr-seg-medium"
    )
    assert (
        choose({"rfdetr-seg-medium": result(0.80), "yolo26s-seg": result(0.86)})[0] == "yolo26s-seg"
    )
    assert (
        choose({"rfdetr-seg-medium": result(0.90), "yolo26s-seg": result(0.70)})[0]
        == "rfdetr-seg-medium"
    )


def test_mlflow_metrics_are_flat_numbers() -> None:
    summary = {
        "precision": 0.9,
        "merged": 1,
        "by_class": {"end": {"recall": 0.8, "class_ok": None, "iou_median": 0.7}},
    }
    assert flat_metrics(summary) == {
        "precision": 0.9,
        "merged": 1.0,
        "end_recall": 0.8,
        "end_iou_median": 0.7,
    }
