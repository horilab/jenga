"""분할 모델 하나를 가르치고 빼 둔 장으로 잰다 (jenga 0006의 6). 파일은 PC 폴더로 받고 넘긴다.

모델 꾸러미는 horilab_vision의 모델 포트로만 부른다. 재는 셈은 evaluate.py다 (0006의 배경과 같은 셈).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2

from horilab_learn.datasets import DatasetVersion, write_yolo
from horilab_learn.evaluate import Tally, polygons_to_masks


def train_and_evaluate(
    version: DatasetVersion,
    source: Path,
    work: Path,
    model: str,
    *,
    resolution: int,
    epochs: int,
    patience: int,
    log: Callable[[str], None] = print,
) -> tuple[Path, dict[str, object]]:
    """source(images/, labels/)의 장으로 model을 가르치고, 빼 둔 장(version.val)에서 잰다. (가중치 파일, 평가 요약)."""
    from horilab_vision.models import SegModel, SegSpec, train_seg

    spec = SegSpec.parse(model)
    data = write_yolo(version, source, work / "data")
    best = train_seg(
        spec, data, work / "run", resolution=resolution, epochs=epochs, patience=patience, log=log
    )
    segmenter = SegModel(spec, best, version.classes)
    tally = Tally(version.classes)
    for e in version.val:
        image = cv2.imread(str(data / "valid" / "images" / f"{e.name}.png"))
        if image is None:
            raise FileNotFoundError(f"평가할 장을 읽지 못했다: {e.name}")
        text = (data / "valid" / "labels" / f"{e.name}.txt").read_text(encoding="utf-8")
        truth = polygons_to_masks(text, image.shape[:2])
        tally.add(truth, [(piece.cls, piece.mask) for piece in segmenter.predict(image)])
    return best, tally.summary()
