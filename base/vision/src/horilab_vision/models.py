"""분할 모델 꾸러미(rfdetr)를 부르는 곳은 이 파일 하나다 (jenga 0006의 6, 10).

- 모델은 RF-DETR 분할만 가르친다 (0006의 6). 모델 이름은 "rfdetr-seg-<크기>" 꼴이다: rfdetr-seg-medium 같은 것.
- train_seg: YOLO 분할 꼴의 데이터 폴더(images/{train,val}, labels/{train,val}, data.yaml)로 가르쳐 가장 나은 가중치를
  낸다. YOLO 분할 꼴은 정답 글의 꼴 이름이고, RF-DETR이 그대로 읽는다. 미리 배운 가중치에서 모델 전체를 다시
  가르친다 (2026-12-06 조사: 작은 모델·작은 데이터에서 LoRA나 얼리기는 이득이 없었다). 여러 크기로 바꿔 넣는 늘리기를
  끄고(작은 데이터에서 거의 도움이 안 되고 한 돌림이 길다, 공식 안내) 오르지 않으면 일찍 멈춘다.
- SegModel: 가중치 파일을 읽어 사진 한 장의 조각(부류, 점수, 마스크)을 낸다. load_seg는 모델 폴더를 지문을 본 뒤
  읽는다 (spec.py).
- 바깥으로 보내는 사용 통계는 끈다 (Hugging Face의 통계). 미리 배운 가중치는 처음 한 번 받는다.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from horilab_vision.spec import ModelSpec, checked_weights

RFDETR_SIZES = ("nano", "small", "medium", "large", "xlarge", "2xlarge")


@dataclass(frozen=True)
class SegSpec:
    size: str

    @classmethod
    def parse(cls, name: str) -> SegSpec:
        size = name.removeprefix("rfdetr-seg-")
        if not name.startswith("rfdetr-seg-") or size not in RFDETR_SIZES:
            raise ValueError(f"모르는 분할 모델: {name} (RF-DETR 분할만 가르친다, jenga 0006의 6)")
        return cls(size)

    @property
    def name(self) -> str:
        return f"rfdetr-seg-{self.size}"

    def check_resolution(self, resolution: int) -> None:
        """RF-DETR은 24(조각 12 × 창 2)의 배수만 받는다."""
        if resolution % 24:
            raise ValueError(f"{self.name}의 입력 크기는 24의 배수여야 한다: {resolution}")


@dataclass(frozen=True)
class Piece:
    cls: int  # 가르친 부류 번호 (data.yaml의 names 차례)
    score: float
    mask: np.ndarray  # 사진 크기의 bool


def quiet() -> None:
    """바깥으로 보내는 사용 통계를 끈다. 모델 꾸러미를 부르기 전에 부른다."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def resume_point(out: Path) -> Path | None:
    """out에서 끊긴 학습의 마지막 저장 지점 (학습기가 돌림마다 덮어쓴다). 없으면 None (처음부터 가르친다)."""
    path = out / "last.ckpt"
    return path if path.exists() else None


def train_seg(
    spec: SegSpec,
    data: Path,
    out: Path,
    *,
    resolution: int,
    epochs: int,
    patience: int,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> Path:
    """data(YOLO 분할 꼴)로 가르치고 가장 나은 가중치 파일을 돌려준다. out에 학습 기록이 남는다.
    out에 끊긴 학습의 저장 지점이 있으면 거기서 잇는다 (jenga 0008의 3): 같은 일을 다시 잡은 일꾼이 같은 out을 준다."""
    spec.check_resolution(resolution)
    quiet()
    out.mkdir(parents=True, exist_ok=True)
    point = resume_point(out)
    if point is not None:
        log(f"{spec.name}: 끊긴 학습을 {point.name}에서 잇는다")
    model = _rfdetr_class(spec.size)(resolution=resolution)
    log(f"{spec.name}: 입력 {resolution}, 최대 {epochs}돌림, {patience}돌림 동안 안 오르면 멈춘다")
    model.train(
        resume=str(point) if point is not None else None,
        dataset_dir=str(data),
        dataset_file="yolo",
        epochs=epochs,
        # 12 GB에 들게 둘씩 넣고 넷을 모아 한 걸음 (한 걸음에 여덟 장)
        batch_size=2,
        grad_accum_steps=4,
        multi_scale=False,
        expanded_scales=False,
        early_stopping=True,
        early_stopping_patience=patience,
        eval_interval=1,
        checkpoint_interval=epochs,
        output_dir=str(out),
        num_workers=0,
        tensorboard=False,
        seed=seed,
        progress_bar=None,
    )
    best = out / "checkpoint_best_total.pth"
    if not best.exists():
        raise FileNotFoundError(f"가르친 가중치가 없다: {best}")
    return best


class SegModel:
    """가중치 파일 하나를 읽은 분할 모델. predict는 사진(BGR) 한 장의 조각들을 낸다."""

    def __init__(self, spec: SegSpec, weights: Path, classes: Sequence[str]) -> None:
        quiet()
        from rfdetr.detr import RFDETR

        self.spec, self.classes = spec, list(classes)
        self._model: Any = RFDETR.from_checkpoint(str(weights))

    def predict(self, image_bgr: np.ndarray, threshold: float = 0.5) -> list[Piece]:
        h, w = image_bgr.shape[:2]
        det = self._model.predict(image_bgr[:, :, ::-1].copy(), threshold=threshold)
        masks = np.zeros((0, h, w), bool) if det.mask is None else np.asarray(det.mask, bool)
        names = det.data.get("class_name") if hasattr(det, "data") else None
        if names is not None and len(names):
            cls = [self.classes.index(str(n)) if str(n) in self.classes else -1 for n in names]
        else:
            cls = [int(c) for c in np.asarray(det.class_id)]
        scores = [float(s) for s in np.asarray(det.confidence)]
        # RF-DETR은 배경 자리(__background__)도 조각으로 낼 때가 있다: 가르친 부류가 아니면 뺀다
        pieces = zip(cls, scores, masks, strict=True)
        return [Piece(c, s, m) for c, s, m in pieces if c >= 0]


def load_seg(folder: Path) -> tuple[ModelSpec, SegModel]:
    """모델 폴더(가중치와 spec.json)를 가중치의 지문이 명세와 같은지 본 뒤 읽는다 (jenga 0008의 8)."""
    spec, weights = checked_weights(folder)
    return spec, SegModel(SegSpec.parse(spec.name), weights, spec.classes)


def _rfdetr_class(size: str) -> Any:
    import rfdetr

    return {
        "nano": rfdetr.RFDETRSegNano,
        "small": rfdetr.RFDETRSegSmall,
        "medium": rfdetr.RFDETRSegMedium,
        "large": rfdetr.RFDETRSegLarge,
        "xlarge": rfdetr.RFDETRSegXLarge,
        "2xlarge": rfdetr.RFDETRSeg2XLarge,
    }[size]
