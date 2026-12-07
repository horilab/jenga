"""분할 모델 꾸러미(rfdetr, ultralytics)를 부르는 곳은 이 파일 하나다 (jenga 0006의 6, 10).

- 모델 이름은 "<집안>-seg-<크기>" 꼴이다: rfdetr-seg-medium, yolo26s-seg 같은 것.
- train_seg: YOLO 분할 꼴의 데이터 폴더(images/{train,val}, labels/{train,val}, data.yaml)로 가르쳐 가장 나은 가중치를
  낸다. 미리 배운 가중치에서 모델 전체를 다시 가르친다 (2026-12-06 조사: 작은 모델·작은 데이터에서 LoRA나 얼리기는
  이득이 없었다). RF-DETR은 여러 크기로 바꿔 넣는 늘리기를 끄고(작은 데이터에서 거의 도움이 안 되고 한 돌림이
  길다, 공식 안내) 오르지 않으면 일찍 멈춘다.
- SegModel: 가중치 파일을 읽어 사진 한 장의 조각(부류, 점수, 마스크)을 낸다. load_seg는 모델 폴더를 지문을 본 뒤
  읽는다 (spec.py).
- 바깥으로 보내는 사용 통계는 끈다 (ultralytics의 sync, Hugging Face의 통계). 미리 배운 가중치는 처음 한 번 받는다.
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
YOLO_SIZES = ("n", "s", "m", "l", "x")
# YOLO 가중치를 받아 두는 곳 (일하는 폴더에 받지 않게)
WEIGHTS_CACHE = Path.home() / ".cache" / "horilab" / "weights"


@dataclass(frozen=True)
class SegSpec:
    family: str  # "rfdetr" | "yolo"
    size: str

    @classmethod
    def parse(cls, name: str) -> SegSpec:
        if name.startswith("rfdetr-seg-") and name.removeprefix("rfdetr-seg-") in RFDETR_SIZES:
            return cls("rfdetr", name.removeprefix("rfdetr-seg-"))
        if name.startswith("yolo26") and name.endswith("-seg") and name[6:-4] in YOLO_SIZES:
            return cls("yolo", name[6:-4])
        raise ValueError(f"모르는 분할 모델: {name}")

    @property
    def name(self) -> str:
        return f"rfdetr-seg-{self.size}" if self.family == "rfdetr" else f"yolo26{self.size}-seg"

    def check_resolution(self, resolution: int) -> None:
        """RF-DETR은 24(조각 12 × 창 2), YOLO는 32의 배수만 받는다."""
        step = 24 if self.family == "rfdetr" else 32
        if resolution % step:
            raise ValueError(f"{self.name}의 입력 크기는 {step}의 배수여야 한다: {resolution}")


@dataclass(frozen=True)
class Piece:
    cls: int  # 가르친 부류 번호 (data.yaml의 names 차례)
    score: float
    mask: np.ndarray  # 사진 크기의 bool


def quiet() -> None:
    """바깥으로 보내는 사용 통계를 끈다. 모델 꾸러미를 부르기 전에 부른다."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("YOLO_VERBOSE", "False")


def _yolo_finished(point: Path) -> bool:
    """ultralytics는 끝난 학습의 저장 지점에 epoch -1을 적는다."""
    import torch

    return int(torch.load(point, map_location="cpu", weights_only=False).get("epoch", -1)) == -1


def resume_point(spec: SegSpec, out: Path) -> Path | None:
    """out에서 끊긴 학습의 마지막 저장 지점 (학습기가 돌림마다 덮어쓴다). 없으면 None (처음부터 가르친다)."""
    path = out / "last.ckpt" if spec.family == "rfdetr" else out / "train" / "weights" / "last.pt"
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
    point = resume_point(spec, out)
    if point is not None:
        log(f"{spec.name}: 끊긴 학습을 {point.name}에서 잇는다")
    if spec.family == "rfdetr":
        model = _rfdetr_class(spec.size)(resolution=resolution)
        log(
            f"{spec.name}: 입력 {resolution}, 최대 {epochs}돌림, {patience}돌림 동안 안 오르면 멈춘다"
        )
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
    else:
        from ultralytics import YOLO, settings

        settings.update({"sync": False})
        WEIGHTS_CACHE.mkdir(parents=True, exist_ok=True)
        log(
            f"{spec.name}: 입력 {resolution}, 최대 {epochs}돌림, {patience}돌림 동안 안 오르면 멈춘다"
        )
        if point is not None:
            # 이미 끝난 학습(끝난 뒤 재기에서 끊겼다)은 잇지 않고 남은 가중치를 쓴다. 끝난 저장 지점을
            # resume=True로 주면 ultralytics 8.4는 멈추지 않고 기본 설정(coco8-seg, 전역 runs_dir)으로 새로
            # 가르친다 (2026-12-07 시험에서 다른 프로젝트 폴더에 학습이 생겼다)
            if _yolo_finished(point):
                log(f"{spec.name}: 이미 끝난 학습이라 남은 가중치를 쓴다")
            else:
                # 이을 때는 저장 지점에 적힌 설정(데이터 자리, 돌림 수, 저장 자리)으로 잇는다
                YOLO(str(point)).train(resume=True)
        else:
            YOLO(str(WEIGHTS_CACHE / f"{spec.name}.pt")).train(
                data=str(data / "data.yaml"),
                imgsz=resolution,
                epochs=epochs,
                patience=patience,
                batch=8,
                seed=seed,
                deterministic=True,
                workers=0,
                project=str(out),
                name="train",
                exist_ok=True,
                plots=False,
                verbose=False,
            )
        best = out / "train" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"가르친 가중치가 없다: {best}")
    return best


class SegModel:
    """가중치 파일 하나를 읽은 분할 모델. predict는 사진(BGR) 한 장의 조각들을 낸다."""

    def __init__(self, spec: SegSpec, weights: Path, classes: Sequence[str]) -> None:
        quiet()
        self.spec, self.classes = spec, list(classes)
        if spec.family == "rfdetr":
            from rfdetr.detr import RFDETR

            self._model: Any = RFDETR.from_checkpoint(str(weights))
        else:
            from ultralytics import YOLO, settings

            settings.update({"sync": False})
            self._model = YOLO(str(weights))

    def predict(self, image_bgr: np.ndarray, threshold: float = 0.5) -> list[Piece]:
        h, w = image_bgr.shape[:2]
        if self.spec.family == "rfdetr":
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
        result = self._model.predict(image_bgr, conf=threshold, retina_masks=True, verbose=False)[0]
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy() > 0.5
        cls = [int(c) for c in result.boxes.cls.cpu().numpy()]
        scores = [float(s) for s in result.boxes.conf.cpu().numpy()]
        return [Piece(c, s, m) for c, s, m in zip(cls, scores, masks, strict=True)]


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
