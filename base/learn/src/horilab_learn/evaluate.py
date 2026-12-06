"""분할 모델 평가 (jenga 0006의 배경과 같은 셈): 빼 둔 장에서 면마다 찾았나.

- 정답 조각과 찾은 조각을 IoU가 큰 짝부터 하나씩 묶는다 (IoU 0.5 이상). 부류는 묶은 뒤 따로 본다.
- 부류마다 찾음(recall) = 묶인 정답 / 정답, 부류 맞음 = 부류까지 맞은 몫, IoU의 가운데 값과 10%.
- 맞은 몫(precision) = 묶인 찾은 조각 / 찾은 조각. 붙여 가른 조각 = 정답 둘 이상을 절반 넘게 덮은 찾은 조각.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

MATCH_IOU = 0.5


@dataclass
class _ClassTally:
    gt: int = 0
    found: int = 0
    right_class: int = 0
    ious: list[float] = field(default_factory=list)


@dataclass
class Tally:
    """장들을 하나씩 더해 가는 셈."""

    classes: Sequence[str]
    by_class: dict[int, _ClassTally] = field(default_factory=dict)
    predicted: int = 0
    matched: int = 0
    merged: int = 0
    images: int = 0

    def add(
        self, truth: Sequence[tuple[int, np.ndarray]], found: Sequence[tuple[int, np.ndarray]]
    ) -> None:
        """한 장: truth와 found는 (부류, bool 마스크)의 목록."""
        self.images += 1
        self.predicted += len(found)
        for c, _ in truth:
            self.by_class.setdefault(c, _ClassTally()).gt += 1
        if not truth or not found:
            return
        iou = np.zeros((len(truth), len(found)))
        for i, (_, g) in enumerate(truth):
            for j, (_, q) in enumerate(found):
                union = int((g | q).sum())
                iou[i, j] = (g & q).sum() / union if union else 0.0
        for _, q in found:
            covered = sum((g & q).sum() / max(int(g.sum()), 1) >= 0.5 for _, g in truth)
            self.merged += int(covered >= 2)
        used_truth: set[int] = set()
        used_found: set[int] = set()
        pairs = sorted(np.argwhere(iou >= MATCH_IOU).tolist(), key=lambda ij: -iou[ij[0], ij[1]])
        for i, j in pairs:
            if i in used_truth or j in used_found:
                continue
            used_truth.add(i)
            used_found.add(j)
            tally = self.by_class[truth[i][0]]
            tally.found += 1
            tally.right_class += int(found[j][0] == truth[i][0])
            tally.ious.append(float(iou[i, j]))
        self.matched += len(used_found)

    def summary(self) -> dict[str, object]:
        by_class: dict[str, object] = {}
        for c, name in enumerate(self.classes):
            t = self.by_class.get(c, _ClassTally())
            by_class[name] = {
                "gt": t.gt,
                "recall": t.found / t.gt if t.gt else None,
                "class_ok": t.right_class / t.found if t.found else None,
                "iou_median": float(np.median(t.ious)) if t.ious else None,
                "iou_p10": float(np.percentile(t.ious, 10)) if t.ious else None,
            }
        return {
            "images": self.images,
            "predicted": self.predicted,
            "precision": self.matched / self.predicted if self.predicted else 0.0,
            "merged": self.merged,
            "by_class": by_class,
        }


def polygons_to_masks(text: str, shape: tuple[int, int]) -> list[tuple[int, np.ndarray]]:
    """YOLO 분할 꼴의 정답 글("부류 x1 y1 x2 y2 ...", 0~1)을 (부류, 마스크)로."""
    h, w = shape
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        points = np.array([float(v) for v in parts[1:]]).reshape(-1, 2) * [w, h]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
        out.append((int(parts[0]), mask.astype(bool)))
    return out


def choose(
    results: dict[str, dict[str, object]],
    *,
    metric: str = "end",
    prefer: str = "rfdetr",
    margin: float = 0.05,
) -> tuple[str, str]:
    """견주기 (0006의 6): metric 부류의 찾음이 높은 모델을 고르되, prefer 집안과의 차가 margin 안이면 prefer를 고른다.
    (고른 모델 이름, 까닭)."""

    def recall(name: str) -> float:
        by_class = results[name]["by_class"]
        assert isinstance(by_class, dict)
        value = by_class[metric]["recall"]
        return float(value) if value is not None else 0.0

    best = max(results, key=recall)
    preferred = [name for name in results if name.startswith(prefer)]
    if preferred and not best.startswith(prefer):
        alt = max(preferred, key=recall)
        if recall(best) - recall(alt) <= margin:
            return alt, (
                f"{metric} 찾음 {best} {recall(best):.3f}, {alt} {recall(alt):.3f}: "
                f"차가 {margin} 안이라 {alt}"
            )
    return best, f"{metric} 찾음이 가장 높다: {best} {recall(best):.3f}"
