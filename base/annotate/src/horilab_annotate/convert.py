"""정답의 꼴 바꾸기 (jenga 0010의 6): YOLO 분할 꼴과 CVAT 모양, 화소 차이.

- YOLO 분할 꼴: 한 줄에 면 하나 "부류 x1 y1 x2 y2 ...", 자른 사진 안의 0~1, 소수 다섯 자리 (정답 그리기 단계의 꼴).
- CVAT 다각형: 화소 좌표 [x1, y1, x2, y2, ...]. 왕복(0~1 → 화소 → 0~1)은 같은 글이 된다: 다섯 자리 값에 폭을 곱했다
  나누면 다섯 자리에서 같게 반올림된다.
- 사람이 클릭 AI로 그린 마스크는 저절로 그린 정답과 같은 셈(바깥 윤곽을 1화소로 줄인다)으로 다각형이 된다. 사각형은
  네 모서리 다각형이다. 다른 모양(점, 선 등)은 정답이 아니라 건너뛰고 그 수를 알린다.
- 화소 차이: 부류마다 다각형을 반올림해 채운 마스크(평가와 같은 셈)로, 겹친 몫(IoU)과 두 경계 사이의 평균 거리(화소).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from cvat_sdk.masks import decode_mask

DIGITS = 5
# 마스크를 다각형으로 바꿀 때 버리는 작은 조각 (화소 수)
MIN_PIECE = 20


@dataclass(frozen=True)
class Polygon:
    cls: int
    points: list[float]  # 화소 좌표 [x1, y1, x2, y2, ...]


def yolo_to_polygons(text: str, width: int, height: int) -> list[Polygon]:
    """YOLO 분할 꼴의 글을 화소 다각형으로. 점이 셋보다 적은 줄은 건너뛴다."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 == 0:
            continue
        values = [float(v) for v in parts[1:]]
        points = [v * (width if i % 2 == 0 else height) for i, v in enumerate(values)]
        out.append(Polygon(int(parts[0]), points))
    return out


def polygons_to_yolo(polygons: Sequence[Polygon], width: int, height: int) -> str:
    """화소 다각형을 YOLO 분할 꼴의 글로 (정답 그리기 단계와 같이 줄을 \\n으로 잇고 끝에 줄바꿈이 없다)."""
    lines = []
    for polygon in polygons:
        values = [v / (width if i % 2 == 0 else height) for i, v in enumerate(polygon.points)]
        lines.append(f"{polygon.cls} " + " ".join(f"{v:.{DIGITS}f}" for v in values))
    return "\n".join(lines)


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    """마스크의 조각마다 바깥 윤곽을 1화소로 줄인 다각형 (jenga_learn.render.label_lines와 같은 셈)."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    out = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_PIECE:
            continue
        outline = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(outline) >= 3:
            out.append([float(v) for v in outline.reshape(-1)])
    return out


def shape_to_polygons(
    kind: str, points: Sequence[float], width: int, height: int
) -> list[list[float]] | None:
    """CVAT 모양 하나를 화소 다각형들로. 정답으로 쓰지 않는 모양이면 None."""
    if kind == "polygon":
        return [list(points)] if len(points) >= 6 else []
    if kind == "rectangle":
        x1, y1, x2, y2 = points[:4]
        return [[x1, y1, x2, y1, x2, y2, x1, y2]]
    if kind == "mask":
        return mask_to_polygons(decode_mask(points, image_width=width, image_height=height))
    return None


def shapes_to_polygons(
    shapes: Sequence[Any], label_class: dict[int, int], width: int, height: int
) -> tuple[list[Polygon], int]:
    """CVAT 모양들(만든 차례)을 다각형으로. (다각형들, 건너뛴 모양 수). 모양은 type, points, label_id, id를 가진다."""
    out: list[Polygon] = []
    skipped = 0
    for shape in sorted(shapes, key=lambda s: s.id or 0):
        kind = str(getattr(shape.type, "value", shape.type))
        found = shape_to_polygons(kind, list(shape.points), width, height)
        cls = label_class.get(shape.label_id)
        if found is None or cls is None:
            skipped += 1
            continue
        out.extend(Polygon(cls, points) for points in found)
    return out, skipped


def class_masks(text: str, width: int, height: int, classes: int) -> list[np.ndarray]:
    """부류마다 그 부류의 다각형을 모두 채운 마스크 (horilab_learn.evaluate.polygons_to_masks와 같은 셈)."""
    masks = [np.zeros((height, width), np.uint8) for _ in range(classes)]
    for polygon in yolo_to_polygons(text, width, height):
        if 0 <= polygon.cls < classes:
            points = np.round(np.array(polygon.points).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(masks[polygon.cls], [points], 1)
    return [mask.astype(bool) for mask in masks]


def _edge(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0


def boundary_distance(a: np.ndarray, b: np.ndarray) -> float | None:
    """두 마스크 경계 사이의 평균 거리 (화소, 양쪽에서 잰 것의 평균). 한쪽이 비면 None."""
    edge_a, edge_b = _edge(a), _edge(b)
    if not edge_a.any() or not edge_b.any():
        return None
    to_a = cv2.distanceTransform((~edge_a).astype(np.uint8), cv2.DIST_L2, 5)
    to_b = cv2.distanceTransform((~edge_b).astype(np.uint8), cv2.DIST_L2, 5)
    return float((to_b[edge_a].sum() + to_a[edge_b].sum()) / (edge_a.sum() + edge_b.sum()))


def difference(
    auto: str, fixed: str, width: int, height: int, classes: Sequence[str]
) -> dict[str, Any]:
    """저절로 그린 정답과 고친 정답의 차이: 글이 같은지, 부류마다 겹친 몫과 경계 거리(화소), 가장 큰 경계 거리,
    한쪽에만 있는 부류 (사람이 그 부류의 면을 새로 그렸거나 다 지웠다: 경계 거리를 잴 수 없다)."""
    a = class_masks(auto, width, height, len(classes))
    f = class_masks(fixed, width, height, len(classes))
    per_class: dict[str, dict[str, float | None]] = {}
    for name, ma, mf in zip(classes, a, f, strict=True):
        union = int((ma | mf).sum())
        if union == 0:
            continue
        per_class[name] = {
            "iou": round(float((ma & mf).sum()) / union, 4),
            "px": None if (d := boundary_distance(ma, mf)) is None else round(d, 2),
        }
    distances = [v["px"] for v in per_class.values() if v["px"] is not None]
    return {
        "same": auto == fixed,
        "px": round(max(distances), 2) if distances else 0.0,
        "only_one_side": [name for name, v in per_class.items() if v["px"] is None],
        "classes": per_class,
    }
