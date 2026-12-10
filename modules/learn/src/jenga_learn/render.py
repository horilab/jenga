"""탑 모양으로 사진에 정답 그리기의 셈 (jenga 0006의 6). 2026-12-05 사진 판 시험(build/fable/.../autolabel.py)을 옮겼다.

1. 깊이에서 탑 윤곽을 뽑는다: 깊이 점을 카메라 자세로 셀 좌표에 옮겨, 책상 위로 6 mm 넘게 솟고 탑 자리 둘레에 든 화소.
2. 블록의 면(끝면, 긴 옆면, 윗면·밑면)을 가림까지 넣어 그린다 (화소마다 가까운 면이 이긴다).
3. 탑은 손으로 놓아 1 cm 안에서 어긋나고 카메라 자세도 자세마다 5 ~ 9 mm 틀리므로, 탑 전체를 책상 위에서 (dx, dy)만큼
   옮겨 가며 그린 윤곽과 깊이 윤곽의 IoU가 가장 큰 자리를 찾는다 (3 mm 간격 ±12 mm, 다음 1 mm 간격 ±2 mm).
4. 그 자리에서 보이는 면마다 조각 하나가 정답이다. 150화소가 안 되거나 가려서 35%가 안 보이는 면은 뺀다.
모든 길이는 m, 회전 R은 블록 축(x 길이, y 폭, z 높이)을 셀 좌표로 옮기는 3×3이다.
"""

from __future__ import annotations

import cv2
import numpy as np

# 면 그리기(2의 셈)는 게임 중 인식도 쓰므로 바탕으로 옮겼다 (2026-12-10, horilab_vision.render)
from horilab_vision.render import (
    CLASSES,
    FACES,
    MIN_COS,
    Block,
    Camera,
    Drawn,
    face_corners,
    render,
)

__all__ = [
    "CLASSES",
    "FACES",
    "MIN_COS",
    "MIN_PIXELS",
    "MIN_VISIBLE",
    "Block",
    "Camera",
    "Drawn",
    "crop_box",
    "face_corners",
    "fit",
    "foreground",
    "label_lines",
    "render",
]

MIN_PIXELS, MIN_VISIBLE = 150, 0.35


def foreground(
    depth_m: np.ndarray, camera: Camera, box_lo: np.ndarray, box_hi: np.ndarray
) -> np.ndarray:
    """깊이에서 책상 위로 6 mm 넘게(20 cm 아래로) 솟고, 탑 자리 둘레(±10 mm 더)에 든 화소."""
    h, w = depth_m.shape
    K = camera.K
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = depth_m
    points = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    cell = points @ camera.pose[:3, :3].T + camera.pose[:3, 3]
    inside = np.all(cell[..., :2] > box_lo - 0.01, axis=-1) & np.all(
        cell[..., :2] < box_hi + 0.01, axis=-1
    )
    return (z > 0.05) & (cell[..., 2] > 0.006) & (cell[..., 2] < 0.2) & inside


def fit(
    blocks: list[Block], half: np.ndarray, camera: Camera, fg: np.ndarray
) -> tuple[tuple[float, float], float]:
    """그린 윤곽과 깊이 윤곽(fg)의 IoU가 가장 큰 탑 옮김 (dx, dy)와 그 IoU."""
    best, shift = -1.0, (0.0, 0.0)
    valid = (
        cv2.dilate(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    )  # 깊이가 빈 가장자리를 조금 봐준다
    for step, span in ((0.003, 0.012), (0.001, 0.002)):
        base = shift
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                drawn = render(blocks, half, camera, fg.shape, (base[0] + dx, base[1] + dy))
                mask = drawn.ids > 0
                iou = float((mask & valid).sum() / max(1, (mask | fg).sum()))
                if iou > best:
                    best, shift = iou, (base[0] + dx, base[1] + dy)
    return shift, best


def label_lines(drawn: Drawn, crop: tuple[int, int, int, int]) -> list[str]:
    """보이는 면마다 YOLO 분할 꼴의 한 줄 ("부류 x1 y1 ...", 자른 그림 안의 0~1)."""
    x0, y0, x1, y1 = crop
    lines = []
    for number, face in enumerate(drawn.faces, start=1):
        visible = (drawn.ids == number)[y0:y1, x0:x1]
        count = int(visible.sum())
        if count < MIN_PIXELS or count < MIN_VISIBLE * face["area"]:
            continue
        contours, _ = cv2.findContours(
            visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), 1.0, True).reshape(-1, 2)
        if len(outline) < 3:
            continue
        points = outline / [x1 - x0, y1 - y0]
        lines.append(f"{face['cls']} " + " ".join(f"{v:.5f}" for v in points.reshape(-1)))
    return lines


def crop_box(drawn: Drawn, margin: int = 60) -> tuple[int, int, int, int] | None:
    """그린 탑 둘레로 margin 화소 더 자른 칸 (x0, y0, x1, y1). 탑이 2,000화소보다 작게 보이면 None."""
    ys, xs = np.nonzero(drawn.ids > 0)
    if len(xs) < 2000:
        return None
    h, w = drawn.ids.shape
    return (
        max(int(xs.min()) - margin, 0),
        max(int(ys.min()) - margin, 0),
        min(int(xs.max()) + margin, w),
        min(int(ys.max()) + margin, h),
    )
