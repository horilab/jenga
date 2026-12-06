"""탑 모양으로 사진에 정답 그리기의 셈 (jenga 0006의 6). 2026-12-05 사진 판 시험(build/fable/.../autolabel.py)을 옮겼다.

1. 깊이에서 탑 윤곽을 뽑는다: 깊이 점을 카메라 자세로 셀 좌표에 옮겨, 책상 위로 6 mm 넘게 솟고 탑 자리 둘레에 든 화소.
2. 블록의 면(끝면, 긴 옆면, 윗면·밑면)을 가림까지 넣어 그린다 (화소마다 가까운 면이 이긴다).
3. 탑은 손으로 놓아 1 cm 안에서 어긋나고 카메라 자세도 자세마다 5 ~ 9 mm 틀리므로, 탑 전체를 책상 위에서 (dx, dy)만큼
   옮겨 가며 그린 윤곽과 깊이 윤곽의 IoU가 가장 큰 자리를 찾는다 (3 mm 간격 ±12 mm, 다음 1 mm 간격 ±2 mm).
4. 그 자리에서 보이는 면마다 조각 하나가 정답이다. 150화소가 안 되거나 가려서 35%가 안 보이는 면은 뺀다.
모든 길이는 m, 회전 R은 블록 축(x 길이, y 폭, z 높이)을 셀 좌표로 옮기는 3×3이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 부류: 끝면(블록 x축), 긴 옆면(y축), 윗면·밑면(z축)
CLASSES = ("end", "side", "top")
FACES = (
    (0, 1, 0),
    (0, -1, 0),
    (1, 1, 1),
    (1, -1, 1),
    (2, 1, 2),
    (2, -1, 2),
)  # (법선 축, 부호, 부류)
MIN_COS = 0.2  # 등을 보이거나 78°보다 비스듬한 면은 그리지 않는다
MIN_PIXELS, MIN_VISIBLE = 150, 0.35


@dataclass(frozen=True)
class Block:
    center: np.ndarray  # (3,) m
    rotation: np.ndarray  # (3, 3)


@dataclass(frozen=True)
class Camera:
    pose: np.ndarray  # (4, 4) 카메라 → 셀
    K: np.ndarray  # (3, 3) 렌즈 (깊이와 왼쪽 눈 영상이 같은 값)


@dataclass(frozen=True)
class Drawn:
    ids: np.ndarray  # 화소마다 면 번호 (0은 없음, 1부터 faces 차례)
    faces: list[dict]  # 면마다 block, cls, cos, area, axis, sign (블록 축과 바깥 쪽)
    depth: np.ndarray | None = None  # 화소마다 그린 면까지의 카메라 z (m, 없는 곳 inf)


def face_corners(
    block: Block, half: np.ndarray, axis: int, sign: int
) -> tuple[np.ndarray, np.ndarray]:
    a, b = [k for k in range(3) if k != axis]
    normal = block.rotation[:, axis] * sign
    center = block.center + normal * half[axis]
    u, v = block.rotation[:, a] * half[a], block.rotation[:, b] * half[b]
    return np.array([center - u - v, center + u - v, center + u + v, center - u + v]), normal


def render(
    blocks: list[Block],
    half: np.ndarray,
    camera: Camera,
    shape: tuple[int, int],
    shift: tuple[float, float],
) -> Drawn:
    """면마다 번호를 칠한 그림. shift는 탑 전체를 책상 위에서 옮긴 길이 (dx, dy)."""
    h, w = shape
    inv = np.linalg.inv(camera.pose)
    K = camera.K
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    ids = np.zeros((h, w), np.int32)
    zbuf = np.full((h, w), np.inf, np.float32)
    faces: list[dict] = []
    offset = np.array([shift[0], shift[1], 0.0])
    for index, block in enumerate(blocks):
        moved = Block(block.center + offset, block.rotation)
        for axis, sign, cls in FACES:
            corners, normal = face_corners(moved, half, axis, sign)
            pc = corners @ inv[:3, :3].T + inv[:3, 3]
            nc = inv[:3, :3] @ normal
            if pc[:, 2].min() < 0.03:
                continue
            mid = pc.mean(axis=0)
            cos = -float(nc @ (mid / np.linalg.norm(mid)))
            if cos < MIN_COS:
                continue
            uv = np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], axis=1)
            x0, y0 = np.floor(uv.min(axis=0)).astype(int)
            x1, y1 = np.ceil(uv.max(axis=0)).astype(int) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            polygon = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(polygon, [np.round(uv - [x0, y0]).astype(np.int32)], 1)
            us, vs = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            rays = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, float)], axis=-1)
            z = (nc @ pc[0]) / (rays @ nc)
            near = (polygon > 0) & (z < zbuf[y0:y1, x0:x1]) & (z > 0)
            faces.append(
                {
                    "block": index,
                    "cls": cls,
                    "cos": cos,
                    "area": int(polygon.sum()),
                    "axis": axis,
                    "sign": sign,
                }
            )
            ids[y0:y1, x0:x1][near] = len(faces)
            zbuf[y0:y1, x0:x1][near] = z[near]
    return Drawn(ids, faces, zbuf)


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
