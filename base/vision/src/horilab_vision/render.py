"""크기를 아는 상자들의 면을 가림까지 넣어 장에 그린다 (화소마다 가까운 면이 이긴다).

jenga의 정답 그리기(`jenga_learn.render`, 0006의 6)에서 옮겼다 (2026-12-10). 바뀜 보고(`jenga_perception.change`)도
블록 영역을 이것으로 잡는다. 모든 길이는 m, 회전 R은 상자 축(x 길이, y 폭, z 높이)을 셀 좌표로 옮기는 3×3이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# 부류: 끝면(상자 x축), 긴 옆면(y축), 윗면·밑면(z축)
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
    faces: list[dict]  # 면마다 block, cls, cos, area, axis, sign (상자 축과 바깥 쪽)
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
    shift: tuple[float, float] = (0.0, 0.0),
) -> Drawn:
    """면마다 번호를 칠한 그림. shift는 상자 전체를 책상 위에서 옮긴 길이 (dx, dy)."""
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
