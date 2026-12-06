"""시험용 합성 장면: 책상 위의 블록을 깊이, 면 번호, 왼쪽 눈 영상(끝면에 칠한 줄)으로 그린다."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from horilab_vision.depth import rays
from jenga_tower.params import EndMarks

K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
SHAPE = (720, 1280)
SIZE = np.array([0.075, 0.025, 0.018])
TABLE, FACE, LINE = 70, 180, 60  # 밝기


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """카메라 → 셀 (카메라 z가 target 쪽, x가 오른쪽, y가 아래)."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def block(center: tuple[float, float, float], yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = center
    return T


@dataclass
class Drawn:
    depth: np.ndarray  # m
    ids: np.ndarray  # 0은 없음(책상), 1부터 faces 차례
    faces: list[tuple[int, int, int]]  # (블록, 축, 부호)
    image: np.ndarray  # BGR


def draw(blocks: list[np.ndarray], T_cam: np.ndarray, marks: EndMarks | None = None) -> Drawn:
    inv = np.linalg.inv(T_cam)
    r = rays(K, SHAPE).astype(np.float64)
    # 책상 (셀 z = 0)
    n_t = inv[:3, :3] @ np.array([0.0, 0.0, 1.0])
    p_t = inv[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (n_t @ p_t) / (r @ n_t)
    depth = np.where(t_table > 0, t_table, 0.0)
    ids = np.zeros(SHAPE, np.int32)
    gray = np.full(SHAPE, TABLE, np.uint8)
    faces: list[tuple[int, int, int]] = []
    zbuf = np.where(depth > 0, depth, np.inf)
    for b, T in enumerate(blocks):
        R, c = T[:3, :3], T[:3, 3]
        for axis in range(3):
            for sign in (1, -1):
                n = R[:, axis] * sign
                point = c + n * SIZE[axis] / 2
                n_c, p_c = inv[:3, :3] @ n, inv[:3, :3] @ point + inv[:3, 3]
                if n_c @ p_c >= 0:  # 등을 보인다
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (n_c @ p_c) / (r @ n_c)
                hit = r * t[..., None]
                local = (hit - p_c) @ (inv[:3, :3] @ R)  # 블록 축 자리
                k1, k2 = (k for k in range(3) if k != axis)
                inside = (
                    (t > 0)
                    & (np.abs(local[..., k1]) <= SIZE[k1] / 2)
                    & (np.abs(local[..., k2]) <= SIZE[k2] / 2)
                    & (t < zbuf)
                )
                faces.append((b, axis, sign))
                ids[inside] = len(faces)
                zbuf[inside] = t[inside]
                depth[inside] = t[inside]
                shade = np.full(SHAPE, FACE, np.uint8)
                if marks is not None and axis == 0:
                    y, z = local[..., 1], local[..., 2]
                    on = np.zeros(SHAPE, bool)
                    for m in marks.lateral:
                        on |= np.abs(y - m) < marks.width / 2
                    on &= np.abs(z) < marks.length / 2
                    shade[on] = LINE
                gray[inside] = shade[inside]
    image = np.repeat(gray[..., None], 3, axis=2)
    return Drawn(depth=depth.astype(np.float32), ids=ids, faces=faces, image=image)
