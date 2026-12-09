"""셀의 수평 평면에 사진을 펴는 셈 (jenga 0006의 1, 2026-12-07 가까운 보기 견주기의 공통 셈).

고친 카메라 자리 T(카메라 → 셀, 책상 z = 0)와 렌즈 값 K로, 수평 평면(z = 물체 윗면 높이) 위 격자 점마다 사진의 화소를
낸다. 상자 꼴 물체의 윗면을 위에서 본 장이면 어느 응용이나 쓴다. 길이는 m다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Grid:
    """수평 평면(셀 z = z) 위의 격자. 격자 좌표 (a, b)는 c0에서 psi만큼 돈 축(a: 물체 길이 쪽, b: 폭 쪽) [m]."""

    c0: np.ndarray
    psi: float
    a: np.ndarray
    b: np.ndarray
    res: float
    z: float

    def cell(self, ab: np.ndarray) -> np.ndarray:
        """격자 좌표 (..., 2) → 셀 (x, y)."""
        ab = np.asarray(ab, float)
        c, s = math.cos(self.psi), math.sin(self.psi)
        out = np.empty(ab.shape)
        out[..., 0] = self.c0[0] + (c * ab[..., 0] - s * ab[..., 1])
        out[..., 1] = self.c0[1] + (s * ab[..., 0] + c * ab[..., 1])
        return out

    def to_px(self, ab: np.ndarray) -> np.ndarray:
        """격자 좌표 (..., 2) → 격자 그림의 (열, 행) 실수 자리."""
        out = np.empty(ab.shape)
        out[..., 0] = (ab[..., 0] - self.a[0]) / self.res
        out[..., 1] = (ab[..., 1] - self.b[0]) / self.res
        return out

    def of_cell(self, xy: np.ndarray) -> np.ndarray:
        """셀 (x, y) → 격자 좌표 (a, b)."""
        c, s = math.cos(self.psi), math.sin(self.psi)
        d = np.asarray(xy, float) - self.c0
        return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def make_grid(c0: np.ndarray, psi: float, half: tuple[float, float], res: float, z: float) -> Grid:
    """c0 둘레 ±half[0] × ±half[1]을 res 칸으로 (가운데 칸이 c0)."""
    na, nb = round(2 * half[0] / res) + 1, round(2 * half[1] / res) + 1
    a = (np.arange(na) - (na - 1) / 2) * res
    b = (np.arange(nb) - (nb - 1) / 2) * res
    return Grid(np.asarray(c0, float), psi, a, b, res, z)


def grid_pixels(g: Grid, T: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """격자 점마다 사진 화소 (u, v)와 그 점의 카메라 z [m]. 격자 점의 카메라 좌표는 (a, b)의 1차 식이라
    (R^T (c0 + a 축_a + b 축_b − t)), 줄(a)과 칸(b)을 펼쳐 더한다 (점마다 행렬 곱 대신, 2026-12-09 걸음 1의 셈 줄이기)."""
    c, s = math.cos(g.psi), math.sin(g.psi)
    R, t = T[:3, :3], T[:3, 3]
    base = R.T @ (np.array([g.c0[0], g.c0[1], g.z]) - t)
    da = R.T @ np.array([c, s, 0.0])
    db = R.T @ np.array([-s, c, 0.0])
    A, B = g.a[None, :], g.b[:, None]
    pcx = (base[0] + da[0] * A) + db[0] * B
    pcy = (base[1] + da[1] * A) + db[1] * B
    pcz = (base[2] + da[2] * A) + db[2] * B
    u = K[0, 0] * pcx / pcz + K[0, 2]
    v = K[1, 1] * pcy / pcz + K[1, 2]
    return u.astype(np.float32), v.astype(np.float32), pcz


def heights(
    depth: np.ndarray, K: np.ndarray, T: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """격자 점이 비추는 화소(가장 가까운 화소)의 깊이로 잰 셀 높이 [m]. 깊이가 없거나 사진 밖이면 nan."""
    h, w = depth.shape
    ui = np.rint(u).astype(np.float32)
    vi = np.rint(v).astype(np.float32)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    # 온 화소 자리라 가까운 화소 읽기가 depth[vi, ui] 그대로다 (사진 밖은 0)
    z = cv2.remap(
        depth.astype(np.float32, copy=False),
        ui,
        vi,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # 셀 높이 = T 셋째 줄 · (카메라 점) = z (T20 (u−cx)/fx + T21 (v−cy)/fy + T22) + T23
    q = (T[2, 2] - T[2, 0] * K[0, 2] / K[0, 0] - T[2, 1] * K[1, 2] / K[1, 1]) + (
        (T[2, 0] / K[0, 0]) * ui + (T[2, 1] / K[1, 1]) * vi
    )
    pz = z * q + T[2, 3]
    return np.where(inside & (z > 0.03), pz, np.nan).astype(np.float32)


def remap(img: np.ndarray, u: np.ndarray, v: np.ndarray, nearest: bool = False) -> np.ndarray:
    """격자 점마다 사진 값 (사진 밖은 0)."""
    mode = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.remap(img, u, v, mode, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to_plane(uv: np.ndarray, T: np.ndarray, K: np.ndarray, z: float) -> np.ndarray:
    """화소 (..., 2)의 광선이 셀 수평 평면 z와 만나는 점 (..., 2) [m]."""
    uv = np.asarray(uv, float)
    ray = np.stack(
        [
            (uv[..., 0] - K[0, 2]) / K[0, 0],
            (uv[..., 1] - K[1, 2]) / K[1, 1],
            np.ones(uv.shape[:-1]),
        ],
        -1,
    )
    d = ray @ T[:3, :3].T
    s = (z - T[2, 3]) / d[..., 2]
    return T[:2, 3] + s[..., None] * d[..., :2]


def wrap180(deg: float) -> float:
    """길이 방향(앞뒤가 같다)의 각 차 [-90, 90)."""
    return (deg + 90.0) % 180.0 - 90.0
