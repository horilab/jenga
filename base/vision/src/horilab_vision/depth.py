"""깊이 사진을 점으로 (jenga 0006의 2, 10): 버티는 동안의 장을 겹치고, 화소를 점으로 바꾸고, 평면을 맞춘다.

깊이는 m, 렌즈 K는 깊이와 같은 화소의 3×3, 자세 T는 카메라 → 바깥 좌표(셀)의 4×4다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def median_depth(frames: Sequence[np.ndarray], least: int | None = None) -> np.ndarray:
    """장마다의 깊이를 화소마다 가운데 값으로 겹친다. 깊이가 없는(0) 장은 빼고, 읽힌 장이 least보다 적은 화소는 0이다 (없으면 절반
    넘게).

    `np.nanmedian`은 모두 빈 화소마다 경고를 하나씩 만들어 1280 × 720 넉 장에 0.7초를 쓴다: 줄을 세워 빈 장(0) 다음부터 고른다."""
    n = len(frames)
    stack = np.sort(np.stack([np.asarray(f, np.float32) for f in frames]), axis=0)
    filled = (stack > 0).sum(axis=0)
    out = np.zeros(stack.shape[1:], np.float32)
    for k in range(n // 2 + 1 if least is None else least, n + 1):
        low, high = stack[n - k + (k - 1) // 2], stack[n - k + k // 2]
        np.copyto(out, (low + high) / 2, where=filled == k)
    return out


def rays(K: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """화소마다 z = 1인 카메라 좌표 (h, w, 3)."""
    h, w = shape
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)


def points_of(depth: np.ndarray, K: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """깊이가 있는 화소(mask 안)의 카메라 좌표 점 (N, 3)."""
    ys, xs = np.nonzero((depth > 0) if mask is None else (mask & (depth > 0)))
    z = depth[ys, xs].astype(np.float64)
    return np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)


def moved(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """점을 T로 옮긴다."""
    return points @ T[:3, :3].T + T[:3, 3]


def in_box(
    depth: np.ndarray, K: np.ndarray, T: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """바깥 좌표로 옮긴 점이 상자 [lo, hi] 안에 드는 화소."""
    world = rays(K, depth.shape) * depth[..., None] @ T[:3, :3].T + T[:3, 3]
    return (depth > 0) & np.all(world >= lo, axis=-1) & np.all(world <= hi, axis=-1)


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray  # 단위 벡터, toward 쪽을 본다
    point: np.ndarray  # 남은 점의 가운데
    rms: float  # 남은 점의 평면에서 떨어진 거리의 제곱 평균 제곱근
    inliers: np.ndarray  # 넣은 점마다 남았는지 (bool)


def fit_plane(
    points: np.ndarray,
    toward: np.ndarray | None = None,
    *,
    rounds: int = 4,
    spread: float = 3.0,
    floor: float = 0.0003,
    min_points: int = 30,
) -> Plane | None:
    """최소 제곱 평면을 맞추고, 떨어진 거리가 가운데 값의 spread배(MAD 기준, floor 아래로는 floor)를 넘는 점을
    빼며 다시 맞춘다. 법선은 toward(카메라 자리)를 보게 돌린다. 점이 모자라면 None이다."""
    if len(points) < min_points:
        return None
    keep = np.ones(len(points), bool)
    center, normal = _least_squares(points[keep])
    for _ in range(rounds):
        distance = np.abs((points - center) @ normal)
        scale = 1.4826 * float(np.median(distance[keep]))
        within = distance <= max(spread * scale, floor)
        if within.sum() < min_points or np.array_equal(within, keep):
            break
        keep = within
        center, normal = _least_squares(points[keep])
    if toward is not None and float((toward - center) @ normal) < 0:
        normal = -normal
    distance = np.abs((points[keep] - center) @ normal)
    return Plane(
        normal=normal, point=center, rms=float(np.sqrt(np.mean(distance**2))), inliers=keep
    )


def _least_squares(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = points.mean(axis=0)
    # 점 N개의 N×N을 만들지 않는 SVD (1280×720에서 메모리가 모자랐다, 2026-12-05 시험)
    _, _, vt = np.linalg.svd(points - center, full_matrices=False)
    return center, vt[2]
