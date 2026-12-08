"""책상 평면 찾기 (horibot 0054의 5: 사진마다 책상 평면으로 카메라 기울기와 높이를 고친다, jenga 0006의 5).

버티기의 깊이에서, 팔이 아는 카메라 자리로 어림한 책상 둘레(±25 mm, 법선 5° 안)에 맞는 평면을 RANSAC으로 찾는다.

- 2026-12-07 판의 R1 도구(horibot build/jenga-r1/camfix.py의 table_plane)와 같은 셈이다: 장들의 깊이 가운데 값(0은
  빼고), 셋째 화소마다의 점, 씨앗 0. 정답 그리기(jenga_learn.table)도 이것을 쓴다.
- 평면은 카메라 좌표다: 카메라 쪽(위)을 보는 단위 법선 n과, n·p + d = 0의 d(카메라의 책상 위 높이 [m]).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plane:
    n: np.ndarray  # 카메라 쪽(위)을 보는 단위 법선, 카메라 좌표
    d: float  # n·p + d = 0. d는 카메라의 책상 위 높이
    inliers: int = 0


def stacked_depth(depths: Sequence[np.ndarray]) -> np.ndarray:
    """버티기 장들의 깊이 가운데 값 (0은 빼고, 한 장이라도 있으면 그 값)."""
    stack = np.stack(list(depths)).astype(np.float32)
    stack[stack <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(stack, axis=0)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def cloud(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """화소마다 카메라 좌표의 점 (h, w, 3). 깊이가 없는 화소는 0이다."""
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (us - K[0, 2]) / K[0, 0] * depth
    y = (vs - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def find_table(pts: np.ndarray, T_arm: np.ndarray, rng: np.random.Generator) -> Plane:
    """점들(N, 3, 카메라 좌표)에서 팔이 아는 책상(카메라 → 셀 T_arm의 z = 0) 둘레의 평면. 못 찾으면 ValueError."""
    n0 = T_arm[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    d0 = float(T_arm[2, 3])
    p = pts[pts[:, 2] > 0.05]
    near = p[np.abs(p @ n0 + d0) < 0.04]
    planes: list[Plane] = []
    rest = near
    for _ in range(3):
        if len(rest) < 500:
            break
        idx = rng.integers(0, len(rest), size=(300, 3))
        a, b, c = rest[idx[:, 0]], rest[idx[:, 1]], rest[idx[:, 2]]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n, axis=1)
        ok = norm > 1e-9
        n, a = n[ok] / norm[ok, None], a[ok]
        n *= np.sign(n @ n0)[:, None]
        good = n @ n0 > np.cos(np.radians(8))
        n, a = n[good], a[good]
        if len(n) == 0:
            break
        d = -np.einsum("ij,ij->i", n, a)
        sample = rest[rng.integers(0, len(rest), size=min(len(rest), 20000))]
        k = int(np.argmax((np.abs(sample @ n.T + d) < 0.0015).sum(axis=0)))
        inl = rest[np.abs(rest @ n[k] + d[k]) < 0.002]
        centroid = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
        nn = vt[2] if vt[2] @ n0 > 0 else -vt[2]
        plane = Plane(nn, -float(nn @ centroid), len(inl))
        planes.append(plane)
        rest = rest[np.abs(rest @ plane.n + plane.d) > 0.004]
    ok_planes = [
        q
        for q in planes
        if q.inliers > 0.03 * len(near)
        and abs(q.d - d0) < 0.025
        and q.n @ n0 > np.cos(np.radians(5))
    ]
    if not ok_planes:
        raise ValueError("책상 평면을 찾지 못했다")
    return max(ok_planes, key=lambda q: q.d)


def table_plane(depths: Sequence[np.ndarray], K: np.ndarray, T_arm: np.ndarray) -> Plane:
    """버티기 장들(깊이 [m])의 책상 평면: R1 도구와 같은 셈 (가운데 값, 셋째 화소마다, 씨앗 0)."""
    points = cloud(stacked_depth(depths), K)
    return find_table(points[::3, ::3].reshape(-1, 3), T_arm, np.random.default_rng(0))
