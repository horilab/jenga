"""보기마다 그 사진의 블록으로 카메라를 고치는 셈 (걸음 0의 실험 2, jenga 0006의 1, horibot 0054의 5).

책상 평면 고침(기울기·높이) 뒤에 남는 책상 위 옮김과 돌림(3자유도)을 "이 보기의 블록들 ↔ 장면의 블록들"을 짝지어 푼다.
짝은 위치와 길이 방향으로 고르고, 튀는 짝은 RANSAC으로 버린다. 길이는 mm, 각은 °다.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mark:
    """한 보기에서 본 블록 하나: 셀 (x, y) [mm], 길이 방향 [°], 믿음."""

    xy: np.ndarray
    yaw: float
    score: float = 1.0


def yaw_gap(a: float, b: float) -> float:
    """길이 방향(앞뒤 같음)의 차 [°]."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


def rigid2d(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """src (n, 2)를 dst로 보내는 가장 작은 제곱의 돌림 R (2 × 2)과 옮김 t: dst ≈ src @ R.T + t."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R, cd - cs @ R.T


def turn_deg(R: np.ndarray) -> float:
    return math.degrees(math.atan2(R[1, 0], R[0, 0]))


@dataclass(frozen=True)
class Fix2d:
    """한 보기의 책상 위 고침: 고친 자리 = 자리 @ R.T + t. 짝이 모자라면 `ok`가 거짓이고 그대로 둔다."""

    R: np.ndarray
    t: np.ndarray
    pairs: int
    rms: float
    ok: bool

    def apply(self, xy: np.ndarray) -> np.ndarray:
        return xy @ self.R.T + self.t


IDENTITY = Fix2d(np.eye(2), np.zeros(2), 0, 0.0, False)


def solve(
    marks: Sequence[Mark],
    scene: Sequence[Mark],
    *,
    window: float = 20.0,
    turn: float = 20.0,
    inlier: float = 3.0,
    min_pairs: int = 3,
) -> Fix2d:
    """보기의 블록을 장면의 블록에 맞추는 고침. 짝 후보는 window [mm] 안, 길이 방향 turn [°] 안이다. 후보 짝 둘마다
    고침을 세워 inlier [mm] 안에 드는 짝이 가장 많은 것을 고르고, 든 짝으로 다시 푼다."""
    cands = [
        (i, j)
        for i, m in enumerate(marks)
        for j, s in enumerate(scene)
        if np.linalg.norm(m.xy - s.xy) <= window and yaw_gap(m.yaw, s.yaw) <= turn
    ]
    if len(cands) < min_pairs:
        return IDENTITY
    src_all = np.array([marks[i].xy for i, _ in cands])
    dst_all = np.array([scene[j].xy for _, j in cands])
    best: list[int] = []
    for a, b in itertools.combinations(range(len(cands)), 2):
        if cands[a][0] == cands[b][0] or cands[a][1] == cands[b][1]:
            continue
        R, t = rigid2d(src_all[[a, b]], dst_all[[a, b]])
        if abs(turn_deg(R)) > 5.0:
            continue
        err = np.linalg.norm(src_all @ R.T + t - dst_all, axis=1)
        inl = [k for k in np.argsort(err) if err[k] <= inlier]
        # 한 블록은 한 짝만
        used_i, used_j, keep = set(), set(), []
        for k in inl:
            i, j = cands[k]
            if i in used_i or j in used_j:
                continue
            used_i.add(i)
            used_j.add(j)
            keep.append(int(k))
        if len(keep) > len(best):
            best = keep
    if len(best) < min_pairs:
        return IDENTITY
    R, t = rigid2d(src_all[best], dst_all[best])
    rms = float(np.sqrt(np.mean(np.sum((src_all[best] @ R.T + t - dst_all[best]) ** 2, axis=1))))
    return Fix2d(R, t, len(best), rms, True)


def cluster(
    views: Sequence[Sequence[Mark]], window: float = 15.0, turn: float = 20.0
) -> list[list[tuple[int, int]]]:
    """여러 보기의 블록을 같은 블록끼리 묶는다 (보기마다 한 블록은 한 묶음에만). 묶음은 (보기, 블록) 목록이다."""
    groups: list[list[tuple[int, int]]] = []
    centers: list[np.ndarray] = []
    yaws: list[float] = []
    order = sorted(range(len(views)), key=lambda v: -len(views[v]))
    for v in order:
        taken: set[int] = set()
        pairs = sorted(
            (
                (float(np.linalg.norm(m.xy - centers[g])), i, g)
                for i, m in enumerate(views[v])
                for g in range(len(groups))
                if yaw_gap(m.yaw, yaws[g]) <= turn
            ),
        )
        assigned: dict[int, int] = {}
        for d, i, g in pairs:
            if d > window or i in assigned or g in taken:
                continue
            assigned[i] = g
            taken.add(g)
        for i, m in enumerate(views[v]):
            if i in assigned:
                g = assigned[i]
                groups[g].append((v, i))
                pts = np.array([views[a][b].xy for a, b in groups[g]])
                centers[g] = np.median(pts, axis=0)
            else:
                groups.append([(v, i)])
                centers.append(m.xy.copy())
                yaws.append(m.yaw)
    return groups


def spread(
    groups: Sequence[Sequence[tuple[int, int]]], positions: Sequence[Sequence[np.ndarray | None]]
) -> list[float]:
    """묶음마다 보기 사이 가장 먼 두 자리의 거리 [mm] (보기 셋 넘게 본 묶음만)."""
    out = []
    for g in groups:
        pts = [positions[v][i] for v, i in g if positions[v][i] is not None]
        if len(pts) < 3:
            continue
        arr = np.array(pts)
        d = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        out.append(float(d.max()))
    return out
