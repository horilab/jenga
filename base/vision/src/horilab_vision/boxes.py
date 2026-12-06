"""크기를 아는 상자를 면의 깊이 점에 맞춘다 (jenga 0006의 2의 3, 10). 팔레타이징(크기 다른 상자)도 그대로 쓴다.

분할 모델이 "어느 점이 어느 면인가"를 내면, 면마다 평면을 맞춰 상자 자세의 후보를 내고(guess), 같은 상자의 면을
묶어(group) 하나로 합친다(merge). 길이는 m다.

- 면 하나에서: 법선이 그 면의 축이고, 그 축의 가운데는 평면에서 반 크기만큼 안쪽이다 (깊이로 재서 가장 정확하다).
  면 안의 두 축은 점의 퍼짐(주성분)으로 정한다. 두 축의 크기가 30% 안으로 비슷하면 위쪽 축(up_axis)을 중력 쪽에 맞춘다.
  면 안의 가운데는 점의 1 ~ 99% 자리의 가운데다. 보인 길이가 크기보다 많이 짧으면(short_limit) 가린 것으로 보고 그
  축은 재지 않은 것으로 둔다. 크기의 OVERSIZE배보다 길면 조각이 면 여럿에 걸친 것이라 쓰지 않는다.
- 같은 상자: 세 축이 ANGLE 안에서 맞고, 가운데가 둘 다 잰 축에서 tol 안, 한쪽이라도 재지 않은 축에서는 반 크기 + tol
  안이다. 한 상자에 같은 축의 면은 하나만 든다.
- 합치기: 법선이 둘 넘게 있으면 그 둘로 축을 정한다. 축마다 가운데는 무게 평균이다: 법선 축은 σ 0.5 mm, 면 안의
  잰 축은 1.5 mm, 재지 않은 축은 10 mm로 본다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from horilab_vision.depth import Plane

UP = np.array([0.0, 0.0, 1.0])
ANGLE = math.radians(20.0)
SIGMA_NORMAL, SIGMA_SEEN, SIGMA_HIDDEN = 0.0005, 0.0015, 0.010
LOW, HIGH = 1.0, 99.0  # 보인 길이를 재는 점의 자리 [%]
OVERSIZE = (
    1.3  # 보인 길이가 상자 면의 이 배를 넘으면 그 조각은 면 하나가 아니다 (면 둘이 뭉치면 2배쯤)
)


def short_limit(size: float) -> float:
    """이보다 짧게 보이면 가린 것으로 본다: 크기에서 3 mm나 8% 가운데 큰 것을 뺀 길이."""
    return size - max(0.003, 0.08 * size)


@dataclass(frozen=True)
class FaceSeen:
    axis: int  # 이 면의 법선이 상자의 어느 축인가 (0, 1, 2)
    plane: Plane  # 바깥 좌표. 법선은 상자 밖(카메라 쪽)을 본다
    points: np.ndarray  # 평면에 남은 점 (N, 3), 바깥 좌표
    score: float = 1.0  # 모델 점수 따위 (0 ~ 1)


@dataclass(frozen=True)
class BoxGuess:
    """면 하나에서 낸 상자 후보."""

    R: np.ndarray  # 상자 축 → 바깥 (3×3)
    center: np.ndarray
    measured: np.ndarray  # (3,) bool: 가운데를 잰 축
    extents: np.ndarray  # (3,) 보인 길이 (법선 축은 nan)
    face: FaceSeen


@dataclass(frozen=True)
class BoxFit:
    T: np.ndarray  # 상자 → 바깥 (4×4)
    measured: tuple[bool, bool, bool]  # 가운데를 잰 축
    faces: tuple[FaceSeen, ...]
    rms: float  # 면 평면의 rms 가운데 가장 큰 것
    size_error: float  # 다 보인 축에서 보인 길이와 크기의 차 가운데 가장 큰 것 (없으면 0)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _right_handed(R: np.ndarray, fixed: Sequence[int]) -> np.ndarray:
    """det이 -1이면 fixed에 없는 축 하나를 뒤집는다 (상자는 축마다 뒤집어도 같은 모양이다)."""
    if np.linalg.det(R) < 0:
        free = next(k for k in (2, 1, 0) if k not in fixed)
        R = R.copy()
        R[:, free] = -R[:, free]
    return R


def guess(
    face: FaceSeen, size: np.ndarray, *, up: np.ndarray = UP, up_axis: int | None = None
) -> BoxGuess:
    a = face.axis
    b, c = (k for k in range(3) if k != a)
    n = face.plane.normal
    offsets = face.points - face.plane.point
    flat = offsets - np.outer(offsets @ n, n)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    e1 = _unit(vt[0] - (vt[0] @ n) * n)
    e2 = np.cross(n, e1)
    if abs(size[b] - size[c]) / max(size[b], size[c]) >= 0.3:
        longer, shorter = (b, c) if size[b] > size[c] else (c, b)
        axes = {longer: e1, shorter: e2}
    elif up_axis in (b, c) and abs(float(n @ up)) < 0.7:
        vertical = _unit(up - (up @ n) * n)
        other = c if up_axis == b else b
        axes = {up_axis: vertical, other: np.cross(n, vertical)}
    else:
        axes = {b: e1, c: e2}
    R = np.zeros((3, 3))
    R[:, a], R[:, b], R[:, c] = n, axes[b], axes[c]
    R = _right_handed(R, fixed=(a,))
    measured = np.zeros(3, bool)
    measured[a] = True
    extents = np.full(3, np.nan)
    center = face.plane.point - n * size[a] / 2
    for k in (b, c):
        t = offsets @ R[:, k]
        lo, hi = np.percentile(t, [LOW, HIGH])
        extents[k] = (hi - lo) / ((HIGH - LOW) / 100)
        center = center + R[:, k] * (lo + hi) / 2
        measured[k] = extents[k] >= short_limit(float(size[k]))
    return BoxGuess(R=R, center=center, measured=measured, extents=extents, face=face)


def _quality(g: BoxGuess) -> float:
    return len(g.face.points) * g.face.score / (g.face.plane.rms + 0.0002)


def _fits(g: BoxGuess, members: list[BoxGuess], size: np.ndarray, tol: float) -> float | None:
    """g가 members와 같은 상자면 가운데의 떨어진 정도(작을수록 가깝다), 아니면 None."""
    ref = members[0]
    if g.face.axis in {m.face.axis for m in members}:
        return None
    cos = math.cos(ANGLE)
    if any(abs(float(g.R[:, k] @ ref.R[:, k])) < cos for k in range(3)):
        return None
    seen = np.any([m.measured for m in members], axis=0)
    center = np.mean([m.center for m in members], axis=0)
    gap = 0.0
    for k in range(3):
        d = abs(float((g.center - center) @ ref.R[:, k]))
        limit = tol if (g.measured[k] and seen[k]) else size[k] / 2 + tol
        if d > limit:
            return None
        gap += d / limit
    return gap


def group(
    guesses: Sequence[BoxGuess], size: np.ndarray, *, tol: float = 0.008
) -> list[list[BoxGuess]]:
    """같은 상자의 후보끼리 묶는다. 좋은 후보(점이 많고 평면이 고른 것)부터 넣는다."""
    boxes: list[list[BoxGuess]] = []
    for g in sorted(guesses, key=_quality, reverse=True):
        scored = [
            (gap, i) for i, m in enumerate(boxes) if (gap := _fits(g, m, size, tol)) is not None
        ]
        if scored:
            boxes[min(scored)[1]].append(g)
        else:
            boxes.append([g])
    return boxes


def merge(members: Sequence[BoxGuess], size: np.ndarray) -> BoxFit:
    """같은 상자의 후보를 하나로 합친다. members[0]이 가장 좋은 후보다."""
    ref = members[0]
    normals: dict[int, np.ndarray] = {}
    for m in members:
        k = m.face.axis
        normals[k] = normals.get(k, np.zeros(3)) + m.face.plane.normal * np.sign(
            float(m.face.plane.normal @ ref.R[:, k])
        ) * len(m.face.points)
    order = sorted(normals, key=lambda k: -float(np.linalg.norm(normals[k])))
    R = ref.R.copy()
    first = order[0]
    R[:, first] = _unit(normals[first])
    if len(order) > 1:
        second = order[1]
        v = normals[second] - (normals[second] @ R[:, first]) * R[:, first]
        R[:, second] = _unit(v)
    else:
        second = next(k for k in range(3) if k != first)
        v = ref.R[:, second] - (ref.R[:, second] @ R[:, first]) * R[:, first]
        R[:, second] = _unit(v)
    third = 3 - first - second
    R[:, third] = np.cross(R[:, first], R[:, second])
    if (first, second) in ((1, 0), (2, 1), (0, 2)):
        R[:, third] = -R[:, third]
    center = np.zeros(3)
    measured = [False, False, False]
    for k in range(3):
        values, weights = [], []
        for m in members:
            if m.face.axis == k:
                sigma = SIGMA_NORMAL
            elif m.measured[k]:
                sigma = SIGMA_SEEN
            else:
                sigma = SIGMA_HIDDEN
            values.append(float(m.center @ R[:, k]))
            weights.append(1.0 / sigma**2)
            measured[k] = measured[k] or bool(m.measured[k])
        center += R[:, k] * float(np.average(values, weights=weights))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, center
    errors = [
        abs(float(m.extents[k]) - float(size[k]))
        for m in members
        for k in range(3)
        if k != m.face.axis and m.measured[k]
    ]
    return BoxFit(
        T=T,
        measured=(measured[0], measured[1], measured[2]),
        faces=tuple(m.face for m in members),
        rms=max(m.face.plane.rms for m in members),
        size_error=max(errors) if errors else 0.0,
    )


def oversized(g: BoxGuess, size: np.ndarray) -> bool:
    """보인 길이가 상자 면의 OVERSIZE배를 넘는다: 조각이 면 여럿(이웃 상자, 뒤의 물건)에 걸쳤다. 2026-12-05 사진 판의
    블록 면 조각은 크기의 0.92 ~ 1.08배가 대부분이고, 1.5 ~ 2배는 위아래 층의 면이 한 조각으로 뭉친 것이었다."""
    return any(g.extents[k] > size[k] * OVERSIZE for k in range(3) if k != g.face.axis)


def fit_boxes(
    faces: Sequence[FaceSeen],
    size: np.ndarray,
    *,
    up: np.ndarray = UP,
    up_axis: int | None = None,
    tol: float = 0.008,
) -> list[BoxFit]:
    """면들에서 상자들을 낸다. 상자 면보다 큰 조각은 쓰지 않는다."""
    guesses = [guess(f, size, up=up, up_axis=up_axis) for f in faces]
    guesses = [g for g in guesses if not oversized(g, size)]
    return [merge(members, size) for members in group(guesses, size, tol=tol)]
