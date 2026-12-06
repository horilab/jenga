"""끝면 줄 읽기 (0006의 2의 4): 끝면 평면에 사진을 0.1 mm 눈금으로 펴고, 옆은 칠한 홈 넷의 자리, 높이는 줄의 위아래
끝으로 읽는다. 줄 길이가 정한 폭(params의 [marks]) 밖이면 그 읽기를 버린다. 2026-12-05 아침·밤 사진 시험
(아침 사진 먼 보기에서 높이 90%가 0.82 mm)의 셈을 옮겼다.

평면은 다른 읽기(상자 맞추기)가 준다: 끝면 가운데 c0, 옆 방향 eu(블록 y), 위 방향 ev(블록 z)를 카메라 좌표로 받아,
홈 무늬의 가운데가 c0에서 eu, ev 쪽으로 얼마나 떨어졌는지를 낸다. 홈은 양 끝면에 같은 y 자리로 나 있어 밖에서 보면
두 끝면의 무늬가 좌우로 뒤집히므로 두 꼴 다 맞춘다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from jenga_tower.params import EndMarks

GRID = 0.1  # 눈금 [mm]
U = np.arange(-20.0, 20.0 + GRID / 2, GRID)  # 옆 [mm]
V = np.arange(-14.0, 14.0 + GRID / 2, GRID)  # 위 [mm]
BAND = 6.0  # 홈 자리를 찾을 때 평균 내는 위아래 띠 [mm]
MIN_CONTRAST = 8.0  # 줄이 둘레보다 이만큼 어두워야 읽는다 (밝기 단위, 2026-12-05 시험)


@dataclass(frozen=True)
class EndRead:
    lateral: float  # 홈 무늬 가운데의 eu 쪽 자리 [m] (c0에서)
    height: float  # 줄 가운데의 ev 쪽 자리 [m] (c0에서)
    length: float  # 읽은 줄 길이 [m]
    score: float  # 홈 무늬가 맞은 정도 (0 ~ 1)
    mirror: bool  # 무늬가 뒤집혀 보였는지
    contrast: float


def rectify(
    gray: np.ndarray, c0: np.ndarray, eu: np.ndarray, ev: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """평면 위 눈금 (len(V), len(U))의 밝기. 위쪽 줄이 +V다."""
    uu, vv = np.meshgrid(U, V)
    points = c0 + (uu[..., None] * eu + vv[..., None] * ev) * 1e-3
    z = points[..., 2]
    x = (K[0, 0] * points[..., 0] / z + K[0, 2]).astype(np.float32)
    y = (K[1, 1] * points[..., 1] / z + K[1, 2]).astype(np.float32)
    return cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderValue=0)[::-1]


def _detrend(profile: np.ndarray, window: int) -> np.ndarray:
    """넓은 밝기 흐름(창의 가운데 값)을 빼고 어두운 쪽만 남긴다."""
    pad = np.pad(profile, window // 2, mode="edge")
    base = np.array([np.median(pad[i : i + window]) for i in range(len(profile))])
    return np.clip(base - profile, 0, None)


def visible_columns(patch: np.ndarray) -> np.ndarray:
    """끝면이 보이는 열. 가운데 띠가 전체의 0.6배보다 어두운 열이 3 mm 넘게 이어지면 가린 것(검은 손가락)으로 본다.
    칠한 홈(폭 1.2 mm)은 좁아서 남는다."""
    rows = np.abs(V[::-1]) < BAND
    column = np.median(patch[rows].astype(float), axis=0)
    dark = column < 0.6 * np.median(column)
    visible = np.ones(len(column), bool)
    i = 0
    while i < len(dark):
        if not dark[i]:
            i += 1
            continue
        j = i
        while j < len(dark) and dark[j]:
            j += 1
        if j - i > round(3.0 / GRID):
            visible[i:j] = False
        i = j
    return visible


def _marks(lateral_mm: np.ndarray, shift: float, mirror: bool) -> np.ndarray:
    return (-lateral_mm if mirror else lateral_mm) + shift


def find_lateral(
    patch: np.ndarray, visible: np.ndarray, marks: EndMarks, search_mm: float
) -> tuple[float, float, bool]:
    """홈 넷의 자리로 옆 어긋남 [mm]: 가운데 띠의 밝기를 평균 내 어두운 쪽을 홈 무늬와 맞춘다. (맞음, 어긋남, 뒤집힘)."""
    rows = np.abs(V[::-1]) < BAND
    dark = _detrend(patch[rows].astype(float).mean(axis=0), round(3.0 / GRID) + 1)
    dark[~visible] = 0.0
    edge = np.convolve((~visible).astype(float), np.ones(round(4.0 / GRID) + 1), mode="same") > 0
    dark[edge] = 0.0  # 가린 열의 가장자리 2 mm도 뺀다
    lateral = np.array(marks.lateral) * 1e3
    sigma = marks.width * 1e3 / 2.355
    best = (-1.0, 0.0, False)
    norm = np.linalg.norm(dark) + 1e-9
    for mirror in (False, True):
        for shift in np.arange(-search_mm, search_mm + GRID / 2, GRID / 2):
            template = np.zeros_like(U)
            for p in _marks(lateral, float(shift), mirror):
                template += np.exp(-0.5 * ((U - p) / sigma) ** 2)
            score = float(dark @ template / (np.linalg.norm(template) * norm))
            if score > best[0]:
                best = (score, float(shift), mirror)
    return best


def line_ends(
    patch: np.ndarray, shift: float, mirror: bool, visible: np.ndarray, marks: EndMarks
) -> tuple[float, float, float] | None:
    """칠한 줄의 위아래 끝으로 (줄 길이, 가운데 높이, 대비) [mm]. 가린 열은 뺀다."""
    p = patch.astype(float)[::-1]  # 줄 차례를 V(아래 → 위)로
    lateral = np.array(marks.lateral) * 1e3
    where = _marks(lateral, shift, mirror)
    near = np.abs(U[:, None] - where[None, :])
    on = np.any(near < 0.5, axis=1) & visible
    off = (np.abs(U - shift) < 11.0) & np.all(near > 1.5, axis=1) & visible
    if on.sum() < 10 or off.sum() < 30:
        return None
    dark = np.convolve(p[:, off].mean(axis=1) - p[:, on].mean(axis=1), np.ones(5) / 5, mode="same")
    contrast = float(np.median(dark[np.abs(V) < 5]))
    if contrast < MIN_CONTRAST:
        return None
    half = contrast / 2
    window = np.nonzero((np.abs(V) < 8) & (dark > half))[0]
    if len(window) == 0:
        return None
    c = int(window[np.argmin(np.abs(V[window]))])
    a = c
    while a > 0 and dark[a - 1] > half:
        a -= 1
    b = c
    while b < len(V) - 1 and dark[b + 1] > half:
        b += 1

    def cross(i: int, j: int) -> float:
        if dark[j] == dark[i]:
            return float(V[i])
        return float(V[i] + (half - dark[i]) / (dark[j] - dark[i]) * (V[j] - V[i]))

    lo = cross(a - 1, a) if a > 0 else float(V[0])
    hi = cross(b + 1, b) if b < len(V) - 1 else float(V[-1])
    return hi - lo, (lo + hi) / 2, contrast


def read_end(
    gray: np.ndarray,
    K: np.ndarray,
    c0: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    marks: EndMarks,
    *,
    search_mm: float = 6.0,
) -> EndRead | None:
    """끝면 하나를 줄로 읽는다 (카메라 좌표의 c0, eu, ev). 줄 끝을 못 찾거나 줄 길이가 정한 폭 밖이면 None이다."""
    patch = rectify(gray, c0, eu, ev, K)
    visible = visible_columns(patch)
    score, shift, mirror = find_lateral(patch, visible, marks, search_mm)
    ends = line_ends(patch, shift, mirror, visible, marks)
    if ends is None:
        return None
    length, height, contrast = ends
    if abs(length * 1e-3 - marks.length) > marks.length_tolerance:
        return None
    return EndRead(
        lateral=shift * 1e-3,
        height=height * 1e-3,
        length=length * 1e-3,
        score=score,
        mirror=mirror,
        contrast=contrast,
    )
