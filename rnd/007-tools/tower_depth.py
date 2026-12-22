"""깊이로 탑 자리와 나온 블록 재기 (갈래 007, 2026-12-22): 먼 보기 한 곳의 깊이 장만으로 바로 잰다.

실물 판 열 개(12-12 ~ 12-22)를 다시 보니 둘러보기 아홉 곳에 125초를 쓰면서 탑 자리는 거의 둘레/03 한 곳의 블록으로 정해졌다. 인식
모델이 받는 왼쪽 눈 장에서 탑이 53 ~ 99 % 하얗게 날아가 다른 곳에서는 블록이 0 ~ 4개만 나왔다. 같은 장의 깊이는 67 ~ 99 %가 읽힌다.

- 탑 자리(`fit_place`): 보이는 옆면의 점은 그 면의 자리를, 맨 위 면은 네 모서리의 자리를 준다. 가운데와 방향을 되풀이해 푼다.
- 나온 블록(`sticking_out`): 탑의 옆면 밖으로 나온 점을 층(높이)과 자리(옆)로 묶는다. 나온 끝까지의 길이, 옆으로 벗어난 양, 도는 각을
  블록마다 낸다. 사람이 손으로 밀어 둔 블록도 이것으로 안다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
MM = 1e-3
HALF_MM = 37.5
"""탑 한 변의 반 (블록 길이 75, 폭 25 × 3)"""
LAYER_MM = 18.17
"""잰 블록 두께의 평균"""
WIDTH_MM = 25.0
AROUND_MM = 70.0
"""어림 자리에서 이만큼 바깥까지의 점을 쓴다"""
TOP_BAND_MM = 5.0
"""맨 위 면으로 보는 높이의 폭 (±)"""
EDGE_PERCENT = 1.0
"""맨 위 면의 모서리: 점의 이 %와 100 − 이 % 자리"""
COVERED_MM = 6.0
"""맨 위 면의 폭이 이만큼 넘게 좁으면 그 위의 블록이 모서리를 가린 것이다"""
MIN_TOP = 800
MIN_SIDE = 400


def cell_points(depth_m: NDArray[np.float32], K: F, T_cam: F, stride: int = 2) -> F:
    """깊이 장의 점들 [mm] (셀 좌표)."""
    d = depth_m[::stride, ::stride]
    v, u = np.nonzero(d > 0.0)
    z = d[v, u].astype(np.float64)
    rays = np.stack(
        [(u * stride - K[0, 2]) / K[0, 0], (v * stride - K[1, 2]) / K[1, 1], np.ones(len(u))],
        axis=1,
    )
    return (rays * z[:, None] @ T_cam[:3, :3].T + T_cam[:3, 3]) / MM


@dataclass(frozen=True)
class Place:
    """깊이로 잰 탑 자리."""

    x_mm: float
    y_mm: float
    yaw_deg: float
    top_mm: float
    """맨 위 면의 높이"""
    sides: tuple[str, ...]
    """옆면으로 잡은 쪽"""
    width_mm: tuple[float, float]
    """맨 위 면에서 읽힌 폭 (탑 x, y): 75 mm에서 크게 벗어나면 가려졌거나 다른 것이다"""
    rms_mm: float


def _local(points: F, x: float, y: float, yaw: float) -> F:
    c, s = math.cos(yaw), math.sin(yaw)
    p = points[:, :2] - (x, y)
    return np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c, points[:, 2]], axis=1)


def fit_place(
    points: F,
    eye_mm: F,
    guess: tuple[float, float, float],
    layers: int = 13,
    rounds: int = 12,
) -> Place | None:
    """점들(셀, mm)에서 탑 자리를 푼다. guess: 어림 자리 (x, y [mm], 방향 [°]). 탑이 안 보이면 None이다."""
    x, y, yaw = guess[0], guess[1], math.radians(guess[2])
    height = layers * LAYER_MM
    around = np.abs(points[:, :2] - (x, y)).max(axis=1) < HALF_MM * 1.5 + AROUND_MM
    points = points[around & (points[:, 2] > 20.0) & (points[:, 2] < height + 25.0)]
    if len(points) < MIN_TOP:
        return None
    top = height
    sides: tuple[str, ...] = ()
    width = (0.0, 0.0)
    rms = math.inf
    for k in range(rounds):
        gate = max(4.0, 14.0 - 2.0 * k)
        p = _local(points, x, y, yaw)
        inside = np.abs(p[:, :2]).max(axis=1) < HALF_MM - 6.0
        near_top = inside & (np.abs(p[:, 2] - height) < 12.0)
        if int(near_top.sum()) < MIN_TOP // 2:
            return None
        top = float(np.median(p[near_top, 2]))
        on_top = p[np.abs(p[:, 2] - top) < TOP_BAND_MM]
        rows: list[F] = []
        rhs: list[F] = []
        # 맨 위 면의 모서리: 마주 보는 두 모서리의 가운데가 탑의 가운데다 (깊이가 번지는 양은 양쪽이 같다)
        found = []
        for axis in (0, 1):
            other = np.abs(on_top[:, 1 - axis]) < HALF_MM - 8.0
            line = on_top[other & (np.abs(on_top[:, axis]) < HALF_MM + 12.0), axis]
            if len(line) < MIN_TOP // 2:
                return None
            low, high = np.percentile(line, [EDGE_PERCENT, 100.0 - EDGE_PERCENT])
            found.append(float(high - low))
            middle = (low + high) / 2
            if high - low < 2 * HALF_MM - COVERED_MM:
                # 위에 놓인 블록이 한쪽 모서리를 가렸다: 제자리에 가까운 모서리만 쓴다
                middle = (
                    low + HALF_MM if abs(low + HALF_MM) < abs(high - HALF_MM) else high - HALF_MM
                )
            weight = 40.0
            row = np.zeros(3)
            row[axis] = weight
            rows.append(row[None])
            rhs.append(np.array([middle * weight]))
        width = (found[0], found[1])
        eye = _local(eye_mm[None], x, y, yaw)[0]
        used = []
        left: list[F] = []
        for axis, sign in ((0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)):
            if sign * eye[axis] < HALF_MM + 15.0:
                continue  # 이 면은 카메라를 보지 않는다
            r = sign * p[:, axis] - HALF_MM
            on = (
                (np.abs(r) < gate)
                & (np.abs(p[:, 1 - axis]) < HALF_MM - 3.0)
                & (p[:, 2] < top - 6.0)
            )
            if int(on.sum()) < MIN_SIDE:
                continue
            used.append(f"{'xy'[axis]}{'+' if sign > 0 else '-'}")
            q, r = p[on], r[on]
            w = 1.0 / np.maximum(1.0, np.abs(r - np.median(r)) / 1.0)
            w *= 60.0 / math.sqrt(len(r))
            row = np.zeros((len(r), 3))
            row[:, axis] = sign
            # 탑의 방향을 dψ 돌리면 탑 좌표의 x는 +y·dψ, y는 −x·dψ만큼 바뀐다
            row[:, 2] = -sign * q[:, 1] if axis == 0 else sign * q[:, 0]
            rows.append(row * w[:, None])
            rhs.append(r * w)
            left.append(r)
        # 옆면이 안 보이면 방향은 맨 위 면의 모서리 줄로 잡는다
        if not used:
            turn = _edge_turn(on_top, gate)
            rows.append(np.array([[0.0, 0.0, 400.0]]))
            rhs.append(np.array([turn * 400.0]))
        a, b = np.vstack(rows), np.concatenate(rhs)
        step, *_ = np.linalg.lstsq(a, b, rcond=None)
        c, s = math.cos(yaw), math.sin(yaw)
        x += c * step[0] - s * step[1]
        y += s * step[0] + c * step[1]
        yaw += float(np.clip(step[2], -0.1, 0.1))
        sides = tuple(used)
        rms = float(np.sqrt(np.mean(np.concatenate(left) ** 2))) if left else 0.0
        if np.abs(step[:2]).max() < 0.01 and abs(step[2]) < 1e-4 and k >= 5:
            break
    return Place(x, y, math.degrees(yaw), top, sides, width, rms)


def _edge_turn(on_top: F, gate: float) -> float:
    """맨 위 면의 네 모서리 줄이 탑 축에서 돈 각 [rad]: 모서리마다 줄을 맞춰 가운데 값을 낸다. 제자리에서 gate [mm]보다 먼 끝은
    위에 놓인 블록이 가린 것이라 쓰지 않는다."""
    turns = []
    for axis in (0, 1):
        t, r = on_top[:, 1 - axis], on_top[:, axis]
        for end in (1.0, -1.0):
            ts, es = [], []
            for low in np.arange(-HALF_MM + 6.0, HALF_MM - 6.0, 3.0):
                strip = r[(t >= low) & (t < low + 3.0)] * end
                strip = strip[strip < HALF_MM + 12.0]
                if len(strip) <= 30:
                    continue
                edge = float(np.percentile(strip, 98.0))
                if abs(edge - HALF_MM) < gate:
                    ts.append(low + 1.5)
                    es.append(edge * end)
            if len(ts) > 8:
                slope = float(np.polyfit(ts, es, 1)[0])
                turns.append(-slope if axis == 0 else slope)
    return float(np.median(turns)) if turns else 0.0


def on_top(points: F, place: Place, layers: int = 13) -> float:
    """탑 위 새 층에 놓인 블록 수 (블록 윗면 넓이로 나눈 값): 놓은 블록이 정말 위에 있는지 본다."""
    p = _local(points, place.x_mm, place.y_mm, math.radians(place.yaw_deg))
    above = p[:, 2] - place.top_mm
    new = np.abs(above - LAYER_MM) < 4.0
    new &= np.abs(p[:, :2]).max(axis=1) < HALF_MM * 2
    cells = np.unique(np.floor(p[new, :2] / GRID_MM).astype(np.int64), axis=0)
    return len(cells) * GRID_MM**2 / ((2 * HALF_MM + GRID_MM) * (WIDTH_MM + GRID_MM))


# ---- 나온 블록 ----
GRID_MM = 3.0
OUT_FROM_MM = 8.0
"""탑 옆면에서 이만큼 바깥부터 나온 것으로 본다: 깊이는 모서리에서 번진다"""
OUT_TO_MM = 62.0
MIN_OUT_MM = 15.0
"""이보다 덜 나온 것은 세지 않는다 (무는 자리가 끝에서 9 mm다)"""
MIN_POINTS = 60
BIN_MM = 4.0
FACE_BAND_MM = 3.5
"""블록 윗면으로 보는 높이의 폭 (±)"""


@dataclass(frozen=True)
class Out:
    """탑 옆면 밖으로 나온 블록 하나."""

    layer: int
    index: int
    sign: int
    out_mm: float
    """끝면이 탑 옆면에서 나온 길이"""
    side_mm: float
    """나온 부분의 가운데가 제자리에서 옆(`across`)으로 벗어난 양"""
    turn_deg: float
    """탑에 견주어 돈 각"""
    points: int


def sticking_out(points: F, place: Place, layers: int = 13) -> list[Out]:
    """탑 옆면 밖으로 나온 블록들. 높이는 이 장에서 읽힌 맨 위 면에 맞춰 층을 센다 (장마다 5 mm까지 통째로 높거나 낮다)."""
    p = _local(points, place.x_mm, place.y_mm, math.radians(place.yaw_deg))
    z = p[:, 2] - (place.top_mm - layers * LAYER_MM)
    found: list[Out] = []
    for layer in range(2, layers + 1):  # 1층은 책상 점과 섞인다
        odd = layer % 2 == 1
        along, across = (p[:, 0], p[:, 1]) if odd else (p[:, 1], -p[:, 0])
        low, high = (layer - 1) * LAYER_MM, layer * LAYER_MM
        band = (z > low + FACE_BAND_MM) & (z < high + FACE_BAND_MM)
        band &= np.abs(across) < HALF_MM + 8.0
        for sign in (1, -1):
            far = sign * along - HALF_MM
            on = band & (far > OUT_FROM_MM) & (far < OUT_TO_MM)
            if int(on.sum()) < MIN_POINTS:
                continue
            for index in (-1, 0, 1):
                own = on & (np.abs(across - index * WIDTH_MM) < WIDTH_MM / 2)
                out = _one(far[own], across[own], z[own] - high, layer, index, sign)
                if out is not None:
                    found.append(out)
    return found


def _one(far: F, across: F, above: F, layer: int, index: int, sign: int) -> Out | None:
    if len(far) < MIN_POINTS:
        return None
    end = float(np.percentile(far, 98.0))
    if end < MIN_OUT_MM:
        return None
    # 탑에서 끝까지 이어져 있어야 블록이다: 떨어진 점 무리는 번진 깊이거나 다른 물건이다
    steps = np.arange(OUT_FROM_MM, end - 1.0, BIN_MM)
    filled = [int(((far >= a) & (far < a + BIN_MM)).sum()) >= 5 for a in steps]
    if np.mean(filled) < 0.7:
        return None
    top = np.abs(above) < FACE_BAND_MM
    ats, middles = [], []
    for a in steps:
        strip = across[top & (far >= a) & (far < a + BIN_MM)]
        if len(strip) >= 8:
            lo, hi = np.percentile(strip, [4.0, 96.0])
            if hi - lo > WIDTH_MM * 0.6:
                ats.append(a + BIN_MM / 2)
                middles.append(float(lo + hi) / 2)
    if len(ats) < 3:
        return None  # 윗면이 폭만큼 안 읽혔다: 실물 판 열 개의 멀쩡한 탑에서 나온 헛것은 다 이것이었다 (책상과 번진 점)
    side = float(np.median(middles)) - index * WIDTH_MM
    turn = math.degrees(math.atan(np.polyfit(ats, middles, 1)[0])) * sign
    return Out(layer, index, sign, end, side, turn, len(far))
