"""깊이로 탑 자리와 나온 블록 재기 (갈래 007, 2026-12-22): 먼 보기 한 곳의 깊이 장만으로 바로 잰다.

실물 판 열 개(12-12 ~ 12-22)를 다시 보니 둘러보기 아홉 곳에 125초를 쓰면서 탑 자리는 거의 둘레/03 한 곳의 블록으로 정해졌다. 인식
모델이 받는 왼쪽 눈 장에서 탑이 53 ~ 99 % 하얗게 날아가 다른 곳에서는 블록이 0 ~ 4개만 나왔다. 같은 장의 깊이는 67 ~ 99 %가 읽힌다.

- 탑 자리(`fit_place`): 보이는 옆면의 점은 그 면의 자리를, 맨 위 면은 네 모서리의 자리를 준다. 가운데와 방향을 되풀이해 푼다. 위에 블록을
  놓은 뒤에는 그 블록이 덮거나 가린 모서리를 빼고 잰다 (12-22 리허설: 빼지 않으면 25 mm까지 틀린다).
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
STRIP_MM = 3.0
"""맨 위 면의 모서리를 재는 줄의 폭"""
MIN_STRIPS = 3
"""한 축을 모서리로 잡으려면 있어야 하는 줄 수"""
BLUR_MM = -0.6
"""깊이가 모서리에서 번져 안쪽으로 읽히는 양 (실물 판 열 개, 보기 90개의 가운데 값)"""
MIN_TOP = 800
MIN_SIDE = 400
LEVEL_BINS = 3
"""윗면의 높이를 찾을 때 한 칸(0.5 mm) 둘레로 묶는 칸 수"""
MIN_LEVEL = 200
"""윗면의 높이를 찾으려면 한 높이에 모여 있어야 하는 점의 수"""
CELL_MM, FLAT_MM = 4.0, 5.0
"""누운 면을 고르는 칸의 크기와, 칸 안의 높이가 고르다고 보는 폭 (`_flat`)"""
MIN_REACH = 40
"""윗면이 가렸을 때, 옆면이 맨 위층까지 있다고 보려면 그 층의 옆면에서 읽혀야 하는 점의 수"""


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
    """맨 위 면에서 읽힌 폭 (탑 x, y). 마주 보는 두 모서리가 다 보인 축만 있다 (아니면 nan)"""
    rms_mm: float


def _local(points: F, x: float, y: float, yaw: float) -> F:
    c, s = math.cos(yaw), math.sin(yaw)
    p = points[:, :2] - (x, y)
    return np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c, points[:, 2]], axis=1)


def in_tower(points: F, place: Place) -> F:
    """점들을 탑 좌표로: 가운데가 원점, x가 홀수 층의 길이 방향, 높이는 셀 그대로 [mm]."""
    return _local(points, place.x_mm, place.y_mm, math.radians(place.yaw_deg))


def fit_place(
    points: F,
    eye_mm: F,
    guess: tuple[float, float, float],
    layers: int = 13,
    rounds: int = 14,
    above: int = 0,
) -> Place | None:
    """점들(셀, mm)에서 탑 자리를 푼다. guess: 어림 자리 (x, y [mm], 방향 [°]). 탑이 안 보이거나, 위에 놓인 블록이 가려 한 방향이라도
    잡을 것이 없으면 None이다 (어림을 답으로 내지 않는다). above: 탑 위에 블록이 놓인 층 수. 0보다 크면 맨 위 면이 다 가렸어도 그 위 블록의
    윗면으로 높이를 안다 (`_level`). 윗면이 하나도 안 보이면 두 옆면이 맨 위층까지 있을 때만 믿는 높이로 푼다: 옆에서 낮게 보면 앞
    모서리에 쌓인 블록이 윗면을 다 가린다."""
    x, y, yaw = guess[0], guess[1], math.radians(guess[2])
    height = layers * LAYER_MM
    around = np.abs(points[:, :2] - (x, y)).max(axis=1) < HALF_MM * 1.5 + AROUND_MM
    points = points[around & (points[:, 2] > 20.0) & (points[:, 2] < height + 65.0)]
    if len(points) < MIN_TOP:
        return None
    top, blur, rms, hidden = height, BLUR_MM, 0.0, False
    sides: tuple[str, ...] = ()
    edges: list[tuple[int, float, float, float]] = []
    for k in range(rounds):
        gate = max(4.0, 14.0 - 2.0 * k)
        p = _local(points, x, y, yaw)
        inside = np.abs(p[:, :2]).max(axis=1) < HALF_MM - 6.0
        if above:
            level = _level(p[inside] - (0.0, 0.0, height), above)
            hidden = level is None
            top = height + (level or 0.0)
        else:
            near_top = inside & (np.abs(p[:, 2] - height) < 12.0)
            if int(near_top.sum()) < MIN_TOP // 4:
                return None
            top = float(np.median(p[near_top, 2]))
        # 푸는 것: 탑 좌표에서 옮길 양 (x, y), 돌 각, 깊이가 모서리에서 번지는 양. 탑의 방향을 dψ 돌리면 탑 좌표의 x는 +y·dψ, y는
        # −x·dψ만큼 바뀐다
        rows: list[F] = [np.array([[0.0, 0.0, 0.0, 12.0]]), np.array([[0.0, 0.0, 60.0, 0.0]])]
        rhs: list[F] = [np.array([12.0 * BLUR_MM]), np.zeros(1)]
        edges = _edges(p, top, gate)
        for axis, end, t, e in edges:
            weight = 6.0 / max(1.0, abs(e - HALF_MM - blur))
            row = np.array([0.0, 0.0, -end * t if axis == 0 else end * t, 1.0])
            row[axis] = end
            rows.append(row[None] * weight)
            rhs.append(np.array([(e - HALF_MM) * weight]))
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
            w = 1.0 / np.maximum(1.0, np.abs(r - np.median(r)))
            w *= 60.0 / math.sqrt(len(r))
            row = np.zeros((len(r), 4))
            row[:, axis] = sign
            row[:, 2] = -sign * q[:, 1] if axis == 0 else sign * q[:, 0]
            rows.append(row * w[:, None])
            rhs.append(r * w)
            left.append(r)
        step, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
        c, s = math.cos(yaw), math.sin(yaw)
        x += c * step[0] - s * step[1]
        y += s * step[0] + c * step[1]
        yaw += float(np.clip(step[2], -0.1, 0.1))
        blur = float(step[3])
        sides = tuple(used)
        rms = float(np.sqrt(np.mean(np.concatenate(left) ** 2))) if left else 0.0
        if np.abs(step[:2]).max() < 0.01 and abs(step[2]) < 1e-4 and k >= 5:
            break
    for axis in (0, 1):
        strips = sum(1 for e in edges if e[0] == axis)
        if strips < MIN_STRIPS and not any(side[0] == "xy"[axis] for side in sides):
            return None
    if hidden and not _reaches(_local(points, x, y, yaw), sides, height):
        return None
    width = [
        [float(np.median(e)) if len(e) >= MIN_STRIPS else math.nan for e in ends]
        for ends in (
            [[e for a, s, _, e in edges if a == axis and s == end] for end in (1.0, -1.0)]
            for axis in (0, 1)
        )
    ]
    return Place(x, y, math.degrees(yaw), top, sides, (sum(width[0]), sum(width[1])), rms)


def _reaches(p: F, sides: tuple[str, ...], height: float) -> bool:
    """서로 다른 방향의 두 옆면이 맨 위층까지 있는지: 위가 무너진 탑은 남은 옆면이 멀쩡해도 여기까지 없다."""
    if len({side[0] for side in sides}) < 2:
        return False
    layer = (p[:, 2] > height - LAYER_MM + 3.0) & (p[:, 2] < height - 3.0)
    for side in sides:
        axis, sign = "xy".index(side[0]), 1.0 if side[1] == "+" else -1.0
        face = np.abs(sign * p[:, axis] - HALF_MM) < 3.0
        if int((layer & face & (np.abs(p[:, 1 - axis]) < HALF_MM - 3.0)).sum()) < MIN_REACH:
            return False
    return True


def _flat(p: F) -> F:
    """누운 면의 점만: 위에서 본 칸마다 높이가 고른 칸의 것. 블록의 옆면이 든 칸은 높이가 고루 퍼져 있다."""
    if len(p) == 0:
        return p
    column, row = (np.floor(p[:, k] / CELL_MM).astype(np.int64) for k in (0, 1))
    cell = column * 1000 + row
    order = np.lexsort((p[:, 2], cell))
    cell, z = cell[order], p[order, 2]
    first = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
    count = np.diff(np.r_[first, len(cell)])
    low, high = (z[first + (count * share).astype(np.int64)] for share in (0.1, 0.9))
    return p[order[np.repeat((count >= 4) & (high - low < FLAT_MM), count)]]


def _level(p: F, above: int) -> float | None:
    """탑의 윗면들이 믿는 높이(0)에서 벗어난 양 [mm]: 맨 위 면과 그 위 above층까지의 블록 윗면은 층 두께만큼씩 떨어져 있으므로 한꺼번에 맞춘다.
    윗면이 안 보이면 None이다."""
    half = LAYER_MM / 2
    z = _flat(p[(p[:, 2] > -half) & (p[:, 2] < above * LAYER_MM + half)])[:, 2]
    off = (z + half) % LAYER_MM - half
    bins = 36
    count, _ = np.histogram(off, bins, (-half, half))
    wide = np.sum([np.roll(count, k) for k in range(-LEVEL_BINS, LEVEL_BINS + 1)], axis=0)
    k = int(np.argmax(wide))
    flat = (2 * LEVEL_BINS + 1) / bins * len(z)
    if wide[k] < MIN_LEVEL or wide[k] < 2.0 * flat:
        return None
    peak = (k + 0.5) * LAYER_MM / bins - half
    near = (off - peak + half) % LAYER_MM - half
    return peak + float(np.median(near[np.abs(near) < 2.5]))


def _edges(p: F, top: float, gate: float) -> list[tuple[int, float, float, float]]:
    """맨 위 면의 네 모서리를 STRIP_MM 폭의 줄마다 잰다: (축, 쪽, 모서리를 따라간 자리, 모서리 자리)들. 위에 놓인 블록이 그 줄의 모서리를
    덮거나 가리면 (모서리보다 바깥에 높은 점이 있으면) 쓰지 않는다. 제자리에서 gate [mm]보다 먼 것도 쓰지 않는다."""
    near = np.abs(p[:, :2]).max(axis=1) < HALF_MM + 30.0
    face = p[near & (np.abs(p[:, 2] - top) < TOP_BAND_MM)]
    above = p[near & (p[:, 2] > top + 8.0) & (p[:, 2] < top + 60.0)]
    n = int((2 * HALF_MM - 9.0) / STRIP_MM)
    low = -n * STRIP_MM / 2
    found = []
    for axis in (0, 1):
        k = np.floor((face[:, 1 - axis] - low) / STRIP_MM).astype(int)
        over = (above[:, 1 - axis] - low) / STRIP_MM
        for end in (1.0, -1.0):
            r = face[:, axis] * end
            good = (r > 0.0) & (r < HALF_MM + 12.0) & (k >= 0) & (k < n)
            rs, ks = r[good], k[good]
            high = above[:, axis] * end
            for b in range(n):
                strip = rs[ks == b]
                if len(strip) < 25:
                    continue
                edge = float(np.percentile(strip, 98.0))
                if abs(edge - HALF_MM) > gate:
                    continue
                if int(((over > b - 0.5) & (over < b + 1.5) & (high > edge - 1.5)).sum()) > 2:
                    continue
                found.append((axis, end, low + (b + 0.5) * STRIP_MM, edge))
    return found


def on_top(points: F, place: Place, layers: int = 13) -> float:
    """탑 위 새 층에 놓인 블록 수 (블록 윗면 넓이로 나눈 값): 놓은 블록이 정말 위에 있는지 본다."""
    p = _local(points, place.x_mm, place.y_mm, math.radians(place.yaw_deg))
    above = p[:, 2] - place.top_mm
    new = np.abs(above - LAYER_MM) < 4.0
    new &= np.abs(p[:, :2]).max(axis=1) < HALF_MM * 2
    cells = np.unique(np.floor(p[new, :2] / GRID_MM).astype(np.int64), axis=0)
    return len(cells) * GRID_MM**2 / ((2 * HALF_MM + GRID_MM) * (WIDTH_MM + GRID_MM))


THERE_CELLS = 0.3
"""블록 윗면의 칸 가운데 이만큼은 읽혀야 있는지 없는지를 말한다"""


def is_there(points: F, place: Place, T_block: F, layers: int = 13) -> bool | None:
    """탑 위에 놓았다고 믿는 블록(자세 T_block, 셀 [m])이 정말 거기 있는가: 그 자리의 칸이 블록 윗면 높이로 읽히면 참, 거의 다 한 층쯤 아래로
    읽히면 (떨어져 없다) 거짓이다. 덜 보이거나 섞여 있으면 None이다: 없다고 하지 않는다."""
    d = points - T_block[:3, 3] * 1e3
    along, aside = d @ T_block[:3, 0], d @ T_block[:3, 1]
    inside = (np.abs(along) < HALF_MM - 6.0) & (np.abs(aside) < WIDTH_MM / 2 - 3.0)
    layer = math.floor(float(T_block[2, 3]) * 1e3 / LAYER_MM) + 1
    above = d[inside, 2] + float(T_block[2, 3]) * 1e3 - place.top_mm - (layer - layers) * LAYER_MM
    at = np.stack([along[inside], aside[inside]], axis=1)
    _, cell = np.unique(np.floor(at / GRID_MM).astype(np.int64), axis=0, return_inverse=True)
    if not len(cell):
        return None
    order = np.argsort(above)
    height = np.zeros(int(cell.max()) + 1)
    height[cell[order]] = above[order]  # 칸마다 가장 높은 점
    on = int((np.abs(height) < 6.0).sum())
    under = int((height < -11.0).sum())
    whole = (2 * HALF_MM - 12.0) * (WIDTH_MM - 6.0) / GRID_MM**2
    if on + under < THERE_CELLS * whole:
        return None
    share = on / (on + under)
    return True if share > 0.6 else False if share < 0.2 else None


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
