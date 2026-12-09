"""가까운 보기 v1 (jenga 0006의 1, 0003의 9의 걸음 1): 손끝이 홈 위 40 ~ 100 mm인 자세에서 찍은 한 장으로 과녁 블록의
홈 가운데와 길이 방향을 셀 좌표로 낸다.

1. 첫 걸음 (어림 자리와 방향):
   - 분할 모델의 윗면 조각 (`seg_blocks`): 조각 화소를 윗면 평면에 펴서 사각형을 맞춘다. 붙어 놓인 블록도 하나씩
     가른다 (2026-12-08 붙은 셋, 깊이만으로는 75 × 75 mm 정사각형이 된다).
   - 조각이 없거나 맞춤이 받히지 않으면 깊이 상자 (`depth_box`): 과녁 둘레 ±20 mm, 과녁 방향 ±12°에서 윗면 꼴을 찾는다.
     그리퍼가 블록 한쪽을 가려 조각 가운데가 길이 쪽으로 밀린 장(2026-12-07 손목 뒤집음 j4n70)을 이 길이 찾았다.
2. 마지막 맞춤 (`edge_fit`): 2026-12-07에 고른 가장자리 셈. 윗면 평면에 편 영상에서 블록 둘레를 맞추고(옮김, 돌림,
   반길이·반폭), 그 방향으로 홈 입구를 맞춘다. 높이와 가림은 깊이로 가른다.
3. 받는 조건 (`reject_reason`): 2026-12-07 견주기의 넷 (`near-compare.md`의 1) — 맞춤이 끝났고, 홈 가장자리 정보가 길이·
   폭 쪽 모두 10 넘고, 홈 가운데와 블록 둘레 가운데의 차가 1.0 mm 안이고, 둘레 가장자리 점이 200개 넘는다.
   - 붙은 변 (2026-12-09 걸음 1): 이웃 블록의 윗면이 둘레 바로 밖(깊이로 윗면 높이)에 있는 변은 경계가 아니라 이음매(깎은
     모서리 둘, 1.6 mm)이고, 펜 점을 지우는 3 mm 닫기가 그 이음매를 메워 가장자리가 없어지거나 이웃 쪽으로 밀린다
     (2026-12-08 붙은 셋 세 장: 홈은 또렷했는데 둘레가 폭 쪽으로 1.79 ~ 1.90 mm 밀렸다). 그래서 그 변의 점은 둘레 맞춤에서
     빼고, 그 축의 블록 가운데는 홈(설계상 블록 가운데)으로 내고, 그 축의 차는 `TOUCH_MM` 안으로만 본다. 둘레 점 수의
     조건은 남은 점의 몫만큼 줄인다. 붙은 변이 없으면 2026-12-07 셈 그대로다.
4. 과녁과 견줌: 홈이 과녁에서 `MATCH_MM` 안, 방향이 `MATCH_DEG` 안이어야 그 블록이다 (판 중 R1 셈의 과녁 창).

장 하나로 잰다 (걸음 1): 버티기의 가운데 값 대신 한 장을 넣어도 된다. 길이는 m다 (이름에 _mm만 mm). 블록 치수는
params의 [block]·[groove]와 같다 (시험이 견준다). 윗면 높이 `TOP`은 잰 보통 블록 셋의 평균 두께다 (params [block]의 주석).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from horilab_vision.edges import DS as EDGE_DS
from horilab_vision.edges import coarse_two, find_edges, profiles, rot, side_share, top_side, tukey
from horilab_vision.plane import Grid, grid_pixels, heights, make_grid, remap, to_plane, wrap180

BLOCK_L, BLOCK_W = 0.075, 0.025
TOP = 0.01817
"""누운 블록의 윗면 높이: 잰 보통 블록 셋의 평균 두께 (params의 [block] 주석, jenga 0006의 배경)"""
EDGE = 0.0008  # 열두 모서리 깎기: 윗면 가장자리는 0.8 mm 안쪽 (params [groove] chamfer_mm)
SLOT_HL, SLOT_HW = 0.009, 0.007  # 홈 입구 반길이·반폭, 양 끝은 반지름 7 mm 반원 (params [groove])
SLOT_C = SLOT_HL - SLOT_HW  # 끝 반원의 가운데 (±2 mm)
TOP_TOL, LOW_DEPTH, HIGH = 0.0015, 0.003, 0.003
DARK = 30

MATCH_MM = 15.0
MATCH_DEG = 10.0
"""과녁 창: 홈이 과녁에서 이 안, 방향이 이 안이어야 과녁 블록이다 (R1 near.py의 MATCH_MM, MATCH_DEG)"""
GUESS_WITHIN = 0.025
"""첫 걸음이 낸 어림 가운데 과녁에서 이 안의 가장 가까운 것을 맞춘다 [m]"""
SEG_YAW_DEG = 12.0
"""윗면 조각의 방향이 과녁 방향과 이 안이어야 그 블록의 어림으로 쓴다 (깊이 상자가 찾는 폭과 같다)"""
CENTER_MM = 1.0
"""홈 가운데와 블록 둘레 가운데의 차 (2026-12-07 받는 조건)"""
TOUCH_MM = 2.5
"""붙은 변 쪽 축의 차 한계: 둘레가 이음매(깎은 모서리 둘 1.6 mm와 틈)에 걸려 밀린다. 2026-12-08 붙은 셋 1.79 ~ 1.90 mm"""
TOUCH_BAND = np.linspace(0.002, 0.0045, 6)
"""붙었는지 보는 띠: 윗면 가장자리 밖 2 ~ 4.5 mm (이웃의 깎은 모서리를 지나 그 윗면)"""
TOUCH_SHARE = 0.5
"""띠에서 깊이로 윗면 높이인 몫이 이보다 크면 그 변에 이웃 윗면이 붙어 있다"""


@dataclass(frozen=True)
class Shot:
    """가까운 보기 한 장: 회색 영상과 깊이 [m](0은 없음), 책상 평면으로 고친 카메라 자리(카메라 → 셀), 렌즈 값, 볼 윗면의
    높이 [m] (책상에 누운 블록은 `TOP`, 탑의 k층은 k × `TOP`)."""

    ir: np.ndarray
    depth: np.ndarray
    T: np.ndarray
    K: np.ndarray
    top: float = TOP


@dataclass(frozen=True)
class Guess:
    """첫 걸음이 낸 블록 하나의 어림: 셀 (x, y) [m], 길이 방향 [rad], 보인 크기 [m], 점수."""

    xy: np.ndarray
    yaw: float
    size: tuple[float, float] = (BLOCK_L, BLOCK_W)
    score: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)


# ---- 꼴 -------------------------------------------------------------------------------------------


def stadium(a: np.ndarray, b: np.ndarray, grow_by: float = 0.0) -> np.ndarray:
    """홈 입구 꼴 안 (블록 좌표, grow_by만큼 넓힘)."""
    r = SLOT_HW + grow_by
    da = np.maximum(np.abs(a) - SLOT_C, 0.0)
    return da * da + b * b <= r * r


def rect(a: np.ndarray, b: np.ndarray, ha: float, hb: float) -> np.ndarray:
    return (np.abs(a) <= ha) & (np.abs(b) <= hb)


def kernel(kind: str, theta: float, res: float) -> np.ndarray:
    """격자 칸 크기 res의 꼴 판 (가운데가 블록 윗면 가운데, 블록 길이 쪽이 격자 a에서 theta 돈 쪽)."""
    r = math.ceil(0.5 * math.hypot(BLOCK_L + 0.008, BLOCK_W + 0.008) / res) + 1
    if kind.startswith("g"):
        r = math.ceil((SLOT_HL + 0.004) / res) + 1
    xs = np.arange(-r, r + 1) * res
    X, Y = np.meshgrid(xs, xs)
    c, s = math.cos(theta), math.sin(theta)
    a, b = c * X + s * Y, -s * X + c * Y  # 격자 → 블록 좌표
    ha, hb = BLOCK_L / 2 - EDGE, BLOCK_W / 2 - EDGE
    if kind == "face":
        m = rect(a, b, ha, hb) & ~stadium(a, b, 0.001)
    elif kind == "ring":
        m = rect(a, b, BLOCK_L / 2 + 0.004, BLOCK_W / 2 + 0.004) & ~rect(
            a, b, BLOCK_L / 2 + 0.0015, BLOCK_W / 2 + 0.0015
        )
    elif kind == "groove":
        m = stadium(a, b, -0.0005)
    elif kind == "gring":  # 홈 둘레 띠 1 ~ 3 mm
        m = stadium(a, b, 0.003) & ~stadium(a, b, 0.001)
    else:
        raise ValueError(kind)
    return m.astype(np.float32)


def conv(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(m, -1, k, borderType=cv2.BORDER_CONSTANT)


def peak2d(sc: np.ndarray, r: int, c: int) -> tuple[float, float]:
    """점수 봉우리의 칸 아래 자리 (포물선)."""

    def para(m1: float, z0: float, p1: float) -> float:
        den = m1 - 2 * z0 + p1
        return 0.0 if den >= 0 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))

    dr = para(sc[r - 1, c], sc[r, c], sc[r + 1, c]) if 0 < r < sc.shape[0] - 1 else 0.0
    dc = para(sc[r, c - 1], sc[r, c], sc[r, c + 1]) if 0 < c < sc.shape[1] - 1 else 0.0
    return r + dr, c + dc


def classes(
    shot: Shot, g: Grid, uv: tuple[np.ndarray, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """격자 점마다 깊이로 가른 갈래: 윗면(±1.5 mm), 낮음(3 mm 넘게 아래), 가림(3 mm 넘게 위, 어둡고 깊이 없음). uv는
    이미 셈한 격자의 화소 (`grid_pixels`)이고, 없으면 셈한다."""
    u, vv = uv if uv is not None else grid_pixels(g, shot.T, shot.K)[:2]
    h = heights(shot.depth, shot.K, shot.T, u, vv)
    gray = remap(shot.ir, u, vv, nearest=True)
    dark = gray < DARK
    inside = (u >= 0) & (u < shot.ir.shape[1] - 1) & (vv >= 0) & (vv < shot.ir.shape[0] - 1)
    with np.errstate(invalid="ignore"):
        top = np.abs(h - g.z) < TOP_TOL
        low = h < g.z - LOW_DEPTH
        high = h > g.z + HIGH
    none = np.isnan(h)
    occ = high | (dark & none) | ~inside
    # 깊이 없고 어둑한 곳(60 아래)은 홈 안이 아니라 그리퍼·그늘일 수 있어 구멍으로 세지 않는다 (홈 안은 100 넘게 밝았다)
    dim_none = none & (gray < 60)
    return {"top": top, "low": low, "none": none, "occ": occ, "dim_none": dim_none}


def grow(mask: np.ndarray, cells: int) -> np.ndarray:
    if cells <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cells + 1, 2 * cells + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


# ---- 첫 걸음: 깊이 상자 ---------------------------------------------------------------------------------


def depth_box(shot: Shot, target_xy: np.ndarray, target_yaw: float) -> Guess | None:
    """먼 보기 과녁(셀 x, y [m], 길이 방향 [rad]) 둘레 ±20 mm, ±12°에서 깊이로 블록 윗면을 찾는다. 1 mm·2°로 넓게
    찾고 0.25 mm·0.5°로 다듬는다 (2026-12-07 견주기의 후보 1의 첫 자리)."""
    c0 = np.asarray(target_xy, float)
    g1 = make_grid(c0, target_yaw, (0.065, 0.045), 0.001, shot.top)
    k1 = classes(shot, g1)
    ok = ~grow(k1["occ"], 1)
    top = (k1["top"] & ok).astype(np.float32)
    low = (k1["low"] & ok).astype(np.float32)
    best: tuple[float, float, int, int] | None = None
    A1, B1 = np.meshgrid(g1.a, g1.b)
    near_c0 = (np.abs(A1) <= 0.020) & (np.abs(B1) <= 0.020)
    for deg in np.arange(-12.0, 12.01, 2.0):
        th = math.radians(deg)
        sc = (
            conv(top - 2 * low, kernel("face", th, 0.001))
            - conv(top, kernel("groove", th, 0.001))
            - conv(top, kernel("ring", th, 0.001))
        )
        sc[~near_c0] = -1e9
        j = int(np.argmax(sc))
        if best is None or sc.flat[j] > best[0]:
            r, c = divmod(j, sc.shape[1])
            best = (float(sc.flat[j]), th, r, c)
    if best is None:
        return None
    _, th1, r1, c1 = best
    cA = g1.cell(np.array([g1.a[c1], g1.b[r1]]))
    psi1 = target_yaw + th1
    g2 = make_grid(cA, psi1, (0.048, 0.024), 0.00025, shot.top)
    k2 = classes(shot, g2)
    ok2 = ~grow(k2["occ"], 2)
    top2 = (k2["top"] & ok2).astype(np.float32)
    low2 = (k2["low"] & ok2).astype(np.float32)
    cy, cx = (len(g2.b) - 1) // 2, (len(g2.a) - 1) // 2
    win = round(0.003 / g2.res)
    best2: tuple[float, float, int, int, np.ndarray] | None = None
    for deg in np.arange(-2.0, 2.01, 0.5):
        th = math.radians(deg)
        sc = conv(top2 - 2 * low2, kernel("face", th, g2.res)) - conv(
            top2, kernel("ring", th, g2.res)
        )
        w = sc[cy - win : cy + win + 1, cx - win : cx + win + 1]
        j = int(np.argmax(w))
        if best2 is None or w.flat[j] > best2[0]:
            r, c = divmod(j, w.shape[1])
            best2 = (float(w.flat[j]), th, r + cy - win, c + cx - win, sc)
    if best2 is None:
        return None
    _, th2, r2, c2, sc2 = best2
    rr, cc = peak2d(sc2, r2, c2)
    xy = g2.cell(np.array([g2.a[0] + cc * g2.res, g2.b[0] + rr * g2.res]))
    return Guess(xy, psi1 + th2, extra={"coarse_off_mm": float(np.linalg.norm(cA - c0) * 1000)})


# ---- 첫 걸음: 분할 모델의 윗면 조각 -------------------------------------------------------------------------


def seg_blocks(
    shot: Shot, masks: Sequence[tuple[np.ndarray, float]], min_px: int = 2000
) -> list[Guess]:
    """윗면 조각(사진 크기 bool, 점수)마다 화소를 윗면 평면에 펴서 가장 작은 둘레 사각형을 맞춘다. 길이 쪽이
    블록 길이보다 짧게 보여도(가려짐) 받고, 폭은 블록 폭 둘레(18 ~ 32 mm)만 받는다."""
    out = []
    for mask, score in masks:
        ys, xs = np.nonzero(mask)
        if len(xs) < min_px:
            continue
        step = max(1, len(xs) // 4000)
        uv = np.stack([xs[::step], ys[::step]], -1).astype(float)
        xy = to_plane(uv, shot.T, shot.K, shot.top)
        (cx, cy), (w, h), ang = cv2.minAreaRect((xy * 1000).astype(np.float32))
        length, width = max(w, h) / 1000, min(w, h) / 1000
        yaw = math.radians(ang if w >= h else ang + 90.0)
        if not (0.018 <= width <= 0.032 and 0.030 <= length <= 0.085):
            continue
        out.append(Guess(np.array([cx, cy]) / 1000, yaw, (length, width), score))
    return out


def nearest(guesses: Sequence[Guess], target_xy: np.ndarray, within: float) -> Guess | None:
    """과녁에 가장 가까운 어림 (within [m] 안). 없으면 None."""
    best = None
    for g in guesses:
        d = float(np.linalg.norm(g.xy - target_xy))
        if d <= within and (best is None or d < best[0]):
            best = (d, g)
    return None if best is None else best[1]


# ---- 마지막 맞춤: 가장자리 -------------------------------------------------------------------------------


def outer_points(step: float = 0.00025) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """윗면 둘레 점 (블록 좌표)과 법선, 변 종류(1 긴 변, 0 끝 변). 끝면 칠한 홈 자리와 모서리 1.5 mm는 뺀다."""
    pts, nrm, side = [], [], []
    ha, hb = BLOCK_L / 2 - EDGE, BLOCK_W / 2 - EDGE
    marks = np.array([-0.008, -0.0045, 0.001, 0.007])
    for s in (1, -1):
        for t in np.arange(-ha + 0.0015, ha - 0.0015 + 1e-9, step):
            pts.append((t, s * hb))
            nrm.append((0.0, s))
            side.append(1)
        for t in np.arange(-hb + 0.0015, hb - 0.0015 + 1e-9, step):
            if np.min(np.abs(marks - t)) < 0.0012:
                continue
            pts.append((s * ha, t))
            nrm.append((s, 0.0))
            side.append(0)
    return np.array(pts), np.array(nrm), np.array(side)


def groove_points(step: float = 0.00025) -> tuple[np.ndarray, np.ndarray]:
    pts, nrm = [], []
    for s in (1, -1):
        for t in np.arange(-SLOT_C, SLOT_C + 1e-9, step):
            pts.append((t, s * SLOT_HW))
            nrm.append((0.0, s))
    n_arc = math.ceil(math.pi * SLOT_HW / step)
    for s in (1, -1):
        for ang in np.linspace(-math.pi / 2, math.pi / 2, n_arc, endpoint=False) + math.pi / (
            2 * n_arc
        ):
            c, sn = math.cos(ang), math.sin(ang)
            pts.append((s * (SLOT_C + SLOT_HW * c), SLOT_HW * sn))
            nrm.append((s * c, sn))
    return np.array(pts), np.array(nrm)


OUTER_P, OUTER_N, OUTER_SIDE = outer_points()
GROOVE_P, GROOVE_N = groove_points()
SIDE_SEL = {
    "+b": (OUTER_SIDE == 1) & (OUTER_N[:, 1] > 0),
    "-b": (OUTER_SIDE == 1) & (OUTER_N[:, 1] < 0),
    "+a": (OUTER_SIDE == 0) & (OUTER_N[:, 0] > 0),
    "-a": (OUTER_SIDE == 0) & (OUTER_N[:, 0] < 0),
}
"""둘레 점의 변: 블록 좌표의 바깥 방향 (+b, -b 긴 변, +a, -a 끝 변)"""
OUTER_MIN = 200
"""받는 둘레 가장자리 점 수 (2026-12-07, 둘레 점 전부일 때). 붙은 변을 빼면 남은 점의 몫만큼 줄인다"""
SEARCH = 0.0010
PRIOR_W = 0.01  # 약한 앞 값: 가장자리 잡음 0.05 mm, 앞 값 폭 0.5 mm → (0.05/0.5)²
PRIOR_HALF = (0.03693, 0.01187)  # 12-07 d1-b2 27장이 맞춘 반길이·반폭의 가운데 (깎은 모서리의 그늘)


def _outline(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """맞춤 값 x = [a, b, 돌림, 반길이, 반폭] (격자 좌표)의 둘레 점, 법선, 돌림."""
    sgn = np.sign(OUTER_P)
    base = OUTER_P.copy()
    base[OUTER_SIDE == 1, 1] = sgn[OUTER_SIDE == 1, 1] * x[4]
    base[OUTER_SIDE == 0, 0] = sgn[OUTER_SIDE == 0, 0] * x[3]
    R = rot(x[2])
    return base @ R.T + x[:2], OUTER_N @ R.T, R


def touch_shares(k: dict[str, np.ndarray], g: Grid, x: np.ndarray) -> dict[str, float]:
    """맞춘 둘레의 변마다 바깥 띠(`TOUCH_BAND`)가 깊이로 윗면 높이인 몫 (가리지 않은 점만). 키는 블록 좌표의 바깥
    방향 (+b, -b: 긴 변, +a, -a: 끝 변). 보이는 점이 셋에 하나도 안 되면 0이다 (모름은 붙지 않은 것으로 본다)."""
    P, N, _ = _outline(x)
    top = side_share(k["top"] & ~k["occ"], g, P, N, TOUCH_BAND)
    seen = side_share(~k["occ"], g, P, N, TOUCH_BAND)
    out = {}
    for name, sel in SIDE_SEL.items():
        v = float(seen[sel].mean())
        out[name] = float(top[sel].mean()) / v if v >= 1 / 3 else 0.0
    return out


def edge_fit(
    shot: Shot, block_xy: np.ndarray, yaw: float, turn_span_deg: float = 2.5
) -> dict[str, Any]:
    """어림(셀 x, y [m], 길이 방향 [rad]) 둘레에서 블록 둘레와 홈 입구를 가장자리로 맞춘다. 둘레의 넓게 찾기는
    ±turn_span_deg, ±2.5 mm다. 답의 `ok`가 거짓이면 `why`에 까닭이 있다. 이웃 윗면이 붙은 축이 있으면(`touch_side`
    폭 쪽, `touch_end` 길이 쪽) 그 축의 블록 가운데(`block_xy`)를 홈으로 내고, 둘레로 낸 가운데는 `outline_xy`에 둔다."""
    t0 = time.perf_counter()
    psi = yaw
    cB = np.asarray(block_xy, float)
    g = make_grid(cB, psi, (0.044, 0.019), 0.0001, shot.top)
    u, vv, pcz = grid_pixels(g, shot.T, shot.K)
    ir = shot.ir
    if not np.isfinite(u).all() or (pcz <= 0.02).any():
        return {"ok": False, "why": "outside", "sec": time.perf_counter() - t0}
    # 작은 검은 점(펜 점, 1.5 ~ 2.3 mm)을 지우는 닫기: 원래 영상에서 약 3 mm 원판 (거리마다 화소 수)
    z_mid = float(pcz[pcz.shape[0] // 2, pcz.shape[1] // 2])
    kpx = round(0.003 / (z_mid / shot.K[0, 0])) | 1
    u0, u1 = int(max(0, np.floor(u.min()) - kpx)), int(min(ir.shape[1], np.ceil(u.max()) + kpx + 1))
    v0, v1 = (
        int(max(0, np.floor(vv.min()) - kpx)),
        int(min(ir.shape[0], np.ceil(vv.max()) + kpx + 1)),
    )
    if u1 - u0 < 10 or v1 - v0 < 10:
        return {"ok": False, "why": "outside", "sec": time.perf_counter() - t0}
    roi = ir[v0:v1, u0:u1]
    closed = cv2.morphologyEx(
        roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kpx, kpx))
    )
    ur, vr = u - u0, vv - v0
    flat = remap(closed.astype(np.float32), ur, vr)
    raw = remap(roi.astype(np.float32), ur, vr)
    sm = cv2.GaussianBlur(flat, (0, 0), 1.5)
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    k = classes(shot, g, (u, vv))
    occ_b = grow(k["occ"], 5)
    occ = occ_b.astype(np.float32)  # 여러 번 읽는 그림은 한 번만 바꾼다
    top_f = k["top"].astype(np.float32)
    smb = cv2.GaussianBlur(flat, (0, 0), 4.0)
    gxb = cv2.Sobel(smb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gyb = cv2.Sobel(smb, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    # 1단: 둘레로 (x, y, th, 반길이, 반폭)
    base0 = OUTER_P.copy()
    sg0 = np.sign(OUTER_P)
    base0[OUTER_SIDE == 1, 1] = sg0[OUTER_SIDE == 1, 1] * PRIOR_HALF[1]
    base0[OUTER_SIDE == 0, 0] = sg0[OUTER_SIDE == 0, 0] * PRIOR_HALF[0]
    topmap = cv2.GaussianBlur(k["top"].astype(np.float32), (0, 0), 3.0)
    degs = np.arange(-turn_span_deg, turn_span_deg + 1e-9, 0.25)
    th0, off0 = coarse_two(
        gxb, gyb, occ, g, base0, OUTER_N, degs, 0.0025, 0.00025, True, np.zeros(2), topmap, -1.0
    )
    x = np.array([off0[0], off0[1], th0, PRIOR_HALF[0], PRIOR_HALF[1]])
    # 붙은 변: 점 지우기 닫기가 이음매(1.6 mm)를 메워 가장자리가 없어지거나 이웃 쪽으로 밀린다. 그 변의 점은 맞춤에서
    # 빼고, 두 변이 다 붙은 축은 첫 걸음의 어림 자리에 약한 앞 값을 둔다 (그 축의 자리는 홈이 정한다)
    shares = touch_shares(k, g, x)
    touched = {name: v > TOUCH_SHARE for name, v in shares.items()}
    skip = np.zeros(len(OUTER_P), bool)
    for name, sel in SIDE_SEL.items():
        if touched[name]:
            skip |= sel
    both = (touched["+a"] and touched["-a"], touched["+b"] and touched["-b"])
    for axis in (0, 1):
        if both[axis]:
            x[axis] = 0.0
    lam_ab = [PRIOR_W if both[0] else 0.0, PRIOR_W if both[1] else 0.0]
    Lam = np.diag([lam_ab[0], lam_ab[1], 0, PRIOR_W, PRIOR_W])
    used_o = np.zeros(len(OUTER_P), bool)
    r_o, w_o, Jo = np.zeros(0), np.zeros(0), np.zeros((0, 5))
    for it in range(10):
        half = SEARCH if it < 4 else SEARCH / 2
        P, N, R = _outline(x)
        d, s, bad = profiles(gx, gy, occ, g, P, N, half)
        bad |= top_side(top_f, g, P, N, -1.0) < 0.5
        bad |= skip
        e, st = find_edges(d, s, signed=True)
        thr = max(1.0, 0.25 * float(np.median(st[~bad])) if (~bad).any() else 1.0)
        use = ~bad & (st > thr) & (np.abs(e) < half - EDGE_DS)
        if use.sum() < 40:
            return {"ok": False, "why": "outer_edges", "sec": time.perf_counter() - t0}
        base = (P - x[:2]) @ R  # 돌리기 전 둘레 점
        Jp = np.zeros((len(P), 5))
        Jp[:, 0], Jp[:, 1] = N[:, 0], N[:, 1]
        Jrp = (base @ R.T) @ np.array([[0.0, 1.0], [-1.0, 0.0]])
        Jp[:, 2] = (Jrp * N).sum(1)
        Jp[:, 3] = np.where(OUTER_SIDE == 0, 1.0, 0.0)
        Jp[:, 4] = np.where(OUTER_SIDE == 1, 1.0, 0.0)
        r = e[use]
        w = tukey(r)
        J = Jp[use]
        Hm = J.T @ (J * w[:, None]) + Lam
        prior = np.array([-x[0], -x[1], 0, PRIOR_HALF[0] - x[3], PRIOR_HALF[1] - x[4]])
        dx = np.linalg.solve(Hm, J.T @ (w * r) + Lam @ prior)
        x = x + dx
        used_o, r_o, w_o, Jo = use, r - J @ dx, w, J
        if np.abs(dx[:2]).max() < 1e-6 and abs(dx[2]) < 1e-5 and it >= 4:
            break
    R = rot(x[2])
    sig2_o = float((w_o * r_o**2).sum() / max(1.0, w_o.sum() - 5))
    cov_o = sig2_o * np.linalg.inv(Jo.T @ (Jo * w_o[:, None]) + Lam)
    touch_side = touched["+b"] or touched["-b"]
    touch_end = touched["+a"] or touched["-a"]

    # 2단: 홈 가운데 (방향은 1단 그대로). 처음 자리와 약한 앞 값은 블록 둘레의 가운데 (홈은 설계상 가운데). 붙은 축이
    # 있으면 둘레 가운데가 그 축으로 덜 맞아 넓게 찾는 폭을 3 mm로
    c_prior = x[:2].copy()
    _, offg = coarse_two(
        gxb,
        gyb,
        occ,
        g,
        GROOVE_P @ R.T,
        GROOVE_N @ R.T,
        np.zeros(1),
        0.003 if (touch_side or touch_end) else 0.002,
        0.0002,
        False,
        c_prior,
        topmap,
        1.0,
    )
    xg = c_prior + offg
    used_g = np.zeros(len(GROOVE_P), bool)
    r_g, w_g, Jg = np.zeros(0), np.zeros(0), np.zeros((0, 2))
    ok_g = True
    for it in range(10):
        half = SEARCH if it < 4 else SEARCH / 2
        P = GROOVE_P @ R.T + xg
        N = GROOVE_N @ R.T
        d, s, bad = profiles(gx, gy, occ, g, P, N, half)
        bad |= top_side(top_f, g, P, N, 1.0) < 0.5
        e, st = find_edges(d, s, signed=False)
        thr = max(1.0, 0.25 * float(np.median(st[~bad])) if (~bad).any() else 1.0)
        use = ~bad & (st > thr) & (np.abs(e) < half - EDGE_DS)
        if use.sum() < 10:
            ok_g = False
            break
        J = N[use]
        r = e[use]
        w = tukey(r)
        Hm = J.T @ (J * w[:, None]) + PRIOR_W * np.eye(2)
        dx = np.linalg.solve(Hm, J.T @ (w * r) + PRIOR_W * (c_prior - xg))
        xg = xg + dx
        used_g, r_g, w_g, Jg = use, r - J @ dx, w, J
        if np.abs(dx).max() < 1e-6 and it >= 4:
            break
    outline_xy = g.cell(x[:2])
    out: dict[str, Any] = {
        "block_xy": outline_xy,
        "outline_xy": outline_xy,
        "yaw": psi + float(x[2]),
        "half_mm": [x[3] * 1000, x[4] * 1000],
        "outer_n": int(used_o.sum()),
        "outer_avail": int((~skip).sum()),
        "outer_rms_mm": float(np.sqrt((w_o * r_o**2).sum() / max(1e-9, w_o.sum()))) * 1000,
        "sig_yaw_deg": math.degrees(math.sqrt(max(cov_o[2, 2], 0))),
        "touch": {name: round(v, 3) for name, v in shares.items()},
        "touch_side": touch_side,
        "touch_end": touch_end,
    }
    A, B = g.a[None, :] - x[0], g.b[:, None] - x[1]  # [A, B] @ R를 줄과 칸으로 펼친다
    da, db = A * R[0, 0] + B * R[1, 0], A * R[0, 1] + B * R[1, 1]
    face = rect(da, db, BLOCK_L / 2 - EDGE - 0.001, BLOCK_W / 2 - EDGE - 0.001) & ~stadium(
        da, db, 0.001
    )
    vis = face & ~occ_b
    out["sat"] = float((raw[vis] >= 250).mean()) if vis.any() else 1.0
    out["face_vis"] = float(vis.sum()) / max(1.0, float(face.sum()))
    if not ok_g or len(r_g) == 0:
        out.update(
            ok=False, why="groove_edges", groove_n=int(used_g.sum()), sec=time.perf_counter() - t0
        )
        return out
    Hg = Jg.T @ (Jg * w_g[:, None])
    Hb = R.T @ Hg @ R  # 블록 좌표 (길이, 폭) 쪽의 정보
    off_block = R.T @ (xg - x[:2])
    # 붙은 축은 둘레 자리를 못 믿어 블록 가운데를 홈으로 (홈은 설계상 블록 가운데)
    moved = np.array([off_block[0] if touch_end else 0.0, off_block[1] if touch_side else 0.0])
    out.update(
        ok=True,
        block_xy=g.cell(x[:2] + R @ moved),
        groove_xy=g.cell(xg),
        groove_n=int(used_g.sum()),
        groove_rms_mm=float(np.sqrt((w_g * r_g**2).sum() / max(1e-9, w_g.sum()))) * 1000,
        info_groove=[float(Hb[0, 0]), float(Hb[1, 1])],
        groove_off_block_mm=(off_block * 1000).tolist(),
        sec=time.perf_counter() - t0,
    )
    return out


def reject_reason(e: dict[str, Any]) -> str | None:
    """받는 조건 (모듈 머리말의 3). 받으면 None, 아니면 까닭: 맞춤의 `why`(outside, outer_edges, groove_edges),
    groove_weak(홈 가장자리 정보가 한쪽 10 아래), outer_few(둘레 점 200 아래), off_center(홈과 둘레 가운데가 어긋남)."""
    if not e.get("ok"):
        return str(e.get("why") or "fit")
    if min(e["info_groove"]) <= 10.0:
        return "groove_weak"
    if e["outer_n"] < OUTER_MIN * e.get("outer_avail", len(OUTER_P)) / len(OUTER_P):
        return "outer_few"
    off_l, off_w = e["groove_off_block_mm"]
    free_l = 0.0 if e.get("touch_end") else off_l
    free_w = 0.0 if e.get("touch_side") else off_w
    if math.hypot(free_l, free_w) > CENTER_MM or max(abs(off_l), abs(off_w)) > TOUCH_MM:
        return "off_center"
    return None


def accepted(e: dict[str, Any]) -> bool:
    return reject_reason(e) is None


def yaw_gap_deg(a: float, b: float) -> float:
    """두 길이 방향 [rad]의 차 [°] (앞뒤 같음)."""
    return abs(wrap180(math.degrees(a - b)))


# ---- 보기 v1 입구 ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NearSeen:
    """가까운 보기 v1의 답."""

    found: bool
    why: str | None
    """못 찾은 까닭: no_block(과녁 둘레에 조각도 깊이 상자도 없다), 맞춤과 받는 조건의 까닭(`reject_reason`),
    far_from_target(받았지만 과녁 창 밖: 다른 블록)"""
    groove_xy: np.ndarray | None
    """홈 가운데, 셀 [m]"""
    block_xy: np.ndarray | None
    """블록 윗면 가운데, 셀 [m]"""
    yaw: float | None
    """블록 길이 방향 [rad]"""
    first: str
    """답을 낸 첫 걸음: seg, depth, 없으면 빈 글"""
    fit: dict[str, Any]
    """가장자리 맞춤의 숫자 (기록용, 답을 낸 것이나 마지막 것)"""
    sec: float


def _target_miss(e: dict[str, Any], target_xy: np.ndarray, target_yaw: float) -> bool:
    far = float(np.linalg.norm(np.asarray(e["groove_xy"]) - target_xy)) * 1000
    return far > MATCH_MM or yaw_gap_deg(e["yaw"], target_yaw) > MATCH_DEG


def _safe_fit(shot: Shot, guess: Guess, span: float) -> dict[str, Any]:
    try:
        return edge_fit(shot, guess.xy, guess.yaw, turn_span_deg=span)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {"ok": False, "why": f"{type(error).__name__}", "sec": 0.0}


def see_near(
    shot: Shot,
    target_xy: np.ndarray,
    target_yaw: float,
    tops: Sequence[tuple[np.ndarray, float]] | None = None,
) -> NearSeen:
    """과녁(장면이 아는 블록 가운데 셀 x, y [m]과 길이 방향 [rad])의 홈을 찾는다. tops는 분할 모델의 윗면 조각(사진
    크기 bool, 점수)이고, 없으면 깊이 상자만 쓴다."""
    t0 = time.perf_counter()
    target_xy = np.asarray(target_xy, float)
    first_why: str | None = None
    last: dict[str, Any] = {}

    def attempt(first: str, guess: Guess | None) -> NearSeen | None:
        nonlocal first_why, last
        if guess is None:
            return None
        e = _safe_fit(shot, guess, 2.5)
        e["first"] = first
        last = e
        why = reject_reason(e)
        if why is None and _target_miss(e, target_xy, target_yaw):
            why = "far_from_target"
        if why is None:
            return NearSeen(
                True,
                None,
                np.asarray(e["groove_xy"]),
                np.asarray(e["block_xy"]),
                float(e["yaw"]),
                first,
                e,
                time.perf_counter() - t0,
            )
        first_why = first_why or why
        return None

    if tops is not None:
        guesses = [
            q for q in seg_blocks(shot, tops) if yaw_gap_deg(q.yaw, target_yaw) <= SEG_YAW_DEG
        ]
        done = attempt("seg", nearest(guesses, target_xy, GUESS_WITHIN))
        if done is not None:
            return done
    done = attempt("depth", depth_box(shot, target_xy, target_yaw))
    if done is not None:
        return done
    return NearSeen(
        False, first_why or "no_block", None, None, None, "", last, time.perf_counter() - t0
    )
