"""편 영상에서 꼴의 가장자리 맞추기 (jenga 0006의 1, 2026-12-07에 고른 가장자리 셈의 공통 몫).

꼴은 평면 위 점과 바깥 법선의 줄이다 (블록 둘레, 홈 입구, 상자 윗면 둘레). 점마다 법선을 따라 영상 기울기의 법선
성분을 표본으로 떠서 가장 센 가장자리를 찾고(포물선으로 칸 아래), 튀는 것은 Tukey 무게로 줄여 옮김·돌림(과 크기)을
푸는 데 쓴다. 넓게 찾기는 흐린 기울기에서 꼴 점의 법선 성분 합이 가장 큰 (돌림, 옮김)이다. 격자는 `plane.Grid`이고
길이는 m다. 셈은 horibot `build/optimization-2026-12-07/near/methods.py`의 `edge_fit`에서 왔다.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from horilab_vision.plane import Grid

DS = 0.00005
"""가장자리를 찾는 표본 간격 [m] (0.05 mm)"""
GATE_S = np.linspace(0.0006, 0.002, 8)
"""윗면 쪽인지 보는 띠: 가장자리에서 안쪽 0.6 ~ 2 mm [m]"""


def rot(th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def _sample(img: np.ndarray, px: np.ndarray, nearest: bool, outside: float) -> np.ndarray:
    """격자 그림 img를 px (..., 2)의 (열, 행)에서 읽는다. img가 float32가 아니면 바꿔 읽는다 (같은 그림을 여러 번
    읽을 때는 부르는 쪽이 한 번 바꿔 넘긴다)."""
    mode = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    return cv2.remap(
        img,
        np.ascontiguousarray(px[..., 0], dtype=np.float32),
        np.ascontiguousarray(px[..., 1], dtype=np.float32),
        mode,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=outside,
    )


def profiles(
    gx: np.ndarray,
    gy: np.ndarray,
    occ: np.ndarray,
    g: Grid,
    P: np.ndarray,
    N: np.ndarray,
    half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """점마다 법선을 따라 ±half 안 기울기의 법선 성분 (점 수 × 표본 수), 표본 자리 s, 가림이 닿거나 격자 밖인지."""
    s = np.arange(-half, half + 1e-12, DS)
    Q = P[:, None, :] + s[None, :, None] * N[:, None, :]
    px = g.to_px(Q).astype(np.float32)
    ax = _sample(gx, px, False, 0)
    ay = _sample(gy, px, False, 0)
    d = ax * N[:, None, 0] + ay * N[:, None, 1]
    o = _sample(occ, px, True, 1)
    mx, my = px[..., 0], px[..., 1]
    out = (mx < 0) | (my < 0) | (mx > gx.shape[1] - 1) | (my > gx.shape[0] - 1)
    return d, s, (o.max(axis=1) > 0) | out.any(axis=1)


def side_share(
    mask: np.ndarray, g: Grid, P: np.ndarray, N: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """점마다 법선을 따라 offsets 자리들에서 mask가 참인 몫. 윗면 쪽(음의 offsets)이 깊이로 윗면 높이인지, 바깥 띠(양의
    offsets)가 이웃 물체의 윗면인지 볼 때 쓴다."""
    Q = P[:, None, :] + offsets[None, :, None] * N[:, None, :]
    t = _sample(mask, g.to_px(Q), True, 0)
    return t.mean(axis=1)


def top_side(top: np.ndarray, g: Grid, P: np.ndarray, N: np.ndarray, sign: float) -> np.ndarray:
    """점마다 윗면 쪽 0.6 ~ 2 mm가 깊이로 윗면 높이인 몫 (sign: 윗면 쪽이 법선의 어느 쪽인지). 그리퍼가 윗면을 가린
    곳이면 낮다."""
    return side_share(top, g, P, N, sign * GATE_S)


def find_edges(d: np.ndarray, s: np.ndarray, signed: bool) -> tuple[np.ndarray, np.ndarray]:
    """표본 줄마다 가장 센 가장자리 자리(포물선으로 칸 아래)와 세기. signed면 안 → 밖으로 어두워지는 쪽만."""
    m = -d if signed else np.abs(d)
    j = np.argmax(m, axis=1)
    k = np.arange(len(j))
    strength = m[k, j]
    jm, jp = np.clip(j - 1, 0, m.shape[1] - 1), np.clip(j + 1, 0, m.shape[1] - 1)
    y0, ym, yp = m[k, j], m[k, jm], m[k, jp]
    den = ym - 2 * y0 + yp
    with np.errstate(all="ignore"):
        off = np.where((den < 0) & (j > 0) & (j < m.shape[1] - 1), 0.5 * (ym - yp) / den, 0.0)
    return s[j] + off * DS, strength


def coarse(
    gxb: np.ndarray,
    gyb: np.ndarray,
    occ: np.ndarray,
    g: Grid,
    P0: np.ndarray,
    N0: np.ndarray,
    degs: np.ndarray,
    span: float,
    step: float,
    signed: bool,
    center: np.ndarray,
    topmap: np.ndarray,
    top_sign: float,
) -> tuple[float, np.ndarray]:
    """넓게 찾기: 흐린 기울기에서 꼴 점의 법선 성분 합이 가장 큰 (돌림, 옮김). 가린 점과 윗면 쪽 1 mm가 깊이로 윗면이
    아닌 점(보이는 옆면·끝면의 바깥 윤곽)은 뺀다."""
    offs = np.arange(-span, span + 1e-12, step)
    OX, OY = np.meshgrid(offs, offs)
    offsets = np.stack([OX.ravel(), OY.ravel()], -1)
    best = (-np.inf, 0.0, np.zeros(2))
    for deg in degs:
        R = rot(math.radians(float(deg)))
        P = P0 @ R.T + center
        N = N0 @ R.T
        Q = P[None, :, :] + offsets[:, None, :]
        px = g.to_px(Q)
        ax = _sample(gxb, px, False, 0)
        ay = _sample(gyb, px, False, 0)
        o = _sample(occ, px, True, 1)
        tp = _sample(topmap, g.to_px(Q + top_sign * 0.001 * N[None, :, :]), False, 0)
        d = ax * N[None, :, 0] + ay * N[None, :, 1]
        val = np.maximum(-d, 0) if signed else np.abs(d)
        sc = (val * (o < 0.5) * (tp > 0.5)).sum(axis=1)
        j = int(np.argmax(sc))
        if sc[j] > best[0]:
            best = (float(sc[j]), float(deg), offsets[j].copy())
    return math.radians(best[1]), best[2]


def coarse_two(
    gxb: np.ndarray,
    gyb: np.ndarray,
    occ: np.ndarray,
    g: Grid,
    P0: np.ndarray,
    N0: np.ndarray,
    degs: np.ndarray,
    span: float,
    step: float,
    signed: bool,
    center: np.ndarray,
    topmap: np.ndarray,
    top_sign: float,
) -> tuple[float, np.ndarray]:
    """넓게 찾기를 두 단으로: 1° · 2칸으로 먼저, 그 둘레를 0.25° · 한 칸으로 (2026-12-07 견주기에서 한 단과 답이 같고
    네 배 빨랐다)."""
    d1 = degs if len(degs) == 1 else np.arange(degs[0], degs[-1] + 1e-9, 1.0)
    th, off = coarse(
        gxb, gyb, occ, g, P0, N0, d1, span, max(2 * step, 0.0005), signed, center, topmap, top_sign
    )
    d2 = np.zeros(1) if len(degs) == 1 else math.degrees(th) + np.arange(-0.5, 0.51, 0.25)
    th2, off2 = coarse(
        gxb,
        gyb,
        occ,
        g,
        P0,
        N0,
        d2,
        0.0005,
        min(step, 0.00025),
        signed,
        center + off,
        topmap,
        top_sign,
    )
    return th2, off + off2


def tukey(r: np.ndarray, floor: float = 0.00015) -> np.ndarray:
    """튀는 남은 값을 줄이는 무게 (Tukey biweight, 폭은 MAD의 4.685배, 아래 한계 floor)."""
    mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826 if len(r) else floor
    c = 4.685 * max(mad, floor)
    u = np.clip(r / c, -1, 1)
    return (1 - u * u) ** 2
