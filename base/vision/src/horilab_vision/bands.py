"""층 띠: 옆에서 본 쌓인 상자(탑)의 장에서 가로 띠(층)의 경계와, 띠·조각마다 두 장 사이의 옮김을 잰다 (2026-12-11, jenga
`build/review-2026-12-11/review.md`의 2.3·3.2).

두 장 사이의 움직임을 호모그래피 하나로 "카메라가 다르게 선 것"으로 빼면, 장의 대부분인 탑이 같이 밀릴 때 그 움직임이
지워진다 (`motion.same_pose_motion`, 12-11 실물: 9층 −1 톡에서 8 ~ 12층이 밀렸는데 0.04 mm로 읽음). 여기서는 빼지 않는다:
띠마다, 그리고 기준 조각(먼 배경, 안 건드린 층)마다 따로 옮김을 재고, 차는 부르는 쪽이 낸다. 민무늬 면은 끝 가장자리만
움직임을 알려 주므로 가장자리를 깎지 않는다.

1. `upright`: 장 안의 "위" 방향이 장의 위(−v)로 오게 돌린다 (보기 자세마다 카메라가 돌아 있다: 12-11 뒤 80 mm 보기는 위아래가
   뒤집혀 있다).
2. `row_edges`, `comb`: 줄마다 세로 기울기로 띠 경계(층 사이 틈)를 찾고 같은 간격의 빗으로 맞춘다.
3. `profile`, `shift_1d`: 띠의 가로 기울기 줄(부호 그대로)을 견줘 가로 옮김을 낸다 (버금 화소).
4. `patch_shift`, `textured_box`: 조각 하나의 2차원 옮김 (먼 배경 같은 기준)과, 무늬가 많은 조각 고르기.
젠가를 모른다: 층 높이와 띠의 뜻은 부르는 쪽이 준다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Upright:
    """돌린 장: M은 원래 화소 → 돌린 화소 (2 × 3), size는 돌린 장의 (너비, 높이)."""

    M: np.ndarray
    size: tuple[int, int]

    def warp(self, image: np.ndarray, nearest: bool = False) -> np.ndarray:
        flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        return cv2.warpAffine(image, self.M, self.size, flags=flags, borderValue=0)

    def points(self, uv: ArrayLike) -> np.ndarray:
        """원래 화소 → 돌린 화소 ((N, 2))."""
        p = np.asarray(uv, float).reshape(-1, 2)
        return p @ self.M[:, :2].T + self.M[:, 2]

    def back(self, uv: ArrayLike) -> np.ndarray:
        """돌린 화소 → 원래 화소 ((N, 2))."""
        p = np.asarray(uv, float).reshape(-1, 2)
        return (p - self.M[:, 2]) @ np.linalg.inv(self.M[:, :2]).T

    def vector_back(self, duv: ArrayLike) -> np.ndarray:
        """돌린 장의 옮김 → 원래 장의 옮김 ((N, 2))."""
        d = np.asarray(duv, float).reshape(-1, 2)
        return d @ np.linalg.inv(self.M[:, :2]).T


def upright(shape: tuple[int, ...], up: ArrayLike) -> Upright:
    """장 크기 (높이, 너비, ...)와 장 안의 "위" 방향 (du, dv)으로, 그 방향이 장의 −v로 오게 돌린다. 돌린 장은 잘리지 않게
    크기를 키운다 (90°의 배수면 크기가 그대로 바뀐다)."""
    h, w = shape[:2]
    up = np.asarray(up, float)
    ux, uy = up / np.linalg.norm(up)
    theta = -np.pi / 2 - np.arctan2(uy, ux)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    R[np.abs(R) < 1e-9] = 0.0
    # 화소 가운데 기준: 90°의 배수로 돌리면 화소가 그대로 옮겨진다 (가장자리가 비지 않는다)
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float) @ R.T
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    M = np.c_[R, -lo]
    size = (int(np.floor(hi[0] - lo[0] + 1e-6)) + 1, int(np.floor(hi[1] - lo[1] + 1e-6)) + 1)
    return Upright(M, size)


def _blur(gray: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)


def row_edges(gray: np.ndarray, x0: int, x1: int, valid: np.ndarray | None = None) -> np.ndarray:
    """줄마다 세로 밝기 기울기 |∂I/∂v|의 평균 (x0 ~ x1 열, valid 화소만): 층 사이 틈(그림자 줄)에서 솟는다."""
    gy = np.abs(cv2.Sobel(_blur(gray), cv2.CV_32F, 0, 1, ksize=3))[:, x0:x1]
    if valid is None:
        return gy.mean(axis=1)
    v = valid[:, x0:x1].astype(np.float32)
    n = v.sum(axis=1)
    return np.where(n > 0, (gy * v).sum(axis=1) / np.maximum(n, 1.0), 0.0)


def stripe_energy(
    gray: np.ndarray, x0: int, x1: int, valid: np.ndarray | None = None
) -> np.ndarray:
    """줄마다 가로 밝기 기울기 |∂I/∂u|의 평균: 세로 줄무늬(칠한 끝면)와 블록 사이 틈이 있는 띠에서 크다."""
    gx = np.abs(cv2.Sobel(_blur(gray), cv2.CV_32F, 1, 0, ksize=3))[:, x0:x1]
    if valid is None:
        return gx.mean(axis=1)
    v = valid[:, x0:x1].astype(np.float32)
    n = v.sum(axis=1)
    return np.where(n > 0, (gx * v).sum(axis=1) / np.maximum(n, 1.0), 0.0)


@dataclass(frozen=True)
class Comb:
    """같은 간격의 띠 경계: lines[k] = phase + k · pitch (줄 lo ~ hi 안). score는 경계 자리의 세기 합 ÷ 줄 평균 세기 합."""

    pitch: float
    phase: float
    lines: tuple[float, ...]
    score: float


def comb(
    edges: np.ndarray, pitch: float, lo: int = 0, hi: int | None = None, spread: float = 0.15
) -> Comb:
    """줄마다 경계 세기(`row_edges`)에 같은 간격의 빗을 맞춘다: 간격은 pitch의 ±spread 안에서 0.25 %씩, 첫 줄은 0.5 화소씩
    찾고, 빗살 자리의 세기 합이 가장 큰 것을 고른다. 빗살마다 ±간격/5 안의 가장 센 줄로 다시 맞춰 간격과 첫 줄을 버금
    화소로 고친다."""
    e = cv2.GaussianBlur(np.asarray(edges, np.float32).reshape(-1, 1), (0, 0), 1.5).ravel()
    n = len(e)
    hi = n if hi is None else min(n, hi)
    lo = max(0, lo)
    rows = np.arange(n, dtype=float)
    mean = float(e[lo:hi].mean()) if hi > lo else 0.0
    best = (-1.0, pitch, 0.0)
    for p in np.arange(pitch * (1 - spread), pitch * (1 + spread) + 1e-9, pitch * 0.0025):
        for ph in np.arange(lo, lo + p, 0.5):
            ys = np.arange(ph, hi - 0.5, p)
            if len(ys) < 2:
                continue
            s = float(np.interp(ys, rows, e).sum()) / max(len(ys) * mean, 1e-9)
            if s > best[0]:
                best = (s, float(p), float(ph))
    score, p, ph = best
    ys = np.arange(ph, hi - 0.5, p)
    peaks = []
    for y in ys:
        a, b = max(lo, int(y - p / 5)), min(hi - 1, int(y + p / 5) + 1)
        if b - a < 3:
            continue
        k = a + int(np.argmax(e[a:b]))
        if k in (a, b - 1):
            continue  # 창 끝이 가장 세다: 꼭대기가 창 밖이거나 경계가 없다
        sub = 0.0
        d = e[k - 1] - 2 * e[k] + e[k + 1]
        if d < 0:
            sub = 0.5 * (e[k - 1] - e[k + 1]) / d
        peaks.append((k + sub, float(e[k])))
    strong = float(np.median([v for _, v in peaks])) if peaks else 0.0
    refined = [
        y for y, v in peaks if v >= 0.3 * strong
    ]  # 세기가 다른 경계의 30 % 아래면 경계가 아니다
    if len(refined) >= 3:
        # 틈 그림자의 위·아래 가장자리를 번갈아 잡으면 띠 높이가 번갈아 흔들린다 (12-11 톡 장: 127 · 158 화소): 둘 건너
        # 경계 사이(두 층)의 반으로 간격을 낸다
        y = np.asarray(refined)
        idx = np.round((y - y[0]) / p).astype(int)
        pairs = [
            (y[j] - y[i]) / (idx[j] - idx[i])
            for i in range(len(y))
            for j in range(i + 1, len(y))
            if idx[j] - idx[i] == 2
        ]
        if pairs and abs(np.median(pairs) - p) < spread * p:
            p = float(np.median(pairs))
            ph = float(np.median(y - idx * p))
    elif len(refined) == 2:
        p = float(refined[1] - refined[0]) if abs(refined[1] - refined[0] - p) < spread * p else p
        ph = float(refined[0])
    return Comb(p, ph, tuple(float(y) for y in refined), score)


def profile(gray: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    """띠(y0 ~ y1 줄, x0 ~ x1 열)의 가로 밝기 기울기 ∂I/∂u의 줄 평균 (부호 그대로): 블록 끝, 틈, 줄무늬에서 솟는다."""
    gx = cv2.Sobel(_blur(gray), cv2.CV_32F, 1, 0, ksize=3)
    return gx[y0:y1, x0:x1].mean(axis=0)


def shift_1d(
    a: np.ndarray, b: np.ndarray, max_shift: int, min_overlap: float = 0.5
) -> tuple[float, float]:
    """b가 a보다 몇 화소 옮겨졌나 (+면 b가 + 쪽)와 그 상관 (겹친 곳의 cos). 버금 화소는 꼭짓점 셋의 포물선이다."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    cs = np.full(2 * max_shift + 1, np.nan)
    for i, s in enumerate(range(-max_shift, max_shift + 1)):
        x, y = (a[: n - s], b[s:]) if s >= 0 else (a[-s:], b[: n + s])
        if len(x) < min_overlap * n:
            continue
        den = float(np.linalg.norm(x) * np.linalg.norm(y))
        if den > 1e-9:
            cs[i] = float(x @ y) / den
    if not np.isfinite(cs).any():
        return 0.0, -1.0
    k = int(np.nanargmax(cs))
    c = float(cs[k])
    sub = 0.0
    if 0 < k < len(cs) - 1 and np.isfinite(cs[k - 1]) and np.isfinite(cs[k + 1]):
        d = cs[k - 1] - 2 * c + cs[k + 1]
        if d < 0:
            sub = float(0.5 * (cs[k - 1] - cs[k + 1]) / d)
    return k - max_shift + sub, c


def patch_shift(
    before: np.ndarray, after: np.ndarray, box: tuple[int, int, int, int], search: int
) -> tuple[float, float, float]:
    """before의 box (x0, y0, x1, y1) 조각이 after에서 몇 화소 옮겨졌나 (du, dv)와 정규화 상관. 찾는 폭은 ±search다."""
    return _match(before, after, box, search, search)


def edge_near(
    gray: np.ndarray,
    y0: int,
    y1: int,
    x_guess: float,
    search: int,
    valid: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """띠(y0 ~ y1 줄)에서 x_guess ±search 안의 가장 센 세로 가장자리 (u, 세기): 줄 평균 가로 기울기 |∂I/∂u|의 꼭대기를
    버금 화소로. valid(있으면)가 다 참인 열만 본다 (그리퍼 가장자리를 빼려고). 찾을 열이 없으면 None."""
    w = gray.shape[1]
    xa, xb = max(1, int(x_guess - search)), min(w - 1, int(x_guess + search) + 1)
    if xb - xa < 3:
        return None
    gx = cv2.Sobel(_blur(gray, 1.5), cv2.CV_32F, 1, 0, ksize=3)[y0:y1, xa:xb]
    p = np.abs(gx.mean(axis=0))
    if valid is not None:
        ok = valid[y0:y1, xa:xb].all(axis=0)
        p = np.where(ok, p, 0.0)
    k = int(np.argmax(p))
    if p[k] <= 0:
        return None
    sub = 0.0
    if 0 < k < len(p) - 1:
        d = p[k - 1] - 2 * p[k] + p[k + 1]
        if d < 0:
            sub = float(0.5 * (p[k - 1] - p[k + 1]) / d)
    return xa + k + sub, float(p[k])


@dataclass(frozen=True)
class Window:
    """띠를 나눈 창 하나의 옮김 (화소)."""

    x0: int
    x1: int
    du: float
    dv: float
    score: float
    """정규화 상관"""


def strip_windows(
    before: np.ndarray,
    after: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    width: int,
    max_du: int,
    max_dv: int,
    min_texture: float = 4.0,
    valid: np.ndarray | None = None,
) -> list[Window]:
    """띠(y0 ~ y1 줄, x0 ~ x1 열)를 너비 width의 창으로 반씩 겹쳐 나누고, 창마다 뒤 장에서 가로 ±max_du, 세로 ±max_dv 안의
    2차원 옮김을 찾는다. 가로 기울기 평균(|∂I/∂u|)이 min_texture 아래인 창(민무늬 면 가운데)과, valid(있으면)가 다
    아닌 창은 건너뛴다. 블록마다 따로 움직이면 창마다 값이 갈린다."""
    g = _blur(before)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    out = []
    step = max(1, width // 2)
    for xa in range(x0, max(x0 + 1, x1 - width + 1), step):
        xb = xa + width
        if xb > x1:
            break
        if valid is not None and not valid[y0:y1, xa:xb].all():
            continue
        if float(gx[y0:y1, xa:xb].mean()) < min_texture:
            continue
        du, dv, score = _match(before, after, (xa, y0, xb, y1), max_du, max_dv)
        out.append(Window(xa, xb, du, dv, score))
    return out


def _match(
    before: np.ndarray, after: np.ndarray, box: tuple[int, int, int, int], max_du: int, max_dv: int
) -> tuple[float, float, float]:
    x0, y0, x1, y1 = box
    h, w = before.shape[:2]
    tpl = _blur(before)[y0:y1, x0:x1]
    sx0, sy0 = max(0, x0 - max_du), max(0, y0 - max_dv)
    sx1, sy1 = min(w, x1 + max_du), min(h, y1 + max_dv)
    win = _blur(after)[sy0:sy1, sx0:sx1]
    if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
        return 0.0, 0.0, -1.0
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (lx, ly) = cv2.minMaxLoc(res)

    def sub(c0: float, cm: float, cp: float) -> float:
        d = cm - 2 * c0 + cp
        return 0.5 * (cm - cp) / d if d < 0 else 0.0

    sx = sub(res[ly, lx], res[ly, lx - 1], res[ly, lx + 1]) if 0 < lx < res.shape[1] - 1 else 0.0
    sy = sub(res[ly, lx], res[ly - 1, lx], res[ly + 1, lx]) if 0 < ly < res.shape[0] - 1 else 0.0
    return lx + sx0 - x0 + sx, ly + sy0 - y0 + sy, float(mx)


def textured_box(
    gray: np.ndarray, allowed: np.ndarray, size: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    """allowed 안에 다 들어가는 size (너비, 높이) 조각 가운데 무늬(기울기 세기 합)가 가장 큰 것 (x0, y0, x1, y1). 없으면
    None."""
    w, h = size
    g = _blur(gray)
    mag = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    inside = cv2.erode(
        allowed.astype(np.uint8), np.ones((h, w), np.uint8), anchor=(0, 0), borderValue=0
    )
    energy = cv2.boxFilter(
        mag, -1, (w, h), anchor=(0, 0), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    energy[inside == 0] = -1.0
    y, x = np.unravel_index(int(np.argmax(energy)), energy.shape)
    if energy[y, x] <= 0:
        return None
    return int(x), int(y), int(x + w), int(y + h)
