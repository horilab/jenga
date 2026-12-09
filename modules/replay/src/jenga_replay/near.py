"""가까운 보기의 견줌 셈 (jenga 0006의 1, 걸음 0의 실험 1). 보기 v1의 셈(분할 조각, 깊이 상자, 가장자리 맞춤, 받는
조건)은 판에서 도는 `jenga_perception.near`에 있고, 여기에는 견주기만 한 첫 걸음을 둔다:

- `grooves` (G): 왼쪽 눈 영상에서 밝은 면 안의 어두운 긴 구멍(홈 입구)을 찾는다 (2026-12-09 Fable의 셈을 옮겼다).
  그리퍼가 홈 둘레를 가리면 못 찾아(2026-12-07 손목 뒤집음 0/40) 보기 v1의 첫 걸음으로는 쓰지 않는다 (0006의 1).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from horilab_vision.plane import to_plane
from jenga_perception.near import SLOT_HL, Guess, Shot

GROOVE_AREA_MM2 = 14 * (18 - 14) + math.pi * 7 * 7  # 18 × 14 mm 긴 구멍


def grooves(shot: Shot) -> list[Guess]:
    """밝은 면 안에서 둘레 밝기의 0.8보다 어두운 긴 구멍. 점은 열기로 지우고, 크기는 둘레 깊이로 mm로 바꿔 거른다
    (2026-12-09 Fable의 셈). 가운데는 영상의 구멍 가운데를 윗면 평면에 편 자리다 (홈은 블록 가운데에 있다).

    둘레 밝기(닫기)의 판 크기는 Fable 셈의 61화소 대신 홈 길이의 1.6배로 둔다 (장의 가운데 깊이로 셈, 4분의 1로 줄인
    영상에서): 가까운 보기(145 mm 안팎)에서 홈은 80화소쯤이라 61화소 닫기는 안이 고르게 어두운 홈을 메우지 못한다
    (그린 장면 시험)."""
    ir = shot.ir
    g = cv2.GaussianBlur(ir, (5, 5), 0)
    valid = shot.depth[shot.depth > 0.05]
    z0 = float(np.median(valid)) if valid.size else 0.15
    k_small = max(3, int(1.6 * (2 * SLOT_HL) * float(shot.K[0, 0]) / z0 / 4) | 1)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    surf_small = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    )
    surf = cv2.resize(surf_small, (ir.shape[1], ir.shape[0]), interpolation=cv2.INTER_LINEAR)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((g.astype(np.float32) < 0.80 * surf.astype(np.float32)) & (surf > t)).astype(np.uint8)
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    closed = 1 - dark
    closed[surf <= t] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    H, W = ir.shape
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    fx = float(shot.K[0, 0])
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < 300 or a > 40000 or x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        pad = 14
        y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
        mm = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = cv2.dilate(mm, ring_k) - mm
        rb = closed[y0:y1, x0:x1][ring > 0]
        if rb.size == 0 or rb.mean() < 0.80:
            continue
        d = shot.depth[y0:y1, x0:x1][ring > 0].astype(float) * 1000.0
        d = d[d > 50]
        if d.size < 20:
            continue
        z = float(np.median(d))
        ppm = fx / z
        area_mm = a / ppm**2
        cnt, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
        L, S = max(rw, rh) / ppm, min(rw, rh) / ppm
        if rw < rh:
            ang += 90
        if not (
            0.45 * GROOVE_AREA_MM2 < area_mm < 1.6 * GROOVE_AREA_MM2 and 10 < L < 26 and 7 < S < 19
        ):
            continue
        center = np.array([cx + x0, cy + y0])
        tip = center + 20.0 * np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        p = to_plane(np.stack([center, tip]), shot.T, shot.K, shot.top)
        yaw = math.atan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0])
        out.append(Guess(p[0], yaw, (L / 1000, S / 1000), 1.0, {"px": center.tolist()}))
    return out
