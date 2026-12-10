"""같은 자세로 찍은 두 장 사이에서 물체가 움직인 양 (jenga `build/push-2026-12-09/analysis-2026-12-10.md`의 "톡 치고 보기").

카메라가 선 채(또는 같은 자세로 돌아와) 찍은 앞 장과 뒤 장에서:
1. 앞 장의 점을 LK로 뒤 장에 옮기고(앞뒤 되짚기 0.5 화소 안), RANSAC 호모그래피(1 화소)로 카메라가 조금 다르게 선 것을
   뺀다. 맞춤에 든 점이 min_matched보다 적으면 모른다(None).
2. 맞춘 앞 장과 뒤 장의 촘촘한 흐름(DIS)을 낸다. 카메라로 설명되지 않는 움직임이다.
3. 화소 → mm는 깊이 / fx다 (깊이는 m). 무늬가 있는 화소(두 장 다)만 믿는다.
깊이가 크게 다른 곳(먼 배경)은 카메라가 옮겨지면 호모그래피 하나로 안 맞는다. 그래서 블록 영역처럼 비슷한 깊이의
영역에서만 모으고, 앞 장을 찍기 전에 `still`로 카메라가 멈췄는지 본다 (2026-12-09 기록: 선 뒤 0.4초에도 흔들린 짝이 있다).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

LK = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
}
TEXTURE = 8.0  # 무늬가 있는 화소: 라플라시안 절대값의 5 × 5 평균이 이것 넘게
STILL = 1.0  # 160 × 90으로 줄인 두 장의 절대 차 가운데 값이 이것 아래면 같은 장면 (밝기 0 ~ 255)


def still(a: np.ndarray, b: np.ndarray) -> bool:
    """두 장(회색)이 같은 장면인가: 카메라와 물체가 멈췄는지 보는 데 쓴다."""
    sa = cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    sb = cv2.resize(b, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.median(np.abs(sa - sb))) <= STILL


def textured(img: np.ndarray) -> np.ndarray:
    lap = np.abs(cv2.Laplacian(img.astype(np.float32), cv2.CV_32F))
    return cv2.boxFilter(lap, -1, (5, 5)) > TEXTURE


@dataclass(frozen=True)
class Motion:
    """같은 자세 두 장 사이의 움직임. 화소 자리는 뒤 장의 것이다."""

    mm: np.ndarray  # (H, W, 2) 장 가로·세로 성분 [mm]
    valid: np.ndarray  # (H, W) 믿을 화소
    matched: int  # 카메라 맞춤에 든 점 수
    residual_px: tuple[float, float]  # 맞춤 점의 남은 차 (p50, p90) [화소]


def same_pose_motion(
    before: np.ndarray,
    after: np.ndarray,
    depth: np.ndarray,
    fx: float,
    ignore: np.ndarray | None = None,
    min_matched: int = 100,
) -> Motion | None:
    """앞 장과 뒤 장(회색, 같은 크기)의 움직임. depth는 앞 장의 깊이 [m] (0은 없음, 그 화소는 12 cm로 본다),
    ignore는 셈에서 뺄 화소(카메라와 같이 움직이는 그리퍼 등)."""
    shape = before.shape
    skip = np.zeros(shape, bool) if ignore is None else ignore
    pts = cv2.goodFeaturesToTrack(
        before, 1500, 0.01, 6, mask=((before > 60) & ~skip).astype(np.uint8)
    )
    if pts is None or len(pts) < min_matched:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(before, after, pts, None, **LK)  # type: ignore[call-overload]
    back, st2, _ = cv2.calcOpticalFlowPyrLK(after, before, nxt, None, **LK)  # type: ignore[call-overload]
    ok = (
        (st.ravel() == 1)
        & (st2.ravel() == 1)
        & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 0.5)
    )
    if ok.sum() < min_matched:
        return None
    p0, p1 = pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
    H, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 1.0)
    if H is None or int(inliers.sum()) < min_matched:
        return None
    inl = inliers.ravel().astype(bool)
    X = np.c_[p0[inl], np.ones(int(inl.sum()))] @ H.T
    res = np.linalg.norm(p1[inl] - X[:, :2] / X[:, 2:3], axis=1)
    size = (shape[1], shape[0])
    warped = cv2.warpPerspective(before, H, size)
    inside = cv2.warpPerspective(np.ones(shape, np.uint8), H, size) > 0
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(warped, after, np.zeros((shape[0], shape[1], 2), np.float32))
    z = np.where(depth > 0.03, depth, 0.12).astype(np.float32)
    z = cv2.warpPerspective(z, H, size, flags=cv2.INTER_NEAREST)
    mm = flow * (z / fx * 1000.0)[..., None]
    skip_after = cv2.warpPerspective(skip.astype(np.uint8), H, size) > 0
    valid = inside & ~skip_after & ~skip & textured(warped) & textured(after)
    return Motion(
        mm.astype(np.float32),
        valid,
        int(inl.sum()),
        (float(np.percentile(res, 50)), float(np.percentile(res, 90))),
    )
