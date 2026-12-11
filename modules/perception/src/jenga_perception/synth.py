"""가짜 장 그리기 (2026-12-11): 장면 블록을 아무 카메라 자리에서 회색 장으로 그린다. 시험과, 팔 오차를 넣은 리허설의 가짜
카메라(걸음 0의 C7)에 쓴다.

실물 12-11 장을 본떴다: 블록은 희고, 끝면에만 세로로 칠한 줄이 블록마다 다른 자리에 있고, 긴 옆면은 민무늬다. 면 사이
틈은 그림자로 어둡다. 무늬는 블록 좌표에 붙어 있어 블록을 옮기면 같이 옮겨진다. 벽은 밝고 거의 민무늬이며, 그리퍼는
검은 사각형으로 장에 붙어 있다 (카메라와 같이 움직인다).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from horilab_vision.render import CLASSES, Block, render
from horilab_vision.render import Camera as RenderCamera

WALL = 222.0
END = 214.0
SIDE = 200.0
TOP = 232.0
STRIPE = 70.0
GAP = 0.55
"""면 경계(틈)의 밝기 몫"""


def stripes_for(ids: Sequence[int], half: np.ndarray, seed: int = 7) -> dict[int, np.ndarray]:
    """블록마다 끝면 줄의 자리 (블록 폭 쪽 y [m]): 끝면마다 넷, 손으로 칠한 것처럼 고르지 않게."""
    rng = np.random.default_rng(seed)
    w = float(half[1])
    return {i: np.sort(rng.uniform(-0.8 * w, 0.8 * w, 4)) for i in ids}


def tower_image(
    blocks: Sequence[tuple[int, np.ndarray]],
    half: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    shape: tuple[int, int],
    stripes: dict[int, np.ndarray],
    *,
    gripper: tuple[int, int, int, int] | None = None,
    noise: float = 1.5,
    seed: int = 0,
    stripe_mm: float = 1.0,
) -> np.ndarray:
    """blocks (번호, 자세 4 × 4 [m])를 카메라 T_cam (카메라 → 셀), 렌즈 K로 본 회색 장 (높이, 너비). gripper는 검게 칠할
    (x0, y0, x1, y1), noise는 화소마다 더하는 흔들림의 표준편차다 (장마다 seed가 다르면 다른 흔들림)."""
    half = np.asarray(half, float)
    T_list = [np.asarray(T, float) for _, T in blocks]
    drawn = render(
        [Block(T[:3, 3], T[:3, :3]) for T in T_list], half, RenderCamera(T_cam, K), shape
    )
    img = np.full(shape, WALL, np.float32)
    ys, xs = np.nonzero(drawn.ids > 0)
    if len(xs) and drawn.depth is not None:
        z = drawn.depth[ys, xs].astype(float)
        rays = np.stack(
            [(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(z)], axis=1
        )
        pc = rays * z[:, None]
        pw = pc @ T_cam[:3, :3].T + T_cam[:3, 3]
        face_of = drawn.ids[ys, xs] - 1
        values = np.empty(len(xs), np.float32)
        for k, face in enumerate(drawn.faces):
            sel = face_of == k
            if not sel.any():
                continue
            T = T_list[face["block"]]
            local = (pw[sel] - T[:3, 3]) @ T[:3, :3]
            cls = CLASSES[face["cls"]]
            if cls == "end":
                v = np.full(int(sel.sum()), END, np.float32)
                for c in stripes.get(blocks[face["block"]][0], ()):
                    on = (np.abs(local[:, 1] - c) < stripe_mm / 2000) & (
                        np.abs(local[:, 2]) < half[2] - 0.001
                    )
                    v[on] = STRIPE
            else:
                v = np.full(int(sel.sum()), SIDE if cls == "side" else TOP, np.float32)
            values[sel] = v
        img[ys, xs] = values
        border = (
            cv2.morphologyEx(
                drawn.ids.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
            )
            > 0
        )
        img[border] *= GAP
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    if gripper is not None:
        x0, y0, x1, y1 = gripper
        img[y0:y1, x0:x1] = 22.0
    if noise > 0:
        img += np.random.default_rng(seed).normal(0.0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def tower(
    layers: int,
    center_mm: Sequence[float] = (0.0, 0.0),
    pitch_mm: float = 18.17,
    half: np.ndarray | None = None,
) -> list[tuple[int, np.ndarray]]:
    """책상 위 탑 (번호, 자세 4 × 4 [m]): 층마다 블록 셋, 홀수 층은 블록 길이가 셀 x, 짝수 층은 셀 y. 번호는 층마다
    3(층 − 1) + (0: −1 자리, 1: 가운데, 2: +1 자리)."""
    half = np.array([0.0375, 0.0125, 0.009]) if half is None else np.asarray(half, float)
    cx, cy = (v / 1000.0 for v in center_mm)
    out = []
    for layer in range(1, layers + 1):
        odd = layer % 2 == 1
        R = np.eye(3) if odd else np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        z = (layer - 0.5) * pitch_mm / 1000.0
        for k, index in enumerate((-1, 0, 1)):
            T = np.eye(4)
            T[:3, :3] = R
            off = index * 2 * half[1]
            T[:3, 3] = (cx, cy + off, z) if odd else (cx + off, cy, z)
            out.append((3 * (layer - 1) + k, T))
    return out


def look_at(
    eye_mm: Sequence[float], target_mm: Sequence[float], up: Sequence[float] = (0.0, 0.0, 1.0)
) -> np.ndarray:
    """eye에서 target을 보는 카메라 자세 (카메라 → 셀, 4 × 4 [m]): 카메라 z가 앞, y가 장의 아래."""
    eye = np.asarray(eye_mm, float) / 1000.0
    target = np.asarray(target_mm, float) / 1000.0
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T
