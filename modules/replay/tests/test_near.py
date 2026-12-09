"""견주기만 한 첫 걸음(영상의 홈 입구)을 그린 장면으로 본다: 책상에 누운 블록 하나를 위에서 비스듬히 본 영상과 깊이를
광선으로 그린다. 보기 v1의 셈 시험은 `modules/perception/tests/test_near.py`다."""

import math

import numpy as np

from jenga_perception.near import BLOCK_L, BLOCK_W, EDGE, SLOT_C, SLOT_HW, TOP, Shot, nearest
from jenga_replay.near import grooves

K = np.array([[643.0, 0.0, 640.0], [0.0, 643.0, 360.0], [0.0, 0.0, 1.0]])
W, H = 1280, 720
CENTER = np.array([0.200, -0.180])
YAW = math.radians(30.0)


def camera_pose() -> np.ndarray:
    """블록 위 140 mm에서 아래를 보되 10° 기운 카메라 (카메라 → 셀)."""
    tilt = math.radians(10.0)
    z = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    x = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = [CENTER[0] - 0.025, CENTER[1], TOP + 0.140]
    return T


def render(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """영상(회색)과 깊이 [m]."""
    us, vs = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
    d = rays @ T[:3, :3].T

    def hit(z: float) -> tuple[np.ndarray, np.ndarray]:
        s = (z - T[2, 3]) / d[..., 2]
        return T[:3, 3] + s[..., None] * d, s

    c, sn = math.cos(YAW), math.sin(YAW)

    def local(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = p[..., :2] - CENTER
        return c * q[..., 0] + sn * q[..., 1], -sn * q[..., 0] + c * q[..., 1]

    top_p, top_z = hit(TOP)
    a, b = local(top_p)
    on_top = (np.abs(a) <= BLOCK_L / 2 - EDGE) & (np.abs(b) <= BLOCK_W / 2 - EDGE)
    da = np.maximum(np.abs(a) - SLOT_C, 0.0)
    in_groove = on_top & (da * da + b * b <= SLOT_HW * SLOT_HW)
    face = on_top & ~in_groove
    table_p, table_z = hit(0.0)
    at, bt = local(table_p)
    under = (np.abs(at) <= BLOCK_L / 2) & (np.abs(bt) <= BLOCK_W / 2) & ~on_top
    _, groove_z = hit(TOP - 0.012)
    image = np.full((H, W), 110.0)
    depth = table_z.copy()
    image[under] = 150.0
    depth[under] = top_z[under]
    image[face] = 205.0
    depth[face] = top_z[face]
    image[in_groove] = 60.0
    depth[in_groove] = groove_z[in_groove]
    image += np.random.default_rng(0).normal(0.0, 2.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8), depth.astype(np.float32)


def test_the_groove_is_found_in_the_image_alone() -> None:
    T = camera_pose()
    image, depth = render(T)
    g = nearest(grooves(Shot(image, depth, T, K, TOP)), CENTER, 0.01)
    assert g is not None
    assert np.linalg.norm(g.xy - CENTER) < 0.001
