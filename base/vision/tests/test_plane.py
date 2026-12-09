"""평면 펴기: 윗면 평면의 화소가 제 점으로 돌아가고, 격자 좌표와 셀 좌표가 서로 오간다."""

import math

import numpy as np

from horilab_vision.plane import grid_pixels, make_grid, to_plane, wrap180

K = np.array([[643.0, 0.0, 640.0], [0.0, 643.0, 360.0], [0.0, 0.0, 1.0]])


def camera_pose() -> np.ndarray:
    """(0.2, -0.18) 위 158 mm에서 아래를 보되 10° 기운 카메라 (카메라 → 셀)."""
    tilt = math.radians(10.0)
    z = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    x = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    T[:3, 3] = [0.175, -0.18, 0.158]
    return T


def test_a_pixel_on_the_plane_goes_back_to_its_point() -> None:
    T = camera_pose()
    p = np.array([0.21, -0.17, 0.018])
    q = np.linalg.inv(T) @ np.append(p, 1.0)
    uv = (K @ (q[:3] / q[2]))[:2]
    assert np.allclose(to_plane(uv, T, K, 0.018), p[:2], atol=1e-9)


def test_grid_points_and_cell_points_meet() -> None:
    T = camera_pose()
    g = make_grid(np.array([0.2, -0.18]), math.radians(30.0), (0.01, 0.005), 0.001, 0.018)
    u, v, _ = grid_pixels(g, T, K)
    back = to_plane(np.stack([u, v], -1).astype(float), T, K, g.z)
    A, B = np.meshgrid(g.a, g.b)
    assert np.allclose(back, g.cell(np.stack([A, B], -1)), atol=1e-6)
    assert np.allclose(g.of_cell(g.cell(np.array([0.003, -0.002]))), [0.003, -0.002], atol=1e-12)


def test_length_directions_are_the_same_both_ways() -> None:
    assert wrap180(179.0) == -1.0
    assert wrap180(-91.0) == 89.0
