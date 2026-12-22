import numpy as np
import pytest

from horilab_vision.depth import fit_plane, in_box, median_depth, moved, points_of
from horilab_vision.table import stacked_depth

K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])


def test_median_depth_skips_empty_frames_and_needs_half() -> None:
    a = np.full((2, 2), 0.20, np.float32)
    b = np.full((2, 2), 0.22, np.float32)
    c = np.full((2, 2), 0.21, np.float32)
    b[0, 0] = 0.0  # 한 장만 빔: 남은 둘의 가운데
    c[0, 1] = b[0, 1] = 0.0  # 셋 가운데 둘이 빔: 0
    out = median_depth([a, b, c])
    assert np.isclose(out[0, 0], 0.205)
    assert out[0, 1] == 0.0
    assert np.isclose(out[1, 1], 0.21)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 6, 7])
def test_median_depth_is_the_middle_of_what_was_read(count: int) -> None:
    rng = np.random.default_rng(count)
    frames = rng.uniform(0.1, 0.5, (count, 40, 50)).astype(np.float32)
    frames[rng.random(frames.shape) < 0.4] = 0.0
    out, any_read = median_depth(list(frames)), stacked_depth(list(frames))
    for y, x in np.ndindex(40, 50):
        read = frames[:, y, x][frames[:, y, x] > 0]
        want = float(np.median(read)) if len(read) else 0.0
        assert any_read[y, x] == pytest.approx(want, abs=1e-6)
        assert out[y, x] == pytest.approx(want if 2 * len(read) > count else 0.0, abs=1e-6)


def test_points_round_trip_through_the_lens() -> None:
    depth = np.zeros((480, 640), np.float32)
    depth[240, 320] = 0.2  # 가운데 화소
    depth[240, 380] = 0.3  # 오른쪽으로 60화소
    points = points_of(depth, K)
    assert np.allclose(sorted(points[:, 0]), [0.0, 0.3 * 60 / 600])
    assert np.allclose(sorted(points[:, 2]), [0.2, 0.3])


def test_plane_fit_drops_outliers_and_faces_the_camera() -> None:
    rng = np.random.default_rng(0)
    xy = rng.uniform(-0.01, 0.01, (400, 2))
    points = np.column_stack([xy, 0.2 + rng.normal(0, 0.0002, 400)])
    points[:20, 2] += 0.01  # 떠 있는 화소
    plane = fit_plane(points, toward=np.zeros(3))
    assert plane is not None
    assert plane.normal[2] < -0.999  # 카메라(원점) 쪽
    assert abs(plane.point[2] - 0.2) < 0.0001
    assert not plane.inliers[:20].any()
    assert plane.rms < 0.0004


def test_in_box_uses_the_camera_pose() -> None:
    depth = np.full((480, 640), 0.5, np.float32)
    T = np.eye(4)
    T[:3, 3] = [1.0, 0.0, 0.0]
    inside = in_box(depth, K, T, np.array([0.95, -0.05, 0.4]), np.array([1.05, 0.05, 0.6]))
    assert inside[240, 320]
    assert not inside[0, 0]  # 모서리 화소는 옆으로 0.27 m
    assert np.allclose(moved(np.zeros((1, 3)), T), [[1.0, 0.0, 0.0]])
