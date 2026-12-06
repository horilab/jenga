import math

import numpy as np

from horilab_vision.boxes import FaceSeen, fit_boxes
from horilab_vision.depth import fit_plane

SIZE = np.array([0.075, 0.025, 0.018])  # 젠가 블록
CAMERA = np.array([0.0, -0.20, 0.15])


def _yaw(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _faces(
    R: np.ndarray, center: np.ndarray, *, keep: dict[int, float] | None = None, seed: int = 0
) -> list[FaceSeen]:
    """카메라 쪽을 보는 면마다 1 mm 간격의 점에 0.2 mm 잡음을 얹는다. keep[축]은 면 안의 긴 축으로 남길 몫."""
    rng = np.random.default_rng(seed)
    faces = []
    for axis in range(3):
        for sign in (1, -1):
            normal = R[:, axis] * sign
            middle = center + normal * SIZE[axis] / 2
            if (CAMERA - middle) @ normal <= 0:
                continue
            b, c = (k for k in range(3) if k != axis)
            ub = np.arange(-SIZE[b] / 2, SIZE[b] / 2, 0.001)
            uc = np.arange(-SIZE[c] / 2, SIZE[c] / 2, 0.001)
            if keep and axis in keep:  # 긴 축의 한쪽을 가린다
                long_ = b if SIZE[b] > SIZE[c] else c
                cut = SIZE[long_] * (keep[axis] - 0.5)
                if long_ == b:
                    ub = ub[ub < cut]
                else:
                    uc = uc[uc < cut]
            gb, gc = np.meshgrid(ub, uc)
            points = middle + np.outer(gb.ravel(), R[:, b]) + np.outer(gc.ravel(), R[:, c])
            points = points + rng.normal(0, 0.0002, points.shape)
            plane = fit_plane(points, toward=CAMERA)
            assert plane is not None
            faces.append(FaceSeen(axis=axis, plane=plane, points=points[plane.inliers]))
    return faces


def _axis_error_deg(A: np.ndarray, B: np.ndarray) -> float:
    return max(math.degrees(math.acos(min(1.0, abs(float(A[:, k] @ B[:, k]))))) for k in range(3))


def test_block_seen_from_the_side_and_above_comes_back() -> None:
    R, center = _yaw(30.0), np.array([0.01, 0.0, 0.009])
    faces = _faces(R, center)
    assert len(faces) == 3  # 끝면, 긴 옆면, 윗면
    [box] = fit_boxes(faces, SIZE, up_axis=2)
    assert np.linalg.norm(box.T[:3, 3] - center) < 0.0005
    assert _axis_error_deg(box.T[:3, :3], R) < 1.0
    assert np.isclose(np.linalg.det(box.T[:3, :3]), 1.0)
    assert box.measured == (True, True, True)
    assert box.size_error < 0.002


def test_hidden_part_of_a_face_is_not_trusted() -> None:
    R, center = _yaw(0.0), np.array([-0.06, 0.0, 0.009])  # 카메라에서 +x 끝면이 보이는 자리
    # 긴 옆면만 보이고 그 반이 가렸다: 길이 방향 자리는 재지 못한다
    side_only = [f for f in _faces(R, center, keep={1: 0.5}) if f.axis == 1]
    [box] = fit_boxes(side_only, SIZE, up_axis=2)
    assert box.measured == (False, True, True)
    # 끝면도 보이면 끝면의 깊이가 길이 방향 자리를 준다
    faces = [f for f in _faces(R, center, keep={1: 0.5}) if f.axis in (0, 1)]
    [box] = fit_boxes(faces, SIZE, up_axis=2)
    assert box.measured == (True, True, True)
    assert abs(float((box.T[:3, 3] - center) @ R[:, 0])) < 0.0007


def test_a_piece_spanning_two_blocks_is_not_used() -> None:
    # 나란한 두 블록의 윗면이 한 조각으로 뭉쳤다 (폭 50 mm): 블록 하나의 면이 아니다
    R = _yaw(0.0)
    tops = [
        f
        for i, y in enumerate((-0.0125, 0.0125))
        for f in _faces(R, np.array([0.0, y, 0.009]), seed=i)
        if f.axis == 2
    ]
    points = np.vstack([f.points for f in tops])
    plane = fit_plane(points, toward=CAMERA)
    assert plane is not None
    merged = FaceSeen(axis=2, plane=plane, points=points[plane.inliers])
    assert fit_boxes([merged], SIZE, up_axis=2) == []
    assert len(fit_boxes(tops, SIZE, up_axis=2)) == 2


def test_neighbours_in_a_layer_stay_apart() -> None:
    # 탑의 한 층: 블록 셋이 25 mm 간격으로 나란하고, 끝면과 윗면이 보인다
    R = _yaw(90.0)
    faces: list[FaceSeen] = []
    for i, x in enumerate((-0.025, 0.0, 0.025)):
        faces += _faces(R, np.array([x, 0.0, 0.009]), seed=i)
    boxes = fit_boxes(faces, SIZE, up_axis=2)
    assert len(boxes) == 3
    xs = sorted(float(b.T[0, 3]) for b in boxes)
    assert np.allclose(xs, [-0.025, 0.0, 0.025], atol=0.0007)
