"""자세 메시지와 행렬 바꾸기."""

import math

import numpy as np
import pytest
from pydantic import ValidationError

from horilab_msgs import Pose, quat_to_rotation, rotation_to_quat


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return quat_to_rotation(q / np.linalg.norm(q))


def test_rotation_round_trip() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        R = _random_rotation(rng)
        assert np.allclose(quat_to_rotation(rotation_to_quat(R)), R, atol=1e-12)


@pytest.mark.parametrize("angle_deg", [0.0, 90.0, 179.999, 180.0])
@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_rotation_near_half_turn(axis: tuple[float, float, float], angle_deg: float) -> None:
    """180° 가까이 돌아도 사원수가 무너지지 않는다 (대각 성분으로 나누는 갈래)."""
    half = math.radians(angle_deg) / 2
    q = np.array([*(math.sin(half) * a for a in axis), math.cos(half)])
    R = quat_to_rotation(q)
    out = rotation_to_quat(R)
    assert out[3] >= 0.0
    assert np.allclose(quat_to_rotation(out), R, atol=1e-12)


def test_pose_matrix_round_trip_in_si() -> None:
    T = np.eye(4)
    T[:3, :3] = quat_to_rotation([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    T[:3, 3] = [0.17, 0.18, 0.009]
    pose = Pose.from_matrix(T)
    assert pose.xyz_mm == pytest.approx([170.0, 180.0, 9.0])
    assert np.allclose(pose.to_matrix(), T)


def test_pose_rejects_wrong_lengths_and_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Pose(xyz_mm=[0.0, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValidationError):
        Pose(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, 0.0, 1.0])
    with pytest.raises(ValidationError):
        Pose.model_validate(
            {"xyz_mm": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "frame": "cell"}
        )


def test_zero_quaternion_is_refused() -> None:
    with pytest.raises(ValueError, match="크기가 0"):
        quat_to_rotation([0.0, 0.0, 0.0, 0.0])
