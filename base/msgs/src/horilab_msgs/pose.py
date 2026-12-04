"""자세: 셀 좌표계에서 본 자리 [mm]와 방향(단위 사원수 x, y, z, w). horibot API의 `Pose`와 같은 꼴이다.

코드 안에서는 4×4 동차 변환 행렬(자리는 m)로 바꿔 쓴다 (horibot conventions.md의 자세). 사원수와 행렬 사이는 여기서만
바꾼다.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from horilab_msgs.base import Message, Quat, Vec3

MM = 1e-3


class Pose(Message):
    """자세 하나."""

    xyz_mm: Vec3
    """자리 [mm]"""
    quat_xyzw: Quat
    """방향: 단위 사원수 (x, y, z, w)"""

    def to_matrix(self) -> NDArray[np.float64]:
        """4×4 동차 변환 행렬 (자리는 m)."""
        T = np.eye(4)
        T[:3, :3] = quat_to_rotation(self.quat_xyzw)
        T[:3, 3] = np.asarray(self.xyz_mm, dtype=float) * MM
        return T

    @classmethod
    def from_matrix(cls, T: NDArray[np.float64]) -> Pose:
        """4×4 동차 변환 행렬(자리는 m)에서."""
        T = np.asarray(T, dtype=float)
        return cls(
            xyz_mm=[float(v) for v in T[:3, 3] / MM],
            quat_xyzw=[float(v) for v in rotation_to_quat(T[:3, :3])],
        )


def quat_to_rotation(q: ArrayLike) -> NDArray[np.float64]:
    """단위 사원수 (x, y, z, w)에서 3×3 회전 행렬. 크기가 1이 아니면 1로 맞춘다."""
    x, y, z, w = (float(v) for v in np.asarray(q, dtype=float).reshape(4))
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        raise ValueError("사원수의 크기가 0이다")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_to_quat(R: ArrayLike) -> NDArray[np.float64]:
    """3×3 회전 행렬에서 단위 사원수 (x, y, z, w). 같은 회전의 두 사원수 가운데 w ≥ 0 쪽을 낸다.

    대각 성분 가운데 가장 큰 것으로 나누어, 회전 각이 180°에 가까워도 값이 무너지지 않는다."""
    m = np.asarray(R, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    out = np.array(q)
    out /= np.linalg.norm(out)
    return -out if out[3] < 0.0 else out
