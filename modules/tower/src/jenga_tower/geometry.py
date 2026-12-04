"""탑의 모양과 자리 (0001의 자리와 자세). horibot의 studies/jenga.py(Tower)와 같은 약속이다.

- 층은 1부터 센다. 홀수 층 블록의 길이 방향은 셀 x에서 yaw만큼 z 둘레로 돈 쪽이고, 짝수 층은 그와 직각이다.
- 층 안의 자리는 -1, 0, 1이다. +1은 그 층 블록의 길이 방향에서 z 둘레로 +90° 돈 쪽(`across`)이다. 탑이 0°이면 15층의
  +1이 셀 y의 + 쪽, 곧 로봇에서 왼쪽이다 (0001의 "15층 왼쪽 끝 블록").
- 블록 좌표계: 블록 가운데가 원점이고, x가 길이 방향, y가 `across`, z가 위다.
- 값은 SI다 (m, rad). 메시지(`Pose`)로 낼 때만 mm로 바꾼다.
"""

import math

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose
from jenga_msgs import Block, Slot, TowerState
from jenga_tower.params import JengaParams

Z = np.array([0.0, 0.0, 1.0])
INDICES: tuple[int, int, int] = (-1, 0, 1)
"""층 안의 자리."""


class TowerGeometry:
    """처음 쌓는 탑의 자리 계산."""

    def __init__(self, params: JengaParams) -> None:
        self.block = params.block
        self.layers = params.tower.layers
        self.yaw = params.tower.yaw
        self.center = np.array([*params.tower.center, 0.0])
        """탑 가운데의 바닥 (셀 좌표) [m]"""

    def _check(self, layer: int, index: int) -> None:
        if layer < 1:
            raise ValueError(f"층은 1부터다: {layer}")
        if index not in INDICES:
            raise ValueError(f"자리는 -1, 0, 1이다: {index}")

    def axis(self, layer: int) -> NDArray[np.float64]:
        """그 층 블록의 길이 방향 (단위 벡터)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c, s, 0.0]) if layer % 2 else np.array([-s, c, 0.0])

    def across(self, layer: int) -> NDArray[np.float64]:
        """그 층에서 자리 -1 → +1 쪽 (z × 길이 방향)."""
        return np.cross(Z, self.axis(layer))

    def slot_center(self, layer: int, index: int) -> NDArray[np.float64]:
        """자리의 블록 가운데 [m]. 처음 쌓은 층보다 위의 층도 같은 약속으로 셈한다."""
        self._check(layer, index)
        return (
            self.center
            + self.across(layer) * self.block.width * index
            + Z * self.block.thickness * (layer - 0.5)
        )

    def T_cell_slot(self, layer: int, index: int, protrusion: float = 0.0) -> NDArray[np.float64]:
        """자리의 블록 좌표계 (블록이 길이 방향으로 protrusion [m] 움직였을 때)."""
        T = np.eye(4)
        T[:3, 0] = self.axis(layer)
        T[:3, 1] = self.across(layer)
        T[:3, 2] = Z
        T[:3, 3] = self.slot_center(layer, index) + self.axis(layer) * protrusion
        return T

    def end_face(
        self, layer: int, index: int, sign: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """자리의 블록 끝면 가운데 [m]와 바깥을 보는 법선. sign이 +1이면 길이 방향의 + 쪽 끝면이다."""
        if sign not in (-1, 1):
            raise ValueError(f"sign은 -1이나 1이다: {sign}")
        normal = self.axis(layer) * sign
        return self.slot_center(layer, index) + normal * self.block.length / 2, normal

    def layer_top(self, layer: int) -> float:
        """그 층 윗면의 높이 [m]."""
        return self.block.thickness * layer

    def slots(self) -> list[tuple[int, int]]:
        """처음 쌓은 탑의 모든 자리 (층, 자리): 아래층부터."""
        return [(layer, index) for layer in range(1, self.layers + 1) for index in INDICES]

    def slot_block(self, layer: int, index: int, protrusion: float = 0.0) -> Block:
        """자리의 블록 메시지 (참값과 가짜 세상이 쓴다)."""
        return Block(
            pose=Pose.from_matrix(self.T_cell_slot(layer, index, protrusion)),
            slot=Slot.model_validate({"layer": layer, "index": index}),
            protrusion_mm=protrusion * 1e3,
        )

    def built_state(self, t_ms: int = 0) -> TowerState:
        """다 쌓은 탑: 모든 자리에 블록이 제자리에 있다."""
        return TowerState(
            t_ms=t_ms, slots=[self.slot_block(layer, index) for layer, index in self.slots()]
        )
