"""놓을 자리 (0003의 9의 걸음 3): 처음 쌓기에서 설계 자리 대신 이미 놓은 블록의 잰 자세에서 셈한다. 12-08 R1 도구의
`target_for`(horibot build/jenga-r1/stack_run.py)를 옮겼다. 12-08에 1층 가운데가 1.9 mm·3.1° 틀어져 놓였고, 설계 자리로
놓은 옆 블록과의 틈이 한쪽으로 벌어졌다.

- 같은 층 옆 자리: 그 층 가운데 블록과 같은 방향으로, 가운데에서 가로로 폭 + 틈([stack] gap_mm)만큼, 같은 높이.
- 층의 가운데 자리: 아래층 가운데 블록의 가운데 위에 90° 돌려서, 그 블록 윗면에.
- 잰 블록이 없거나 잰 값이 설계 자리에서 너무 멀면(높이 4 mm, 방향 10°, 자리 10 mm, R1과 같다) 설계 자리다.
- 블록은 반 바퀴 돌려도 같은 모양이라 방향은 설계 방향에 가까운 쪽으로 본다 (12-08: 176.9°를 −3.1°로 못 봐 설계 자리로
  갔다).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from jenga_tower.geometry import TowerGeometry
from jenga_tower.params import JengaParams
from jenga_tower.place import place_target

FAR_Z = 0.004
FAR_YAW = math.radians(10.0)
FAR_XY = 0.010
"""잰 값으로 셈한 자리가 설계 자리에서 이만큼 넘게 멀면 설계 자리로 간다 (R1 target_for)"""


def yaw_of(T: NDArray[np.float64]) -> float:
    """블록 길이 방향(블록 x)의 셀 xy 방향 [rad]."""
    return math.atan2(float(T[1, 0]), float(T[0, 0]))


def near_turn(yaw: float, toward: float) -> float:
    """yaw를 반 바퀴 돌린 둘 가운데 toward에 가까운 쪽 [rad]."""
    return toward + (yaw - toward + math.pi / 2) % math.pi - math.pi / 2


def flat(yaw: float, xyz: NDArray[np.float64]) -> NDArray[np.float64]:
    """눕힌 블록의 자세: 길이 방향 yaw, 가운데 xyz."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = xyz
    return T


def corrected(
    aim: NDArray[np.float64], along: float, across: float, turn: float
) -> NDArray[np.float64]:
    """겨눈 자세에서 잰 어긋남(겨눈 블록의 길이 쪽·가로 쪽 [m], z 둘레 돌림 [rad])만큼 옮기고 돌린 자세: 놓은 블록의 잰
    자세 (다음 자리 셈에 쓴다)."""
    axis = aim[:2, 0] / max(float(np.linalg.norm(aim[:2, 0])), 1e-12)
    side = np.array([-axis[1], axis[0]])
    return flat(
        yaw_of(aim) + turn, np.array([*(aim[:2, 3] + axis * along + side * across), aim[2, 3]])
    )


def aim_for(
    geom: TowerGeometry,
    params: JengaParams,
    layer: int,
    index: int,
    placed: Mapping[tuple[int, int], NDArray[np.float64]],
) -> tuple[NDArray[np.float64], str]:
    """(층, 자리)에 놓을 블록의 자세와 그 셈의 풀이 (한 줄). placed는 놓은 블록의 잰 자세 (층, 자리) → 4 × 4."""
    design = place_target(geom, params, layer, index)
    design_yaw = yaw_of(design)
    t, w = params.block.thickness, params.block.width
    if index != 0:
        ref = placed.get((layer, 0))
        if ref is None:
            return design, "설계 자리 (그 층 가운데 블록을 재지 않았다)"
        yaw = near_turn(yaw_of(ref), design_yaw)
        offset = design[:2, 3] - geom.T_cell_slot(layer, 0)[:2, 3]
        turn = yaw - design_yaw
        c, s = math.cos(turn), math.sin(turn)
        offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1]])
        offset *= (w + params.stack.gap) / max(float(np.linalg.norm(offset)), 1e-9)
        xyz = np.array([*(ref[:2, 3] + offset), ref[2, 3]])
        how = f"{layer}층 가운데 블록을 잰 자세에서"
    else:
        ref = placed.get((layer - 1, 0))
        if ref is None:
            return design, "설계 자리 (아래층 가운데 블록을 재지 않았다)"
        yaw = near_turn(yaw_of(ref) + math.pi / 2, design_yaw)
        xyz = np.array([*ref[:2, 3], ref[2, 3] + t])
        how = f"{layer - 1}층 가운데 블록을 잰 자세에서"
    T = flat(yaw, xyz)
    dz = abs(float(T[2, 3] - design[2, 3]))
    dyaw = abs(near_turn(yaw - design_yaw, 0.0))
    dxy = float(np.linalg.norm(T[:2, 3] - design[:2, 3]))
    if dz > FAR_Z or dyaw > FAR_YAW or dxy > FAR_XY:
        return design, (
            f"설계 자리 (잰 값이 설계에서 너무 멀다: 높이 {dz * 1e3:.1f} mm, 방향 "
            f"{math.degrees(dyaw):.1f}°, 자리 {dxy * 1e3:.1f} mm)"
        )
    return T, f"{how} (설계에서 자리 {dxy * 1e3:.1f} mm, 방향 {math.degrees(dyaw):.1f}°)"
