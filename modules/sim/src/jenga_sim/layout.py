"""블록의 처음 자리 (0003의 9의 단계 4, jenga 0002의 1의 시뮬레이션 입구): 탑, 집는 자리, 사람 손.

시뮬레이션은 판마다 이 자리로 다시 놓는다. 쓰지 않는 블록은 사람 손에 있는 것으로 보고 팔이 닿지 않는 곳에 둔다.
"""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from jenga_sim.blocks import block_names
from jenga_tower import JengaParams, TowerGeometry, build_order, pick_spots, place_target

PARKED_Y = 1.0
"""사람 손에 있는 블록을 두는 곳: 셀 y [m]. 팔이 닿지 않는다"""
PARKED_PITCH = 0.03
PARKED_ROW = 15


def parked(params: JengaParams, n: int) -> list[NDArray[np.float64]]:
    """사람 손에 있는 블록 n개의 자리: 셀 y 1 m 둘레에 홈이 위로 오게 줄지어."""
    out = []
    for i in range(n):
        T = np.eye(4)
        row, col = divmod(i, PARKED_ROW)
        T[:3, 3] = [
            (col - (PARKED_ROW - 1) / 2) * PARKED_PITCH,
            PARKED_Y + row * (params.block.length + 0.01),
            params.block.thickness / 2,
        ]
        c, s = 0.0, 1.0  # 길이를 셀 y로
        T[:2, :2] = [[c, -s], [s, c]]
        out.append(T)
    return out


def tower_layout(
    params: JengaParams,
    layers: int | None = None,
    surfaces: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """처음 탑을 layers층까지 쌓은 자리 (쌓는 차례대로 블록 이름을 매긴다). 나머지는 사람 손.

    surfaces(블록마다 받침점 높이, `block_mjcf`)를 주면 층마다 아래층의 가장 높은 받침점만큼 올려 놓는다: 놓은 뒤
    가라앉히면 위층이 그 층에서 높은 받침점들에 얹힌다.
    """
    geom = TowerGeometry(params)
    layers = params.tower.layers if layers is None else layers
    slots = [(layer, index) for layer, index in build_order(params) if layer <= layers]
    names = block_names(params)
    poses = [place_target(geom, params, layer, index) for layer, index in slots]
    if surfaces:
        lift = {1: 0.0}
        for layer in range(2, layers + 1):
            below = [n for n, (la, _) in zip(names, slots, strict=False) if la == layer - 1]
            lift[layer] = lift[layer - 1] + max(max(surfaces.get(n, [0.0])) for n in below)
        for T, (layer, _) in zip(poses, slots, strict=True):
            T[2, 3] += lift[layer]
    poses += parked(params, len(names) - len(poses))
    return dict(zip(names, poses, strict=True))


def pick_layout(params: JengaParams) -> dict[str, NDArray[np.float64]]:
    """처음 쌓기의 시작: 집는 자리에 홈이 위로 오게 나란히 (`pick_spots`), 나머지는 사람 손."""
    names = block_names(params)
    poses = pick_spots(params)[: len(names)]
    poses += parked(params, len(names) - len(poses))
    return dict(zip(names, poses, strict=True))
