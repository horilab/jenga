"""처음 쌓기의 놓을 자리와 본 블록 맞추기 (0003의 2, 3).

- 놓을 자리: 양옆 자리(-1, +1)는 자리 가운데에서 틈만큼 바깥으로 띄운다. 층 안의 차례(가운데 먼저)대로 놓으면 어느
  블록도 두 블록 사이로 내려놓지 않고, 틈이 한 층을 보지 않고 놓는 동안의 오차를 받아 준다. 쌓은 뒤 사람이 탑을
  반듯하게 모은다 (0001, 0004의 1).
- 다가가기: 위에서 놓는 자리는 lift만큼 위에서, 옆으로 들어오는 자리는 가운데 자리 쪽으로 side만큼 옆, side_lift만큼
  위에서 다가간다 (horibot의 studies/jenga.py의 stack_ok). 그다음 닿을 때까지 내려간다.
- 맞추기: 윗면이 위로 눕혀 놓인 블록을 높이로 층에, 가로 자리로 -1·0·1에 맞춘다. 맞지 않는 블록은 흩어진 블록이다.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from jenga_msgs import Block
from jenga_tower.geometry import INDICES, TowerGeometry, Z
from jenga_tower.params import JengaParams

FLAT_COS = math.cos(math.radians(10.0))
"""블록 z가 위에서 이 각 안이면 눕혀 놓인 것으로 본다."""
FIT_YAW = math.radians(20.0)
"""자리에 맞추는 돌아간 각의 한계. 더 돌아간 블록은 흩어진 블록이다."""


@dataclass(frozen=True)
class SlotFit:
    """자리에 맞춘 블록."""

    layer: int
    index: int
    block: Block
    offset: NDArray[np.float64]
    """놓으려던 자리(틈 포함)에서 벗어난 것 [m] (셀 좌표)"""
    yaw: float
    """길이 방향이 층의 길이 방향과 어긋난 각 [rad] (−π/2 ~ π/2, 블록은 180° 돌려도 같다)"""


@dataclass(frozen=True)
class TopLayer:
    """탑 맨 위를 본 것."""

    layer: int
    """맨 위층. 탑이 없으면 0이다"""
    fits: dict[int, SlotFit]
    """맨 위층의 자리 → 블록"""
    loose: list[Block]
    """자리에 맞지 않는 블록: 탑 둘레에 흩어진 것, 비뚤게 얹힌 것, 한 자리에 둘째로 맞은 것"""


def is_side(params: JengaParams, layer: int, index: int) -> bool:
    """옆으로 들어와 놓는 자리다."""
    return (layer, index) in params.build.side_approach


def place_target(
    geom: TowerGeometry, params: JengaParams, layer: int, index: int
) -> NDArray[np.float64]:
    """놓을 블록의 자세: 자리의 블록 좌표계에서 양옆 자리를 틈만큼 바깥으로 옮긴 것."""
    T = geom.T_cell_slot(layer, index)
    T[:3, 3] += geom.across(layer) * params.stack.gap * index
    return T


def approach_offsets(
    geom: TowerGeometry, params: JengaParams, layer: int, index: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """놓는 자리에서 (닿을 때까지 내려가기 시작하는 곳, 다가가기 시작하는 곳)까지의 셀 좌표 [m]."""
    s = params.stack
    if is_side(params, layer, index):
        above = Z * s.side_lift
        return above, above - geom.across(layer) * index * s.side
    above = Z * s.lift
    return above, above


def fit_block(geom: TowerGeometry, params: JengaParams, block: Block) -> SlotFit | None:
    """본 블록을 처음 쌓은 탑의 자리에 맞춘다. 맞는 자리가 없으면 None이다."""
    T = block.pose.to_matrix()
    if T[2, 2] < FLAT_COS:
        return None
    c = T[:3, 3]
    size = params.block
    layer = round(float(c[2]) / size.thickness + 0.5)
    if layer < 1:
        return None
    axis, across = geom.axis(layer), geom.across(layer)
    index = round(float((c - geom.center) @ across) / size.width)
    if index not in INDICES:
        return None
    d = c - geom.slot_center(layer, index)
    if (
        abs(float(d @ axis)) > size.length / 4
        or abs(float(d @ across)) > size.width / 2
        or abs(float(d[2])) > size.thickness / 4
    ):
        return None
    x = T[:3, 0]
    yaw = math.atan2(float(np.cross(axis, x)[2]), float(axis @ x))
    if yaw > math.pi / 2:
        yaw -= math.pi
    elif yaw <= -math.pi / 2:
        yaw += math.pi
    if abs(yaw) > FIT_YAW:
        return None
    target = place_target(geom, params, layer, index)[:3, 3]
    return SlotFit(layer=layer, index=index, block=block, offset=c - target, yaw=yaw)


def top_layer(geom: TowerGeometry, params: JengaParams, blocks: list[Block]) -> TopLayer:
    """탑 맨 위를 본 블록에서 맨 위층과 그 층의 블록, 흩어진 블록을 가른다. 맨 위층보다 아래층에 맞은 블록(윗층 사이로
    보이는 것)은 쓰지 않는다."""
    fits: list[SlotFit] = []
    loose: list[Block] = []
    for block in blocks:
        fit = fit_block(geom, params, block)
        if fit is None:
            loose.append(block)
        else:
            fits.append(fit)
    layer = max((f.layer for f in fits), default=0)
    top: dict[int, SlotFit] = {}
    for fit in fits:
        if fit.layer != layer:
            continue
        if fit.index in top:
            loose.append(fit.block)
        else:
            top[fit.index] = fit
    return TopLayer(layer=layer, fits=top, loose=loose)


def misplaced(params: JengaParams, fit: SlotFit) -> bool:
    """놓으려던 자리에서 허용 폭을 넘게 어긋났다."""
    s = params.stack
    return float(np.linalg.norm(fit.offset)) > s.tolerance or abs(fit.yaw) > s.tolerance_yaw


def next_slots(order: list[tuple[int, int]], top: TopLayer, layers: int) -> list[tuple[int, int]]:
    """다음에 놓을 자리 (쌓는 차례대로): 맨 위층이 덜 찼으면 그 층의 빈자리, 다 찼으면 다음 층. 다 쌓았으면 빈 목록이다."""
    layer = top.layer if top.layer and len(top.fits) < len(INDICES) else top.layer + 1
    if layer > layers:
        return []
    filled = set(top.fits) if layer == top.layer else set()
    return [(k, i) for k, i in order if k == layer and i not in filled]


def side_blocked(params: JengaParams, top: TopLayer) -> list[tuple[int, int]]:
    """맨 위층에서 옆으로 들어와 놓아야 하는데 가운데 블록이 먼저 놓여 들어올 길이 막힌 빈자리."""
    if 0 not in top.fits:
        return []
    return [(top.layer, i) for i in (-1, 1) if i not in top.fits and is_side(params, top.layer, i)]
