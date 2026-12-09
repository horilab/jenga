"""장면에 넣는 탑과 집는 자리 (0003의 3).

- 쌓는 동안 탑 맨 위를 본 뒤에는 탑 묶음을 통째로 바꾼다: 맨 위층 아래는 놓은 자리 그대로, 맨 위층과 흩어진 블록은 본
  자세로.
- 판 중에는 다시 보기의 탑 상태로 바꾼다: 자리의 블록(민 블록은 민 자리), 탑 위 블록, 탑에서 떨어진 블록이 다 본 자세다.
- 사람이 손댄 뒤(잠금이 풀린 뒤, 멈춤 뒤) 다시 보기 전까지는 탑 묶음을 넉넉한 덩어리로 덮는다: 탑 둘레에 여유를 두고
  맨 위에 블록을 세운 높이를 더한 상자다. 사람이 세워 놓은 블록이 옛 장면에 없어서다.
"""

import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose
from horilab_robot import Box, SceneSet
from jenga_msgs import Block, TowerState
from jenga_skills.names import (
    PICK_AREA,
    TOWER,
    fallen_name,
    pick_name,
    slot_name,
    top_name,
)
from jenga_tower import INDICES, JengaParams, TopLayer, TowerGeometry, place_target

MM = 1e-3


def block_box(T_block: NDArray[np.float64], params: JengaParams) -> Box:
    """블록 하나의 상자."""
    b = params.block
    return Box(
        pose=Pose.from_matrix(T_block), size_mm=[b.length / MM, b.width / MM, b.thickness / MM]
    )


def tower_scene(geom: TowerGeometry, params: JengaParams, top: TopLayer) -> SceneSet:
    """탑 맨 위를 본 뒤의 탑 묶음."""
    boxes: dict[str, Box] = {}
    for layer in range(1, top.layer):
        for index in INDICES:
            boxes[slot_name(layer, index)] = block_box(
                place_target(geom, params, layer, index), params
            )
    for index, fit in top.fits.items():
        boxes[slot_name(top.layer, index)] = block_box(fit.block.pose.to_matrix(), params)
    for i, block in enumerate(top.loose):
        boxes[f"{TOWER}/흩어진/{i}"] = block_box(block.pose.to_matrix(), params)
    return SceneSet(group=TOWER, boxes=boxes)


def game_scene(state: TowerState, params: JengaParams) -> SceneSet:
    """판 중의 탑 묶음: 다시 보기의 탑 상태 그대로."""
    boxes: dict[str, Box] = {}
    for block in state.slots:
        assert block.slot is not None
        boxes[slot_name(*block.slot.key())] = block_box(block.pose.to_matrix(), params)
    for n, block in enumerate(state.top):
        boxes[top_name(n)] = block_box(block.pose.to_matrix(), params)
    for n, block in enumerate(state.off_tower):
        boxes[fallen_name(n)] = block_box(block.pose.to_matrix(), params)
    return SceneSet(group=TOWER, boxes=boxes)


def stale_tower(geom: TowerGeometry, params: JengaParams, layers: int) -> SceneSet:
    """사람이 손댄 뒤 다시 보기 전까지의 탑 묶음: layers층 탑을 덮는 덩어리."""
    b, s, c = params.block, params.stack, params.scene
    side = max(b.length, 3 * b.width + 2 * s.gap) + 2 * c.stale_margin
    height = max(layers, 0) * b.thickness + c.stale_above
    T = np.eye(4)
    yaw = params.tower.yaw
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:3, 3] = geom.center + np.array([0.0, 0.0, height / 2])
    box = Box(pose=Pose.from_matrix(T), size_mm=[side / MM, side / MM, height / MM])
    return SceneSet(group=TOWER, boxes={f"{TOWER}/덩어리": box})


def pick_area_scene(blocks: Mapping[int, Block], params: JengaParams) -> SceneSet:
    """집는 자리를 본 뒤의 집는 자리 묶음 (장면 블록 번호 → 블록). 이름은 장면 블록 번호다: 한 판에서 다시 쓰지 않아,
    놓은 블록이 다음 탑 보기 전까지 탑 묶음에 그 이름으로 남아도 로봇 모듈의 장면에서 겹치지 않는다 (2026-12-09
    시뮬레이션 판: 본 차례로 이름을 매기자 겹쳐 받지 않았다)."""
    return SceneSet(
        group=PICK_AREA,
        boxes={pick_name(i): block_box(b.pose.to_matrix(), params) for i, b in blocks.items()},
    )
