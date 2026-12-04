"""홈 잡기 자세: 도구 축이 블록 윗면을 내려보고, 끝점이 윗면에서 4.5 mm 아래, 손가락이 블록 길이 방향으로 벌어진다."""

import math
from pathlib import Path

import numpy as np
import pytest

from jenga_tower import T_block_tool, TowerGeometry, groove_grasp, load_params, moved

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)


def test_grasp_on_a_desk_block_matches_the_design_pick_pose() -> None:
    T = groove_grasp(GEOM.T_cell_slot(1, 0), P.grip, P.block.thickness)
    # horibot studies/jenga.py의 pick_pose: 끝점 높이 = 블록 두께 18 − 4.5 = 13.5 mm
    assert T[:3, 3] == pytest.approx([0.170, 0.180, 0.0135])
    assert T[:3, 2] == pytest.approx([0.0, 0.0, -1.0])  # 도구 축이 아래
    assert T[:3, 0] == pytest.approx(GEOM.axis(1))  # 손가락이 블록 길이 방향으로 벌어진다


@pytest.mark.parametrize("flip", [False, True])
def test_tool_frames_are_proper_rotations(flip: bool) -> None:
    R = T_block_tool(P.grip, P.block.thickness, flip=flip)[:3, :3]
    assert R @ R.T == pytest.approx(np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert R[:, 2] == pytest.approx([0.0, 0.0, -1.0])
    assert R[:, 0] == pytest.approx([-1.0 if flip else 1.0, 0.0, 0.0])


def test_fingers_open_toward_the_wanted_side() -> None:
    T_block = GEOM.T_cell_slot(1, 0)
    toward = np.array([-1.0, 0.1, 0.0])
    T = groove_grasp(T_block, P.grip, P.block.thickness, toward)
    assert T[:3, 0] == pytest.approx([-1.0, 0.0, 0.0])
    assert T[:3, 3] == pytest.approx(groove_grasp(T_block, P.grip, P.block.thickness)[:3, 3])


def test_a_tilted_block_tilts_the_tool() -> None:
    a = math.radians(15.0)
    tilt = np.eye(4)
    tilt[:3, :3] = [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    T_block = GEOM.T_cell_slot(1, 0) @ tilt
    T = groove_grasp(T_block, P.grip, P.block.thickness)
    assert T[:3, 2] == pytest.approx(-T_block[:3, 2])


def test_moved_keeps_the_orientation() -> None:
    T = groove_grasp(GEOM.T_cell_slot(1, 0), P.grip, P.block.thickness)
    U = moved(T, np.array([0.0, 0.0, 0.03]))
    assert U[:3, :3] == pytest.approx(T[:3, :3])
    assert U[2, 3] == pytest.approx(T[2, 3] + 0.03)
