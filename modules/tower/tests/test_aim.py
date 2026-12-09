"""놓을 자리 (aim.aim_for, 12-08 R1 도구의 target_for): 잰 블록 자세에서 셈하고, 없거나 설계에서 너무 멀면 설계 자리다."""

import math
from pathlib import Path

import numpy as np
import pytest

from jenga_tower import TowerGeometry, aim_for, corrected, load_params, place_target
from jenga_tower.aim import flat, yaw_of

P = load_params(Path(__file__).resolve().parents[3] / "params" / "jenga.toml")
GEOM = TowerGeometry(P)


def test_without_measured_blocks_the_design_slot() -> None:
    T, how = aim_for(GEOM, P, 1, 1, {})
    assert T == pytest.approx(place_target(GEOM, P, 1, 1)) and "설계 자리" in how


def test_a_side_slot_follows_the_measured_centre_of_its_layer() -> None:
    """1층 가운데가 1.9 mm 옮겨지고 3.1° 돌아 놓였다 (12-08): 옆 자리는 같은 방향으로, 그 가운데에서 폭 + 틈만큼."""
    design = place_target(GEOM, P, 1, 0)
    centre = flat(yaw_of(design) + math.radians(3.1), design[:3, 3] + [0.0019, 0.0, 0.0])
    T, how = aim_for(GEOM, P, 1, 1, {(1, 0): centre})
    assert yaw_of(T) == pytest.approx(yaw_of(centre)) and "가운데" in how
    gap = T[:2, 3] - centre[:2, 3]
    assert np.linalg.norm(gap) == pytest.approx(P.block.width + P.stack.gap)
    assert float(gap @ centre[:2, 0]) == pytest.approx(0.0, abs=1e-9), "길이 방향으로는 그대로다"
    assert T[2, 3] == pytest.approx(centre[2, 3])


def test_a_centre_slot_crosses_the_measured_centre_below() -> None:
    below = place_target(GEOM, P, 1, 0)
    below = flat(yaw_of(below) - math.radians(2.0), below[:3, 3] + [0.0, 0.001, 0.0005])
    T, _ = aim_for(GEOM, P, 2, 0, {(1, 0): below})
    assert T[:2, 3] == pytest.approx(below[:2, 3])
    assert T[2, 3] == pytest.approx(below[2, 3] + P.block.thickness)
    turn = (math.degrees(yaw_of(T) - yaw_of(below)) % 180.0) - 90.0
    assert turn == pytest.approx(0.0, abs=1e-9), "아래층과 직각이다"


def test_a_measurement_far_from_the_design_is_not_followed() -> None:
    design = place_target(GEOM, P, 1, 0)
    off = flat(yaw_of(design), design[:3, 3] + [0.0, 0.015, 0.0])  # 15 mm (한계 10 mm)
    T, how = aim_for(GEOM, P, 1, 1, {(1, 0): off})
    assert T == pytest.approx(place_target(GEOM, P, 1, 1)) and "너무 멀다" in how


def test_a_block_turned_half_way_is_the_same_direction() -> None:
    """블록은 반 바퀴 돌려도 같다: 176.9°로 잰 가운데 블록은 −3.1°다 (12-08에 이것을 못 봐 설계 자리로 갔다)."""
    design = place_target(GEOM, P, 1, 0)
    centre = flat(yaw_of(design) + math.radians(176.9), design[:3, 3])
    T, how = aim_for(GEOM, P, 1, -1, {(1, 0): centre})
    assert not how.startswith("설계 자리")
    assert math.degrees(yaw_of(T) - yaw_of(design)) == pytest.approx(-3.1, abs=1e-6)


def test_a_measured_offset_moves_the_aim_in_its_own_axes() -> None:
    aim = place_target(GEOM, P, 2, 1)
    T = corrected(aim, 0.0006, -0.0008, math.radians(0.5))
    d = T[:2, 3] - aim[:2, 3]
    axis = aim[:2, 0]
    assert float(d @ axis) == pytest.approx(0.0006)
    assert float(d @ np.array([-axis[1], axis[0]])) == pytest.approx(-0.0008)
    assert math.degrees(yaw_of(T) - yaw_of(aim)) == pytest.approx(0.5)
