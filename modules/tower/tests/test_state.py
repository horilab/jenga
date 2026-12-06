"""다시 보기의 탑 상태 (0003의 2, 4): 자리에 맞추기, 나온 길이, 같은 블록 모으기, 탑 위와 떨어진 블록, 탑 높이."""

from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Block
from jenga_tower import (
    TowerGeometry,
    height_layers,
    load_params,
    slot_fit,
    spot_block,
    tower_state,
)

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
TURN = np.diag([-1.0, -1.0, 1.0, 1.0])


def block(T: np.ndarray, confidence: float = 1.0) -> Block:
    return Block(pose=Pose.from_matrix(T), confidence=confidence)


def test_a_pushed_block_fits_its_slot_with_the_length_it_sticks_out() -> None:
    T = GEOM.T_cell_slot(5, 1, protrusion=-0.020) @ TURN  # - 쪽으로 20 mm 나왔고, 180° 돌려 봤다
    fit = slot_fit(GEOM, P, block(T))
    assert fit is not None
    layer, index, along, fixed = fit
    assert (layer, index) == (5, 1) and along == pytest.approx(-0.020)
    assert fixed.protrusion_mm == pytest.approx(-20.0)
    assert fixed.pose.to_matrix()[:3, 0] @ GEOM.axis(5) == pytest.approx(1.0), "x를 + 쪽으로 고친다"


def test_a_block_out_past_the_push_depth_is_not_in_its_slot() -> None:
    out = P.block.length / 2 + P.push.depth + 0.002
    assert slot_fit(GEOM, P, block(GEOM.T_cell_slot(5, 0, protrusion=out))) is None


def test_blocks_seen_twice_are_gathered_and_sorted_into_top_and_off() -> None:
    slot = GEOM.T_cell_slot(7, 0)
    top = spot_block(GEOM, 14, 0, 1, P.top.overhang)
    top[2, 3] = GEOM.layer_top(13) + P.block.thickness / 2
    desk = np.eye(4)
    desk[:3, 3] = GEOM.center + np.array([0.11, 0.0, P.block.thickness / 2])
    shifted = top.copy()
    shifted[0, 3] += 0.001
    seen = [block(slot, 0.5), block(slot @ TURN, 0.9), block(top, 0.6), block(shifted, 0.8)]
    state = tower_state(GEOM, P, [*seen, block(desk)], t_ms=42)
    assert state.t_ms == 42
    assert len(state.slots) == 1 and state.slots[0].confidence == 0.9
    assert len(state.top) == 1 and state.top[0].confidence == 0.8
    assert len(state.off_tower) == 1 and state.off_tower[0].slot is None


def test_the_height_counts_what_stands_on_top() -> None:
    built = GEOM.built_state()
    assert height_layers(GEOM, P, built) == 13
    lying = spot_block(GEOM, 14, 0, 1, 0.0)
    lying[2, 3] = GEOM.layer_top(13) + P.block.thickness / 2
    assert height_layers(GEOM, P, built.model_copy(update={"top": [block(lying)]})) == 14
    upright = np.eye(4)
    upright[:3, :3] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    upright[:3, 3] = GEOM.center + np.array([0.0, 0.0, GEOM.layer_top(13) + P.block.length / 2])
    standing = built.model_copy(update={"top": [block(upright)]})
    assert height_layers(GEOM, P, standing) == 18  # 234 + 75 = 309 mm
