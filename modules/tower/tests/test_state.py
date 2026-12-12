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
    moved,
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


def test_blocks_that_could_not_rest_there_are_dropped() -> None:
    """2026-12-12 실물 판 1: 맨 위층 보기가 탑 가운데에서 (-121, -78) mm, 꼭대기 0.1 mm 위의 허공(위팔)을 비뚤게 누운
    블록으로 냈다. 탑 위 블록은 맨 위층 발자국 위에 있어야 하고, 탑 밖 블록은 책상에 놓였거나 탑에 걸쳐 있어야 한다."""
    top = GEOM.layer_top(P.tower.layers)
    arm = np.eye(4)
    arm[:3, :3] = Pose(xyz_mm=[0, 0, 0], quat_xyzw=[0.5958, 0.2177, 0.6816, 0.3647]).to_matrix()[
        :3, :3
    ]
    arm[:3, 3] = GEOM.center + np.array([-0.121, -0.078, top + 0.0001])
    floating = np.eye(4)
    floating[:3, 3] = GEOM.center + np.array([0.20, 0.0, 0.12])
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    twist = np.eye(4)
    twist[:2, :2] = [[c, -s], [s, c]]
    sticking = GEOM.T_cell_slot(5, 0) @ twist  # 30° 비틀려 자리에 맞지 않지만 탑에 걸쳐 있다
    on_top = spot_block(GEOM, P.tower.layers + 1, 0, 1, P.top.overhang)
    on_top[2, 3] = top + P.block.thickness / 2
    state = tower_state(
        GEOM, P, [block(arm, 1e-13), block(floating), block(sticking), block(on_top)], t_ms=1
    )
    assert len(state.top) == 1, "발자국 위의 블록만 탑 위에 남는다"
    assert state.top[0].pose.xyz_mm[2] == pytest.approx((top + P.block.thickness / 2) * 1e3)
    assert len(state.off_tower) == 1, "허공에 뜬 블록은 버리고, 탑에 걸친 비틀린 블록은 남긴다"
    assert state.off_tower[0].pose.xyz_mm[2] == pytest.approx(sticking[2, 3] * 1e3)


def test_a_box_overlapping_a_slot_block_is_a_phantom() -> None:
    """2026-12-12 실물 판 2: 10층 +1 자리 블록과 7.4 mm 떨어진 같은 방향 상자가 높이 맞춤(4.5 mm)에서 빠져 탑 밖 블록으로
    들어가 미는 길을 막았다. 자리 블록과 같은 곳을 차지하는 상자는 버린다. 가운데가 두께 넘게 떨어진 블록은 남는다."""
    slot = GEOM.T_cell_slot(10, 1)
    phantom = slot.copy()
    phantom[2, 3] += 0.0074
    beside = GEOM.T_cell_slot(5, 0).copy()
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    beside[:2, :2] = beside[:2, :2] @ np.array([[c, -s], [s, c]])
    state = tower_state(GEOM, P, [block(slot), block(phantom, 0.4), block(beside)], t_ms=1)
    assert [b.slot.key() for b in state.slots if b.slot is not None] == [(10, 1)]
    assert len(state.off_tower) == 1, "겹친 헛것은 버리고, 자리 블록과 떨어진 비틀린 블록은 남긴다"
    assert state.off_tower[0].pose.xyz_mm[2] == pytest.approx(beside[2, 3] * 1e3)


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


def test_blocks_not_seen_this_time_are_unknown_and_kept_where_believed() -> None:
    """실물 먼 보기는 탑의 블록을 다 보지 못한다 (12-12 탑 재기 8곳에서 39개 가운데 22개). 못 본 자리는 빠진 것이 아니라
    모르는 자리이고, 믿는 상태는 그 자리에 믿던 블록을 그대로 둔다. 본 자리는 본 블록으로 고친다."""
    from jenga_tower import believe, observe

    believed = GEOM.built_state()
    shown = [b for b in believed.slots if b.slot is not None and b.slot.layer >= 8]
    pushed = shown[0].model_copy(
        update={"pose": Pose.from_matrix(moved(shown[0].pose.to_matrix(), GEOM.axis(8) * 0.01))}
    )
    seen = tower_state(GEOM, P, [pushed, *shown[1:]], 5)
    observed = observe(believed, seen)
    assert {s.key() for s in observed.unseen} == {
        b.slot.key() for b in believed.slots if b.slot is not None and b.slot.layer < 8
    }
    merged = believe(believed, observed)
    assert merged.slot_keys() == believed.slot_keys() and not merged.unseen
    # 앞 보기에서 보던 자리가 안 보이면 모르는 자리로 달지 않는다 (빠진 것일 수 있다). 믿는 상태에서는 빠졌다고 본 것만 뺀다
    again = observe(merged, tower_state(GEOM, P, shown[1:], 6), expected=seen.slot_keys())
    assert {s.key() for s in again.unseen} == {s.key() for s in observed.unseen}
    gone = (8, -1)
    assert believe(merged, again).slot_keys() == believed.slot_keys(), "판단 없이는 빼지 않는다"
    assert believe(merged, again, frozenset({gone})).slot_keys() == believed.slot_keys() - {gone}
    key = (8, shown[0].slot.index) if shown[0].slot is not None else None
    first = next(b for b in merged.slots if b.slot is not None and b.slot.key() == key)
    assert first.protrusion_mm == pytest.approx(10.0), "본 자리는 본 블록으로 고친다"


def test_a_moved_tower_carries_its_believed_blocks() -> None:
    from jenga_tower import carried, carry_state
    from jenga_tower.params import TowerPlace

    believed = GEOM.built_state()
    there = TowerPlace(
        center=(P.tower.center[0] + 0.01, P.tower.center[1]), yaw=P.tower.yaw, layers=P.tower.layers
    )
    D = carried(P.tower, there)
    out = carry_state(believed, D)
    shift = np.array(out.slots[0].pose.xyz_mm) - np.array(believed.slots[0].pose.xyz_mm)
    assert shift == pytest.approx([10.0, 0.0, 0.0], abs=1e-6)
