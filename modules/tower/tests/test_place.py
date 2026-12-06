"""놓을 자리, 다가가기, 본 블록 맞추기, 다음에 놓을 자리."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Block
from jenga_tower import (
    TowerGeometry,
    approach_offsets,
    build_order,
    fit_block,
    load_params,
    misplaced,
    next_slots,
    place_target,
    side_blocked,
    top_layer,
)

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
ORDER = build_order(P)
# 옆으로 들어와 놓는 자리가 있는 탑 (15층 탑의 15층 왼쪽 끝처럼). 13층 탑에는 없다
SIDE = replace(P, build=replace(P.build, side_approach=frozenset({(13, 1)})))


def block(T: np.ndarray) -> Block:
    return Block(pose=Pose.from_matrix(T))


def target(layer: int, index: int) -> Block:
    return block(place_target(GEOM, P, layer, index))


def turned(T: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T @ R


def test_side_slots_are_placed_a_gap_outward() -> None:
    assert place_target(GEOM, P, 1, 1)[:3, 3] == pytest.approx([0.170, 0.206, 0.009])
    assert place_target(GEOM, P, 1, 0)[:3, 3] == pytest.approx([0.170, 0.180, 0.009])
    assert place_target(GEOM, P, 2, 1)[:3, 3] == pytest.approx([0.144, 0.180, 0.027])


def test_approach_from_above_or_from_the_centre_side() -> None:
    above, start = approach_offsets(GEOM, P, 5, 0)
    assert above == pytest.approx([0.0, 0.0, 0.012])
    assert start == pytest.approx(above)
    assert approach_offsets(GEOM, P, 13, 1)[1] == pytest.approx(above), "13층 탑은 모두 위에서"
    above, start = approach_offsets(GEOM, SIDE, 13, 1)  # 옆 자리: 가운데 쪽 30 mm, 위 3 mm
    assert above == pytest.approx([0.0, 0.0, 0.003])
    assert start == pytest.approx([0.0, -0.030, 0.003])


def test_placed_blocks_fit_their_slot_without_offset() -> None:
    for layer, index in GEOM.slots():
        fit = fit_block(GEOM, P, target(layer, index))
        assert fit is not None and (fit.layer, fit.index) == (layer, index)
        assert fit.offset == pytest.approx(np.zeros(3), abs=1e-12)
        assert not misplaced(P, fit)


def test_a_block_turned_half_way_round_is_the_same() -> None:
    fit = fit_block(GEOM, P, block(turned(place_target(GEOM, P, 3, -1), 180.0)))
    assert fit is not None and fit.yaw == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("shift_mm", "turn_deg", "bad"),
    [((3.0, 0.0, 0.0), 0.0, False), ((5.0, 0.0, 0.0), 0.0, True), ((0.0, 0.0, 0.0), 7.0, True)],
)
def test_misplaced_beyond_the_tolerance(
    shift_mm: tuple[float, float, float], turn_deg: float, bad: bool
) -> None:
    T = turned(place_target(GEOM, P, 4, 0), turn_deg)
    T[:3, 3] += np.array(shift_mm) * 1e-3
    fit = fit_block(GEOM, P, block(T))
    assert fit is not None and misplaced(P, fit) is bad


def test_blocks_that_fit_no_slot() -> None:
    lying_on_desk = GEOM.T_cell_slot(1, 0)
    lying_on_desk[:3, 3] += [0.0, -0.110, 0.0]
    on_edge = GEOM.T_cell_slot(3, 0)
    on_edge[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    crossways = turned(GEOM.T_cell_slot(3, 0), 45.0)
    for T in (lying_on_desk, on_edge, crossways):
        assert fit_block(GEOM, P, block(T)) is None


def test_top_layer_uses_the_highest_fitted_layer() -> None:
    seen = [target(2, i) for i in (-1, 0, 1)] + [target(3, 0)]
    desk = GEOM.T_cell_slot(1, 0)
    desk[:3, 3] += [0.0, -0.110, 0.0]
    top = top_layer(GEOM, P, [*seen, block(desk), target(3, 0)])
    assert top.layer == 3
    assert set(top.fits) == {0}
    assert len(top.loose) == 2  # 책상의 블록과 한 자리에 둘째로 맞은 블록
    assert top_layer(GEOM, P, []).layer == 0


def test_next_slots_fill_the_top_layer_then_go_up() -> None:
    empty = top_layer(GEOM, P, [])
    assert next_slots(ORDER, empty, 13) == [(1, 0), (1, -1), (1, 1)]
    part = top_layer(GEOM, P, [target(3, 0)])
    assert next_slots(ORDER, part, 13) == [(3, -1), (3, 1)]
    full12 = top_layer(GEOM, P, [target(12, i) for i in (-1, 0, 1)])
    assert next_slots(ORDER, full12, 13) == [(13, 0), (13, -1), (13, 1)]
    assert next_slots(build_order(SIDE), full12, 13) == [(13, 1), (13, 0), (13, -1)]
    full13 = top_layer(GEOM, P, [target(13, i) for i in (-1, 0, 1)])
    assert next_slots(ORDER, full13, 13) == []


def test_a_side_slot_is_blocked_once_the_centre_is_down() -> None:
    assert side_blocked(SIDE, top_layer(GEOM, SIDE, [target(13, 0)])) == [(13, 1)]
    assert side_blocked(SIDE, top_layer(GEOM, SIDE, [target(13, 1), target(13, 0)])) == []
    assert side_blocked(SIDE, top_layer(GEOM, SIDE, [target(5, 0)])) == []
    assert side_blocked(P, top_layer(GEOM, P, [target(13, 0)])) == [], "13층 탑에는 옆 자리가 없다"
