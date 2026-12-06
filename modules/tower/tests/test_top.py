"""탑 위에 놓을 자리 고르기 (0004의 4, 0003의 3): 받치는 곳 안의 무게 중심, 위가 빈 기둥, 낮은 층부터."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Block, TowerState
from jenga_tower import TopSpot, TowerGeometry, load_params, spot_block, top_spots

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
BUILT = GEOM.built_state()


def spots(
    state: TowerState,
    overhang: float = P.top.overhang,
    allowed: Callable[[int, int, int], bool] | None = None,
) -> list[TopSpot]:
    return list(top_spots(GEOM, P, state, overhang=overhang, allowed=allowed))


def key(spot: TopSpot) -> tuple[int, int, int]:
    return spot.layer, spot.index, spot.sign


def with_top(*poses: np.ndarray) -> TowerState:
    return BUILT.model_copy(update={"top": [Block(pose=Pose.from_matrix(T)) for T in poses]})


def test_the_first_spot_is_the_design_spot() -> None:
    first = spots(BUILT)[0]
    assert key(first) == (14, 0, 1)
    assert first.margin == pytest.approx(2.5e-3)  # 문 끝이 35 mm 나와 받치는 길이가 40 mm다
    assert first.T_block[2, 3] == pytest.approx(GEOM.layer_top(13) + P.block.thickness / 2)
    assert first.T_block[:3, 0] @ GEOM.axis(14) == pytest.approx(1.0)  # x가 문 끝 쪽


def test_the_robot_takes_only_spots_with_a_place_pose() -> None:
    only_minus = spots(BUILT, allowed=lambda layer, index, sign: sign < 0)
    assert only_minus and all(s.sign < 0 for s in only_minus)
    assert key(only_minus[0]) == (14, 0, -1)


def test_without_overhang_the_centre_of_mass_sits_deeper() -> None:
    first = spots(BUILT, overhang=0.0)[0]
    assert key(first) == (14, 0, 1)
    assert first.margin == pytest.approx(P.block.width / 2)


def test_a_taken_spot_and_the_spots_under_a_block_are_not_given() -> None:
    placed = spots(BUILT)[0].T_block
    after = spots(with_top(placed))
    assert key(after[0]) == (14, -1, 1)
    assert (14, 0, 1) not in map(key, after) and (14, 0, -1) not in map(key, after)

    # 사람이 14층 양옆에 놓고 그 위 15층 가운데에 걸쳐 놓았다: 14층 가운데는 비었지만 위가 막혔다
    sides = [spot_block(GEOM, 14, i, 1, 0.0) for i in (-1, 1)]
    for T in sides:
        T[2, 3] = GEOM.layer_top(13) + P.block.thickness / 2
    bridge = spot_block(GEOM, 15, 0, 1, 0.0)
    bridge[2, 3] = GEOM.layer_top(14) + P.block.thickness / 2
    covered = spots(with_top(*sides, bridge))
    assert covered and all(s.layer >= 15 for s in covered)
    assert all(s.margin >= P.top.margin for s in covered)


def test_an_upright_block_blocks_only_the_spots_it_touches() -> None:
    T = np.eye(4)
    T[:3, :3] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]  # 끝으로 세웠다
    T[:3, 3] = GEOM.slot_center(14, 1)
    T[2, 3] = GEOM.layer_top(13) + P.block.length / 2
    near = spots(with_top(T))
    assert key(near[0]) == (14, 0, 1)
    assert not [s for s in near if (s.layer, s.index) == (14, 1)]
