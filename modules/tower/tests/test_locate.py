"""탑 찾기 (2026-12-12): 사람이 아무 데나 쌓은 탑을 본 블록으로 찾는다."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Block
from jenga_tower import TowerGeometry, load_params
from jenga_tower.locate import locate_tower
from jenga_tower.params import TowerPlace

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
TURN = np.diag([-1.0, -1.0, 1.0, 1.0])


def tower_blocks(
    place: TowerPlace, rng: np.random.Generator, noise_mm: float = 1.0, skip: float = 0.3
) -> list[Block]:
    """그 자리에 쌓은 탑에서 보인 블록 (몇은 빠지고, 몇은 180° 돌려 보이고, 몇은 밀려 나왔다)."""
    geom = TowerGeometry(replace(P, tower=place))
    out = []
    for layer, index in geom.slots():
        if rng.random() < skip:
            continue
        protrusion = float(rng.choice([0.0, 0.0, 0.0, 0.012, -0.020]))
        T = geom.T_cell_slot(layer, index, protrusion=protrusion)
        if rng.random() < 0.5:
            T = T @ TURN
        T[:3, 3] += rng.normal(0.0, noise_mm * 1e-3, 3) * np.array([1.0, 1.0, 0.5])
        out.append(Block(pose=Pose.from_matrix(T), confidence=0.8))
    return out


@pytest.mark.parametrize(
    ("x", "y", "yaw_deg"), [(0.17605, 0.1646, 2.905), (0.150, 0.210, -12.0), (0.170, 0.180, 0.0)]
)
def test_it_finds_a_tower_built_anywhere(x: float, y: float, yaw_deg: float) -> None:
    """설계 자리(170, 180, 0°)가 아닌 곳에 쌓은 탑도 1 mm 잡음의 블록으로 1 mm, 0.5° 안에 찾는다 (12-12 실물 탑:
    176.05, 164.6, 2.905°를 손으로 넣었다)."""
    rng = np.random.default_rng(7)
    truth = TowerPlace(center=(x, y), yaw=math.radians(yaw_deg), layers=13)
    found = locate_tower(P, tower_blocks(truth, rng))
    assert found is not None
    assert np.hypot(found.place.center[0] - x, found.place.center[1] - y) < 0.001
    assert abs(math.degrees(found.place.yaw) - yaw_deg) < 0.5
    assert found.odd > 0 and found.even > 0 and found.rms_mm < 2.0


def test_blocks_off_the_tower_do_not_move_it() -> None:
    """탑 위에 놓인 블록과 책상에 떨어진 블록은 자리에 짝지어지지 않아 빠진다."""
    rng = np.random.default_rng(3)
    truth = TowerPlace(center=(0.180, 0.160), yaw=math.radians(5.0), layers=13)
    blocks = tower_blocks(truth, rng)
    geom = TowerGeometry(replace(P, tower=truth))
    top = geom.T_cell_slot(14, 0)
    top[:3, 3] += np.array([0.010, 0.0, 0.0])
    fallen = np.eye(4)
    fallen[:3, 3] = [0.260, 0.120, P.block.thickness / 2]
    blocks += [Block(pose=Pose.from_matrix(top)), Block(pose=Pose.from_matrix(fallen))]
    found = locate_tower(P, blocks)
    assert found is not None
    assert np.hypot(found.place.center[0] - 0.180, found.place.center[1] - 0.160) < 0.001


def test_it_keeps_the_slot_sides_of_the_guess() -> None:
    """방향은 180° 둘레로만 잡히니 어림 방향에 가까운 쪽을 고른다: 자리 −1·+1의 약속이 뒤집히지 않는다."""
    rng = np.random.default_rng(5)
    truth = TowerPlace(center=(0.170, 0.180), yaw=math.radians(178.0), layers=13)
    found = locate_tower(P, tower_blocks(truth, rng))
    assert found is not None
    assert abs(math.degrees(found.place.yaw) - (-2.0)) < 0.5


def test_what_hangs_on_the_tower_moves_with_it() -> None:
    """탑이 옮겨지면 탑에 붙은 끝점 자세도 같이 옮겨진다: 옛 탑 자리의 자리 블록이 새 탑 자리의 같은 자리 블록으로 간다."""
    from jenga_tower.locate import carried, moved_by

    old = TowerPlace(center=(0.170, 0.180), yaw=0.0, layers=13)
    new = TowerPlace(center=(0.17605, 0.1646), yaw=math.radians(2.905), layers=13)
    a = TowerGeometry(replace(P, tower=old)).T_cell_slot(9, -1)
    b = TowerGeometry(replace(P, tower=new)).T_cell_slot(9, -1)
    assert np.allclose(carried(old, new) @ a, b, atol=1e-9)
    d, turn = moved_by(old, new)
    assert d == pytest.approx(math.hypot(0.00605, -0.0154)) and math.degrees(turn) == pytest.approx(
        2.905
    )


def test_only_one_kind_of_layer_cannot_hold_the_center() -> None:
    """홀수 층 블록만 보이면 가운데의 한 축을 모른다: 찾지 못했다고 낸다."""
    rng = np.random.default_rng(1)
    truth = TowerPlace(center=(0.170, 0.180), yaw=0.0, layers=13)
    t = P.block.thickness
    odd = [
        b
        for b in tower_blocks(truth, rng, skip=0.0)
        if round(b.pose.to_matrix()[2, 3] / t + 0.5) % 2
    ]
    assert locate_tower(P, odd) is None
