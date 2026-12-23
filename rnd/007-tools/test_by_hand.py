"""리허설의 가짜 사람이 진짜 사람처럼 두는지 (갈래 007): 맨 위층을 셋으로 채운 뒤에야 새 층을 시작한다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_by_hand.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from arm_error import laid_by_hand  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from test_tower_place import P  # pyright: ignore[reportMissingImports]

from jenga_skills.fake import FakeWorld
from jenga_tower import TowerGeometry
from jenga_tower.top import box_of, overlap

MM = 1e-3
GEOM = TowerGeometry(P)


def world_with(tops: list[tuple[int, float, float]]) -> FakeWorld:
    """13층 탑 위에 (층, 옆으로, 길이로 [mm]) 놓인 블록들."""
    world = FakeWorld(P)
    for layer, i in GEOM.slots():
        world.add(GEOM.T_cell_slot(layer, i))
    for layer, aside, along in tops:
        T = GEOM.T_cell_slot(layer, 0)
        T[:3, 3] += (GEOM.across(layer) * aside + GEOM.axis(layer) * along) * MM
        world.add(T)
    return world


def person_lays(world: FakeWorld, wrong_layer: int, seed: int = 0) -> tuple[np.ndarray, str]:
    """기본 가짜 사람은 자리가 비좁으면 wrong_layer층에 놓는다: 그 뒤 손으로 놓은 만큼 고친 자세와 말."""
    slots = {i: k for k in GEOM.slots() if (i := world.block_at(*k)) is not None}
    was = {i: (slots.get(i), T.copy()) for i, T in world.blocks.items()}
    mine = world.block_at(11, -1)
    assert mine is not None
    world.blocks[mine] = GEOM.T_cell_slot(wrong_layer, 0)
    told = laid_by_hand(world, was, np.random.default_rng(seed))
    return world.blocks[mine], told


def clear(world: FakeWorld, thick: float) -> bool:
    top = [box_of(T, P) for T in world.blocks.values() if T[2, 3] > 12 * thick]
    return not any(overlap(a, b) for a, b in combinations(top, 2))


TWO = [
    [(14, -28.8, 29.0), (14, 2.5, 31.0)],  # 로봇이 바깥과 가운데에 놓았다
    [(14, 3.0, -29.0), (14, -27.3, 27.0)],
    [(14, 29.8, -26.0), (14, -1.7, -30.0)],
    [(14, -24.0, 29.0), (14, 22.0, -29.0)],  # 가운데가 좁다: 옆 블록을 밀어 자리를 낸다
]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tops", TWO)
def test_person_fills_the_layer_before_starting_a_new_one(tops, seed: int) -> None:
    world = world_with(tops)
    T, told = person_lays(world, 15, seed)
    thick = P.block.thickness
    assert T[2, 3] == pytest.approx(13.5 * thick, abs=1e-6), "위층이 아니라 14층을 채운다"
    assert clear(world, thick)
    aside = float((T[:3, 3] - GEOM.slot_center(14, 0)) @ GEOM.across(14)) / MM
    others = [a for _, a, _ in tops]
    assert min(abs(aside - a) for a in others) > 18.0 and abs(aside) < 36.0
    along = float((T[:3, 3] - GEOM.slot_center(14, 0)) @ GEOM.axis(14)) / MM
    assert abs(along) < 12.0, "사람은 층의 길이에 맞춰 놓는다"
    assert told.count("빼서") == 1 and "11층 -1" in told


def test_person_starts_a_new_layer_on_a_full_one() -> None:
    full = [(14, -27.0, 5.0), (14, 0.0, -29.0), (14, 27.0, 4.0)]
    world = world_with(full)
    T, _ = person_lays(world, 15)
    assert T[2, 3] == pytest.approx(14.5 * P.block.thickness, abs=1e-6)
    assert abs(float(T[:3, 0] @ GEOM.axis(15))) > 0.95
    assert clear(world, P.block.thickness)


def test_first_block_of_the_person_goes_on_the_tower() -> None:
    world = world_with([])
    T, _ = person_lays(world, 14)
    assert T[2, 3] == pytest.approx(13.5 * P.block.thickness, abs=1e-6)
    assert clear(world, P.block.thickness)
