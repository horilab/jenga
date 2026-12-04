"""두 탑 상태의 차이로 본 수."""

from pathlib import Path

from horilab_msgs import Pose
from jenga_msgs import Block, Slot, TowerState
from jenga_tower import TowerGeometry, compare, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
G = TowerGeometry(P)
BASE = G.built_state()


def _key(block: Block) -> tuple[int, int]:
    assert block.slot is not None
    return block.slot.key()


def _free(x_mm: float, y_mm: float, z_mm: float) -> Block:
    return Block(pose=Pose(xyz_mm=[x_mm, y_mm, z_mm], quat_xyzw=[0.0, 0.0, 0.0, 1.0]))


def _without(state: TowerState, *keys: tuple[int, int]) -> list[Block]:
    return [b for b in state.slots if _key(b) not in keys]


def test_one_removed_and_one_placed_is_a_move() -> None:
    after = BASE.model_copy(
        update={"slots": _without(BASE, (6, 0)), "top": [_free(170.0, 180.0, 279.0)]}
    )
    seen = compare(BASE, after, P)
    assert seen.verdict == "move"
    assert seen.removed == [Slot(layer=6, index=0)]
    assert len(seen.placed) == 1


def test_nothing_moved_is_none_and_pushed_blocks_are_counted() -> None:
    slots = [
        G.slot_block(8, 1, protrusion=0.005)
        if _key(b) == (8, 1)
        else G.slot_block(9, 0, protrusion=0.002)
        if _key(b) == (9, 0)
        else b
        for b in BASE.slots
    ]
    seen = compare(BASE, BASE.model_copy(update={"slots": slots}), P)
    assert seen.verdict == "none"
    # 3 mm를 넘게 밀린 블록만 센다
    assert seen.shifted == [Slot(layer=8, index=1)]


def test_a_block_on_the_desk_means_fallen() -> None:
    seen = compare(BASE, BASE.model_copy(update={"off_tower": [_free(300.0, 0.0, 9.0)]}), P)
    assert seen.verdict == "fallen"
    assert len(seen.fallen) == 1


def test_a_vanished_top_block_means_fallen() -> None:
    before = BASE.model_copy(update={"top": [_free(170.0, 180.0, 279.0)]})
    seen = compare(before, BASE, P)
    assert seen.verdict == "fallen"
    assert len(seen.vanished) == 1


def test_top_blocks_match_within_the_limit() -> None:
    before = BASE.model_copy(update={"top": [_free(170.0, 180.0, 279.0)]})
    nudged = BASE.model_copy(update={"top": [_free(175.0, 180.0, 279.0)]})
    assert compare(before, nudged, P).verdict == "none"
    moved = BASE.model_copy(update={"top": [_free(190.0, 180.0, 279.0)]})
    assert compare(before, moved, P).verdict == "fallen"


def test_unseen_slots_make_it_unclear() -> None:
    after = BASE.model_copy(
        update={"slots": _without(BASE, (10, 0)), "unseen": [Slot(layer=10, index=0)]}
    )
    seen = compare(BASE, after, P)
    assert seen.verdict == "unclear"
    assert seen.removed == []
    assert seen.unseen == [Slot(layer=10, index=0)]


def test_two_removed_or_a_block_back_in_a_slot_is_unclear() -> None:
    two = BASE.model_copy(
        update={"slots": _without(BASE, (6, 0), (7, 0)), "top": [_free(170.0, 180.0, 279.0)]}
    )
    assert compare(BASE, two, P).verdict == "unclear"
    gap = BASE.model_copy(update={"slots": _without(BASE, (6, 0))})
    seen = compare(gap, BASE, P)
    assert seen.verdict == "unclear"
    assert seen.appeared == [Slot(layer=6, index=0)]
