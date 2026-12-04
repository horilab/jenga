"""탑 상태 메시지: JSON으로 오가고, 어긋난 상태는 받지 않는다."""

from typing import Literal

import pytest
from pydantic import ValidationError

from horilab_msgs import Pose
from jenga_msgs import Block, MoveSeen, Slot, TowerState

POSE = Pose(xyz_mm=[170.0, 180.0, 9.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


def _slot_block(layer: int, index: Literal[-1, 0, 1], protrusion_mm: float | None = None) -> Block:
    return Block(pose=POSE, slot=Slot(layer=layer, index=index), protrusion_mm=protrusion_mm)


def test_tower_state_json_round_trip() -> None:
    state = TowerState(
        t_ms=1234,
        slots=[_slot_block(1, 0, 0.5), _slot_block(1, 1)],
        unseen=[Slot(layer=2, index=-1)],
        top=[Block(pose=POSE, confidence=0.8)],
    )
    assert TowerState.model_validate_json(state.model_dump_json()) == state


def test_slot_blocks_need_a_slot_and_free_blocks_must_not_have_one() -> None:
    with pytest.raises(ValidationError, match="자리가 있어야"):
        TowerState(t_ms=0, slots=[Block(pose=POSE)])
    with pytest.raises(ValidationError, match="자리가 없다"):
        TowerState(t_ms=0, slots=[], top=[_slot_block(3, 0)])


def test_one_block_per_slot_and_unseen_is_not_seen() -> None:
    with pytest.raises(ValidationError, match="블록이 둘"):
        TowerState(t_ms=0, slots=[_slot_block(1, 0), _slot_block(1, 0)])
    with pytest.raises(ValidationError, match="unseen"):
        TowerState(t_ms=0, slots=[_slot_block(1, 0)], unseen=[Slot(layer=1, index=0)])


def test_protrusion_only_for_blocks_in_a_slot() -> None:
    with pytest.raises(ValidationError, match="나온 길이"):
        Block(pose=POSE, protrusion_mm=3.0)


def test_slot_index_and_layer_are_checked() -> None:
    with pytest.raises(ValidationError):
        Slot.model_validate({"layer": 1, "index": 2})
    with pytest.raises(ValidationError):
        Slot.model_validate({"layer": 0, "index": 0})


def test_move_seen_round_trip() -> None:
    seen = MoveSeen(verdict="move", removed=[Slot(layer=5, index=0)], placed=[Block(pose=POSE)])
    assert MoveSeen.model_validate_json(seen.model_dump_json()) == seen
    with pytest.raises(ValidationError):
        MoveSeen.model_validate({"verdict": "maybe"})
