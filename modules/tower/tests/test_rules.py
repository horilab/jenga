"""규칙 엔진 (0004): 뺄 수 있는 블록, 시도와 꼭 빼야 하는 블록, 진 쪽. 노말과 하드는 시도 상한만 다르다."""

import tomllib
from pathlib import Path
from typing import Any

import pytest

from horilab_msgs import Pose
from jenga_msgs import Block, Slot, TowerState
from jenga_tower import (
    Loss,
    RuleEngine,
    RuleError,
    RuleViolation,
    Turn,
    load_rules,
    parse_rules,
)

ROOT = Path(__file__).resolve().parents[3]
NORMAL = load_rules(ROOT / "params" / "rules" / "normal.toml")
HARD = load_rules(ROOT / "params" / "rules" / "hard.toml")
POSE = Pose(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


def tower(missing: frozenset[tuple[int, int]] | set[tuple[int, int]] = frozenset()) -> TowerState:
    keys = [(layer, index) for layer in range(1, 14) for index in (-1, 0, 1)]
    slots = [Slot.model_validate({"layer": k[0], "index": k[1]}) for k in keys if k not in missing]
    return TowerState(t_ms=0, slots=[Block(pose=POSE, slot=s) for s in slots])


def test_the_two_sets_differ_only_in_the_attempt_limit() -> None:
    assert (NORMAL.label, HARD.label) == ("normal@1", "hard@1")
    assert (NORMAL.attempt_limit, HARD.attempt_limit) == (5, 1)
    normal, hard = NORMAL.values(), HARD.values()
    assert {k for k in normal if normal[k] != hard[k]} == {"name", "attempt_limit"}
    assert normal["remove"] == {"human": [1, 12], "robot": [4, 12]}, "판 정보에 JSON 값으로 남는다"
    assert NORMAL.fingerprint() != HARD.fingerprint()
    assert (
        NORMAL.fingerprint() == load_rules(ROOT / "params" / "rules" / "normal.toml").fingerprint()
    )


def test_removable_layers_per_side() -> None:
    engine = RuleEngine(NORMAL)
    full = tower()
    human = engine.removable("human", full)
    robot = engine.removable("robot", full)
    assert {k[0] for k in human} == set(range(1, 13)), "사람은 1~12층"
    assert {k[0] for k in robot} == set(range(4, 13)), "로봇은 4~12층 (0001)"
    assert len(engine.removable("human", tower({(5, 0), (7, 1)}))) == 12 * 3 - 2


def test_normal_allows_five_touches_and_the_fifth_must_come_out() -> None:
    engine = RuleEngine(NORMAL)
    full = tower()
    turn = Turn("robot")
    musts = [engine.touch(turn, key, full) for key in [(5, 0), (6, 0), (7, 0), (8, 0), (9, 0)]]
    assert musts == [False, False, False, False, True]
    assert not engine.may_abandon(turn)
    assert engine.candidates(turn, full) == []
    assert engine.stuck_without_candidates(turn, full) is None, "꼭 빼야 할 블록을 미는 중이다"
    engine.extract(turn)
    assert turn.extracted == (9, 0)


def test_hard_means_the_first_touch_must_come_out() -> None:
    engine = RuleEngine(HARD)
    turn = Turn("human")
    assert engine.touch(turn, (3, 1), tower()) is True
    assert not engine.may_abandon(turn)


def test_a_block_touched_this_turn_is_not_touched_again() -> None:
    engine = RuleEngine(NORMAL)
    full = tower()
    turn = Turn("robot")
    engine.touch(turn, (5, 0), full)
    assert engine.may_abandon(turn)
    assert (5, 0) not in engine.candidates(turn, full)
    with pytest.raises(RuleViolation):
        engine.touch(turn, (5, 0), full)
    with pytest.raises(RuleViolation):
        engine.touch(turn, (2, 0), full)  # 로봇은 1~3층을 빼지 않는다


def test_no_candidate_left_loses() -> None:
    engine = RuleEngine(NORMAL)
    only = {(layer, index) for layer in range(1, 14) for index in (-1, 0, 1)} - {(4, 0), (5, 1)}
    few = tower(missing=only)
    turn = Turn("robot")
    for key in [(4, 0), (5, 1)]:
        engine.touch(turn, key, few)
    assert engine.stuck_without_candidates(turn, few) == Loss("robot", "no_candidate")


def test_a_robot_without_reach_loses_with_its_own_reason() -> None:
    engine = RuleEngine(NORMAL)
    turn = Turn("robot")
    assert engine.stuck_without_candidates(turn, tower(), reachable=set()) == Loss(
        "robot", "no_reach"
    )
    assert engine.stuck_without_candidates(turn, tower(), reachable={(9, 1)}) is None


def test_the_side_on_turn_loses() -> None:
    engine = RuleEngine(HARD)
    assert engine.lose(Turn("human"), "collapse") == Loss("human", "collapse")
    assert engine.lose(Turn("robot"), "no_place") == Loss("robot", "no_place")


def data() -> dict[str, Any]:
    return tomllib.loads((ROOT / "params" / "rules" / "normal.toml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("table", "key", "value"),
    [
        ("attempts", "abandoned", "put_back"),
        ("place", "where", "flat_only"),
        ("end", "collapse", "tower_only"),
        ("end", "time_limit_s", 60),
        ("attempts", "limit", 0),
        ("remove", "robot", [4, 13]),
    ],
)
def test_rules_the_engine_does_not_know_are_refused(table: str, key: str, value: Any) -> None:
    d = data()
    d[table][key] = value
    with pytest.raises(RuleError):
        parse_rules(d)
