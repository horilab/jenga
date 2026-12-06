"""정책 0판 (0003의 5): 명세 파일로 만들어, 고르기와 솜씨 값이 손으로 정한 대로 낸다."""

from pathlib import Path

import pytest

from horilab_msgs import Pose
from horilab_policy import decide, load_spec, make_policy, replay, seeded
from jenga_msgs import (
    Block,
    Probe,
    SelectAnswer,
    SelectRequest,
    SkillAnswer,
    SkillRequest,
    Slot,
    TowerState,
)

ROOT = Path(__file__).resolve().parents[3]
SELECT = make_policy(load_spec(ROOT / "params" / "policies" / "select-0.toml"))
SKILL = make_policy(load_spec(ROOT / "params" / "policies" / "skill-0.toml"))
POSE = Pose(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


def tower(missing: set[tuple[int, int]]) -> TowerState:
    keys = [(layer, index) for layer in range(1, 14) for index in (-1, 0, 1)]
    return TowerState(
        t_ms=0, slots=[Block(pose=POSE, slot=slot(*k)) for k in keys if k not in missing]
    )


def slot(layer: int, index: int) -> Slot:
    return Slot.model_validate({"layer": layer, "index": index})


def ranked(request: SelectRequest, seed: int = 0) -> list[tuple[int, int]]:
    answer, _ = decide(SELECT, request, seeded(seed, "select"), n=1)
    assert isinstance(answer, SelectAnswer)
    return [s.slot.key() for s in answer.ranked]


def test_a_centre_with_both_sides_goes_first_and_a_tight_block_last() -> None:
    request = SelectRequest(
        rules="normal@1",
        tower=tower(missing={(6, 1)}),
        candidates=[slot(5, 1), slot(6, 0), slot(7, 0), slot(8, 0)],
        attempts_left=5,
        probes=[Probe(slot=slot(8, 0), load_change_percent=6.0, tripped=True, pushed_mm=4.0)],
    )
    order = ranked(request)
    assert order[0] == (7, 0), "양옆이 다 있는 가운데 블록"
    assert order[-1] == (8, 0), "앞서 빡빡했던 블록은 뒤로"
    assert set(order[1:3]) == {(5, 1), (6, 0)}, "6층 가운데는 한쪽 이웃이 빠졌다"


def test_ties_are_broken_by_the_seed() -> None:
    request = SelectRequest(
        rules="normal@1",
        tower=tower(missing=set()),
        candidates=[slot(5, 1), slot(6, -1), slot(7, 1), slot(8, -1)],
        attempts_left=1,
    )
    assert ranked(request, seed=1) == ranked(request, seed=1)
    assert len({tuple(ranked(request, seed=s)) for s in range(10)}) > 1


def test_skill_values_and_the_decision_after_probing() -> None:
    def ask(last_attempt: bool, probe: Probe | None = None, retries: int = 0) -> SkillAnswer:
        request = SkillRequest(
            rules="normal@1",
            slot=slot(7, 0),
            last_attempt=last_attempt,
            probe=probe,
            retries=retries,
        )
        answer, record = decide(SKILL, request, seeded(0, "skill"), 1)
        assert isinstance(answer, SkillAnswer)
        assert replay(SKILL, record) == answer
        return answer

    before = ask(last_attempt=False)
    assert (
        before.action,
        before.speed_mm_s,
        before.probe_mm,
        before.guard_load_change_percent,
    ) == (
        "push",
        5.0,
        8.0,
        4.0,
    )
    loose = Probe(slot=slot(7, 0), load_change_percent=2.0, tripped=False, pushed_mm=8.0)
    tight = Probe(slot=slot(7, 0), load_change_percent=5.0, tripped=True, pushed_mm=3.0)
    assert ask(last_attempt=False, probe=loose).action == "continue"
    assert ask(last_attempt=False, probe=tight).action == "stop"
    slower = ask(last_attempt=True, probe=tight)
    assert slower.action == "slower" and slower.speed_mm_s == pytest.approx(2.5)
    again = ask(last_attempt=True, probe=tight, retries=1)
    assert again.speed_mm_s == pytest.approx(1.25), "다시 밀 때마다 더 천천히"
