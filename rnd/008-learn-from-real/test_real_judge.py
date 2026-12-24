"""실물 판 프로그램의 밀기 판단에 배운 값 망을 끼우는 연결(`real_judge.py`)의 시험.

판 프로그램의 규칙(`tower_feel.py`)은 갈래 007의 작업 폴더에 있다: 그 폴더가 없으면 건너뛴다."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = next((p for p in HERE.parents if (p / "build" / "wt" / "007-tools").is_dir()), None)
PROGRAM = None if ROOT is None else ROOT / "build" / "wt" / "007-tools" / "rnd" / "007-tools"
if PROGRAM is None or not (PROGRAM / "tower_feel.py").exists():
    pytest.skip("갈래 007의 작업 폴더가 없다", allow_module_level=True)
sys.path.insert(0, str(PROGRAM))

import real_judge as rj  # noqa: E402
import tower_feel as tf  # noqa: E402  # pyright: ignore[reportMissingImports]


class Scripted:
    """정해 둔 차례로 고르는 가짜 값 망: 받은 칸과 고를 수 있는 손짓을 적어 둔다."""

    def __init__(self, picks: list[int]) -> None:
        self.picks, self.seen = list(picks), []

    def pick(self, features: Any, mask: Any, rng: Any) -> int:
        self.seen.append((np.asarray(features).copy(), np.asarray(mask).copy()))
        return self.picks.pop(0)


def step(at: float, block: float | None, **more: float) -> Any:
    return tf.PushStep(at_mm=at, flex_mm=0.3, block_mm=block, above_mm=0.0, base_mm=0.0, **more)


def judge(picks: list[int]) -> tuple[Any, Scripted]:
    policy = Scripted(picks)
    return rj.learned_judge(tf, policy, tf.PushLimits(goal_mm=38.0), 10, 0), policy  # type: ignore[arg-type]


def test_first_step_is_the_programs_and_later_widths_are_the_picked_ones() -> None:
    j, _ = judge([rj.PUSH4, rj.PUSH1])
    assert j.next_mm(-8.0) == pytest.approx(5.0)  # 끝면 앞 3 mm까지: 판 프로그램 그대로
    assert j.add(step(-3.0, None)) == "go"
    assert j.next_mm(-3.0) == tf.SLIDE_STEP_MM
    assert j.add(step(1.0, 1.0)) == "go"
    assert j.next_mm(1.0) == tf.STEP_MM
    assert j.steps[-1].at_mm == 1.0  # 닿은 자리와 걸음 기록은 규칙의 것 그대로 쌓인다


def test_grip_ends_the_push_as_out_and_leave_as_dragged_without_asking() -> None:
    j, _ = judge([rj.PUSH1, rj.GRIP])
    j.next_mm(-8.0)
    assert j.add(step(1.0, 1.0)) == "go"
    j.next_mm(1.0)
    assert j.add(step(20.0, 19.7)) == "out"
    assert j.sure
    j, _ = judge([rj.LEAVE])
    j.next_mm(-8.0)
    assert j.add(step(1.0, 1.0)) == "dragged"
    assert j.sure  # 곁에 묻지 않는다


def test_grip_can_only_be_picked_once_the_block_is_out_far_enough() -> None:
    j, policy = judge([rj.PUSH1, rj.PUSH1])
    j.next_mm(-8.0)
    j.add(step(1.0, 1.0))
    j.next_mm(1.0)
    j.add(step(17.0, rj.GRIP_FROM_MM))
    first, second = policy.seen[0][1], policy.seen[1][1]
    assert not first[rj.GRIP] and second[rj.GRIP]
    assert first[rj.LEAVE] and first[rj.PUSH1]
    assert not first[4:].any()  # 당기는 손짓은 밀기 단계에서 고를 수 없다


def test_safety_verdicts_of_the_rule_are_kept_and_the_policy_is_not_asked() -> None:
    j, policy = judge([rj.PUSH1])
    j.next_mm(-8.0)
    assert j.add(step(1.0, 1.0)) == "go"
    j.next_mm(1.0)
    slid = tf.PushStep(at_mm=2.0, flex_mm=0.3, block_mm=2.0, above_mm=0.0, base_mm=6.0)
    assert j.add(slid) == "slid"  # 탑이 통째로 밀린다: 규칙 그대로
    assert len(policy.seen) == 1
    assert j.picks == [rj.PUSH1, -1]
