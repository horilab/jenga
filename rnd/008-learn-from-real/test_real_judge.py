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

    def __init__(self, picks: list[int], ends: bool = False) -> None:
        self.picks, self.seen = list(picks), []
        self.ends = ends
        """위층을 끝면이 보이는 층만으로 읽게 배운 값 망인가 (`senses.QPolicy.ends`)"""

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


class Valued:
    """손짓마다 정해 둔 값을 내는 가짜 값 망 (망 둘, 손짓 아홉)."""

    def __init__(self, push1: float, push4: float, leave: float) -> None:
        self.q = np.zeros((2, rj.ACTIONS))
        self.q[:, rj.PUSH1], self.q[:, rj.PUSH4], self.q[:, rj.LEAVE] = push1, push4, leave
        self.seen: list[Any] = []

    def values(self, features: Any) -> Any:
        self.seen.append(np.asarray(features).copy())
        return self.q


def test_a_net_taught_with_end_eyes_is_given_the_end_layers_of_each_step() -> None:
    """끝면 층만 읽는 눈으로 배운 값 망에는, 판 프로그램의 걸음이 실어 온 블록마다의 읽기에서 낸 값이 위층 칸으로 들어간다
    (긴 옆면만 보이는 10층이 7.4 mm로 튀어도 끝면이 보이는 13층의 두 블록 4.0, 4.4 mm를 읽는다). 판의 눈으로 배운 값 망에는
    전과 같이 위층 모두에서 가장 큰 값이 들어간다."""
    if "faces" not in tf.PushStep.__dataclass_fields__:
        pytest.skip("판 프로그램의 걸음에 블록마다의 읽기가 아직 없다")
    adv = tf.Advances(
        0.0,
        {
            (8, 0): 0.0,
            (9, 0): 1.0,
            (10, 0): 7.4,
            (11, -1): 0.1,
            (11, 0): -0.2,
            (11, 1): 0.3,
            (13, -1): 4.0,
            (13, 0): 4.4,
        },
        1.0,
    )
    seen = {}
    for ends in (False, True):
        policy = Scripted([rj.PUSH1], ends)
        j = rj.learned_judge(tf, policy, tf.PushLimits(goal_mm=38.0), 9, 0)  # type: ignore[arg-type]
        j.next_mm(-8.0)
        assert j.add(tf.step_of(1.0, 0.3, 9, 0, adv)) == "go"
        seen[ends] = float(policy.seen[-1][0][11]) * 5.0
    assert seen[False] == pytest.approx(7.4)
    assert seen[True] == pytest.approx(4.2)
    # 톡의 판단도 같은 읽기를 쌓는다
    probe = rj.tap_judge(tf, Scripted([], True), tf.PushLimits(goal_mm=38.0), 9, 0)  # type: ignore[arg-type]
    probe.next_mm(-8.0)
    probe.add(tf.step_of(1.0, 0.3, 9, 0, adv))
    assert probe.reads[-1][rj.sn.READ.index("above")] == pytest.approx(4.2)


def tap(policy: Any) -> Any:
    return rj.tap_judge(tf, policy, tf.PushLimits(goal_mm=38.0), 10, 0)


def test_a_tap_stops_two_steps_after_touching_and_keeps_the_value() -> None:
    """톡 쳐 보기: 닿은 뒤 두 걸음만 1 mm씩 밀고 그친다. 그 자리에서 값 망이 "더 밀 때"와 "그만둘 때"에 매긴 값이 남는다."""
    policy = Valued(0.2, 0.6, -0.1)
    j = tap(policy)
    assert j.next_mm(-8.0) == pytest.approx(5.0)  # 끝면 앞 3 mm까지: 판 프로그램 그대로
    assert j.add(tf.PushStep(at_mm=-3.0, flex_mm=0.0, block_mm=0.0)) == "go"
    assert j.next_mm(-3.0) == tf.STEP_MM
    assert j.add(tf.PushStep(at_mm=-2.0, flex_mm=0.02, block_mm=0.0)) == "go"
    assert j.add(tf.PushStep(at_mm=-1.0, flex_mm=0.3, block_mm=0.1)) == "go"  # 닿았다
    assert j.add(tf.PushStep(at_mm=0.0, flex_mm=0.5, block_mm=0.4)) == "go"
    assert j.value is None
    assert j.next_mm(0.0) == tf.STEP_MM  # 톡은 늘 1 mm 걸음이다
    assert j.add(tf.PushStep(at_mm=1.0, flex_mm=0.6, block_mm=1.2)) == "tapped"
    assert (j.value, j.stop_value) == (0.6, -0.1)
    assert j.sure  # 곁에 묻지 않는다
    assert len(policy.seen) == 1  # 값은 그친 자리에서 한 번만 묻는다
    assert j.picks == [rj.PUSH1] * 4 + [rj.LEAVE]


def test_a_loose_block_ends_the_tap_when_it_is_seen_to_move() -> None:
    """헐거운 블록은 도구가 휘지 않는다: 휨만 기다리면 끝없이 밀어 넣는다. 블록이 2 mm 간 것이 보이면 톡이 끝난다."""
    j = tap(Valued(0.9, 0.1, -0.2))
    j.next_mm(-8.0)
    assert j.add(tf.PushStep(at_mm=-3.0, flex_mm=0.0, block_mm=0.0)) == "go"
    assert j.add(tf.PushStep(at_mm=-2.0, flex_mm=0.05, block_mm=0.9)) == "go"
    assert j.add(tf.PushStep(at_mm=-1.0, flex_mm=0.05, block_mm=2.1)) == "tapped"
    assert j.value == 0.9


def test_safety_verdicts_end_a_tap_without_a_value() -> None:
    j = tap(Valued(0.2, 0.6, -0.1))
    j.next_mm(-8.0)
    assert j.add(tf.PushStep(at_mm=-3.0, flex_mm=0.3, block_mm=0.5, base_mm=9.0)) == "slid"
    assert j.value is None
