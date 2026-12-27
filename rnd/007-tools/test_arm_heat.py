"""팔의 열 (`arm_heat`) 시험: 기다리기 앞에 덜 힘든 쪽으로 다시 서기, 기다리는 동안 알리기."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import arm_heat as ah  # pyright: ignore[reportMissingImports]


class Arm:
    """마찰이 있는 팔: 관절마다 중력 토크 둘레로 마찰만큼 띠가 있고, 마지막에 간 쪽이 어느 끝에 서는지를 정한다."""

    def __init__(self, gravity: tuple[float, float], rub: float = 5.0, slack: float = 1.0) -> None:
        self.gravity, self.rub, self.slack = gravity, rub, slack
        self.q = [0.0, 30.0, 60.0, 0.0, 0.0, 0.0]
        self.load = [0.0, *(g + (rub if g > 0 else -rub) for g in gravity), 0.0, 0.0, 0.0]
        """처음에는 되밀려 서서 가장 힘든 끝이다"""
        self.went: list[list[float]] = []

    def go(self, q: list[float]) -> None:
        self.went.append(list(q))
        for j, g in zip((1, 2), self.gravity, strict=True):
            step = q[j] - self.q[j]
            if step:
                # 이 팔은 각이 커지는 쪽이 중력 쪽이다: 그쪽으로 가다 서면 마찰이 받친다
                eased = abs(g) - self.rub if step > 0 else abs(g) + self.rub
                self.load[j] = max(eased, 0.0) * (1 if g > 0 else -1) * self.slack
        self.q = list(q)

    def read(self) -> list[float] | None:
        return list(self.load)


def test_the_arm_leans_on_its_own_rubbing() -> None:
    """12-27 실물: 같은 각에 서도 J3은 4.8 %나 14.4 %, J2는 13.2 %였다."""
    arm = Arm((-9.0, 10.0))
    told = ah.ease(arm.q, arm.read, arm.go)
    assert told is not None
    assert (told.before[1], told.before[2]) == (-14.0, 15.0)
    assert (told.after[1], told.after[2]) == (-4.0, 5.0)
    assert max(abs(a - b) for a, b in zip(arm.q, [0.0, 30.0, 60.0, 0, 0, 0], strict=True)) <= 1.0


def test_the_other_side_is_tried_when_the_first_does_not_help() -> None:
    arm = Arm((-9.0, 10.0))
    flipped = [-1.0, 1.0]

    def go(q: list[float]) -> None:  # J2만 거꾸로 달린 팔
        arm.went.append(list(q))
        step = q[1] - arm.q[1]
        if step:
            arm.load[1] = -(9.0 + 5.0 * (1 if step * flipped[0] < 0 else -1))
        if q[2] != arm.q[2]:
            arm.load[2] = 5.0 if q[2] > arm.q[2] else 15.0
        arm.q = list(q)

    told = ah.ease(arm.q, arm.read, go)
    assert told is not None
    assert told.after[1] == -4.0 and told.after[2] == 5.0


def test_a_rested_arm_is_left_alone() -> None:
    arm = Arm((-9.0, 10.0))
    arm.load = [0.0, -4.0, 4.8, 0.0, 0.0, 0.0]
    assert ah.ease(arm.q, arm.read, arm.go) is None
    assert arm.went == []


def test_the_arm_goes_back_when_nothing_helps() -> None:
    """두 쪽 다 나아지지 않으면 서 있던 자리로 돌아간다."""
    arm = Arm((-2.0, 14.0), rub=0.0)
    start = list(arm.q)
    ah.ease(arm.q, arm.read, arm.go)
    assert arm.q == start


def test_an_arm_that_cannot_be_read_is_left_alone() -> None:
    arm = Arm((-9.0, 10.0))
    assert ah.ease(arm.q, lambda: None, arm.go) is None
    assert arm.went == []


def test_each_step_of_heat_is_told_once() -> None:
    """12-27 실물: 사람을 기다리는 20분 동안 보호 정지를 아무도 몰랐다."""
    said: list[str] = []
    now = {"t": (3, 40.0), "stopped": ""}
    watch = ah.Watch(lambda: (now["t"], now["stopped"]), said.append)  # type: ignore[arg-type,return-value]
    for joint, c in ((3, 40.0), (3, 43.0), (3, 43.0), (3, 45.0), (3, 46.0), (3, 48.0)):
        now["t"] = (joint, c)
        watch.look()
    assert len(said) == 3
    assert "J3" in said[0] and "43" in said[0]
    now["stopped"] = "j3: 온도 50°C가 쉬는 기준 50°C에 닿았다"
    watch.look()
    watch.look()
    assert len(said) == 4
    assert "보호 정지" in said[3] and "50°C" in said[3]
    now["stopped"] = ""
    now["t"] = (3, 39.0)
    watch.look()  # 식고 풀렸다: 다음에는 다시 알린다
    now["t"] = (2, 44.0)
    watch.look()
    assert len(said) == 5 and "J2" in said[4]
