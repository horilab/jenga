"""팔이 가라앉았는지 (settle, horibot 0053의 3): 관절마다 움직인 폭이 한계 안인 꼬리가 창보다 길면 그 시작이다."""

import threading
import time

import pytest

from jenga_perception.settle import Settle, SettleTimeout

Q = [0.0, -90.0, 90.0, 0.0, 90.0, 0.0]


def q(j1: float = 0.0, j4: float = 0.0) -> list[float]:
    return [Q[0] + j1, Q[1], Q[2], Q[3] + j4, Q[4], Q[5]]


def test_the_still_tail_starts_where_the_arm_stopped() -> None:
    s = Settle(300.0, 0.10)
    for t in range(0, 500, 10):  # 움직이는 동안: J1이 10 ms에 0.5°
        s.push(t, q(j1=t * 0.05))
    for t in range(500, 900, 10):  # 선 뒤: 0.03° 떨림
        s.push(t, q(j1=25.0 + 0.03 * ((t // 10) % 2)))
    assert s.since() == 500


def test_a_tail_shorter_than_the_window_is_not_settled() -> None:
    s = Settle(300.0, 0.10)
    for t in range(0, 500, 10):
        s.push(t, q(j1=t * 0.05))
    for t in range(500, 750, 10):
        s.push(t, q(j1=25.0))
    assert s.since() is None


def test_a_jump_over_the_tolerance_starts_the_window_again() -> None:
    """12-08의 J4 섰다 뛰기 (0.35 ~ 0.44°): 뛴 뒤부터 다시 센다."""
    s = Settle(300.0, 0.10)
    for t in range(0, 1010, 10):
        s.push(t, q(j4=0.4 if t >= 700 else 0.0))
    assert s.since() == 700


def test_an_unread_joint_breaks_the_tail() -> None:
    s = Settle(300.0, 0.10)
    for t in range(0, 1010, 10):
        s.push(t, [None, *Q[1:]] if t == 600 else q())
    assert s.since() == 610


def test_old_states_are_dropped() -> None:
    """오래 서 있어도 꼬리는 든 길이(1 s)까지만: 묻는 장이 카메라 버퍼와 든 로봇 상태 안에 든다."""
    s = Settle(300.0, 0.10)
    for t in range(0, 5010, 10):
        s.push(t, q())
    assert s.since() == 4000


def test_wait_needs_a_state_after_the_question() -> None:
    """물은 뒤에 상태가 오지 않으면(흐름이 멈췄다) 믿지 않는다."""
    s = Settle(300.0, 0.10)
    for t in range(0, 1010, 10):
        s.push(t, q())
    with pytest.raises(SettleTimeout):
        s.wait(0.1)

    def later() -> None:
        time.sleep(0.05)
        s.push(1010, q())

    feeder = threading.Thread(target=later)
    feeder.start()
    assert s.wait(2.0) == 10, "든 길이(1 s) 안의 꼬리 시작"
    feeder.join()
