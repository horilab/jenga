"""가라앉은 창 (settle, horibot 0053의 3): 팔이 0.3 s 넘게 관절마다 0.10° 안에 서 있은 뒤의 장만 쓴다.

12-13 실물 판 넷의 미는 자세 장 묶음에서, 제어기가 "멈춤"이 된 뒤 0.03 ~ 0.26초에 찍은 묶음은 탑 면에서 가운데 1.0 mm
움직였고(그동안 관절은 가운데 0.26°, 가장 큼 0.70° 바뀜), 2초 넘게 선 뒤의 묶음은 0.008 mm였다(관절 변화는 한 칸 0.088°
안). 2026-12-15에 갈래 001에서 쟀다.
"""

import threading
import time

import pytest

from jenga_perception.settle import MARGIN_MS, StateWatch, still_since

Q = [-30.0, 17.0, 116.0, 327.0, -123.0, 0.1]


def moved(t: float, until: float, deg: float) -> list[float | None]:
    """until [ms]까지 J2가 deg만큼 고르게 움직이고 그 뒤 선다."""
    q: list[float | None] = list(Q)
    q[1] = Q[1] + deg * min(t, until) / until
    return q


def test_still_since_finds_when_the_arm_stopped() -> None:
    # 1°를 500 ms에 고르게 가면 마지막 0.10°(50 ms)는 이미 선 것과 같다
    states = [(float(t), moved(t, 500.0, 1.0)) for t in range(0, 1001, 10)]
    assert still_since(states) == pytest.approx(450.0, abs=10.0)


def test_one_encoder_step_still_counts_as_standing() -> None:
    states = [(float(t), list(Q)) for t in range(0, 1001, 10)]
    for i in range(0, len(states), 7):
        q = list(Q)
        q[4] += 0.088  # STS3215 한 칸
        states[i] = (states[i][0], q)
    assert still_since(states) == 0.0


def test_a_quarter_degree_drift_after_stop_is_not_standing() -> None:
    # "멈춤" 뒤에도 마지막 0.2 s 동안 0.26° 움직이면 (12-13 묶음 동안 바뀐 가운데 값) 0.3 s 창을 채우지 못한다
    states: list[tuple[float, list[float | None]]] = []
    for t in range(0, 1001, 10):
        q: list[float | None] = list(Q)
        q[1] = Q[1] + 0.26 * max(0.0, t - 800.0) / 200.0
        states.append((float(t), q))
    since = still_since(states)
    assert since is not None and 1000.0 - since < 300.0


def test_an_unread_joint_breaks_the_window() -> None:
    states = [(float(t), moved(t, 1.0, 0.0)) for t in range(0, 1001, 10)]
    states[-20] = (states[-20][0], [None, *Q[1:]])  # 810 ms
    assert still_since(states) == pytest.approx(820.0)


def test_settled_after_waits_until_the_arm_stands_long_enough() -> None:
    watch = StateWatch()
    t0 = 10_000.0
    for t in range(0, 200, 10):  # 묻기 전: 움직이는 중 (물은 때는 t0 + 190)
        watch.add(t0 + t, moved(t, 400.0, 1.0))

    def feed() -> None:
        for t in range(200, 1200, 10):
            time.sleep(0.002)
            watch.add(t0 + t, moved(t, 400.0, 1.0))

    thread = threading.Thread(target=feed)
    thread.start()
    after = watch.settled_after(wait_ms=5000)
    thread.join()
    # 1°를 400 ms에 가면 마지막 0.10°는 360 ms부터다
    assert after == pytest.approx(t0 + 360.0 + MARGIN_MS, abs=10.0)


def test_settled_after_uses_the_query_time_when_already_standing() -> None:
    watch = StateWatch()
    for t in range(0, 1000, 10):
        watch.add(float(t), list(Q))
    assert watch.settled_after(wait_ms=100) == pytest.approx(990.0)


def test_settled_after_gives_up_when_the_arm_never_stands() -> None:
    watch = StateWatch()
    stop = threading.Event()

    def feed() -> None:
        t = 0
        while not stop.is_set():
            watch.add(float(t), moved(t, 1e9, 1e8))  # 10 ms마다 1°
            t += 10
            time.sleep(0.002)

    thread = threading.Thread(target=feed)
    thread.start()
    try:
        assert watch.settled_after(wait_ms=200) is None
    finally:
        stop.set()
        thread.join()


def test_settled_after_without_states_is_none() -> None:
    assert StateWatch().settled_after(wait_ms=50) is None
