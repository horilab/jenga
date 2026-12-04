"""시각: 버스 시각은 `cell/clock` 봉투의 t이고, 기다림은 버스 시각으로 잰다 (horibot 0050의 11)."""

import threading
import time
from collections.abc import Iterator

import pytest
import zenoh

from horilab_runtime import (
    BusClock,
    ClockStalled,
    ManualClock,
    free_endpoint,
    open_router,
    open_session,
)
from horilab_runtime.keys import CELL_CLOCK


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def tick(session: zenoh.Session, t: int) -> None:
    session.put(
        CELL_CLOCK, f'{{"sender": "robot-module/horibot", "seq": {t}, "t": {t}, "type": "clock"}}'
    )


def test_manual_clock_moves_by_what_is_waited() -> None:
    clock = ManualClock(1000)
    clock.sleep(1.5)
    assert clock.now_ms() == 2500


def test_bus_clock_reads_the_envelope_time(router: str) -> None:
    with open_session(router) as robot, open_session(router) as module:
        clock = BusClock(module)
        time.sleep(0.2)
        tick(robot, 5000)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                if clock.now_ms() == 5000:
                    break
            except ClockStalled:
                tick(robot, 5000)
        assert clock.now_ms() == 5000
        clock.close()


def test_bus_clock_waits_in_bus_time(router: str) -> None:
    """시뮬레이션처럼 버스 시각이 벽시계보다 빠르면 기다림도 그만큼 빨리 끝난다."""
    with open_session(router) as robot, open_session(router) as module:
        clock = BusClock(module, stall_s=2.0)
        time.sleep(0.2)
        stop = threading.Event()

        def publish() -> None:
            t = 0
            while not stop.is_set():
                tick(robot, t)
                t += 100  # 벽시계 1 ms마다 버스 시각 100 ms
                time.sleep(0.001)

        sender = threading.Thread(target=publish)
        sender.start()
        try:
            start = time.monotonic()
            clock.sleep(10.0)  # 버스 시각 10초
            assert time.monotonic() - start < 2.0
        finally:
            stop.set()
            sender.join()
        clock.close()


def test_bus_clock_stalls_without_the_robot_module(router: str) -> None:
    with open_session(router) as module:
        clock = BusClock(module, stall_s=0.2)
        with pytest.raises(ClockStalled):
            clock.now_ms()
        clock.close()
