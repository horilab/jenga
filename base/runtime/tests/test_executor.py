"""실행기: 물음마다 앞뒤로 기록하고, 멈춤은 흐름에 던지고, 끄기 신호면 다음 물음 앞에서 멈춘다 (0003의 3, 7)."""

import threading

import pytest

from horilab_msgs import Ask, Note, Noted, StepRecord, Steps, Wait, Waited, ask
from horilab_runtime import Executor, Interrupted, ManualClock


class Mark(Note):
    text: str


class Halted(Exception):
    """로봇이 섰다 (horilab_robot의 Stopped처럼 까닭과 끝나지 못한 물음을 싣는다)."""

    def __init__(self, cause: str, during: Ask) -> None:
        super().__init__(cause)
        self.cause = cause
        self.during = during


def waits(n: int) -> Steps[int]:
    done = 0
    for _ in range(n):
        try:
            yield from ask(Wait(seconds=1.0), Waited)
            done += 1
        except Halted:
            pass
    return done


def test_each_ask_is_recorded_before_and_after() -> None:
    records: list[StepRecord] = []
    clock = ManualClock(100)
    executor = Executor(lambda q: Waited(), record=records.append, clock=clock)
    assert executor.run(waits(2)) == 2
    assert [(r.n, r.phase, r.type) for r in records] == [
        (1, "ask", "Wait"),
        (1, "reply", "Waited"),
        (2, "ask", "Wait"),
        (2, "reply", "Waited"),
    ]
    assert records[0].body == {"seconds": 1.0}
    assert executor.asks == 2


def test_an_exception_is_recorded_and_thrown_into_the_steps() -> None:
    records: list[StepRecord] = []

    def answer(q: Ask) -> object:
        if len(records) < 2:
            raise Halted("protective", q)
        return Waited()

    executor = Executor(answer, record=records.append, clock=ManualClock())
    assert executor.run(waits(2)) == 1  # 첫 기다림은 멈춤을 잡고 넘어갔다
    error = records[1]
    assert (error.phase, error.type) == ("error", "Halted")
    assert error.body == {"message": "protective", "cause": "protective", "during": "Wait"}


def test_the_shutdown_signal_stops_before_the_next_ask() -> None:
    records: list[StepRecord] = []
    stopping = threading.Event()

    def answer(q: Ask) -> object:
        stopping.set()  # 첫 물음을 하는 동안 끄기 신호가 왔다
        return Waited()

    executor = Executor(answer, record=records.append, clock=ManualClock(), stopping=stopping)
    with pytest.raises(Interrupted):
        executor.run(waits(3))
    assert [(r.n, r.phase) for r in records] == [(1, "ask"), (1, "reply"), (2, "error")]
    assert records[-1].body == {"ask": "Wait"}


def test_a_note_is_recorded_without_asking_outside_even_after_the_shutdown_signal() -> None:
    def steps() -> Steps[None]:
        yield from ask(Mark(text="시도 하나"), Noted)
        yield from ask(Wait(seconds=1.0), Waited)

    records: list[StepRecord] = []
    asked: list[Ask] = []
    stopping = threading.Event()
    stopping.set()  # 시도를 마친 뒤 끄기 신호가 왔다

    def answer(q: Ask) -> object:
        asked.append(q)
        return Waited()

    executor = Executor(answer, record=records.append, clock=ManualClock(), stopping=stopping)
    with pytest.raises(Interrupted):
        executor.run(steps())
    assert asked == []
    assert [(r.n, r.phase, r.type) for r in records] == [
        (1, "ask", "Mark"),
        (1, "reply", "Noted"),
        (2, "error", "Interrupted"),
    ]
    assert records[0].body == {"text": "시도 하나"}
