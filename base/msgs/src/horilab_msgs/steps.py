"""물음과 답의 단계 (jenga 0003의 3, 7): 솜씨와 흐름은 바깥(로봇, 인식, 화면, 시각)에 보낼 물음을 하나씩 내고 답을
받는 생성기다.

- 생성기는 통신하지 않는다. 물음을 보내고 답을 기다리는 것은 실행기다: 시험은 `run`과 가짜가, 모듈은 버스에 붙은
  실행기가 한다. 그래서 모듈 안의 흐름을 스레드로 할지 asyncio로 할지(0003의 7)와 상관없이 같은 솜씨가 돈다.
- 실행기는 물음마다 앞뒤로 기록할 수 있다 (0003의 6의 수 기록).
- 멈춤 같은 일은 실행기가 그 물음 자리에서 생성기 안으로 예외로 던진다. 생성기는 잡아서 나가는 직선으로 나오거나,
  잡지 않고 위로 넘긴다.
"""

from collections.abc import Callable, Generator

from horilab_msgs.base import Message


class Ask(Message):
    """바깥에 보내는 물음 하나. 답의 타입은 물음마다 정하고, `ask`로 받는다."""


type Steps[R] = Generator[Ask, object, R]
"""단계 생성기: 물음을 내고(yield) 답을 받으며, 끝나면 R을 돌려준다."""


class Wait(Ask):
    """기다린다. 실물은 벽시계, 시뮬레이션은 시뮬레이션 시각, 시험은 가짜 시각으로 잰다 (0003의 7). 답은 `Waited`다."""

    seconds: float
    """기다릴 시간 [s]"""


class Waited(Message):
    """기다림이 끝났다."""


class Note(Ask):
    """기록에 남길 것 (0003의 6의 수 기록, 시도 기록 같은 것): 실행기가 바깥에 묻지 않고 물음처럼 앞뒤로 남긴다. 응용이
    제 기록을 이 타입에서 내린다. 답은 `Noted`다."""


class Noted(Message):
    """기록에 남겼다."""


def ask[T](question: Ask, kind: type[T]) -> Steps[T]:
    """물음 하나를 내고 kind 타입의 답을 받는다. 다른 타입이 오면 실행기나 가짜가 틀린 것이다."""
    reply = yield question
    if not isinstance(reply, kind):
        raise TypeError(
            f"{type(question).__name__}의 답은 {kind.__name__}이어야 한다: {type(reply).__name__}"
        )
    return reply


def run[R](steps: Steps[R], answer: Callable[[Ask], object]) -> R:
    """단계를 끝까지 돌린다 (시험과 가짜의 실행기). answer가 물음마다 답을 낸다. answer가 예외를 내면 그 물음 자리에서
    생성기 안으로 던진다."""
    reply: object = None
    error: Exception | None = None
    while True:
        try:
            question = steps.throw(error) if error is not None else steps.send(reply)
        except StopIteration as done:
            return done.value
        try:
            reply, error = answer(question), None
        except Exception as e:
            reply, error = None, e
