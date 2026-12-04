"""물음과 답의 단계: 실행기가 답을 돌려주고, 예외는 그 물음 자리에서 생성기 안으로 던진다."""

import pytest

from horilab_msgs import Ask, Message, Steps, ask, run


class Echo(Ask):
    text: str


class Said(Message):
    text: str


class Broken(Exception):
    pass


def echo_twice() -> Steps[list[str]]:
    a = yield from ask(Echo(text="하나"), Said)
    b = yield from ask(Echo(text="둘"), Said)
    return [a.text, b.text]


def answer(q: Ask) -> object:
    assert isinstance(q, Echo)
    if q.text == "고장":
        raise Broken
    return Said(text=q.text + "!")


def test_run_gives_each_reply_and_returns_the_result() -> None:
    assert run(echo_twice(), answer) == ["하나!", "둘!"]


def test_a_reply_of_the_wrong_type_is_an_error() -> None:
    with pytest.raises(TypeError, match="Said"):
        run(echo_twice(), lambda q: q)


def test_an_error_is_thrown_in_at_the_question_and_can_be_caught() -> None:
    def careful() -> Steps[str]:
        try:
            yield from ask(Echo(text="고장"), Said)
        except Broken:
            said = yield from ask(Echo(text="다시"), Said)
            return "잡았다 " + said.text
        return "못 잡았다"

    assert run(careful(), answer) == "잡았다 다시!"


def test_an_error_not_caught_comes_out_of_run() -> None:
    def careless() -> Steps[None]:
        yield from ask(Echo(text="고장"), Said)

    with pytest.raises(Broken):
        run(careless(), answer)
