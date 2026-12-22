"""판이 끝까지 가는지의 시험 (갈래 007): 실물 판을 끝낸 고장을 그대로 넣는다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_run.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

from horilab_robot import (
    Blocked,
    Checked,
    Line,
    Moved,
    Named,
    PathTo,
    Refused,
    Rest,
    StepChecked,
    Stopped,
    Wake,
)
from horilab_runtime import Interrupted

BROKEN = "상태를 읽지 못했다: j1: 서보 1: 응답이 깨졌다"
"""12-22 22:56:36 실물 컨트롤러의 답"""


class Sleepy:
    """일어나기를 처음 broken번 거절하는 로봇. 거절한 뒤에도 쉬는 자세에 토크가 꺼진 채다."""

    def __init__(self, broken: int, phase: str = "off") -> None:
        self.broken = broken
        self.phase = phase
        self.asked: list[Any] = []

    @property
    def state(self):
        return Space(controller=Space(phase=self.phase))

    def answer(self, q):
        self.asked.append(q)
        if self.broken > 0:
            self.broken -= 1
            raise Refused(q, "bad_state", BROKEN)
        if isinstance(q, PathTo) and self.phase != "ready":
            raise Blocked(q, "쉬는 자세 받침대와 닿는다")
        self.phase = "ready"
        return Moved()


def test_one_broken_reply_does_not_end_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """12-22 실물 판 2: 서보 답 하나가 깨져 일어나기가 거절되자, 쉬는 자세에서 곧장 대기 자세로 가려다 받침대에 막혀 판이 끝났다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    said: list[str] = []
    bot: Any = Sleepy(broken=2)
    pt.wake_up(bot, bot, said.append)
    assert [type(q) for q in bot.asked] == [Wake] * 3
    assert all(
        q.to is not None for q in bot.asked
    )  # 갈 곳 없이 일어나면 카메라가 탑에 닿는다 (12-17)
    assert len(said) == 2 and BROKEN in said[0]


def test_robot_that_is_up_goes_to_wait_by_a_path() -> None:
    bot: Any = Sleepy(broken=0, phase="ready")
    pt.wake_up(bot, bot, lambda _: None)
    assert [type(q) for q in bot.asked] == [PathTo]


def test_robot_that_keeps_refusing_is_told_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=99)
    with pytest.raises(Refused, match="응답이 깨졌다"):
        pt.wake_up(bot, bot, lambda _: None)
    assert len(bot.asked) == pt.AGAIN


def test_rest_is_asked_again_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """쉬러 가기가 한 번 거절됐다고 팔이 토크를 켠 채 서 있으면 안 된다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=1, phase="ready")
    pt.persist(lambda: bot.answer(Rest()), lambda _: None)
    assert [type(q) for q in bot.asked] == [Rest] * 2


def test_one_broken_reply_in_the_middle_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """일어나기만이 아니라 어느 움직임이든 서보 답 하나로 접지 않는다: 받지 않은 것은 움직이지 않은 것이다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=1, phase="ready")
    said: list[str] = []
    q: Any = Line.model_construct(to=None)
    assert isinstance(pt.asked_again(bot.answer, said.append)(q), Moved)
    assert bot.asked == [q, q] and len(said) == 1


def test_run_switched_off_with_a_block_in_hand_goes_to_rest() -> None:
    """끄는 중에는 사람을 기다리지 않는다: 블록을 쥔 채라도 탑에서 들어 올리고 쉬는 자세로 간다. 전에는 쥔 채 서서 토크가 켜져 있었다."""
    bot: Any = Sleepy(broken=0, phase="ready")

    def lift() -> Any:
        yield Line.model_construct(to=None)

    def back_off() -> None:
        raise Interrupted("끄기 신호")

    tool: Any = Space(holding=False, note=lambda _: None)
    pt.put_away(tool, Space(hand="블록", lift_off=lift), bot, Space(back_off=back_off))  # type: ignore[arg-type]
    assert [type(q) for q in bot.asked] == [Line, PathTo, Rest]


class Hunt(pt.Play):
    """둘러보기와 빼기만 하는 판: 장마다 보이는 나온 블록(sights)을 차례로 준다."""

    def __init__(self, sights: list[list[tuple[int, int, int]]]) -> None:
        self.gone: set[tuple[int, int]] = set()
        self.looks: list[bool] = []
        self.pulled: list[tuple[int, int, int]] = []
        g: Any = Space(
            hunting=True,
            ready_blocks=lambda: sights[len(self.looks) - 1],
            believed=lambda k: None if k in self.gone else 1,
        )
        super().__init__(g, Space(note=lambda _: None), lambda steps: None)  # type: ignore[arg-type]

    def look(self) -> None:
        self.looks.append(self.g.hunting)

    def new_turn(self) -> None:
        pass

    def pull_left(self, block: tuple[int, int, int]) -> bool:
        self.pulled.append(block)
        self.gone.add(block[:2])
        return True

    def tool_turn(self, tries: int) -> bool:
        return False


def test_known_blocks_are_not_forgotten_and_two_places_are_looked_at_only_when_needed() -> None:
    """둘째 블록이 한 곳의 장에서 안 보여도 뺀다. 두 곳에서 보는 것은 처음과, 알던 것을 다 뺀 뒤 (아래에 가려 있던 9층이 드러난다)뿐이다."""
    a, b, hidden = (11, 0, 1), (10, 0, 1), (9, 0, 1)
    play = Hunt([[a, b], [], [hidden], []])
    play.play(tries=5, blocks=2)
    assert play.pulled == [a, b, hidden]
    assert play.looks == [True, False, True, True]


LIMIT = "j3: 2.08 s의 2.7926 rad가 소프트 한계 밖이다 (관절 각 보정을 뺀 서보 각)"
"""12-22 23:48 리허설 c2: 네 번째 블록을 놓은 뒤 물러나는 직선을 컨트롤러가 움직이기 전에 거절했고, 판은 멈춤으로 알고 끝났다"""


def test_a_way_the_servo_cannot_take_is_blocked_and_not_the_end() -> None:
    q: Any = Line.model_construct(to=None)

    def refuse(cause: Any, detail: str) -> Any:
        def answer(asked: Any) -> Any:
            raise Stopped(cause, asked, detail)

        return pt.not_the_end(answer)

    with pytest.raises(Blocked, match="소프트 한계"):
        refuse("stop", LIMIT)(q)
    for cause, detail in (("protective", LIMIT), ("stop", "사람이 멈춤을 눌렀다")):
        with pytest.raises(Stopped):
            refuse(cause, detail)(q)


def test_dry_run_leaves_out_poses_the_servo_cannot_reach() -> None:
    """계획은 실제 관절 각으로 한계를 보고, 서보는 보정(j3은 많아야 0.7°)을 뺀 각으로 본다."""

    def dry(j3: float) -> str:
        step = StepChecked(ok=True, end_deg=[0.0, 0.0, j3, 180.0, 0.0, 0.0], duration_s=1.0)
        fake: Any = Space(bot=Space(answer=lambda q: Checked(passed=True, steps=[step])))
        return pt.QuickAnswers.dry(fake, Named(name="x"), 18.0, [])

    assert dry(158.0) == ""
    assert "j3" in dry(159.6)
