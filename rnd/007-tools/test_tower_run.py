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

from horilab_robot import Blocked, Moved, PathTo, Refused, Rest, Wake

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
