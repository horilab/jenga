"""사람과 번갈아 두기의 시험 (갈래 007): 차례가 언제 넘어가고, 본 것에 따라 어떻게 이어 가는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_person.py
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_turn as tt  # pyright: ignore[reportMissingImports]
from desk import Desk  # pyright: ignore[reportMissingImports]
from person import CALL, Sides, higher  # pyright: ignore[reportMissingImports]

from horilab_robot import Stopped
from horilab_runtime import Interrupted
from jenga_game.real import SHAPE_DEG
from jenga_msgs import PoseTable
from jenga_skills import LookFailed, Reach

TOP = tt.Top(1, 4.0, -2.0, 1.0)
MOVE = tt.Turned([(9, 1)], [TOP])


class Match(pt.Play):
    """로봇은 도구 차례마다 시킨 만큼 놓고, 사람이 둔 뒤 본 것(seen)은 차례로 준다."""

    def __init__(self, seen: Iterable[Any] = (), answers: Iterable[str] = ()) -> None:
        self.did: list[str] = []
        self.seen = list(seen)
        self.sides: list[Any] = []
        self.blocks = 0
        g: Any = Space(
            hunting=True,
            theirs=tt.Turned(),
            fell=[],
            p=Space(tower="탑"),
            state=Space(slots=[]),
            give_turn=lambda: None,
            hand_over=lambda: "넘김",
            human_turn=lambda: "사람",
            their_move=self.their_move,
            take_in=lambda gone: f"뺌 {gone}",
            top_drift=lambda: np.zeros(3),
            ready_blocks=lambda: [],
            believed=lambda key: None,
        )
        self.said: list[str] = []
        self.quits = False
        desk = Desk(script=answers, say=self.said.append)
        tool: Any = Space(note=self.said.append, desk=desk, target=None, moved=None)
        tool.proven, tool.views = set(), []
        self.shown: list[Any] = []
        """그림에 그린 수 (뺀 자리, 새 블록)"""
        tool.show_move = lambda g, now: self.shown.append((now.gone, now.laid))
        tool.waiting = lambda: True
        self.leaned = 0
        tool.lean = self.lean
        tool.stopping = lambda: self.quits
        super().__init__(g, tool, self.go)
        self.person.on = True
        self.person.side_views = lambda place: iter([(f"옆/{place}", [0.0])])

    def their_move(self, sides: Any) -> Any:
        self.did.append("본다")
        self.sides = list(sides)
        return self.seen.pop(0)

    def go(self, steps: Any) -> Any:
        if isinstance(steps, str):
            self.did.append(steps)
        elif isinstance(steps, Exception):
            raise steps
        return steps

    def look(self) -> None:
        self.clean = True

    def lean(self) -> None:
        self.leaned += 1

    def new_turn(self) -> None:
        pass

    def back_off(self) -> None:
        self.did.append("물러남")

    def tool_turn(self, tries: int, need: int = 1) -> bool:
        self.did.append(f"로봇 {need}")
        for _ in range(need):
            self.result.tries += 1
            self.blocks += 1
            self.result.placed.append(f"{self.blocks}")
            self.person.robot_laid()
        return True


@pytest.fixture(autouse=True)
def _no_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    import person  # pyright: ignore[reportMissingImports]

    monkeypatch.setattr(person, "slots_of", lambda g: {})


def test_turns_alternate_after_two_blocks_by_the_tool() -> None:
    """도구로 민 블록 둘을 놓은 뒤부터 하나씩 번갈아 둔다."""
    play = Match([MOVE, MOVE, MOVE])
    play.play(tries=99, blocks=4)
    turn = ["넘김", "사람", "본다", "뺌 [(9, 1)]"]
    assert play.did == ["로봇 2", *turn, "로봇 1", *turn, "로봇 1", *turn]
    assert play.said.count(CALL) == 3
    assert play.result.theirs == ["9층 +1"] * 3
    assert play.sides == [("옆/탑", [0.0])]
    assert play.leaned == 3  # 사람이 두는 동안 오래 선다: 덜 힘든 쪽으로 다시 선다


def test_turn_goes_on_when_the_side_views_cannot_be_found() -> None:
    """사람이 두는 동안 옆에서 볼 자세를 찾다 실패해도 차례는 이어진다: 위에서 보는 곳으로만 본다."""
    play = Match([MOVE])

    def broken(place: Any) -> Any:
        raise RuntimeError("답이 없다")
        yield

    play.person.side_views = broken
    play.play(tries=99, blocks=2)
    assert play.did[-3:] == ["사람", "본다", "뺌 [(9, 1)]"] and play.sides == []


def test_side_views_not_found_yet_are_found_while_looking() -> None:
    """사람이 금방 두면 옆에서 볼 자리를 하나만 찾고 본다. 그 한 곳에서 탑이 안 보이자 다른 쪽을 보지 않고 무너졌다고 했다 (12-24 리허설 e1)."""
    found: list[int] = []

    def views(place: Any) -> Any:
        for k in range(5):
            found.append(k)
            yield f"옆/{k}", [float(k)]

    sides = Sides(views("탑"))
    sides.find(lambda: True)  # 벌써 두었다
    assert found == [0]
    assert [name for name, _ in sides] == [f"옆/{k}" for k in range(5)]
    assert [name for name, _ in sides] == [f"옆/{k}" for k in range(5)] and found == list(range(5))
    found.clear()
    sides = Sides(views("탑"))
    sides.find(lambda: False)  # 사람이 천천히 둔다: 쪽마다 하나씩 찾아 두고 그친다
    assert found == [0, 1, 2]


def test_search_for_side_views_that_breaks_ends_quietly() -> None:
    """보다가 이어 찾는 일이 실패해도 앞에 찾은 자리로 읽은 것은 남는다."""

    def views(place: Any) -> Any:
        yield "옆/0", [0.0]
        raise RuntimeError("답이 없다")

    said: list[str] = []
    sides = Sides(views("탑"), said.append)
    sides.find(lambda: True)
    assert [name for name, _ in sides] == ["옆/0"] and len(said) == 1


def test_robot_lays_up_to_the_seventeenth_layer_when_it_plays_with_a_person() -> None:
    """자세 표에는 15층까지만 있어, 번갈아 두면 위에 여섯 개가 쌓인 뒤 로봇이 놓을 곳이 없었다 (12-23 리허설 q1·q3)."""
    table = PoseTable.model_validate_json(Path("params/poses.json").read_text(encoding="utf-8"))
    more = higher(table)
    place = Reach.from_names(more.poses_deg).place
    for layer in (14, 15, 16, 17):
        assert {index for k, index, _, _ in place if k == layer} == {-1, 0, 1}
    for name in more.poses_deg.keys() - table.poses_deg.keys():
        _, kind, layer, rest = name.split("/", 3)
        below = table.poses_deg[f"jenga/{kind}/{int(layer) - 2:02d}/{rest}"]
        turned = [abs(a - b) for a, b in zip(more.poses_deg[name], below, strict=True)]
        assert max(turned) < SHAPE_DEG


def test_robot_tells_when_there_is_no_room_on_top() -> None:
    """밀 블록이 없는 것과 놓을 자리가 없는 것은 곁에서 할 일이 다르다."""
    play = Match()
    g: Any = play.g
    g.place_options = lambda held, eta: iter([])
    assert play.nothing_left() == "탑 위에 놓을 자리가 없다"
    g.place_options = lambda held, eta: iter([("자리", eta)] if eta < 0 else [])
    assert play.nothing_left() == "더 밀 수 있는 블록이 없다"


def test_robot_plays_alone_when_it_is_off_or_told_so() -> None:
    off = Match()
    off.person.on = False
    off.play(tries=99, blocks=4)
    solo = Match()
    solo.person.solo = lambda: True
    solo.play(tries=99, blocks=4)
    assert off.did == solo.did == ["로봇 2", "로봇 2"]


def test_block_pushed_by_hand_does_not_start_the_turns() -> None:
    """사람이 밀어 둔 블록만 놓았으면 아직 도구 시험 전이다."""
    play = Match()
    play.result.placed, play.result.given = ["12층 +0", "11층 +0"], ["12층 +0", "11층 +0"]
    play.person.robot_laid()
    assert not play.person.due() and not play.person.alternating()


def test_nothing_changed_gives_the_turn_once_more() -> None:
    """A만 누르고 아직 안 두었다: 한 번 더 넘기고, 또 그대로면 이어 간다."""
    play = Match([tt.Turned(), tt.Turned()])
    play.play(tries=99, blocks=2)
    assert play.did == ["로봇 2", "넘김", "사람", "본다", "넘김", "사람", "본다", "뺌 []"]
    assert play.said.count(CALL) == 2 and play.result.theirs == ["모름"]


def test_first_move_is_shown_once_before_it_is_trusted() -> None:
    """사람이 둔 수를 읽는 것은 실물에서 돌아 본 적이 없다: 처음 읽은 수는 그림으로 한 번 확인하고, 맞으면 그 뒤로는 묻지 않는다."""
    play = Match([MOVE, MOVE])
    play.play(tries=99, blocks=3)
    assert sum("처음 읽은 수다" in text for text in play.said) == 1
    assert play.result.theirs == ["9층 +1"] * 2
    assert play.shown == [([(9, 1)], [TOP])] * 2


def test_first_move_read_wrong_is_put_right_and_the_next_is_shown_too() -> None:
    play = Match([MOVE, MOVE], ["took 8 1"])
    play.play(tries=99, blocks=3)
    assert play.result.theirs == ["8층 +1", "9층 +1"]
    assert sum("처음 읽은 수다" in text for text in play.said) == 2


def test_side_says_which_block_was_taken() -> None:
    """뺀 자리가 안 보였으면 곁이 층과 자리를 알려 준다."""
    play = Match([tt.Turned([], [TOP])], ["took 7 -1"])
    play.play(tries=99, blocks=2)
    assert play.did[-1] == "뺌 [(7, -1)]" and play.result.theirs == ["7층 -1"]


def test_unclear_move_is_believed_as_seen_when_no_one_answers() -> None:
    play = Match([tt.Turned([(9, 1), (4, 0)], [TOP])])
    play.play(tries=99, blocks=2)
    assert play.did[-1] == "뺌 [(9, 1), (4, 0)]"
    assert any("또렷하지 않다" in text for text in play.said)


def test_look_that_fails_is_tried_again() -> None:
    play = Match([LookFailed("장이 오지 않았다"), MOVE])
    play.play(tries=99, blocks=2)
    assert play.did[1:] == ["넘김", "사람", "본다", "물러남", "본다", "뺌 [(9, 1)]"]


def test_fallen_tower_ends_the_run_only_after_a_second_look() -> None:
    lost = tt.Turned(lost=True)
    play = Match([lost, lost])
    play.play(tries=99, blocks=9)
    assert play.did == ["로봇 2", "넘김", "사람", "본다", "본다"]
    again = Match([lost, MOVE])
    again.play(tries=99, blocks=2)
    assert again.did[-1] == "뺌 [(9, 1)]"


def test_arm_that_stops_while_looking_does_not_give_the_turn_again() -> None:
    """사람은 벌써 두었다: 이어 갈 때 보기부터 다시 한다."""
    ask: Any = Space()
    stop = Stopped("protective", ask, "보호 정지")
    play = Match([stop, MOVE])
    with pytest.raises(Stopped):
        play.play(tries=99, blocks=2)
    play.did.clear()
    play.play(tries=99, blocks=2)
    assert play.did == ["본다", "뺌 [(9, 1)]"]


def test_turn_that_was_cut_off_is_given_again() -> None:
    """사람이 두기를 기다리다 꺼졌으면 다시 띄워 차례부터 넘긴다."""
    play = Match([MOVE])
    g: Any = play.g
    g.human_turn = lambda: Interrupted("끄기 신호")
    with pytest.raises(Interrupted):
        play.play(tries=99, blocks=2)
    assert play.person.step == "due" and play.person.facing
