"""사람과 번갈아 두기 (갈래 007, 2026-12-23).

사용자 2026-12-23: 도구 시험이 잘되면 할 수 있는 것은 이어서 한다. 로봇이 블록 하나를 위에 놓으면 차례를 넘긴다. 사람은 블록 하나를 빼서 맨 위에 얹고 손을
치운 뒤 A를 누른다. 로봇은 다시 보고 (`QuickGame.their_move`) 무엇이 바뀌었는지 안 뒤 이어 둔다. 로봇 차례에 도구를 끼우고 빼는 것은 그대로 사람이
한다.

- 도구로 민 블록을 FROM개 놓은 뒤에 시작한다: 그 전에는 도구 시험이 먼저다.
- 사람이 둔 수가 또렷하지 않으면 사진을 그려 놓고 곁에 묻는다. 답이 없으면 본 만큼만 믿고 이어 간다: 없는 블록을 밀거나 물려고 하면 손을 대기
  직전에 가까이서 재다가 안다. 처음 읽은 수는 또렷해도 한 번 묻는다: 실물에서 사람이 둔 수를 읽어 본 적이 없다.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from itertools import count
from pathlib import Path
from typing import Any

import tower_turn as tt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from tower_place import slots_of  # pyright: ignore[reportMissingImports]

from horilab_robot import Stopped
from horilab_runtime import Interrupted
from jenga_msgs import PoseTable
from jenga_skills import go_wait

FROM = 2
"""도구로 민 블록을 이만큼 놓은 뒤부터 번갈아 둔다"""
CALL = "사람 차례다: 블록 하나를 빼서 맨 위에 얹고, 손을 치우기를 기다린다"
WORDS = {
    "go": "본 만큼만 믿고 이어 간다",
    "took": "뺀 자리를 정해 준다: 층 자리 (여럿이면 이어서)",
    "again": "다시 본다",
    "turn": "사람이 아직 안 두었다: 차례를 다시 넘긴다",
    "over": "무너졌다: 판을 마친다",
}
KIND = "사람"
"""처음 읽은 수를 곁이 맞다고 했는지 적는 이름 (`ToolArm.proven`)"""
HIGH_FILE = Path(__file__).parent / "high_poses.json"
"""16·17층에 놓는 출발 자세"""


Side = tuple[str, list[float]]
"""탑을 옆에서 낮게 볼 자리: (이름, 관절 각)"""


class Sides:
    """옆에서 볼 자리들. 사람이 두는 동안 찾아 두고, 본 것이 모자라면 볼 때 이어 찾는다."""

    def __init__(self, ways: Iterable[Side], say: Callable[[str], None] = lambda text: None):
        self.found: list[Side] = []
        self.ways, self.say = iter(ways), say

    def more(self) -> Side | None:
        """하나 더 찾는다. 더 없거나 찾다 실패하면 None이다."""
        try:
            side = next(self.ways, None)
        except (Stopped, Interrupted):
            raise
        except Exception as error:  # 앞에 찾은 자리로만 본다
            self.say(f"옆에서 볼 자세를 못 찾았다: {type(error).__name__} {error}")
            return None
        if side is not None:
            self.found.append(side)
        return side

    def find(self, hurry: Callable[[], bool]) -> None:
        """쪽마다 하나씩 찾아 둔다. 사람이 벌써 두었으면(hurry) 하나만 찾고 그친다."""
        while len(self.found) < len(tt.SIDES_DEG) and self.more() is not None:
            if hurry():
                break

    def __iter__(self) -> Iterator[Side]:
        yield from list(self.found)
        while (side := self.more()) is not None:
            yield side


def higher(table: PoseTable) -> PoseTable:
    """16·17층에 놓는 출발 자세를 더한 자세 표. 표에는 15층까지만 있어, 번갈아 두면 위에 여섯 개가 쌓인 뒤 로봇이 놓을 곳이 없다. 다른 탑 자리로
    셈한 표에는 더하지 않는다."""
    more = json.loads(HIGH_FILE.read_text(encoding="utf-8"))
    if more["made"]["tower"] != table.made.get("tower"):
        return table
    return table.model_copy(update={"poses_deg": {**table.poses_deg, **more["poses_deg"]}})


class Person:
    """사람 차례."""

    def __init__(self, play: Any) -> None:
        self.play = play
        self.on = False
        """번갈아 둔다 (`--with-person`)"""
        self.facing = False
        """번갈아 두기를 시작했다"""
        self.step = ""
        """due면 사람이 둘 차례고, look이면 사람이 두었는데 아직 못 봤다 (보다가 팔이 서면 차례를 다시 넘기지 않고 이어 본다)"""
        self.solo: Callable[[], bool] = lambda: False
        """참이면 로봇 혼자 이어 둔다"""
        self.side_views: Callable[[Any], Iterable[Side]] = lambda place: ()
        """그 탑을 옆에서 낮게 볼 자리들, 볼 차례대로 (하나씩 찾는 대로 낸다)"""
        self.sides: Iterable[Side] = ()
        self.given_again = False
        """이번 차례를 한 번 다시 넘겼다"""

    def robot_laid(self) -> None:
        """로봇이 하나 놓았다."""
        self.step = "due"

    def due(self) -> bool:
        """사람이 둘 차례거나, 사람이 둔 것을 봐야 한다."""
        if not self.on or not self.step:
            return False
        result = self.play.result
        self.facing |= len([n for n in result.placed if n not in result.given]) >= FROM
        return self.step == "look" or (self.facing and not self.solo())

    def alternating(self) -> bool:
        return self.on and self.facing and not self.solo()

    def turn(self) -> bool:
        """사람 차례 하나: 넘기고 사람이 두면 본다. 판이 끝났으면 거짓이다."""
        play, g, tool = self.play, self.play.g, self.play.tool
        if self.step == "due":
            play.run(go_wait())
            tool.lean()
            tool.note(CALL)
            g.give_turn()
            play.run(g.hand_over())
            sides = self.sides = Sides(self.side_views(g.p.tower), tool.note)
            sides.find(lambda: not tool.waiting())
            play.run(g.human_turn())
            self.step = "look"
        return self.see()

    def see(self) -> bool:
        """사람이 둔 수를 보고 믿는 탑에 넣는다. 또렷하지 않으면 곁에 묻는다."""
        play, g, tool = self.play, self.play.g, self.play.tool
        now, looked = tt.Turned(), False
        tool.views.clear()
        for k in count(1):
            seen = play.one("사람이 둔 수 보기", lambda: play.run(g.their_move(self.sides)))
            looked = isinstance(seen, tt.Turned)
            now = seen if looked else g.theirs
            play.count_fallen(g.fell)
            if looked:
                tool.note(f"사람이 둔 수: {now.told()}")
            picture = tool.show_move(g, now)
            sure = looked and (now.clear or now.even)
            if sure and KIND in tool.proven:
                break
            why = "처음 읽은 수다: 그림과 맞나" if sure else "사람이 둔 수가 또렷하지 않다"
            tool.target, tool.moved = (slots_of(g), None), picture
            answer = tool.desk.ask(f"{why}: {now.told()}", WORDS, self.guess(now, looked, k))
            tool.target = tool.moved = None
            if sure and answer.word == "go":
                tool.proven.add(KIND)
            if answer.word == "again":
                continue
            if answer.word == "over":
                tool.note("탑이 무너졌다: 판을 마친다")
                self.step = ""
                return False
            if answer.word == "turn":
                self.step, self.given_again = "due", True
                return True
            if answer.word == "took":
                keys = [int(v) for v in answer.values]
                now = tt.Turned(list(zip(keys[::2], keys[1::2], strict=False)), now.laid)
            break
        play.run(g.take_in(now.gone))
        g.lost = False  # 탑이 안 보였는지는 위에서 물었다
        play.clean, play.seen_drift = looked, g.top_drift()
        play.result.theirs.append(", ".join(f"{k}층 {i:+d}" for k, i in now.gone) or "모름")
        self.step, self.given_again = "", False
        return True

    def guess(self, now: tt.Turned, looked: bool, k: int) -> str:
        """곁의 답이 없으면 할 일."""
        if not looked:
            return "again" if k <= 2 else "go"
        if now.lost:
            return "again" if k == 1 else "over"
        return "turn" if now.same and not self.given_again else "go"
