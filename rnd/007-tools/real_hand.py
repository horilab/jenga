"""리허설의 사람 손과 그리퍼 (갈래 007, 2026-12-23): 도구가 어디 있는지를 따로 세어, 떨어뜨리면 말한다.

시뮬레이션 그리퍼에는 잡히는 것이 없다. 그래서 리허설은 "못 물었다" 뒤의 길을 한 번도 돌지 않았고, 실물 컨트롤러가 쥔 채로는 쉬러 가지 않는
것도 몰랐다: 12-22 실물 판에서 도구를 떨어뜨린 것도, 블록을 든 채 끄면 팔이 선 채 남는 것도 찾지 못했다.

- 사람은 잠금에 적힌 말대로 한다: 끼우고 누르기, 잡고 누르기, 빼고 누르기.
- 그리퍼는 실물 컨트롤러(horibot arm.rs)처럼 답한다: 도구가 끼워져 있으면 벌리다 막혀 "쥠"이고, 쥔 채로는 쉬러 가지 않는다. 쉬러 갈 때는
  그리퍼를 닫는다.
- 도구가 떨어지는 때는 둘이다: 사람이 잡지 않았는데 손가락을 오므릴 때와, 닫힌 손가락에 걸쳐만 있는데 팔이 움직일 때.
- 통이 있으면 (`tool_stand.Rack`, 12-28) 도구는 통 위에 걸쳐 있다. 모은 손가락이 홈 안에서 벌리면 물리고, 통 위의 걸릴 자리에서 손가락을
  모으면 통에 걸린다 (사람이 잡지 않아도 된다). 지킴이 직선은 손가락이 머리에 닿거나 문 도구가 통에 앉으면 선다. 사람은 받은 도구를 통 위에
  도로 걸쳐 둔다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from tool_stand import tool_of  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

from horilab_msgs import Pose
from horilab_robot import (
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Lock,
    PathTo,
    Refused,
    Rest,
    WaitUnlock,
    Wake,
)

WALL_MM = 16.1
"""홈에 넣은 손가락이 벌어지다 막히는 폭: 12-07 실물 블록 (docs/status.md). 도구 머리의 홈도 같은 꼴이다"""
SAME_MM = 1.0
"""목표 폭에서 이 안에 오면 컨트롤러는 "막힌 것 없이 넓혔다"로 답한다 (horibot robot.toml의 grasp_tolerance_mm)"""
HOLDS = "그리퍼가 물건을 쥐고 있다: 내려놓고 편 뒤 쉬러 보낸다"
"""쥔 채 쉬러 보내면 로봇 모듈이 하는 말 (horibot lifecycle.rs)"""

PERSON, LOOSE, GRIPPED = "사람 손", "닫힌 손가락에 걸침", "벌린 손가락에 물림"
RACK = "통 위에 걸침"


class RealHand:
    """로봇(answer)의 앞에 서서, 도구와 그리퍼를 실물처럼 흉내 낸다."""

    def __init__(
        self,
        answer: Callable[[Any], Any],
        say: Callable[[str], None],
        forgets: Callable[[], bool] = lambda: False,
        doubts: Callable[[], bool] = lambda: False,
    ) -> None:
        self.answer = answer
        self.say = say
        self.forgets = forgets
        """이번에는 사람이 도구를 끼우지 않고 누른다"""
        self.doubts = doubts
        """이번에는 컨트롤러가 문 도구를 못 물었다고 답한다 (12-22 실물)"""
        self.block: Callable[[], bool] = lambda: False
        """블록을 물고 있다"""
        self.tool = PERSON
        self.caught = False
        """사람이 도구를 잡고 있다"""
        self.sure = False
        """컨트롤러가 도구를 쥐었다고 안다"""
        self.told = ""
        """걸린 잠금의 말"""
        self.drops: list[str] = []
        self.rack: Any = None
        """통과 그 위에 걸친 도구 (`tool_stand.Rack`). 없으면 도구는 늘 사람이 끼워 준다"""
        self.now: Callable[[], Any] = lambda: None
        """팔 셈의 끝점 자세 (4×4 [m])"""
        self.true: Callable[[Any], Any] = lambda T: T
        """팔 셈의 끝점이 그 자세일 때 손가락이 참으로 있는 자세"""
        self.rng = np.random.default_rng(0)
        self.hung = 0
        """사람이 도구를 통 위에 도로 걸쳐 둔 횟수"""

    def put_rack(
        self, rack: Any, now: Callable[[], Any], true: Callable[[Any], Any], seed: int = 0
    ) -> None:
        """통을 둔다: 도구는 그 위에 걸쳐 있다."""
        self.rack, self.now, self.true = rack, now, true
        self.rng = np.random.default_rng(seed + 7100)
        self.tool = RACK if rack.hung is not None else PERSON

    def drop(self, why: str) -> None:
        self.drops.append(why)
        self.say(f"[참] 도구를 떨어뜨렸다: {why}")
        self.tool, self.caught = PERSON, False  # 사람이 줍는다
        if self.rack is not None:
            self.rack.hung = None

    def hang(self) -> None:
        """사람이 받은 도구를 통 위에 도로 걸쳐 둔다 (대충)."""
        if self.rack is not None:
            self.rack.hang_anyhow(self.rng)
            self.tool, self.hung = RACK, self.hung + 1
            self.say("[참] 사람이 도구를 통 위에 걸쳐 두었다")

    def pressed(self) -> None:
        """사람이 잠금의 말대로 하고 눌렀다."""
        told, self.told = self.told, ""
        if "끼우고" in told:
            if not self.forgets():
                self.tool, self.caught = LOOSE, True
                if self.rack is not None:
                    self.rack.hung = None  # 통에서 집어 끼웠다
        elif "빼" in told:
            if self.tool == LOOSE:
                self.tool, self.caught = PERSON, False
                self.hang()
        elif "도구를 잡고" in told:
            self.caught = self.tool not in (PERSON, RACK)

    def closing(self, what: str) -> None:
        if self.tool == GRIPPED:
            rack, rest = self.rack, None
            if rack is not None and not self.caught:
                rest = rack.rests(tool_of(self.true(self.now())))
            if rack is not None and rest is not None:
                self.tool, rack.hung = RACK, rest
            elif self.caught:
                self.tool = LOOSE
            else:
                self.drop(f"사람이 잡지 않았는데 {what}")
        self.sure = False

    def guarded(self, q: GuardedLine) -> Any:
        """통이 있을 때의 지킴이 직선: 모은 손가락이 걸친 도구의 머리에 닿거나, 문 도구가 통이나 책상에 닿으면 거기서 선다."""
        a, b = self.now(), q.to.to_matrix()
        start, end = self.true(a), self.true(b)
        s = None
        if self.tool == RACK:
            s = self.rack.struck(start, end)
        elif self.tool == GRIPPED:
            s = self.rack.lands(tool_of(start), tool_of(end))
        if s is None:
            return self.answer(q)
        T = b.copy()
        T[:3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * s
        reply = self.answer(q.model_copy(update={"to": Pose.from_matrix(T)}))
        return Guarded(tcp=reply.tcp, tripped=True, load_change_percent=q.load_change_percent + 5.0)

    def __call__(self, q: Any) -> Any:
        if isinstance(q, Lock):
            self.told = q.reason
        if isinstance(q, Rest):
            if self.sure or self.block():
                raise Refused(q, "bad_state", HOLDS)
            self.closing("쉬러 갔다 (그리퍼를 닫는다)")
        if isinstance(q, Grip) and q.action != "expand":
            self.closing("손가락을 오므렸다")
        if isinstance(q, PathTo | Line | GuardedLine | Wake | Rest) and self.tool == LOOSE:
            self.drop("닫힌 손가락에 걸친 채 팔을 움직였다")
        if isinstance(q, GuardedLine) and self.rack is not None:
            reply = self.guarded(q)
        else:
            reply = self.answer(q)
        if isinstance(q, WaitUnlock):
            self.pressed()
        rack = self.rack
        if isinstance(q, Grip) and q.action == "expand" and self.tool == RACK and rack is not None:
            if rack.bites(self.true(self.now())):
                self.tool, rack.hung = LOOSE, None  # 홈 안에서 벌린다: 아래와 같이 물린다
        if isinstance(q, Grip) and q.action == "expand" and self.tool == LOOSE:
            # 물리는 것을 보고 사람은 손을 뗀다
            width = min(q.width_mm, WALL_MM)
            self.tool, self.caught = GRIPPED, False
            self.sure = q.width_mm - width > SAME_MM and not self.doubts()
            return Gripped(holding=self.sure, width_mm=width)
        return reply
