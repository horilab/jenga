"""시뮬레이션 길 (0003의 9의 걸음 3): 움직임은 버스(시뮬레이션 컨트롤러와 로봇 모듈)로 보내고, 블록과 닿음은 블록 세상
(`jenga_skills.fake.FakeWorld`)이 흉내 낸다.

horibot 시뮬레이션에는 블록과 손가락이 없다 (블록을 싣는 시뮬레이션 입구는 horibot 0050의 13에 계획만 있다). 그래서
닿음이 드는 물음만 블록 세상으로 답하고 나머지(길 찾아 가기, 직선, 장면, 붙이기, IK, 사슬 …)는 버스로 보낸다.

- 지킴이 직선: 블록 세상이 닿는 곳을 셈해, 닿는 곳까지(닿지 않으면 끝까지) 같은 빠르기의 직선을 버스로 보낸다. 움직임
  시간은 그대로 든다. 시뮬레이션의 지킴이는 쓰지 않는다: 빈 공중에서도 가속 부하로 걸린다 (2026-12-09 리허설).
- 벌려·닫아 잡기와 풀기: 블록 세상이 잡는지·푸는지 정하고, 그리퍼는 그 폭으로 옮긴다 (시뮬레이션 그리퍼는 닫으면 0까지
  간다).
- 잠금과 잠금 풀기: 가짜 사람이 블록 세상에 한다 (집는 자리 채우기 등). 컨트롤러는 잠그지 않는다.
- 상태: 쥔 것은 블록 세상으로 답한다.
- 블록 세상은 보낸 끝점 자세(끝점 자세로 간 길 찾기, 직선, 닿는 곳)로 셈한다: 시뮬레이션 팔이 알리는 끝점은 명령한 자세에서
  몇 mm 비켜(2026-12-09 시뮬레이션 판: 홈을 잡은 깊이가 6.5 ~ 10.2 mm로 흩어져 닿음을 놓쳤다), 블록 세상의 셈과 어긋난다.
  팔의 정밀도는 실물 판이 본다. 이름 자세나 관절 각으로 간 뒤에는 알린 끝점을 쓴다.
- 보라: 참값 인식(`jenga_skills.fake.FakePerception`에 흩어짐을 준 것)이 블록 세상의 블록에 치우침과 흩어짐을 얹어
  답한다 (값 파일 [sim]).

이것으로 안 보이는 것: 블록이 미끄러지거나 밀리거나 쓰러지는 것, 손가락과 홈의 실제 닿음, 서보 부하. 실물 판과 horibot
시뮬레이션 입구의 몫이다.
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Ask, Pose
from horilab_robot import (
    Go,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Lock,
    Locked,
    Moved,
    PathTo,
    ReadState,
    Rest,
    RobotState,
    ToPose,
    Unlocked,
    WaitUnlock,
    Wake,
)
from jenga_msgs import Look
from jenga_skills.fake import FakePerception, FakeWorld

MM = 1e-3
STILL = 1e-5
"""닿는 곳이 출발점에서 이만큼 [m] 안이면 움직이지 않는다"""


class Moves(Protocol):
    """버스로 보내는 쪽 (`horilab_robot.bus.BusRobot`)."""

    def answer(self, q: Ask) -> object: ...

    def tcp(self) -> Pose | None: ...


class SimRobot:
    """시뮬레이션 길의 로봇: `answer`를 실행기에 준다."""

    def __init__(
        self,
        moves: Moves,
        world: FakeWorld,
        *,
        human: Callable[[str], None],
        perception: FakePerception,
        clock: Callable[[], int],
    ) -> None:
        self.moves = moves
        self.world = world
        self.human = human
        self.perception = perception
        self.clock = clock
        """버스 시각 [ms]"""
        self.width_mm = 0.0
        """보낸 그리퍼 폭 [mm]"""
        self.locked: str | None = None
        self.locks: list[str] = []
        self.commanded: NDArray[np.float64] | None = None
        """마지막으로 보낸 끝점 자세 (모르면 없다: 알린 끝점을 쓴다)"""

    def answer(self, q: Ask) -> object:
        """물음 하나에 답한다."""
        if isinstance(q, Look):
            return self.perception.answer(q)
        if isinstance(q, GuardedLine):
            return self._guarded(q)
        if isinstance(q, Grip):
            return self._grip(q)
        if isinstance(q, Lock):
            self.locked = q.reason
            self.locks.append(q.reason)
            return Locked(t_ms=self.clock())
        if isinstance(q, WaitUnlock):
            if self.locked is not None:
                self.human(self.locked)
                self.locked = None
            return Unlocked(t_ms=self.clock())
        if isinstance(q, ReadState):
            state = self.moves.answer(q)
            assert isinstance(state, RobotState)
            return state.model_copy(update={"holding": self.world.held is not None})
        reply = self.moves.answer(q)
        if isinstance(q, PathTo | Go):
            self.commanded = q.to.pose.to_matrix() if isinstance(q.to, ToPose) else None
        elif isinstance(q, Line):
            self.commanded = q.to.to_matrix()
        elif isinstance(q, Wake | Rest):
            self.commanded = None
        return reply

    def _tcp(self) -> NDArray[np.float64]:
        if self.commanded is not None:
            return self.commanded
        tcp = self.moves.tcp()
        if tcp is None:
            raise RuntimeError("끝점을 모른다: 시뮬레이션 길은 끝점으로 닿음을 셈한다")
        return tcp.to_matrix()

    def _guarded(self, q: GuardedLine) -> Guarded:
        start, end = self._tcp(), q.to.to_matrix()
        f, load = self.world.guard(start, end, self.width_mm * MM, q.load_change_percent)
        stop = end.copy()
        if f is not None:
            stop[:3, 3] = start[:3, 3] + f * (end[:3, 3] - start[:3, 3])
        tcp = Pose.from_matrix(stop)
        if np.linalg.norm(stop[:3, 3] - start[:3, 3]) > STILL:
            moved = self.moves.answer(
                Line(
                    to=tcp,
                    speed_mm_s=q.speed_mm_s,
                    allowed=q.allowed,
                    margins=q.margins,
                    keep=q.keep,
                    exit_to=q.exit_to,
                )
            )
            assert isinstance(moved, Moved)
        self.commanded = stop
        return Guarded(tcp=tcp, tripped=f is not None, load_change_percent=load)

    def _grip(self, q: Grip) -> Gripped:
        if q.action == "move":
            reply = self.moves.answer(q)
            self.width_mm = q.width_mm
            assert isinstance(reply, Gripped)
            return reply
        tcp = self._tcp()
        holding = False
        width = q.width_mm
        if q.action in ("expand", "close"):
            blocked = self.world.grasp(tcp, q.action, q.width_mm * MM)
            if blocked is not None:
                holding, width = True, blocked / MM
        else:
            self.world.release(tcp)
        self.moves.answer(Grip(action="move", width_mm=width))
        self.width_mm = width
        return Gripped(holding=holding, width_mm=width)
