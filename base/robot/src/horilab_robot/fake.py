"""시험용 가짜 로봇 (jenga 0003의 8): 로봇 포트의 물음에 정한 대로 답한다. 기구학은 흉내 내지 않는다.

- 이름 자세의 끝점은 표(`poses`)로 받는다. 표에 없는 이름이나 관절 각으로 가면 끝점을 모른다.
- IK 물음은 시험이 준 풀이(`ik`)로 답한다. 없으면 가짜 기구학(`tool_q`: J6만 도구 x의 방향, 나머지 0)이다. 상태의 관절
  각도 그 셈이다. 방향 조건과 블렌드는 보지 않는다.
- 사슬 물음은 움직이지 않고, 시험이 준 판정(`chain_ok`)이 지나게 하면 모든 걸음이 지난다. 없으면 늘 지난다.
- 직선은 끝점을 그 자세로 옮긴다. 지킴이 있는 직선은 세상(`World`)이 그 움직임대로 바뀌며 서는 곳과 부하를 낸다.
- 그리퍼의 잡기와 풀기는 세상에 알린다. 세상이 없으면 잡히는 것이 없다.
- 서보 온도는 움직임 물음마다 정한 만큼 오르고, 쉬는 동안 기다리면 정한 빠르기로 내린다. 쉬는 기준에 닿으면 과열
  보호 정지로 선다.
- 시각(`time_s`)은 기다림만큼, 움직임 물음마다 `motion_s`만큼, 잠금이 풀리기를 기다리면 `human_s`만큼 간다.
- 시험이 정한 차례의 움직임 물음에서 선다 (`stops`). 갈 곳을 준 일어나기도 움직임 물음이다. 잠금 동안, 조종권이 없을
  때, 쉬는 동안 움직이라고 하거나 쥔 것 없이 풀라고 하면 흐름이 틀린 것이라 AssertionError를 낸다.
- 잠금이 풀리기를 기다리면 `human`을(그 기다림의 한가운데 시각에), 멈춤 뒤 이어 가기를 기다리면 `on_resume`을 부른다.
  시험은 거기서 사람이 하는 일(블록 채우기, 탑 고치기, 사람 차례의 수)을 세상에 한다.
"""

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Ask, Note, Noted, Pose, Wait, Waited
from horilab_robot.asks import (
    Attach,
    Box,
    Chain,
    Checked,
    Detach,
    Done,
    Goal,
    Grip,
    GripAction,
    Gripped,
    Guarded,
    GuardedLine,
    Ik,
    Joints,
    Line,
    Lock,
    Locked,
    Moved,
    Named,
    PathTo,
    ReadState,
    Rest,
    Resume,
    RobotState,
    SceneSet,
    Solved,
    StepChecked,
    StopCause,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    Wake,
)

MM = 1e-3
SERVOS = 7
"""관절 J1~J6과 그리퍼."""


class World(Protocol):
    """가짜 로봇이 움직이는 세상. 자세는 셀 좌표계의 4×4 행렬, 길이는 m다."""

    def grasp(self, tcp: NDArray[np.float64], action: GripAction, width: float) -> float | None:
        """손가락이 tcp에서 action으로 width를 향해 갈 때 막혀 서는 폭. 잡히는 것이 없으면 None."""
        ...

    def release(self, tcp: NDArray[np.float64]) -> None:
        """쥔 것을 tcp에서 놓는다."""
        ...

    def guard(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        width: float,
        limit_percent: float,
    ) -> tuple[float | None, float | None]:
        """끝점이 start에서 end로 곧게 가는 지킴이 있는 직선 (손가락 열림 폭 width [m], 서는 기준 limit_percent [%]).
        세상을 그 움직임대로 바꾸고 (선 곳의 0~1 비율, 가장 크게 바뀐 부하 [%])를 낸다. 끝까지 가면 비율이 None,
        부하를 흉내 내지 않으면 부하가 None이다."""
        ...


def tool_q(T: NDArray[np.float64]) -> list[float]:
    """가짜 기구학의 관절 각 [°]: J6만 도구 x의 셀 xy 방향이고 나머지는 0이다. 도구 축 둘레 반 바퀴 돌린 두 자세는 J6가
    180° 다르다 (손목을 덜 돌리는 쪽 고르기를 시험한다)."""
    return [0.0, 0.0, 0.0, 0.0, 0.0, math.degrees(math.atan2(float(T[1, 0]), float(T[0, 0])))]


def between(start: NDArray[np.float64], end: NDArray[np.float64], f: float) -> NDArray[np.float64]:
    """start에서 end로 f만큼 간 자세 (방향은 end)."""
    T = end.copy()
    T[:3, 3] = start[:3, 3] + f * (end[:3, 3] - start[:3, 3])
    return T


class FakeRobot:
    """가짜 로봇. `answer`가 물음 하나에 답한다."""

    def __init__(
        self,
        *,
        world: World | None = None,
        poses: dict[str, Pose] | None = None,
        temp_c: float = 35.0,
        temp_warn_c: float = 45.0,
        temp_rest_c: float = 50.0,
        ambient_c: float = 25.0,
        heat_per_motion_c: float = 0.0,
        cool_per_s_c: float = 0.0,
        motion_s: float = 0.0,
        human_s: float = 0.0,
        stops: dict[int, StopCause] | None = None,
        human: Callable[[str], None] | None = None,
        on_resume: Callable[[StopCause], None] | None = None,
        ik: Callable[[Ik], list[list[float]]] | None = None,
        chain_ok: Callable[[Chain], bool] | None = None,
        max_asks: int = 100_000,
    ) -> None:
        self.world = world
        self.poses = dict(poses or {})
        self.ik = ik
        """IK 물음의 풀이: 관절 한계 안의 해를 기준에 가까운 차례로"""
        self.chain_ok = chain_ok
        """사슬 물음의 판정: 거짓이면 첫 걸음에서 막힌다"""
        self.temp_c = [temp_c] * SERVOS
        self.temp_warn_c = temp_warn_c
        self.temp_rest_c = temp_rest_c
        self.ambient_c = ambient_c
        self.heat_per_motion_c = heat_per_motion_c
        self.cool_per_s_c = cool_per_s_c
        self.motion_s = motion_s
        """움직임 물음 하나에 가는 시각 [s]"""
        self.human_s = human_s
        """잠금이 풀리기를 기다리면 가는 시각 [s]: 사람이 하는 동안"""
        self.stops: dict[int, StopCause] = dict(stops or {})
        """움직임 물음의 차례(1부터) → 그때 서는 까닭"""
        self.human = human
        self.on_resume = on_resume
        self.max_asks = max_asks

        self.tcp: NDArray[np.float64] | None = None
        self.at: str | None = None
        """마지막으로 길 찾아 간 이름 자세. 그 뒤 움직였으면 없다"""
        self.holding = False
        self.width_mm = 0.0
        self.locked: str | None = None
        """걸린 잠금의 까닭"""
        self.control = True
        self.resting = False
        self.time_s = 0.0
        self.motions = 0
        self.log: list[Ask] = []
        self.locks: list[tuple[str, str | None]] = []
        """걸린 잠금마다 (까닭, 그때의 이름 자세)"""
        self.scene: dict[str, dict[str, Box]] = {}
        self.attached: dict[str, Box] = {}

    def answer(self, q: Ask) -> object:
        """물음 하나에 답한다."""
        self.log.append(q)
        assert len(self.log) <= self.max_asks, "흐름이 끝나지 않는다 (물음이 너무 많다)"
        if isinstance(q, PathTo | Line | GuardedLine):
            return self._move(q)
        if isinstance(q, Grip):
            return self._grip(q)
        if isinstance(q, SceneSet):
            self.scene[q.group] = dict(q.boxes)
            return Done()
        if isinstance(q, Attach):
            for boxes in self.scene.values():
                boxes.pop(q.name, None)
            self.attached[q.name] = q.box
            return Done()
        if isinstance(q, Detach):
            assert q.name in self.attached, f"붙이지 않은 것을 떼라고 했다: {q.name}"
            self.scene.setdefault(q.group, {})[q.name] = self.attached.pop(q.name)
            return Done()
        if isinstance(q, Lock):
            self.locked = q.reason
            self.locks.append((q.reason, self.at))
            return Locked(t_ms=self.now_ms())
        if isinstance(q, WaitUnlock):
            if self.locked is not None:
                self.time_s += self.human_s / 2
                if self.human is not None:
                    self.human(self.locked)
                self.time_s += self.human_s / 2
                self.locked = None
            return Unlocked(t_ms=self.now_ms())
        if isinstance(q, Resume):
            if self.on_resume is not None:
                self.on_resume(q.cause)
            if q.cause == "takeover":
                self.locked = None
            if q.cause == "heat":
                self.temp_c = [min(t, self.temp_warn_c - 5.0) for t in self.temp_c]
            return Done()
        if isinstance(q, TakeControl):
            self.control = True
            return Done()
        if isinstance(q, ReadState):
            q_now: list[float | None] | None = None if self.tcp is None else list(tool_q(self.tcp))
            return RobotState(
                tcp=None if self.tcp is None else Pose.from_matrix(self.tcp),
                q_deg=q_now,
                holding=self.holding,
                temp_c=list(self.temp_c),
                temp_warn_c=self.temp_warn_c,
                temp_rest_c=self.temp_rest_c,
            )
        if isinstance(q, Rest):
            self._may_move(q)
            assert not self.holding, "쥔 채 쉬러 가라고 했다"
            self.resting, self.tcp, self.at = True, None, None
            return Done()
        if isinstance(q, Wake):
            assert self.resting, "쉬지 않는데 일어나라고 했다"
            self.resting = False
            self._may_move(q)
            if q.to is not None:
                self._motion(q)
                self._go(q.to)
            return Done()
        if isinstance(q, Wait):
            self.time_s += q.seconds
            if self.resting:
                drop = self.cool_per_s_c * q.seconds
                self.temp_c = [max(self.ambient_c, t - drop) for t in self.temp_c]
            return Waited()
        if isinstance(q, Note):
            return Noted()  # 실행기처럼 받아 두기만 한다 (시험은 log에서 본다)
        if isinstance(q, Ik):
            solutions = [tool_q(q.pose.to_matrix())] if self.ik is None else self.ik(q)
            return Solved(q_deg=solutions if q.every else solutions[:1])
        if isinstance(q, Chain):
            if self.chain_ok is None or self.chain_ok(q):
                return Checked(passed=True, steps=[StepChecked(ok=True) for _ in q.steps])
            return Checked(passed=False, steps=[StepChecked(ok=False, why="가짜 사슬 판정")])
        raise TypeError(f"가짜 로봇이 모르는 물음이다: {type(q).__name__}")

    def now_ms(self) -> int:
        """가짜 시각 [ms]."""
        return round(self.time_s * 1000)

    def _may_move(self, q: Ask) -> None:
        assert self.locked is None, f"잠금 중에 움직이라고 했다: {type(q).__name__}"
        assert self.control, f"조종권 없이 움직이라고 했다: {type(q).__name__}"
        assert not self.resting, f"쉬는 동안 움직이라고 했다: {type(q).__name__}"

    def _stop(self, cause: StopCause, q: Ask) -> None:
        if isinstance(q, Line | GuardedLine) and self.tcp is not None:
            self.tcp = between(self.tcp, q.to.to_matrix(), 0.5)
        self.at = None
        self.control = False
        if cause == "takeover":
            self.locked = "사람 끼어들기"
        raise Stopped(cause, q)

    def _motion(self, q: Ask) -> None:
        """움직임 물음 하나: 서보를 데우고 시각을 보내며, 시험이 정한 차례이거나 쉬는 기준에 닿으면 선다."""
        self.motions += 1
        self.time_s += self.motion_s
        self.temp_c = [t + self.heat_per_motion_c for t in self.temp_c]
        cause = self.stops.pop(self.motions, None)
        if cause is not None:
            self._stop(cause, q)
        if max(self.temp_c) >= self.temp_rest_c:
            self._stop("heat", q)

    def _go(self, goal: Goal) -> None:
        """길 찾아 goal에 간다."""
        if isinstance(goal, Named):
            pose = self.poses.get(goal.name)
            self.tcp, self.at = (None if pose is None else pose.to_matrix()), goal.name
        elif isinstance(goal, Joints):
            self.tcp, self.at = None, None
        else:
            self.tcp, self.at = goal.pose.to_matrix(), None

    def _move(self, q: PathTo | Line | GuardedLine) -> Moved | Guarded:
        self._may_move(q)
        self._motion(q)
        if isinstance(q, PathTo):
            self._go(q.to)
            return Moved(tcp=None if self.tcp is None else Pose.from_matrix(self.tcp))
        end = q.to.to_matrix()
        self.at = None
        if isinstance(q, Line):
            self.tcp = end
            return Moved(tcp=q.to)
        start = self.tcp
        f, load = None, None
        if self.world is not None and start is not None:
            f, load = self.world.guard(start, end, self.width_mm * MM, q.load_change_percent)
        self.tcp = end if f is None or start is None else between(start, end, f)
        return Guarded(
            tcp=Pose.from_matrix(self.tcp), tripped=f is not None, load_change_percent=load
        )

    def _grip(self, q: Grip) -> Gripped:
        self._may_move(q)
        if q.action == "move":
            assert not self.holding, "쥔 채 그리퍼 폭을 옮기라고 했다 (풀기는 release다)"
            self.width_mm = q.width_mm
        elif q.action in ("expand", "close"):
            assert not self.holding, "쥔 채 다시 잡으라고 했다"
            blocked = None
            if self.world is not None and self.tcp is not None:
                blocked = self.world.grasp(self.tcp, q.action, q.width_mm * MM)
            self.holding = blocked is not None
            self.width_mm = q.width_mm if blocked is None else blocked / MM
        else:
            assert self.holding, "쥔 것이 없는데 풀라고 했다 (폭을 옮기는 것은 move다)"
            if self.world is not None and self.tcp is not None:
                self.world.release(self.tcp)
            self.holding = False
            self.width_mm = q.width_mm
        return Gripped(holding=self.holding, width_mm=self.width_mm)
