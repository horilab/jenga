"""버스 어댑터 (jenga 0003의 9의 단계 5, horibot 0050): 로봇 포트의 물음을 horibot 로봇 모듈의 버스 명령으로 옮긴다.

- `horibot_bus.Robot` 하나(세션, 임대 신호, 받은 상태와 이벤트)를 받아 쓴다. 처음 조종권 받기와 닫기는 부르는 쪽이
  한다 (세션과 도우미는 `with`로 연다: 닫지 않고 죽으면 프로세스가 끝나지 않는다, horibot 0050의 12).
- 움직이는 물음은 보내고 끝 이벤트까지 기다린다. 받지 않으면 움직이지 않은 것이다: 장면이나 컨트롤러에 막혔으면
  `Blocked`, 그 밖이면 `Refused`. 끝내지 못하면 그때의 상태로 멈춤의 갈래를 가려 `Stopped`를 던진다.
- 벌려 잡기·닫아 잡기가 막히지 않고 그 폭에 닿으면(못 잡음) 팔이 멀쩡할 때는 멈춤이 아니라 `Gripped(holding=False)`다.
  잡았는지의 판단은 흐름이 사진으로 한다 (컨트롤러의 "못 잡았다"만으로 손가락을 모으지 않는다).
- 길 찾아 가기는 길 물음의 경유 자세를 그대로 간다. 정밀하게 서기면 길 물음의 답에 다가가는 자리가 이미 들어 있어
  이동에는 다시 붙이지 않는다. 블렌드(`blend_mm`)는 그 경유 자세 묶음에 싣고, 방향 조건(`keep`)은 길 물음과 이동에
  같이 싣는다 (찾은 길과 간 길을 같은 조건으로 본다).
- 방향 조건의 좌표계는 붙인 물체 이름이다 (포트는 "쥔 물체"라고만 한다).
- 닿아도 되는 짝의 물체 쪽이 이 어댑터가 비운 묶음(물체가 없는 묶음)이면 그 짝은 보내지 않는다: 닿을 것이 없고, 로봇
  모듈은 장면에 없는 이름을 받지 않는다 (2026-12-09 시뮬레이션 판: 첫 블록을 놓을 때 빈 탑 묶음). 한 번도 넣지 않은
  이름은 그대로 보내 로봇 모듈이 틀린 이름을 알린다.
- 장면의 물체는 이 어댑터가 받은 여유(`margin_mm`)로 넣는다: 포트의 상자에는 여유가 없다. 이동 하나만 다른 여유가
  필요하면 물음에 싣는다 (`Margin`, 버스의 MarginOverride).
- 붙이기·떼기는 로봇 모듈이 팔이 다 선 뒤(도는 명령과 줄에 선 명령이 없을 때)에만 받아서, 상태가 그렇게 보일 때까지
  기다렸다 보낸다.
- 기다리는 상한은 벽시계다 (`horibot_bus`와 같다): 멈춘 것을 알아채는 마지막 상한이다. 기다림(`Wait`)은 버스 시각으로
  잰다 (시뮬레이션은 시뮬레이션 시각).
- 젠가를 모른다.
"""

import time
from collections.abc import Callable
from typing import Protocol

from horibot_bus import bus
from horibot_bus.robot import NotDone
from horibot_bus.robot import Refused as BusRefused

from horilab_msgs import Ask, Pose, Wait, Waited
from horilab_robot.asks import (
    Attach,
    Blocked,
    Chain,
    ChainStep,
    Checked,
    Contact,
    Detach,
    Done,
    Go,
    Goal,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Ik,
    Joints,
    Keep,
    Line,
    Lock,
    Locked,
    Margin,
    Moved,
    Named,
    PathTo,
    ReadState,
    Refused,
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

FINGERS = "손가락"
"""버스에서 그리퍼의 두 손가락을 가리키는 이름 (horibot 0050의 5)"""

MOVE_TIMEOUT_S = 600.0
"""움직이는 물음의 끝을 기다리는 상한 [s]: 느린 지킴이 직선(3 mm/s로 100 mm면 33 s)과 일어나기·쉬러 가기도 든다"""

STATE_TIMEOUT_S = 10.0
"""상태에 바뀐 것이 보이기를 기다리는 상한 [s] (잠금이 걸림 등)"""

HUMAN_TIMEOUT_S = 24 * 3600.0
"""사람을 기다리는 상한 [s] (잠금 풀기, 이어서): 사람이 할 때까지 기다린다"""


class BusLike(Protocol):
    """어댑터가 쓰는 `horibot_bus.Robot`의 몫 (시험은 가짜로 바꿔 끼운다)."""

    @property
    def state(self) -> bus.RobotState | None: ...

    @property
    def clock_ms(self) -> int | None: ...

    def info(self, timeout: float = 2.0) -> bus.RobotInfo: ...

    def wait_state(
        self, match: Callable[[bus.RobotState], bool], timeout: float
    ) -> bus.RobotState: ...

    def take_control(self, app: str) -> None: ...

    def lock(self, reason: str) -> None: ...

    def move(
        self,
        motion: bus.JointMove | bus.LineMove | bus.WaypointsMove,
        *,
        touch: list[bus.TouchPair] | None = None,
        margins: list[bus.MarginOverride] | None = None,
        precise: bool = False,
        keep: bus.Keep | None = None,
    ) -> tuple[int, bus.MovePlan]: ...

    def wait_done(self, request_id: int, timeout: float) -> bus.RequestDoneEvent: ...

    def path(
        self,
        to: bus.JointsGoal | bus.PoseGoal | bus.NamedGoal,
        *,
        start: bus.JointsGoal | bus.NamedGoal | None = None,
        search: bool = True,
        touch: list[bus.TouchPair] | None = None,
        margins: list[bus.MarginOverride] | None = None,
        precise: bool = False,
        fingers_mm: float | None = None,
        keep: bus.Keep | None = None,
    ) -> tuple[bus.PathAnswer, str | None]: ...

    def ik(
        self, pose: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]: ...

    def chain(
        self,
        steps: list[
            bus.ChainMoveStep | bus.ChainFingersStep | bus.ChainAttachStep | bus.ChainDetachStep
        ],
        *,
        start: bus.JointsGoal | bus.NamedGoal | None = None,
        fingers_mm: float | None = None,
    ) -> bus.ChainAnswer: ...

    def gripper(
        self, command: bus.GripperOpenCmd | bus.GripperGraspCmd | bus.GripperReleaseCmd
    ) -> int: ...

    def wake(self, to: bus.JointsGoal | bus.PoseGoal | bus.NamedGoal | None = None) -> int: ...

    def rest(self) -> int: ...

    def scene_add(self, objects: list[bus.SceneObject]) -> str: ...

    def scene_group(self, group: str, objects: list[bus.SceneObject]) -> str: ...

    def scene_attach(
        self, name: str, mass_g: float, center_mm: list[float] | None = None
    ) -> str: ...

    def scene_detach(self, name: str) -> str: ...

    def scene(self, timeout: float = 2.0) -> bus.SceneState: ...


def to_bus_pose(pose: Pose) -> bus.Pose:
    return bus.Pose(xyz_mm=list(pose.xyz_mm), quat_xyzw=list(pose.quat_xyzw))


def from_bus_pose(pose: bus.Pose) -> Pose:
    return Pose(xyz_mm=list(pose.xyz_mm), quat_xyzw=list(pose.quat_xyzw))


def to_bus_goal(goal: Goal) -> bus.NamedGoal | bus.JointsGoal | bus.PoseGoal:
    if isinstance(goal, Named):
        return bus.NamedGoal(name=goal.name)
    if isinstance(goal, Joints):
        return bus.JointsGoal(q_deg=list(goal.q_deg))
    near = None if goal.near_deg is None else list(goal.near_deg)
    return bus.PoseGoal(
        xyz_mm=list(goal.pose.xyz_mm), quat_xyzw=list(goal.pose.quat_xyzw), near_deg=near
    )


def to_bus_start(start: Joints | Named | None) -> bus.JointsGoal | bus.NamedGoal | None:
    if start is None:
        return None
    if isinstance(start, Named):
        return bus.NamedGoal(name=start.name)
    return bus.JointsGoal(q_deg=list(start.q_deg))


def describe_blocked(blocked: bus.Blocked) -> str:
    """막힌 곳을 사람이 읽는 글로."""
    return (
        f"{blocked.arm} ↔ {blocked.other} {blocked.distance_mm:.1f} mm "
        f"(여유 {blocked.margin_mm:.1f} mm, 길의 {blocked.along * 100:.0f} %)"
    )


class BusRobot:
    """버스 어댑터. `answer`가 물음 하나에 답한다 (가짜 로봇과 같은 입구)."""

    def __init__(
        self,
        robot: BusLike,
        *,
        app: str,
        margin_mm: float,
        move_timeout_s: float = MOVE_TIMEOUT_S,
        human_timeout_s: float = HUMAN_TIMEOUT_S,
    ) -> None:
        self.robot = robot
        self.app = app
        """응용 자세의 이름 공간 (조종권을 받을 때 댄다)"""
        self.margin_mm = margin_mm
        """장면에 넣는 물체의 여유 [mm]"""
        self.move_timeout_s = move_timeout_s
        self.human_timeout_s = human_timeout_s
        self.held: str | None = None
        """도구에 붙인 물체의 이름"""
        self.groups: dict[str, set[str]] = {}
        """이 어댑터가 장면에 넣은 묶음 → 그 묶음의 물체 이름 (붙인 물체는 빠진다)"""

    def tcp(self) -> Pose | None:
        """받은 상태의 끝점 (모르면 없다): 감싸는 쪽(시뮬레이션 길)이 이동 앞뒤의 자리를 읽는다."""
        return self._tcp()

    def answer(self, q: Ask) -> object:
        """물음 하나에 답한다."""
        if isinstance(q, PathTo):
            return self._path_to(q)
        if isinstance(q, Go):
            motion = bus.JointMove(to=to_bus_goal(q.to), speed_percent=q.speed_percent)
            return self._moved(q, motion, q.allowed, q.margins, q.keep, precise=q.precise)
        if isinstance(q, Line):
            motion = bus.LineMove(to=self._pose_goal(q.to), speed_mm_s=q.speed_mm_s)
            return self._moved(q, motion, q.allowed, q.margins, q.keep)
        if isinstance(q, GuardedLine):
            return self._guarded(q)
        if isinstance(q, Grip):
            return self._grip(q)
        if isinstance(q, Chain):
            return self._chain(q)
        if isinstance(q, SceneSet):
            objects = [
                self._object(name, box.pose, box.size_mm, q.group) for name, box in q.boxes.items()
            ]
            self._call(q, lambda: self.robot.scene_group(q.group, objects))
            self.groups[q.group] = set(q.boxes)
            return Done()
        if isinstance(q, Attach):
            self._wait_still()
            # 붙인 물체는 묶음에 남으면 묶음을 바꿀 때 같이 빠진다: 묶음 없이 다시 넣고 붙인다
            for names in self.groups.values():
                names.discard(q.name)
            obj = self._object(q.name, q.box.pose, q.box.size_mm, None)
            self._call(q, lambda: self.robot.scene_add([obj]))
            self._call(q, lambda: self.robot.scene_attach(q.name, q.mass_g))
            self.held = q.name
            return Done()
        if isinstance(q, Detach):
            return self._detach(q)
        if isinstance(q, Lock):
            self._call(q, lambda: self.robot.lock(q.reason))
            state = self.robot.wait_state(
                lambda s: s.controller is not None and s.controller.lock is not None,
                STATE_TIMEOUT_S,
            )
            assert state.controller is not None and state.controller.lock is not None
            return Locked(t_ms=state.controller.lock.since_ms)
        if isinstance(q, WaitUnlock):
            self.robot.wait_state(
                lambda s: s.controller is not None and s.controller.lock is None,
                self.human_timeout_s,
            )
            return Unlocked(t_ms=self.robot.clock_ms or 0)
        if isinstance(q, Resume):
            self.robot.wait_state(self._can_resume, self.human_timeout_s)
            return Done()
        if isinstance(q, TakeControl):
            self._call(q, lambda: self.robot.take_control(self.app))
            return Done()
        if isinstance(q, ReadState):
            return self._read_state()
        if isinstance(q, Rest):
            self._run(q, lambda: self._call(q, self.robot.rest))
            return Done()
        if isinstance(q, Wake):
            to = None if q.to is None else to_bus_goal(q.to)
            self._run(q, lambda: self._call(q, lambda: self.robot.wake(to)))
            return Done()
        if isinstance(q, Wait):
            self._wait(q.seconds)
            return Waited()
        if isinstance(q, Ik):
            near = None if q.near_deg is None else list(q.near_deg)
            found = self._call(
                q, lambda: self.robot.ik(to_bus_pose(q.pose), near_deg=near, every=q.every)
            )
            return Solved(q_deg=[list(s) for s in found])
        raise TypeError(f"버스 어댑터가 모르는 물음이다: {type(q).__name__}")

    # 움직임

    def _path_to(self, q: PathTo) -> Moved:
        touch = self._touch(q.allowed, self.held)
        margins = self._margins(q.margins)
        keep = self._keep(q.keep, self.held)
        found, why = self._call(
            q,
            lambda: self.robot.path(
                to_bus_goal(q.to), touch=touch, margins=margins, precise=q.precise, keep=keep
            ),
        )
        if not found.found:
            raise self._blocked(q, why or "길이 없다", found.blocked)
        motion = bus.WaypointsMove(
            q_deg=[list(p) for p in found.waypoints_deg], blend_mm=q.blend_mm
        )
        # 정밀하게 서기의 다가가는 자리는 경유 자세에 이미 들어 있다
        return self._moved(q, motion, q.allowed, q.margins, q.keep)

    def _moved(
        self,
        q: Ask,
        motion: bus.JointMove | bus.LineMove | bus.WaypointsMove,
        allowed: list[Contact],
        margins: list[Margin],
        keep: Keep | None,
        *,
        precise: bool = False,
    ) -> Moved:
        touch = self._touch(allowed, self.held)
        over = self._margins(margins)
        kept = self._keep(keep, self.held)
        self._run(q, lambda: self._send_move(q, motion, touch, precise, over, kept))
        return Moved(tcp=self._tcp())

    def _guarded(self, q: GuardedLine) -> Guarded:
        guard = bus.Guard(load_change_percent=q.load_change_percent, then=bus.GuardHold())
        motion = bus.LineMove(to=self._pose_goal(q.to), speed_mm_s=q.speed_mm_s, guard=guard)
        touch = self._touch(q.allowed, self.held)
        over = self._margins(q.margins)
        kept = self._keep(q.keep, self.held)
        done = self._run(q, lambda: self._send_move(q, motion, touch, False, over, kept))
        tcp = self._tcp()
        assert tcp is not None, "지킴이 직선 뒤 끝점을 모른다 (관절을 다 읽지 못했다)"
        trip = done.guard
        load = None
        if trip is not None and trip.cause == bus.GuardCause.load:
            load = trip.value
        return Guarded(tcp=tcp, tripped=trip is not None, load_change_percent=load)

    def _grip(self, q: Grip) -> Gripped:
        command: bus.GripperOpenCmd | bus.GripperGraspCmd | bus.GripperReleaseCmd
        if q.action == "move":
            command = bus.GripperOpenCmd(width_mm=q.width_mm, queued=True)
        elif q.action == "release":
            command = bus.GripperReleaseCmd(width_mm=q.width_mm, queued=True)
        else:
            command = bus.GripperGraspCmd(
                width_mm=q.width_mm, outward=q.action == "expand", queued=True
            )
        request_id = self._call(q, lambda: self.robot.gripper(command))
        try:
            done = self.robot.wait_done(request_id, self.move_timeout_s)
        except NotDone as error:
            if q.action in ("expand", "close") and self._arm_fine():
                # 막히지 않고 그 폭에 닿았다: 못 잡음 (팔은 멀쩡하다)
                return Gripped(holding=False, width_mm=self._width())
            raise self._stopped(q, error) from error
        grip = done.grip
        width = grip.width_mm if grip is not None else self._width()
        holding = grip is not None and grip.grasped and q.action in ("expand", "close")
        return Gripped(holding=holding, width_mm=width)

    def _detach(self, q: Detach) -> Done:
        self._wait_still()
        self._call(q, lambda: self.robot.scene_detach(q.name))
        self.held = None
        # 뗀 자리에 같은 이름으로 묶음에 다시 넣는다 (버스의 떼기는 묶음을 받지 않는다)
        scene = self.robot.scene()
        placed = next((o for o in scene.objects if o.name == q.name), None)
        if placed is None:
            raise Refused(q, "bad_state", f"뗀 물체 {q.name}이 장면에 없다")
        regrouped = placed.model_copy(update={"group": q.group})
        self._call(q, lambda: self.robot.scene_add([regrouped]))
        self.groups.setdefault(q.group, set()).add(q.name)
        return Done()

    def _chain(self, q: Chain) -> Checked:
        held = self.held
        steps: list[
            bus.ChainMoveStep | bus.ChainFingersStep | bus.ChainAttachStep | bus.ChainDetachStep
        ] = []
        for step in q.steps:
            converted, held = self._chain_step(step, held)
            steps.append(converted)
        answer = self._call(
            q,
            lambda: self.robot.chain(steps, start=to_bus_start(q.start), fingers_mm=q.fingers_mm),
        )
        return Checked(passed=answer.passed, steps=[self._step_checked(s) for s in answer.steps])

    def _chain_step(
        self, step: ChainStep, held: str | None
    ) -> tuple[
        bus.ChainMoveStep | bus.ChainFingersStep | bus.ChainAttachStep | bus.ChainDetachStep,
        str | None,
    ]:
        """사슬 걸음 하나와 그 뒤 붙인 물체."""
        if isinstance(step, Grip):
            return bus.ChainFingersStep(width_mm=step.width_mm), held
        if isinstance(step, Attach):
            return bus.ChainAttachStep(name=step.name), step.name
        if isinstance(step, Detach):
            return bus.ChainDetachStep(name=step.name), None
        motion: bus.JointMove | bus.LineMove
        precise = False
        if isinstance(step, Go):
            motion = bus.JointMove(to=to_bus_goal(step.to), speed_percent=step.speed_percent)
            precise = step.precise
        elif isinstance(step, GuardedLine):
            guard = bus.Guard(load_change_percent=step.load_change_percent, then=bus.GuardHold())
            motion = bus.LineMove(
                to=self._pose_goal(step.to), speed_mm_s=step.speed_mm_s, guard=guard
            )
        else:
            motion = bus.LineMove(to=self._pose_goal(step.to), speed_mm_s=step.speed_mm_s)
        touch = self._touch(step.allowed, held)
        margins = self._margins(step.margins)
        keep = self._keep(step.keep, held)
        converted = bus.ChainMoveStep(
            motion=motion, touch=touch, margins=margins, precise=precise, keep=keep
        )
        return converted, held

    @staticmethod
    def _step_checked(step: bus.ChainStepAnswer) -> StepChecked:
        why = None
        if step.blocked is not None:
            why = describe_blocked(step.blocked)
        elif step.refused is not None:
            why = step.refused
        nearest = slack = None
        if step.nearest is not None:
            nearest = f"{step.nearest.arm} ↔ {step.nearest.other}"
            slack = step.nearest.slack_mm
        end = None if step.end_deg is None else list(step.end_deg)
        return StepChecked(
            ok=step.ok,
            end_deg=end,
            duration_s=step.duration_s,
            nearest=nearest,
            slack_mm=slack,
            why=why,
        )

    # 보내기와 기다리기

    def _send_move(
        self,
        q: Ask,
        motion: bus.JointMove | bus.LineMove | bus.WaypointsMove,
        touch: list[bus.TouchPair],
        precise: bool,
        margins: list[bus.MarginOverride],
        keep: bus.Keep | None = None,
    ) -> int:
        request_id, _ = self._call(
            q,
            lambda: self.robot.move(
                motion, touch=touch, margins=margins or None, precise=precise, keep=keep
            ),
        )
        return request_id

    def _wait_still(self) -> None:
        """팔이 다 설 때까지 기다린다: 서 있고, 도는 명령과 줄에 선 명령이 없다 (붙이기·떼기의 앞 조건)."""
        self.robot.wait_state(
            lambda s: (
                s.controller is not None
                and s.controller.motion == bus.Motion.still
                and s.controller.running is None
                and s.controller.queued == 0
            ),
            STATE_TIMEOUT_S,
        )

    def _run(self, q: Ask, send: Callable[[], int]) -> bus.RequestDoneEvent:
        """보내고 끝을 기다린다. 끝내지 못하면 `Stopped`."""
        request_id = send()
        try:
            return self.robot.wait_done(request_id, self.move_timeout_s)
        except NotDone as error:
            raise self._stopped(q, error) from error

    def _call[T](self, q: Ask, call: Callable[[], T]) -> T:
        """버스 명령 하나. 받지 않으면 막혔으면 `Blocked`, 그 밖이면 `Refused`."""
        try:
            return call()
        except BusRefused as error:
            reply = error.reply
            if reply.code == bus.ReplyCode.blocked:
                why = reply.detail or (
                    describe_blocked(reply.blocked) if reply.blocked else "막혔다"
                )
                raise self._blocked(q, why, reply.blocked) from error
            raise Refused(q, str(reply.code), reply.detail) from error

    @staticmethod
    def _blocked(q: Ask, why: str, blocked: bus.Blocked | None) -> Blocked:
        """막힘 예외: 버스가 알린 막힌 곳이 있으면 싣는다."""
        if blocked is None:
            return Blocked(q, why)
        return Blocked(
            q,
            why,
            arm=blocked.arm,
            other=blocked.other,
            distance_mm=blocked.distance_mm,
            along=blocked.along,
        )

    def _stopped(self, q: Ask, error: NotDone) -> Stopped:
        """끝내지 못한 까닭을 그때의 상태로 가른다 (jenga 0003의 2의 표)."""
        detail = error.event.detail if isinstance(error.event, bus.RequestFailedEvent) else None
        return Stopped(self._cause(), q, detail)

    def _cause(self) -> StopCause:
        state = self.robot.state
        c = state.controller if state is not None else None
        if state is None or not state.connected or c is None:
            return "protective"
        if c.control is not None and c.control.kind != bus.ClientKind.robot_module:
            return "takeover"
        if c.heat.state == bus.HeatState.rest:
            return "heat"
        if c.safety != bus.Safety.normal:
            return "protective"
        return "stop"

    def _arm_fine(self) -> bool:
        """팔이 멀쩡하고 이 모듈이 조종권을 쥐고 있다 (그리퍼만 못 잡았다)."""
        state = self.robot.state
        if state is None or not state.connected or state.controller is None:
            return False
        c = state.controller
        return (
            c.safety == bus.Safety.normal
            and c.heat.state != bus.HeatState.rest
            and c.control is not None
            and c.control.kind == bus.ClientKind.robot_module
            and state.lease is not None
        )

    @staticmethod
    def _can_resume(state: bus.RobotState) -> bool:
        c = state.controller
        return (
            state.connected
            and c is not None
            and c.lock is None
            and c.safety == bus.Safety.normal
            and c.heat.state != bus.HeatState.rest
        )

    def _wait(self, seconds: float) -> None:
        """버스 시각으로 기다린다. 시각을 모르면 벽시계다."""
        start = self.robot.clock_ms
        if start is None:
            time.sleep(seconds)
            return
        until = start + seconds * 1000
        deadline = time.monotonic() + seconds * 2 + STATE_TIMEOUT_S
        while (self.robot.clock_ms or start) < until:
            if time.monotonic() > deadline:
                raise TimeoutError(f"버스 시각이 {seconds} s 동안 가지 않았다")
            time.sleep(0.02)

    # 읽기

    @staticmethod
    def _margins(margins: list[Margin]) -> list[bus.MarginOverride]:
        return [bus.MarginOverride(object=m.other, margin_mm=m.mm) for m in margins]

    @staticmethod
    def _keep(keep: Keep | None, held: str | None) -> bus.Keep | None:
        """방향 조건: 쥔 물체의 축이면 그 좌표계는 붙인 물체 이름이다."""
        if keep is None:
            return None
        if keep.held and held is None:
            raise ValueError("붙인 물체가 없는데 쥔 물체의 방향 조건을 줬다")
        return bus.Keep(
            frame=held if keep.held else None,
            axis=list(keep.axis),
            toward=None if keep.toward is None else list(keep.toward),
            max_deg=keep.max_deg,
        )

    def _touch(self, allowed: list[Contact], held: str | None) -> list[bus.TouchPair]:
        pairs: list[bus.TouchPair] = []
        for contact in allowed:
            if contact.other in self.groups and not self.groups[contact.other]:
                continue  # 비운 묶음: 닿을 것이 없다
            if contact.part == "fingers":
                arm = FINGERS
            elif held is None:
                raise ValueError(f"붙인 물체가 없는데 쥔 물체의 짝을 줬다: {contact.other}")
            else:
                arm = held
            pairs.append(bus.TouchPair(arm=arm, object=contact.other))
        return pairs

    @staticmethod
    def _pose_goal(pose: Pose) -> bus.PoseGoal:
        return bus.PoseGoal(xyz_mm=list(pose.xyz_mm), quat_xyzw=list(pose.quat_xyzw))

    def _object(
        self, name: str, pose: Pose, size_mm: list[float], group: str | None
    ) -> bus.SceneObject:
        return bus.SceneObject(
            name=name,
            group=group,
            margin_mm=self.margin_mm,
            pose=to_bus_pose(pose),
            shape=bus.BoxShape(size_mm=list(size_mm)),
        )

    def _controller(self) -> bus.State | None:
        state = self.robot.state
        return None if state is None else state.controller

    def _tcp(self) -> Pose | None:
        c = self._controller()
        return None if c is None or c.tcp is None else from_bus_pose(c.tcp)

    def _width(self) -> float:
        c = self._controller()
        return 0.0 if c is None or c.gripper is None else c.gripper.width_mm

    def _read_state(self) -> RobotState:
        c = self._controller()
        info = self.robot.info().controller
        if c is None or info is None:
            raise Refused(ReadState(), "bad_state", "컨트롤러 상태를 아직 받지 못했다")
        temps: list[float | None] = [None if t is None else float(t) for t in c.temp_c]
        gripper = c.gripper
        temps.append(None if gripper is None or gripper.temp_c is None else float(gripper.temp_c))
        return RobotState(
            tcp=None if c.tcp is None else from_bus_pose(c.tcp),
            q_deg=[None if q is None else float(q) for q in c.q_deg],
            holding=gripper is not None and gripper.held is not None,
            temp_c=temps,
            temp_warn_c=info.temp_warn_c,
            temp_rest_c=info.temp_rest_c,
        )
