"""버스 어댑터 (`horilab_robot.bus`): 포트의 물음이 버스 명령으로 옮겨지고, 막힘·받지 않음·멈춤·못 잡음이 포트의 답과
예외로 돌아오는지 가짜 버스로 본다. 실제 로봇 모듈과 시뮬레이션 컨트롤러로 끝까지 도는 것은 판 리허설이 본다."""

from collections.abc import Callable
from typing import Any

import pytest
from horibot_bus import bus
from horibot_bus.robot import NotDone
from horibot_bus.robot import Refused as BusRefused
from pydantic import ValidationError

from horilab_msgs import Pose, Wait, Waited
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    Checked,
    Contact,
    Detach,
    Go,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Ik,
    Joints,
    Keep,
    Line,
    Margin,
    Moved,
    Named,
    PathTo,
    ReadState,
    Refused,
    RobotState,
    SceneSet,
    Solved,
    Stopped,
    ToPose,
)
from horilab_robot.bus import FINGERS, BusRobot

HOME = [0.0, -90.0, 90.0, 0.0, 90.0, 0.0]
TCP = bus.Pose(xyz_mm=[300.0, 0.0, 200.0], quat_xyzw=[1.0, 0.0, 0.0, 0.0])


def pose(x: float, y: float, z: float) -> Pose:
    return Pose(xyz_mm=[x, y, z], quat_xyzw=[1.0, 0.0, 0.0, 0.0])


def state(
    *,
    safety: bus.Safety = bus.Safety.normal,
    heat: bus.HeatState = bus.HeatState.normal,
    control: bus.ClientKind | None = bus.ClientKind.robot_module,
    leased: bool = True,
    width_mm: float = 20.0,
    held: bool = False,
    motion: bus.Motion = bus.Motion.still,
    queued: int = 0,
) -> bus.RobotState:
    """검사 없이 어댑터가 읽는 칸만 채운 상태."""
    gripper = bus.GripperState.model_construct(
        width_mm=width_mm,
        temp_c=33,
        held=bus.HeldGrip.model_construct(outward=True, width_mm=width_mm) if held else None,
    )
    controller = bus.State.model_construct(
        safety=safety,
        heat=bus.Heat.model_construct(state=heat),
        control=None if control is None else bus.Client.model_construct(kind=control, name="x"),
        lock=None,
        tcp=TCP,
        q_deg=HOME,
        gripper=gripper,
        temp_c=[30, 31, 32, 33, 34, 35],
        motion=motion,
        running=None,
        queued=queued,
    )
    lease = bus.LeaseHolder.model_construct(module="시험", app="jenga") if leased else None
    return bus.RobotState.model_construct(
        connected=True, controller=controller, lease=lease, scene="지문"
    )


def blocked(along: float = 0.64) -> bus.Blocked:
    return bus.Blocked(
        arm="arm/forearm",
        other="선반",
        distance_mm=3.0,
        margin_mm=5.0,
        q_deg=HOME,
        along=along,
    )


class FakeBus:
    """가짜 버스: 부른 것을 적고, 정해 둔 답·거절·끝내지 못함을 낸다."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.now = state()
        self.clock = 1000
        self.refuse: dict[str, bus.BusReply] = {}
        """부르면 거절할 함수 이름 → 답"""
        self.ends: list[bus.RequestDoneEvent | bus.RequestFailedEvent] = []
        """`wait_done`이 차례로 낼 끝 (없으면 그냥 끝)"""
        self.on_fail: Callable[[], None] | None = None
        """끝내지 못할 때 상태를 바꾼다"""
        self.found = bus.PathAnswer(
            found=True,
            direct=False,
            waypoints_deg=[HOME, [10.0, -80.0, 80.0, 0.0, 90.0, 0.0]],
            bands=[],
        )
        self.why: str | None = None
        self.chained = bus.ChainAnswer(passed=True, steps=[])
        self.objects: list[bus.SceneObject] = []
        self.next_id = 1
        self.later: list[bus.RobotState] = []
        """기다리는 동안 차례로 올 상태 (`wait_state`가 맞는 것까지 넘긴다)"""
        self.solutions: list[list[float]] = [HOME]
        """IK 물음의 답"""

    def _note(self, call: str, /, **fields: Any) -> None:
        self.calls.append((call, fields))
        reply = self.refuse.get(call)
        if reply is not None:
            raise BusRefused(reply)

    def _request(self, call: str, /, **fields: Any) -> int:
        self._note(call, **fields)
        self.next_id += 1
        return self.next_id - 1

    @property
    def state(self) -> bus.RobotState | None:
        return self.now

    @property
    def clock_ms(self) -> int | None:
        self.clock += 100
        return self.clock

    def info(self, timeout: float = 2.0) -> bus.RobotInfo:
        controller = bus.ControllerInfo.model_construct(temp_warn_c=45.0, temp_rest_c=50.0)
        return bus.RobotInfo.model_construct(controller=controller)

    def wait_state(self, match: Callable[[bus.RobotState], bool], timeout: float) -> bus.RobotState:
        while not match(self.now):
            assert self.later, "가짜 버스의 상태가 기다리는 것과 다르다"
            self.now = self.later.pop(0)
        return self.now

    def take_control(self, app: str) -> None:
        self._note("take_control", app=app)

    def lock(self, reason: str) -> None:
        self._note("lock", reason=reason)

    def move(
        self,
        motion: bus.JointMove | bus.LineMove | bus.WaypointsMove,
        *,
        touch: list[bus.TouchPair] | None = None,
        margins: list[bus.MarginOverride] | None = None,
        precise: bool = False,
        keep: bus.Keep | None = None,
    ) -> tuple[int, bus.MovePlan]:
        request_id = self._request(
            "move", motion=motion, touch=touch, margins=margins, precise=precise, keep=keep
        )
        return request_id, bus.MovePlan.model_construct()

    def wait_done(self, request_id: int, timeout: float) -> bus.RequestDoneEvent:
        end = (
            self.ends.pop(0)
            if self.ends
            else bus.RequestDoneEvent(module="시험", request=request_id)
        )
        if isinstance(end, bus.RequestFailedEvent):
            if self.on_fail is not None:
                self.on_fail()
            raise NotDone(end)
        return end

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
    ) -> tuple[bus.PathAnswer, str | None]:
        self._note("path", to=to, touch=touch, margins=margins, precise=precise, keep=keep)
        return self.found, self.why

    def ik(
        self, pose: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]:
        self._note("ik", pose=pose, near_deg=near_deg, every=every)
        return self.solutions

    def chain(
        self,
        steps: list[
            bus.ChainMoveStep | bus.ChainFingersStep | bus.ChainAttachStep | bus.ChainDetachStep
        ],
        *,
        start: bus.JointsGoal | bus.NamedGoal | None = None,
        fingers_mm: float | None = None,
    ) -> bus.ChainAnswer:
        self._note("chain", steps=steps, start=start, fingers_mm=fingers_mm)
        return self.chained

    def gripper(
        self, command: bus.GripperOpenCmd | bus.GripperGraspCmd | bus.GripperReleaseCmd
    ) -> int:
        return self._request("gripper", command=command)

    def wake(self, to: bus.JointsGoal | bus.PoseGoal | bus.NamedGoal | None = None) -> int:
        return self._request("wake", to=to)

    def rest(self) -> int:
        return self._request("rest")

    def scene_add(self, objects: list[bus.SceneObject]) -> str:
        self._note("scene_add", objects=objects)
        names = {o.name for o in objects}
        self.objects = [o for o in self.objects if o.name not in names] + objects
        return "지문"

    def scene_group(self, group: str, objects: list[bus.SceneObject]) -> str:
        self._note("scene_group", group=group, objects=objects)
        return "지문"

    def scene_attach(self, name: str, mass_g: float, center_mm: list[float] | None = None) -> str:
        self._note("scene_attach", name=name, mass_g=mass_g)
        return "지문"

    def scene_detach(self, name: str) -> str:
        self._note("scene_detach", name=name)
        return "지문"

    def scene(self, timeout: float = 2.0) -> bus.SceneState:
        return bus.SceneState(objects=self.objects, attached=[], fingerprint="지문")

    def named(self, call: str) -> list[dict[str, Any]]:
        return [fields for n, fields in self.calls if n == call]


def adapter(fake: FakeBus) -> BusRobot:
    return BusRobot(fake, app="jenga", margin_mm=2.0)


def test_path_to_goes_by_the_found_waypoints() -> None:
    fake = FakeBus()
    reply = adapter(fake).answer(
        PathTo(
            to=Named(name="jenga/대기"), precise=True, allowed=[Contact(part="fingers", other="탑")]
        )
    )
    assert isinstance(reply, Moved) and reply.tcp == Pose(
        xyz_mm=TCP.xyz_mm, quat_xyzw=TCP.quat_xyzw
    )
    (asked,) = fake.named("path")
    assert asked["to"] == bus.NamedGoal(name="jenga/대기") and asked["precise"]
    assert asked["touch"] == [bus.TouchPair(arm=FINGERS, object="탑")]
    (moved,) = fake.named("move")
    # 다가가는 자리는 경유 자세에 이미 들어 있어 정밀하게 서기를 다시 붙이지 않는다
    assert moved["motion"] == bus.WaypointsMove(q_deg=fake.found.waypoints_deg)
    assert not moved["precise"]


def test_no_path_is_a_block() -> None:
    fake = FakeBus()
    fake.found = bus.PathAnswer(
        found=False, direct=False, waypoints_deg=[], blocked=blocked(), bands=[]
    )
    fake.why = "길을 찾지 못했다"
    with pytest.raises(Blocked) as error:
        adapter(fake).answer(PathTo(to=Joints(q_deg=HOME)))
    assert error.value.why == "길을 찾지 못했다"
    assert (error.value.other, error.value.distance_mm, error.value.along) == ("선반", 3.0, 0.64)
    assert not fake.named("move")


def test_a_refused_move_is_a_block_or_a_refusal() -> None:
    fake = FakeBus()
    fake.refuse["move"] = bus.BusReply(
        code=bus.ReplyCode.blocked, detail=None, blocked=blocked(0.73)
    )
    robot = adapter(fake)
    with pytest.raises(Blocked) as stopped:
        robot.answer(Line(to=pose(300, 0, 150)))
    assert stopped.value.along == 0.73 and "선반" in stopped.value.why
    fake.refuse["move"] = bus.BusReply(code=bus.ReplyCode.no_control, detail="조종권이 없다")
    with pytest.raises(Refused) as refused:
        robot.answer(Line(to=pose(300, 0, 150)))
    assert refused.value.code == "no_control" and refused.value.detail == "조종권이 없다"


def test_a_guarded_line_reports_the_trip() -> None:
    fake = FakeBus()
    trip = bus.GuardTrip(
        cause=bus.GuardCause.load, joint=4, value=12.5, limit=10.0, traveled_mm=7.0
    )
    fake.ends = [bus.RequestDoneEvent(module="시험", request=1, guard=trip)]
    reply = adapter(fake).answer(
        GuardedLine(to=pose(300, 0, 150), speed_mm_s=3.0, load_change_percent=10.0)
    )
    assert isinstance(reply, Guarded) and reply.tripped and reply.load_change_percent == 12.5
    (moved,) = fake.named("move")
    motion = moved["motion"]
    assert isinstance(motion, bus.LineMove) and motion.guard is not None
    assert motion.guard.load_change_percent == 10.0 and motion.speed_mm_s == 3.0


def test_a_grasp_that_reaches_its_width_is_not_holding() -> None:
    fake = FakeBus()
    robot = adapter(fake)
    fake.ends = [
        bus.RequestDoneEvent(
            module="시험", request=1, grip=bus.GripEnd(grasped=True, width_mm=13.8)
        )
    ]
    assert robot.answer(Grip(action="expand", width_mm=18.0)) == Gripped(
        holding=True, width_mm=13.8
    )
    (sent,) = fake.named("gripper")
    assert sent["command"] == bus.GripperGraspCmd(width_mm=18.0, outward=True, queued=True)
    # 막히지 않고 그 폭에 닿음: 팔은 멀쩡하니 멈춤이 아니다
    fake.now = state(width_mm=18.0)
    fake.ends = [bus.RequestFailedEvent(module="시험", request=2, detail="못 잡았다")]
    assert robot.answer(Grip(action="expand", width_mm=18.0)) == Gripped(
        holding=False, width_mm=18.0
    )


@pytest.mark.parametrize(
    ("after", "cause"),
    [
        (state(safety=bus.Safety.stopped), "protective"),
        (state(control=bus.ClientKind.gamepad, leased=False), "takeover"),
        (state(heat=bus.HeatState.rest, safety=bus.Safety.stopped), "heat"),
        (state(control=None, leased=False), "stop"),
    ],
)
def test_an_unfinished_move_is_a_stop_with_its_cause(after: bus.RobotState, cause: str) -> None:
    fake = FakeBus()

    def stop() -> None:
        fake.now = after

    fake.on_fail = stop
    fake.ends = [bus.RequestFailedEvent(module="시험", request=1, detail="보호 정지")]
    with pytest.raises(Stopped) as error:
        adapter(fake).answer(Grip(action="close", width_mm=2.0))
    assert error.value.cause == cause and error.value.detail == "보호 정지"


def test_attach_and_detach_keep_the_group() -> None:
    fake = FakeBus()
    robot = adapter(fake)
    box = Box(pose=pose(250, -150, 9), size_mm=[75.0, 25.0, 15.0])
    robot.answer(Attach(name="블록-3", box=box, mass_g=20.0))
    (added,) = fake.named("scene_add")
    assert added["objects"][0].group is None and added["objects"][0].margin_mm == 2.0
    assert fake.named("scene_attach") == [{"name": "블록-3", "mass_g": 20.0}]
    robot.answer(Line(to=pose(250, -150, 60), allowed=[Contact(part="held", other="집는 자리")]))
    (moved,) = fake.named("move")
    assert moved["touch"] == [bus.TouchPair(arm="블록-3", object="집는 자리")]
    robot.answer(Detach(name="블록-3", group="집는 자리"))
    readded = fake.named("scene_add")[-1]["objects"][0]
    assert readded.name == "블록-3" and readded.group == "집는 자리"
    assert robot.held is None


def test_a_margin_for_one_move_goes_with_its_path_and_move() -> None:
    fake = FakeBus()
    robot = adapter(fake)
    tower = [Margin(other="탑", mm=0.5)]
    robot.answer(PathTo(to=Named(name="jenga/대기"), margins=tower))
    robot.answer(GuardedLine(to=pose(300, 0, 150), speed_mm_s=3.0, load_change_percent=10.0))
    override = [bus.MarginOverride(object="탑", margin_mm=0.5)]
    assert [c["margins"] for c in fake.named("path")] == [override]
    # 여유는 그 이동에만: 다음 이동은 장면의 여유 그대로다
    assert [c["margins"] for c in fake.named("move")] == [override, None]


def test_attach_and_detach_wait_until_the_arm_stands_still() -> None:
    fake = FakeBus()
    robot = adapter(fake)
    fake.now = state(motion=bus.Motion.moving, queued=1)
    fake.later = [state(queued=1), state()]
    box = Box(pose=pose(250, -150, 9), size_mm=[75.0, 25.0, 15.0])
    robot.answer(Attach(name="블록-3", box=box, mass_g=20.0))
    assert fake.named("scene_attach") and not fake.later
    fake.now = state(motion=bus.Motion.moving)
    with pytest.raises(AssertionError, match="기다리는 것과 다르다"):
        robot.answer(Detach(name="블록-3", group="탑"))
    assert not fake.named("scene_detach")


def test_a_pose_goal_carries_its_reference_joints() -> None:
    """끝점 자세는 기준 자세에 가장 가까운 해로 간다 (horibot 0055의 1): 길 물음과 곧은 관절 이동에 싣는다."""
    fake = FakeBus()
    robot = adapter(fake)
    near = [5.0, -85.0, 95.0, 0.0, 85.0, 180.0]
    robot.answer(PathTo(to=ToPose(pose=pose(300, 0, 150), near_deg=near)))
    robot.answer(Go(to=ToPose(pose=pose(300, 0, 150), near_deg=near)))
    robot.answer(PathTo(to=ToPose(pose=pose(300, 0, 150))))
    first, plain = fake.named("path")
    assert isinstance(first["to"], bus.PoseGoal) and first["to"].near_deg == near
    assert isinstance(plain["to"], bus.PoseGoal) and plain["to"].near_deg is None
    go = fake.named("move")[1]["motion"]
    assert isinstance(go, bus.JointMove) and isinstance(go.to, bus.PoseGoal)
    assert go.to.near_deg == near


def test_a_blended_path_does_not_stop_at_its_waypoints() -> None:
    """블렌드는 찾은 경유 자세 묶음에 싣는다 (horibot 0033): 경유 자세에서 서지 않는다."""
    fake = FakeBus()
    adapter(fake).answer(PathTo(to=Named(name="jenga/탑 위"), blend_mm=20.0))
    (moved,) = fake.named("move")
    assert moved["motion"] == bus.WaypointsMove(q_deg=fake.found.waypoints_deg, blend_mm=20.0)


def test_keep_goes_with_the_path_and_the_move_in_the_held_block() -> None:
    """방향 조건은 찾은 길과 간 길을 같이 본다. 쥔 물체의 축이면 좌표계는 붙인 물체 이름이다 (horibot 0055의 2)."""
    fake = FakeBus()
    robot = adapter(fake)
    up = Keep(axis=[0.0, 0.0, 1.0], max_deg=4.0)
    with pytest.raises(ValueError, match="붙인 물체가 없는데"):
        robot.answer(PathTo(to=Named(name="jenga/탑 위"), keep=up))
    assert not fake.named("path")
    box = Box(pose=pose(250, -150, 9), size_mm=[75.0, 25.0, 15.0])
    robot.answer(Attach(name="블록-3", box=box, mass_g=20.0))
    robot.answer(PathTo(to=Named(name="jenga/탑 위"), keep=up, blend_mm=20.0))
    down = Keep(held=False, axis=[0.0, 0.0, 1.0], toward=[0.0, 0.0, -1.0], max_deg=4.0)
    robot.answer(Line(to=pose(250, -150, 60), keep=down))
    kept = bus.Keep(frame="블록-3", axis=[0.0, 0.0, 1.0], max_deg=4.0)
    assert [c["keep"] for c in fake.named("path")] == [kept]
    tool = bus.Keep(frame=None, axis=[0.0, 0.0, 1.0], toward=[0.0, 0.0, -1.0], max_deg=4.0)
    assert [c["keep"] for c in fake.named("move")] == [kept, tool]


def test_keep_and_a_precise_stop_do_not_go_together() -> None:
    """정밀하게 서기의 마지막 다가감은 든 물체를 12° 기울인다 (horibot 0055의 2): 포트에서 막는다."""
    up = Keep(axis=[0.0, 0.0, 1.0], max_deg=4.0)
    with pytest.raises(ValidationError, match="같이 쓰지 않는다"):
        PathTo(to=Named(name="jenga/탑 위"), precise=True, keep=up)
    with pytest.raises(ValidationError, match="같이 쓰지 않는다"):
        Go(to=Named(name="jenga/탑 위"), precise=True, keep=up)
    with pytest.raises(ValidationError, match="0 벡터"):
        Keep(axis=[0.0, 0.0, 0.0], max_deg=4.0)


def test_ik_gives_the_solutions_nearest_first() -> None:
    fake = FakeBus()
    fake.solutions = [HOME, [0.0, -90.0, 90.0, 0.0, 90.0, 180.0]]
    reply = adapter(fake).answer(Ik(pose=pose(300, 0, 150), near_deg=HOME, every=True))
    assert reply == Solved(q_deg=fake.solutions)
    (asked,) = fake.named("ik")
    assert asked == {
        "pose": bus.Pose(xyz_mm=[300.0, 0.0, 150.0], quat_xyzw=[1.0, 0.0, 0.0, 0.0]),
        "near_deg": HOME,
        "every": True,
    }


def test_a_chain_carries_the_steps_and_says_where_it_stops() -> None:
    fake = FakeBus()
    fake.objects = []
    stop = bus.ChainStepAnswer(ok=False, blocked=blocked(0.64))
    passed = bus.ChainStepAnswer(
        ok=True,
        end_deg=HOME,
        duration_s=1.5,
        nearest=bus.Nearness(arm="gripper/finger", other="탑", slack_mm=4.0),
    )
    fake.chained = bus.ChainAnswer(passed=False, steps=[passed, stop])
    reply = adapter(fake).answer(
        Chain(
            steps=[
                Go(to=Joints(q_deg=HOME), precise=True),
                GuardedLine(to=pose(300, 0, 150), speed_mm_s=3.0, load_change_percent=10.0),
                Grip(action="expand", width_mm=18.0),
                Attach(name="블록-3", box=Box(pose=pose(0, 0, 9), size_mm=[75, 25, 15]), mass_g=20),
                Line(
                    to=pose(300, 0, 170),
                    allowed=[Contact(part="held", other="집는 자리")],
                    keep=Keep(axis=[0.0, 0.0, 1.0], max_deg=4.0),
                ),
            ],
            start=Named(name="ready"),
            fingers_mm=10.0,
        )
    )
    (asked,) = fake.named("chain")
    kinds = [type(s).__name__ for s in asked["steps"]]
    assert kinds == [
        "ChainMoveStep",
        "ChainMoveStep",
        "ChainFingersStep",
        "ChainAttachStep",
        "ChainMoveStep",
    ]
    assert asked["steps"][0].precise and asked["steps"][-1].touch == [
        bus.TouchPair(arm="블록-3", object="집는 자리")
    ]
    # 사슬 안에서 붙인 물체의 방향 조건도 그 이름의 좌표계다
    assert asked["steps"][-1].keep == bus.Keep(frame="블록-3", axis=[0.0, 0.0, 1.0], max_deg=4.0)
    assert asked["start"] == bus.NamedGoal(name="ready") and asked["fingers_mm"] == 10.0
    assert isinstance(reply, Checked) and not reply.passed
    assert reply.steps[0].nearest == "gripper/finger ↔ 탑" and reply.steps[0].slack_mm == 4.0
    assert (
        reply.steps[1].why is not None
        and "선반" in reply.steps[1].why
        and "64 %" in reply.steps[1].why
    )


def test_wait_uses_the_bus_clock() -> None:
    fake = FakeBus()
    start = fake.clock
    assert adapter(fake).answer(Wait(seconds=0.5)) == Waited()
    assert fake.clock - start >= 500


def test_read_state_gives_the_temperatures_and_holding() -> None:
    fake = FakeBus()
    fake.now = state(held=True)
    reply = adapter(fake).answer(ReadState())
    assert isinstance(reply, RobotState) and reply.holding
    assert reply.temp_c == [30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 33.0]
    assert (reply.temp_warn_c, reply.temp_rest_c) == (45.0, 50.0)


def test_a_contact_with_an_emptied_group_is_not_sent() -> None:
    """비운 묶음(첫 블록을 놓을 때의 탑)과는 닿을 것이 없어 짝을 보내지 않는다. 로봇 모듈은 장면에 없는 이름을 받지
    않는다. 한 번도 넣지 않은 이름은 그대로 보내 틀린 이름이 드러난다."""
    fake = FakeBus()
    robot = adapter(fake)
    robot.answer(SceneSet(group="탑", boxes={}))
    box = Box(pose=pose(250, -150, 9), size_mm=[75.0, 25.0, 15.0])
    robot.answer(Attach(name="블록-3", box=box, mass_g=20.0))
    touching = [Contact(part="held", other="탑"), Contact(part="held", other="오타")]
    robot.answer(Line(to=pose(170, 180, 30), allowed=touching))
    assert fake.named("move")[-1]["touch"] == [bus.TouchPair(arm="블록-3", object="오타")]
    fake.objects = [
        bus.SceneObject(
            name="블록-3", margin_mm=2.0, pose=TCP, shape=bus.BoxShape(size_mm=[75, 25, 15])
        )
    ]
    robot.answer(Detach(name="블록-3", group="탑"))
    robot.answer(Line(to=pose(170, 180, 60), allowed=[Contact(part="fingers", other="탑")]))
    assert fake.named("move")[-1]["touch"] == [bus.TouchPair(arm=FINGERS, object="탑")]
