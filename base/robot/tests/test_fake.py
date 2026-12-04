"""가짜 로봇: 정한 대로 답하고, 흐름이 틀린 물음(잠금 중 움직임 등)은 바로 드러낸다."""

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from horilab_msgs import Pose
from horilab_robot import (
    DESK,
    Attach,
    Box,
    Contact,
    Detach,
    Grip,
    GripAction,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Lock,
    Locked,
    Moved,
    Named,
    PathTo,
    ReadState,
    Resume,
    RobotState,
    SceneSet,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
)
from horilab_robot.fake import FakeRobot

DOWN = [1.0, 0.0, 0.0, 0.0]  # 도구 z가 아래


def pose(x: float, y: float, z: float) -> Pose:
    return Pose(xyz_mm=[x, y, z], quat_xyzw=DOWN)


class Floor:
    """z = 10 mm에 닿는 세상. 잡으면 폭 10 mm에서 막힌다."""

    def __init__(self) -> None:
        self.released: list[NDArray[np.float64]] = []

    def grasp(self, tcp: NDArray[np.float64], action: GripAction, width: float) -> float | None:
        return 0.010 if action == "expand" else None

    def release(self, tcp: NDArray[np.float64]) -> None:
        self.released.append(tcp)

    def guard(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        width: float,
        limit_percent: float,
    ) -> tuple[float | None, float | None]:
        z0, z1 = start[2, 3], end[2, 3]
        if z1 > 0.010:
            return None, 1.0
        return (z0 - 0.010) / (z0 - z1), limit_percent + 1.0


def test_moves_follow_the_pose_table_and_lines() -> None:
    robot = FakeRobot(poses={"jenga/대기": pose(0, -200, 300)})
    reply = robot.answer(PathTo(to=Named(name="jenga/대기")))
    assert isinstance(reply, Moved) and reply.tcp == pose(0, -200, 300)
    assert robot.at == "jenga/대기"
    reply = robot.answer(PathTo(to=Named(name="모르는 자세")))
    assert isinstance(reply, Moved) and reply.tcp is None
    robot.answer(Line(to=pose(100, 0, 50)))
    assert robot.at is None
    assert robot.tcp is not None and robot.tcp[:3, 3] == pytest.approx([0.1, 0.0, 0.05])


def test_guarded_line_stops_where_the_world_is_touched() -> None:
    robot = FakeRobot(world=Floor())
    robot.answer(Line(to=pose(0, 0, 50)))
    reply = robot.answer(GuardedLine(to=pose(0, 0, -30), speed_mm_s=10.0, load_change_percent=5.0))
    assert isinstance(reply, Guarded) and reply.tripped
    assert reply.tcp.xyz_mm == pytest.approx([0.0, 0.0, 10.0])
    assert reply.load_change_percent == pytest.approx(6.0)
    reply = robot.answer(GuardedLine(to=pose(0, 0, 40), speed_mm_s=10.0, load_change_percent=5.0))
    assert isinstance(reply, Guarded) and not reply.tripped


def test_fingers_never_pair_with_the_desk() -> None:
    """손가락과 책상은 컨트롤러가 늘 막는다 (horibot 0050의 5). 쥔 물체와 책상은 된다."""
    with pytest.raises(ValidationError, match="책상"):
        Contact(part="fingers", other=DESK)
    Contact(part="held", other=DESK)


def test_grip_asks_the_world() -> None:
    world = Floor()
    robot = FakeRobot(world=world)
    robot.answer(Line(to=pose(0, 0, 13.5)))
    reply = robot.answer(Grip(action="expand", width_mm=14.0))
    assert isinstance(reply, Gripped) and reply.holding
    assert reply.width_mm == pytest.approx(10.0)
    reply = robot.answer(Grip(action="release", width_mm=0.0))
    assert reply == Gripped(holding=False, width_mm=0.0)
    assert len(world.released) == 1
    with pytest.raises(AssertionError, match="쥔 것이 없는데"):
        robot.answer(Grip(action="release", width_mm=0.0))


def test_no_motion_while_locked_and_the_human_unlocks() -> None:
    done: list[tuple[str, float]] = []
    robot = FakeRobot(human_s=20.0, motion_s=1.0)
    robot.human = lambda reason: done.append((reason, robot.time_s))
    assert robot.answer(Lock(reason="블록을 채워 주세요")) == Locked(t_ms=0)
    with pytest.raises(AssertionError, match="잠금"):
        robot.answer(Line(to=pose(0, 0, 50)))
    assert robot.answer(WaitUnlock()) == Unlocked(t_ms=20_000)
    assert done == [("블록을 채워 주세요", 10.0)], "사람은 기다림의 한가운데에 한다"
    assert robot.locks == [("블록을 채워 주세요", None)]
    assert robot.answer(WaitUnlock()) == Unlocked(t_ms=20_000), "풀린 잠금은 바로 답한다"
    robot.answer(Line(to=pose(0, 0, 50)))
    assert robot.time_s == pytest.approx(21.0)


def test_a_stop_needs_resume_and_control_before_moving_again() -> None:
    robot = FakeRobot(stops={2: "stop"})
    robot.answer(Line(to=pose(0, 0, 100)))
    with pytest.raises(Stopped) as stopped:
        robot.answer(Line(to=pose(0, 0, 0)))
    assert stopped.value.cause == "stop"
    assert robot.tcp is not None and robot.tcp[2, 3] == pytest.approx(0.05)  # 가운데서 섰다
    with pytest.raises(AssertionError, match="조종권"):
        robot.answer(Line(to=pose(0, 0, 100)))
    robot.answer(Resume(cause="stop"))
    robot.answer(TakeControl())
    robot.answer(Line(to=pose(0, 0, 100)))


def test_a_takeover_locks_until_the_human_resumes() -> None:
    robot = FakeRobot(stops={1: "takeover"})
    with pytest.raises(Stopped):
        robot.answer(PathTo(to=Named(name="jenga/대기")))
    assert robot.locked is not None
    robot.answer(Resume(cause="takeover"))
    robot.answer(TakeControl())
    assert robot.locked is None


def test_reaching_the_rest_temperature_is_a_heat_stop() -> None:
    robot = FakeRobot(temp_c=49.5, heat_per_motion_c=1.0)
    with pytest.raises(Stopped) as stopped:
        robot.answer(Line(to=pose(0, 0, 100)))
    assert stopped.value.cause == "heat"
    state = robot.answer(ReadState())
    assert isinstance(state, RobotState) and max(t for t in state.temp_c if t) >= 50.0


def test_attach_takes_the_object_out_of_its_group_and_detach_puts_it_back() -> None:
    robot = FakeRobot()
    box = Box(pose=pose(0, 0, 9), size_mm=[75.0, 25.0, 18.0])
    robot.answer(SceneSet(group="집는 자리", boxes={"블록": box}))
    with pytest.raises(ValidationError):
        Attach(name="블록", box=box, mass_g=0.0)  # 무게는 꼭 준다 (horibot 0050의 8)
    robot.answer(Attach(name="블록", box=box, mass_g=12.6))
    assert robot.scene["집는 자리"] == {}
    robot.answer(Detach(name="블록", group="탑"))
    assert robot.scene["탑"] == {"블록": box}
    with pytest.raises(AssertionError, match="붙이지 않은"):
        robot.answer(Detach(name="블록", group="탑"))
