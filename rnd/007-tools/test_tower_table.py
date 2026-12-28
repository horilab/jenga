"""돌림판 위의 탑 (`tower_table`) 시험: 탑 좌표와 셀 좌표 바꾸기, 관절 각마다 판의 각 기억하기, 움직이기 전에 판 돌리기, 축 재기."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_table as tb  # pyright: ignore[reportMissingImports]
from arm_error import ArmError  # pyright: ignore[reportMissingImports]
from horibot_bus import bus

from horilab_msgs import Pose
from horilab_robot import Blocked, Joints, Line, Moved, Named, PathTo, ToPose
from jenga_tower.params import TowerPlace

AXIS = (203.0, 188.0)
HIGH = 42.4
SURE = ArmError(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3))
"""셈한 자리에 그대로 서는 팔"""


def pose(x: float, y: float, z: float, yaw: float = 0.0) -> bus.Pose:
    a = math.radians(yaw) / 2
    return bus.Pose(xyz_mm=[x, y, z], quat_xyzw=[0.0, 0.0, math.sin(a), math.cos(a)])


def yaw_of(p: bus.Pose) -> float:
    x, y, z, w = p.quat_xyzw
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Raw:
    """로봇 모듈 흉내: 관절 각이 곧 끝점 자세다 (x, y, z [mm], 방향 [°], 0, J6)."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, Any]] = []
        self.objects: dict[str, bus.SceneObject] = {}
        self.named: dict[str, list[float]] = {"jenga/대기": [0.0, -100.0, 300.0, 0.0, 0.0, 0.0]}
        self.q = list(self.named["jenga/대기"])
        self.blocked: set[tuple[float, ...]] = set()
        """갈 수 없는 관절 각 (x, y)"""
        self.low = -math.inf
        """팔이 이 높이보다 낮으면 갈 수 없다"""
        self.count = 0
        self.fresh()

    def fresh(self) -> None:
        self.count += 1
        self._state = SimpleNamespace(
            connected=True,
            controller=Copyable(
                tcp=self.fk(self.q),
                flange=self.fk(self.q),
                links=[self.fk(self.q)] * 6,
                q_deg=list(self.q),
                gripper=None,
                phase="on",
            ),
            stamp=self.count,
        )
        self._state.model_copy = lambda update: SimpleNamespace(
            **{**vars(self._state), **update, "was": self._state}
        )

    @property
    def state(self) -> Any:
        return self._state

    def wait_state(self, match: Any, timeout: float) -> Any:
        assert match(self._state)
        return self._state

    def fk(self, q: list[float]) -> bus.Pose:
        return pose(q[0], q[1], q[2], q[3])

    def ik(
        self, at: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]:
        self.asked.append(("ik", at))
        x, y, z = at.xyz_mm
        return [[x, y, z, yaw_of(at), 0.0, 0.0]]

    def path(self, to: Any, *, start: Any = None, **kw: Any) -> tuple[Any, str | None]:
        self.asked.append(("path", (to, start, kw, dict(self.objects))))
        q = to.q_deg if isinstance(to, bus.JointsGoal) else None
        bad = q is not None and ((round(q[0]), round(q[1])) in self.blocked or q[2] < self.low)
        return SimpleNamespace(found=not bad, waypoints_deg=[], blocked=None), (
            "막혔다" if bad else None
        )

    def chain(self, steps: list[Any], *, start: Any = None, fingers_mm: Any = None) -> Any:
        self.asked.append(("chain", (steps, start, dict(self.objects))))
        return SimpleNamespace(passed=True, steps=[])

    def move(self, motion: Any, **kw: Any) -> Any:
        self.asked.append(("move", (motion, dict(self.objects))))
        return 1, None

    def pose_set(self, name: str, q_deg: list[float]) -> Any:
        self.named[name] = list(q_deg)

    def poses(self, app: str | None = None) -> list[Any]:
        return [bus.NamedPose(name=n, q_deg=q, common=False) for n, q in self.named.items()]

    def scene_add(self, objects: list[bus.SceneObject]) -> str:
        self.asked.append(("scene_add", objects))
        self.objects |= {o.name: o for o in objects}
        return ""

    def scene_group(self, group: str, objects: list[bus.SceneObject]) -> str:
        self.asked.append(("scene_group", (group, objects)))
        self.objects = {n: o for n, o in self.objects.items() if o.group != group}
        self.objects |= {o.name: o for o in objects}
        return ""

    def scene_attach(self, name: str, mass_g: float, center_mm: Any = None) -> str:
        return ""

    def scene_detach(self, name: str) -> str:
        return ""

    def scene(self, timeout: float = 2.0) -> Any:
        return SimpleNamespace(
            objects=list(self.objects.values()),
            model_copy=lambda update: SimpleNamespace(**update),
        )

    def gripper(self, command: Any) -> int:
        return 7


class Copyable(SimpleNamespace):
    def model_copy(self, update: dict[str, Any]) -> Copyable:
        return Copyable(**{**vars(self), **update})


class Wheel:
    """돌림판 흉내: 시킨 각에서 off만큼 벗어나 선다."""

    settle_s = 0.0

    def __init__(self, at: float = 0.0, off: float = 0.0) -> None:
        self.at, self.off = at, off
        self.went: list[float] = []

    def read(self) -> float:
        return self.at

    def turn(self, deg: float) -> float:
        self.went.append(deg)
        self.at = deg + self.off
        return self.at

    def close(self) -> None: ...


def rig(at: float = 0.0, off: float = 0.0) -> tuple[Raw, Wheel, tb.TurnedRobot]:
    raw, wheel = Raw(), Wheel(0.0, off)
    table = tb.Table(wheel, AXIS, HIGH, zero_deg=0.0, say=lambda _: None)
    robot = tb.TurnedRobot(raw, table)
    if at:
        table.turn_to(at)
    return raw, wheel, robot


def block(name: str, at: bus.Pose, group: str | None = "jenga/탑") -> bus.SceneObject:
    return bus.SceneObject(
        name=name,
        group=group,
        margin_mm=5.0,
        pose=at,
        shape=bus.BoxShape(size_mm=[75.0, 25.0, 18.0]),
    )


def same(a: bus.Pose, b: bus.Pose, mm: float = 1e-6) -> bool:
    return (
        np.allclose(a.xyz_mm, b.xyz_mm, atol=mm)
        and abs(abs(float(np.dot(a.quat_xyzw, b.quat_xyzw))) - 1.0) < 1e-9
    )


# ---- 좌표 ----


@pytest.mark.parametrize("deg", [0.0, 37.0, -90.0, 180.0, 262.0])
def test_turn_round_trip_and_matrix(deg: float) -> None:
    turn = tb.Turn(AXIS, HIGH, deg)
    p = pose(230.0, 150.0, 80.0, 25.0)
    out = turn.out(p)
    assert same(turn.back(out), p)
    T = turn.matrix()
    want = T @ np.array([0.230, 0.150, 0.080, 1.0])
    assert np.allclose(np.array(out.xyz_mm) * 1e-3, want[:3])
    assert tb.apart(yaw_of(out), 25.0 + deg) < 1e-6
    # 축에 있는 점은 돌아도 그 자리이고 높이만 다르다
    assert np.allclose(turn.out(pose(*AXIS, 10.0)).xyz_mm, [*AXIS, 10.0 + HIGH])


def test_state_is_told_in_tower_coordinates_and_kept_by_identity() -> None:
    """BusRobot은 "본 것과 다른 새 상태"를 객체로 견준다: 같은 상태는 늘 같은 객체로 낸다."""
    raw, _, robot = rig()
    raw.q = [300.0, 188.0, 142.4, 0.0, 0.0, 0.0]
    raw.fresh()
    first = robot.state
    assert np.allclose(first.controller.tcp.xyz_mm, [300.0, 188.0, 100.0])
    assert robot.state is first
    assert robot.wait_state(lambda s: s is first, 1.0) is first
    raw.fresh()
    assert robot.state is not first
    robot.table.turn_to(90.0)
    # 판이 90° 돌면, 같은 자리에 선 팔은 탑에서 보아 -90°만큼 돌아 있다
    assert np.allclose(robot.state.controller.tcp.xyz_mm, [203.0, 188.0 - 97.0, 100.0])
    assert len(robot.state.controller.links) == 6


# ---- 관절 각이 딸린 판의 각 ----


def test_joints_remember_the_angle_they_were_solved_at() -> None:
    raw, _, robot = rig()
    want = pose(250.0, 188.0, 60.0)
    q = robot.ik_at(90.0, want)[0]
    assert np.allclose(raw.asked[-1][1].xyz_mm, [203.0, 235.0, 102.4])
    assert same(robot.fk(q), want)  # 판은 아직 0°에 있지만 90°에서 본 자리로 낸다
    assert robot.turn_of(q) == pytest.approx(90.0)
    # 가까울 관절 각을 주면 그 각에서 푼다
    again = robot.ik(pose(251.0, 188.0, 60.0), near_deg=q)[0]
    assert robot.turn_of(again) == pytest.approx(90.0)
    # 모르는 관절 각은 지금 판의 각이다
    assert robot.turn_of([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) == pytest.approx(0.0)
    # J6만 바꾼 자세는 같은 자세로 본다 (카메라는 J6 앞에 있다)
    assert robot.turn_of([*q[:5], 40.0]) == pytest.approx(90.0)


def test_close_enough_to_the_real_angle_uses_the_real_one() -> None:
    """판은 시킨 각에서 0.3 ~ 0.7° 벗어나 선다: 선 뒤에는 읽은 각으로 셈한다."""
    _, _, robot = rig(off=0.5)
    q = robot.ik_at(90.0, pose(250.0, 188.0, 60.0))[0]
    robot.table.turn_to(90.0)
    assert robot.turn_of(q) == pytest.approx(90.5)


def test_same_joints_for_two_angles_are_told_apart() -> None:
    """탑은 반 바퀴 돌려도 같은 모양이라, 마주 보는 두 블록의 자세는 관절 각이 똑같다: 판의 각만 다르다."""
    _, _, robot = rig()
    a = robot.remember([10.0, 20.0, 30.0, 40.0, 50.0, 0.0], 82.0)
    b = robot.remember([10.0, 20.0, 30.0, 40.0, 50.0, 0.0], 262.0)
    assert robot.turn_of(a) == pytest.approx(82.0)
    assert tb.apart(robot.turn_of(b), 262.0) < 1e-6
    assert max(abs(x - y) for x, y in zip(a, b, strict=True)) < 0.01


def test_named_pose_keeps_its_angle_through_the_robot_module() -> None:
    raw, _, robot = rig()
    q = robot.ik_at(180.0, pose(260.0, 188.0, 60.0))[0]
    robot.pose_set("jenga/잡기/05/0/+/옆+", q)
    got = next(p for p in robot.poses() if p.name == "jenga/잡기/05/0/+/옆+")
    assert tb.apart(robot.turn_of(list(got.q_deg)), 180.0) < 1e-6
    deg = robot.turn_of_goal(bus.NamedGoal(name=got.name))
    assert deg is not None and tb.apart(deg, 180.0) < 1e-6
    robot.pose_set("jenga/대기", raw.named["jenga/대기"])
    assert robot.turn_of_goal(bus.NamedGoal(name="jenga/대기")) is None


# ---- 길과 장면 ----


def test_path_to_another_angle_sees_the_tower_turned() -> None:
    raw, _, robot = rig()
    robot.scene_group("jenga/탑", [block("a", pose(230.0, 188.0, 9.0))])
    assert np.allclose(raw.objects["a"].pose.xyz_mm, [230.0, 188.0, 51.4])
    q = robot.ik_at(90.0, pose(270.0, 188.0, 60.0))[0]
    robot.path(bus.JointsGoal(q_deg=q))
    to, start, _, scene = raw.asked[-1][1]
    assert np.allclose(scene["a"].pose.xyz_mm, [203.0, 215.0, 51.4])
    assert start == bus.NamedGoal(name="jenga/대기")  # 판을 돌리고 나면 팔은 대기에서 온다
    assert to.q_deg == q
    # 움직일 때는 판이 정말 있는 각으로 되돌린다
    robot.move(bus.LineMove(to=bus.PoseGoal(xyz_mm=[270.0, 188.0, 60.0], quat_xyzw=[0, 0, 0, 1])))
    motion, scene = raw.asked[-1][1]
    assert np.allclose(scene["a"].pose.xyz_mm, [230.0, 188.0, 51.4])
    assert np.allclose(motion.to.xyz_mm, [270.0, 188.0, 102.4])


def test_path_at_the_present_angle_starts_from_here() -> None:
    raw, _, robot = rig()
    robot.path(bus.JointsGoal(q_deg=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    assert raw.asked[-1][1][1] is None


def test_pose_goal_near_a_known_shape_is_solved_at_its_angle() -> None:
    raw, _, robot = rig()
    q = robot.ik_at(90.0, pose(270.0, 188.0, 60.0))[0]
    goal = bus.PoseGoal(xyz_mm=[270.0, 188.0, 60.0], quat_xyzw=[0, 0, 0, 1], near_deg=q)
    robot.path(goal)
    assert np.allclose(raw.asked[-1][1][0].xyz_mm, [203.0, 255.0, 102.4])


def test_chain_is_checked_at_the_angle_of_its_start() -> None:
    raw, _, robot = rig()
    robot.scene_group("jenga/탑", [block("a", pose(230.0, 188.0, 9.0))])
    q = robot.ik_at(90.0, pose(270.0, 188.0, 60.0))[0]
    line = bus.ChainMoveStep(
        motion=bus.LineMove(
            to=bus.PoseGoal(xyz_mm=[260.0, 188.0, 60.0], quat_xyzw=[0, 0, 0, 1]), speed_mm_s=20.0
        ),
        touch=[],
        margins=[],
        precise=False,
    )
    robot.chain([line], start=bus.JointsGoal(q_deg=q))
    steps, _, scene = raw.asked[-1][1]
    assert np.allclose(steps[0].motion.to.xyz_mm, [203.0, 245.0, 102.4])
    assert np.allclose(scene["a"].pose.xyz_mm, [203.0, 215.0, 51.4])
    robot.chain([line])  # 지금 자리에서
    steps, _, scene = raw.asked[-1][1]
    assert np.allclose(steps[0].motion.to.xyz_mm, [260.0, 188.0, 102.4])
    assert np.allclose(scene["a"].pose.xyz_mm, [230.0, 188.0, 51.4])


def test_things_fixed_to_the_desk_do_not_turn_with_the_table() -> None:
    """책상에 붙은 묶음(도구를 걸쳐 둔 통)은 셀 좌표로 받아 그대로 넣고, 판이 돌아도 그 자리에 둔다. 읽을 때도 셀 좌표 그대로다."""
    raw, _, robot = rig()
    robot.fixed.add("거치대")
    robot.scene_group("jenga/탑", [block("a", pose(230.0, 188.0, 9.0))])
    robot.scene_group("거치대", [block("통", pose(170.0, -165.0, 90.0), "거치대")])
    assert np.allclose(raw.objects["통"].pose.xyz_mm, [170.0, -165.0, 90.0])
    robot.sync(90.0)
    assert np.allclose(raw.objects["a"].pose.xyz_mm, [203.0, 215.0, 51.4])
    assert np.allclose(raw.objects["통"].pose.xyz_mm, [170.0, -165.0, 90.0])
    placed = {o.name: o for o in robot.scene().objects}
    assert np.allclose(placed["통"].pose.xyz_mm, [170.0, -165.0, 90.0])
    assert np.allclose(placed["a"].pose.xyz_mm, [230.0, 188.0, 9.0])
    robot.scene_group("거치대", [])
    assert "통" not in raw.objects and "a" in raw.objects


def test_attached_block_is_not_put_back_into_the_tower() -> None:
    raw, _, robot = rig()
    robot.scene_group("jenga/탑", [block("a", pose(230.0, 188.0, 9.0))])
    robot.scene_add([block("a", pose(230.0, 188.0, 9.0), None)])
    robot.scene_attach("a", 12.0)
    robot.sync(90.0)
    sent = [o.name for what, o in raw.asked if what == "scene_group" for o in o[1]]
    assert sent == ["a"]  # 처음 넣은 한 번뿐
    # 놓으면 놓인 자리를 탑 좌표로 알려 준다
    raw.objects = {"a": block("a", pose(230.0, 188.0, 51.4), None)}
    robot.scene_detach("a")
    robot.sync(0.0)
    placed = robot.scene().objects[0]
    assert np.allclose(placed.pose.xyz_mm, [230.0, 188.0, 9.0])
    robot.scene_add([placed.model_copy(update={"group": "jenga/탑"})])
    robot.sync(90.0)
    assert np.allclose(raw.objects["a"].pose.xyz_mm, [203.0, 215.0, 51.4])


def test_other_calls_go_straight_through() -> None:
    _, _, robot = rig()
    assert robot.gripper(None) == 7


# ---- 움직이기 전에 판 돌리기 ----


def turner(robot: tb.TurnedRobot, raw: Raw) -> tuple[tb.Turner, list[Any]]:
    done: list[Any] = []

    def answer(q: Any) -> Any:
        done.append((type(q).__name__, robot.table.deg, getattr(q, "to", None)))
        if isinstance(q, PathTo):
            goal = q.to
            raw.q = list(raw.named[goal.name] if isinstance(goal, Named) else goal.q_deg)  # type: ignore[union-attr]
            raw.fresh()
        return Moved(tcp=None)

    return tb.Turner(robot, answer, lambda _: None), done


def test_the_table_turns_before_the_arm_goes() -> None:
    raw, wheel, robot = rig()
    q = robot.ik_at(90.0, pose(270.0, 188.0, 60.0))[0]
    turning, done = turner(robot, raw)
    turning.answer(PathTo(to=Joints(q_deg=q)))
    assert wheel.went == [90.0]
    assert [d[:2] for d in done] == [("PathTo", 90.0)]  # 대기에 있던 팔은 비킬 것이 없다
    turning.answer(PathTo(to=Joints(q_deg=q)))
    assert wheel.went == [90.0]


def test_a_line_never_turns_the_table() -> None:
    raw, wheel, robot = rig()
    turning, _ = turner(robot, raw)
    turning.answer(Line(to=Pose(xyz_mm=[1.0, 2.0, 3.0], quat_xyzw=[0, 0, 0, 1])))
    assert wheel.went == []


def test_the_arm_backs_away_before_the_table_turns() -> None:
    """탑 앞에 선 팔은 판이 쓰는 자리에서 먼저 물러난다: 물러날 곳이 없으면 대기로 간다."""
    raw, wheel, robot = rig()
    raw.q = [270.0, 188.0, 102.4, 0.0, 0.0, 0.0]  # 축에서 67 mm: 팔이 탑 곁에 있다
    raw.fresh()
    raw.blocked = {(270, 188), (300, 188)}  # 여기와 30 mm 물러난 곳은 탑이 쓸고 지나간다
    q = robot.ik_at(180.0, pose(270.0, 188.0, 60.0))[0]
    turning, done = turner(robot, raw)
    turning.answer(PathTo(to=Joints(q_deg=q)))
    assert [d[0] for d in done] == ["PathTo", "PathTo"]
    assert done[0][1] == 0.0 and np.allclose(done[0][2].q_deg[:3], [330.0, 188.0, 102.4])
    assert abs(done[1][1]) == 180.0
    assert len(wheel.went) == 1

    raw.q = [270.0, 188.0, 102.4, 0.0, 0.0, 0.0]
    raw.fresh()
    raw.blocked |= {(330, 188), (360, 188)}
    done.clear()
    turning.answer(PathTo(to=Joints(q_deg=robot.ik_at(0.0, pose(280.0, 188.0, 60.0))[0])))
    assert done[0][2] == Named(name="jenga/대기")


def test_the_arm_is_lifted_clear_before_it_goes_all_the_way_back() -> None:
    """12-27 실물 판: 뒤로 물러난 자리 셋이 다 막혀 블록을 바꿀 때마다 대기까지 갔다 왔다 (J3가 257°를 오가 한 번에 40초). 위로 들면 비킨다.
    여럿이면 팔이 가장 적게 도는 자리로 간다."""
    raw, wheel, robot = rig()
    raw.q = [270.0, 188.0, 102.4, 0.0, 0.0, 0.0]
    raw.fresh()
    raw.low = 150.0
    q = robot.ik_at(180.0, pose(270.0, 188.0, 160.0))[0]
    turning, done = turner(robot, raw)
    turning.answer(PathTo(to=Joints(q_deg=q)))
    assert np.allclose(done[0][2].q_deg[:3], [270.0, 188.0, 152.4]) and done[0][1] == 0.0
    assert len(wheel.went) == 1 and len(done) == 2


def test_room_around_the_arm_is_asked_without_looking_for_a_way() -> None:
    """대기에서 거기로 오는 길로 물으면 로봇 모듈이 넓힌 탑을 돌아가는 길을 찾느라 5 ~ 8초 걸렸다 (12-24). 선 자세에서 그대로 있는 길이면 끝
    자세만 본다."""
    raw, _, robot = rig()
    q = [270.0, 188.0, 102.4, 0.0, 0.0, 0.0]
    raw.asked.clear()
    assert tb.Turner(robot, lambda q: None, print).clear(q)
    (kind, (to, start, more, _)), *_ = [a for a in raw.asked if a[0] == "path"]
    assert kind == "path" and to == start == bus.JointsGoal(q_deg=q)
    assert [(m.object, m.margin_mm) for m in more["margins"]] == [(tb.TOWER, tb.SWEEP_MM)]


def test_goal_kinds_that_carry_an_angle() -> None:
    raw, wheel, robot = rig()
    robot.pose_set("jenga/보기/둘레/03", robot.ik_at(106.0, pose(300.0, 188.0, 200.0))[0])
    turning, _ = turner(robot, raw)
    near = ToPose(
        pose=Pose(xyz_mm=[300.0, 188.0, 200.0], quat_xyzw=[0, 0, 0, 1]), near="jenga/보기/둘레/03"
    )
    assert turning.goal_deg(near) == pytest.approx(106.0)
    assert turning.goal_deg(Named(name="jenga/보기/둘레/03")) == pytest.approx(106.0)
    assert turning.goal_deg(Named(name="jenga/대기")) is None
    assert wheel.went == []


def test_a_stuck_table_blocks_only_this_way() -> None:
    raw, wheel, robot = rig()
    q = robot.ik_at(90.0, pose(270.0, 188.0, 60.0))[0]
    turning, done = turner(robot, raw)

    def jam(deg: float) -> float:
        wheel.at = 31.0
        raise tb.TableStuck("걸렸다", 31.0)

    wheel.turn = jam  # type: ignore[method-assign]
    with pytest.raises(Blocked, match="돌림판"):
        turning.answer(PathTo(to=Joints(q_deg=q)))
    assert done == []
    assert robot.table.deg == pytest.approx(31.0)  # 선 자리는 읽어 둔다


def test_the_table_takes_the_short_way() -> None:
    _, wheel, robot = rig()
    robot.table.turn_to(170.0)
    robot.table.turn_to(-170.0)
    assert wheel.went == [170.0, 190.0]


# ---- 자세 표 ----


def table_data() -> dict[str, Any]:
    return {
        "made": {"tower": "200 192 0", "base_mm": HIGH, "commit": "x"},
        "tool": {
            "05/+1/+": [{"turn": 180.0, "q_deg": [120.0, 217.0, 124.0, 0.0, 0.0, 0.0]}],
            "05/-1/-": [{"turn": 0.0, "q_deg": [120.0, 217.0, 124.0, 0.0, 0.0, 0.0]}],
        },
        "poses": {
            "jenga/잡기/05/0/+/옆+": [
                {"turn": 0.0, "q_deg": [110.0, 192.0, 124.0, 0.0, 0.0, 0.0]},
                {"turn": 8.0, "q_deg": [111.0, 190.0, 124.0, 8.0, 0.0, 0.0]},
            ],
            "jenga/보기/둘레/03": [{"turn": 106.0, "q_deg": [90.0, 90.0, 420.0, 0.0, 0.0, 0.0]}],
        },
    }


def test_station_moves_the_poses_to_where_the_tower_is() -> None:
    """설계 자리에서 본 탑과 자세의 사이가, 옮겨지고 비뚤게 놓인 탑에서도 그대로다."""
    raw, _, robot = rig()
    fixed = {"jenga/대기": raw.named["jenga/대기"]}
    station = tb.Station(table_data(), robot, fixed)
    first = station.table()
    assert set(first.poses_deg) == {"jenga/대기", "jenga/잡기/05/0/+/옆+", "jenga/보기/둘레/03"}
    place = TowerPlace(center=(0.206, 0.185), yaw=math.radians(-3.0), layers=13)
    done = station.put(place)
    assert not done.dropped and "jenga/대기" in done.kept
    design = Pose(xyz_mm=[200.0, 192.0, HIGH], quat_xyzw=[0.0, 0.0, 0.0, 1.0]).to_matrix()
    now = pose(206.0, 185.0, 0.0, -3.0)
    N = Pose(xyz_mm=list(now.xyz_mm), quat_xyzw=list(now.quat_xyzw)).to_matrix()
    for name, k, turn in (
        ("jenga/잡기/05/0/+/옆+", 0, 0.0),
        ("jenga/보기/둘레/03", 0, 106.0),
    ):
        q = next(list(p.q_deg) for p in robot.poses() if p.name == name)
        assert tb.apart(robot.turn_of(q), turn + 3.0) < 1e-6
        at = robot.fk(q)
        got = (
            np.linalg.inv(N)
            @ Pose(xyz_mm=list(at.xyz_mm), quat_xyzw=list(at.quat_xyzw)).to_matrix()
        )
        was = raw.fk(table_data()["poses"][name][k]["q_deg"])
        # 설계의 탑은 판이 turn만큼 돈 때 셀에 있다
        D = tb.Turn((200.0, 192.0), 0.0, turn).matrix() @ design
        want = (
            np.linalg.inv(D)
            @ Pose(xyz_mm=list(was.xyz_mm), quat_xyzw=list(was.quat_xyzw)).to_matrix()
        )
        assert np.allclose(got, want, atol=1e-6)


def test_station_registers_the_tool_shapes_with_their_angle() -> None:
    _, _, robot = rig()
    station = tb.Station(table_data(), robot, {})
    a, b = (station.tool[n][0]["q_deg"] for n in ("05/+1/+", "05/-1/-"))
    assert abs(robot.turn_of(a)) == pytest.approx(180.0)
    assert robot.turn_of(b) == pytest.approx(0.0)
    station.put(TowerPlace(center=(0.203, 0.188), yaw=math.radians(90.0), layers=13))
    a, b = (station.tool[n][0]["q_deg"] for n in ("05/+1/+", "05/-1/-"))
    assert tb.apart(robot.turn_of(a), 90.0) < 1e-6
    assert tb.apart(robot.turn_of(b), -90.0) < 1e-6


def test_station_starts_with_the_poses_made_for_the_nearest_place() -> None:
    """돌림판이 로봇 쪽으로 3 cm 들어와 있으면 그 자리에서 셈해 둔 자세가 먼저다 (멀리 두고 셈한 보기 자세는 팔이 접혀 막힌다)."""
    data = table_data()
    name = "jenga/보기/둘레/03"
    closer = {"at": [168.0, 192.0], "turn": 100.0, "q_deg": [60.0, 95.0, 420.0, 0.0, 0.0, 0.0]}
    data["poses"][name].append(closer)
    for axis, turn, x in (((203.0, 188.0), 106.0, 90.0), ((170.0, 191.0), 100.0, 60.0)):
        raw, _, robot = rig()
        robot.table.axis_mm = axis
        station = tb.Station(data, robot, {})
        assert station.near(name)[0]["turn"] == turn
        place = TowerPlace(center=(axis[0] * 1e-3, axis[1] * 1e-3), yaw=0.0, layers=13)
        assert not station.put(place).dropped
        q = next(list(p.q_deg) for p in robot.poses() if p.name == name)
        assert robot.turn_of(q) == pytest.approx(turn)
        made_at = 200.0 if x == 90.0 else 168.0
        assert raw.fk(q).xyz_mm[0] == pytest.approx(x + axis[0] - made_at)


def test_station_tries_the_next_shape() -> None:
    _, _, robot = rig()
    station = tb.Station(table_data(), robot, {})
    name = "jenga/잡기/05/0/+/옆+"
    station.put(TowerPlace(center=(0.200, 0.192), yaw=0.0, layers=13))
    assert station.ways(name) == 2
    station.use(name, 1)
    q = next(list(p.q_deg) for p in robot.poses() if p.name == name)
    assert robot.turn_of(q) == pytest.approx(8.0)


def test_each_shape_comes_with_its_tool_pose() -> None:
    """꼴을 바꿔 넣으면 손의 방향도 바뀔 수 있다: 게임은 그때의 도구 끝점으로 물기와 놓기를 셈한다."""
    _, _, robot = rig()
    answers: Any = tb.OnTable()
    answers.station = station = tb.Station(table_data(), robot, {})
    name = "jenga/잡기/05/0/+/옆+"
    station.put(TowerPlace(center=(0.200, 0.192), yaw=0.0, layers=13))
    turns = []
    for tcp in answers.forms(name):
        q = next(list(p.q_deg) for p in robot.poses() if p.name == name)
        turns.append(robot.turn_of(q))
        assert list(tcp.xyz_mm) == pytest.approx(robot.fk(q).xyz_mm)
    assert turns == pytest.approx([station.near(name)[0]["turn"], 8.0])


BACK = 30.0


def back(name: str, tcp: Pose) -> Pose:
    """물기 자세에서 재러 설 곳: 여기서는 BACK만큼 아래다."""
    assert name.startswith("jenga/잡기/")
    x, y, z = tcp.xyz_mm
    return tcp.model_copy(update={"xyz_mm": [x, y, z - BACK]})


def cramped(raw: Raw, yaw: float) -> None:
    """그 방향의 꼴로는 재러 설 곳에 못 선다 (관절 한계)."""
    solve = raw.ik

    def ik(at: bus.Pose, **kw: Any) -> list[list[float]]:
        low = at.xyz_mm[2] < 124.0 - BACK / 2
        return [] if low and tb.apart(yaw_of(at), yaw) < 1.0 else solve(at, **kw)

    raw.ik = ik  # type: ignore[method-assign]


@pytest.mark.parametrize(
    ("kind", "stuck", "first"),
    [
        ("잡기/05/0/+/옆+", None, 0.0),
        ("잡기/05/0/+/옆+", 0.0, 8.0),
        ("잡기/05/0/+/옆+", 8.0, 0.0),
        ("놓기/14/0/+/+", 0.0, 0.0),
    ],
)
def test_shapes_that_can_stand_back_to_measure_come_first(
    kind: str, stuck: float | None, first: float
) -> None:
    """물기 앞에서 탑을 재려면 출발 자세에서 물러서야 한다. 첫 꼴이 관절 한계에 붙어 있으면 재지 못한 채 물었다 (12-27: 5 ~ 7층). 물러설 수
    있는 꼴부터 해 보고, 못 물러서는 꼴도 버리지는 않는다. 다른 자세의 차례는 그대로다."""
    raw, _, robot = rig()
    data, name = table_data(), f"jenga/{kind}"
    data["poses"][name] = data["poses"].pop("jenga/잡기/05/0/+/옆+")
    answers: Any = tb.OnTable()
    answers.station = tb.Station(data, robot, {})
    answers.stand = back
    answers.station.put(TowerPlace(center=(0.200, 0.192), yaw=0.0, layers=13))
    if stuck is not None:
        cramped(raw, stuck)
    turns = []
    for tcp in answers.forms(name):
        q = next(list(p.q_deg) for p in robot.poses() if p.name == name)
        turns.append(robot.turn_of(q))
        assert list(tcp.xyz_mm) == pytest.approx(robot.fk(q).xyz_mm)
    assert turns == pytest.approx([first, 8.0 - first])


# ---- 축 재기 ----


@pytest.mark.parametrize("seed", range(6))
def test_axis_is_found_from_four_looks(seed: int) -> None:
    rng = np.random.default_rng(seed)
    axis = rng.uniform((180.0, 175.0), (215.0, 205.0))
    away, yaw = rng.uniform(-6.0, 6.0, 2), rng.uniform(0.0, 90.0)
    looks = []
    for servo in (500.0, 600.0, 690.0, 780.0):
        a = math.radians(servo)
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        x, y = axis + R @ away + rng.normal(0.0, 0.3, 2)
        looks.append(tb.Spot(servo, x, y, (yaw + servo + rng.normal(0.0, 0.1)) % 90.0))
    found = tb.solve_axis(looks)
    assert found.sign == 1
    assert math.dist(found.axis_mm, axis) < 0.8
    assert found.left_mm < 1.0
    # 탑 좌표에서 탑은 나란히 서 있다
    turn = tb.Turn(found.axis_mm, 0.0, 500.0 - found.zero_deg)
    assert abs(tb.wrap(4 * (yaw + 500.0 - turn.deg))) / 4 < 0.3
    at = turn.out(pose(*found.tower_mm, 0.0))
    assert math.dist(at.xyz_mm[:2], (looks[0].x_mm, looks[0].y_mm)) < 1.0


def test_axis_tells_a_servo_that_counts_the_other_way() -> None:
    looks = [
        tb.Spot(
            s,
            200.0 + 4 * math.cos(math.radians(-s)),
            192.0 + 4 * math.sin(math.radians(-s)),
            (20.0 - s) % 90,
        )
        for s in (0.0, 100.0, 190.0, 280.0)
    ]
    found = tb.solve_axis(looks)
    assert found.sign == -1
    assert math.dist(found.axis_mm, (200.0, 192.0)) < 0.1


# ---- 리허설의 가짜 돌림판 ----


def test_fake_drive_stops_off_the_mark_and_knows_the_truth() -> None:
    drive = tb.FakeDrive(3)
    read = drive.turn(90.0)
    assert 0.0 < abs(read - 90.0) < 0.8
    assert abs(drive.true_deg - read) < 0.2


def test_fake_table_starts_with_the_tower_turned_as_told() -> None:
    """리허설에서 탑을 돌려 둔 만큼은 판이 안다: 탑 좌표의 탑은 반듯해야 참값과 믿는 것의 방향이 같다 (12-24 c2: 당기는 쪽이 70° 비켜 보였다)."""
    drive = tb.FakeDrive(3, AXIS, yaw_deg=-20.0)
    assert drive.at - drive.zero_deg == pytest.approx(-20.0)


def test_table_error_is_nothing_when_all_is_known() -> None:
    drive = tb.FakeDrive(3)
    drive.off_deg = drive.zero_deg = 0.0
    table = tb.Table(drive, AXIS, HIGH, zero_deg=0.0, say=lambda _: None)
    drive.axis_mm, drive.high_mm = AXIS, HIGH
    drive.turn(90.0)
    drive.true_deg = table.servo_deg = drive.read()
    wrong = tb.TableError(SURE, table, drive)
    T = np.eye(4)
    T[:3, 3] = (0.25, 0.19, 0.1)
    assert np.allclose(wrong.motion(T), np.eye(4), atol=1e-9)


def test_table_error_grows_with_a_wrong_axis() -> None:
    """축을 10 mm 틀리게 알면, 반 바퀴 돌린 뒤 믿는 자리와 정말 자리는 20 mm 벌어진다."""
    drive = tb.FakeDrive(3)
    drive.off_deg = drive.zero_deg = 0.0
    drive.axis_mm, drive.high_mm = (AXIS[0] + 10.0, AXIS[1]), HIGH
    table = tb.Table(drive, AXIS, HIGH, zero_deg=0.0, say=lambda _: None)
    wrong = tb.TableError(SURE, table, drive)
    T = np.eye(4)
    T[:3, 3] = (0.25, 0.19, 0.1)
    drive.true_deg = table.servo_deg = 180.0
    moved = wrong.motion(T) @ T
    assert np.linalg.norm(moved[:3, 3] - T[:3, 3]) == pytest.approx(0.020, abs=1e-6)


# ---- 서보와 말하기 ----

SERVER = """
import json, sys
at = 500.0
print(json.dumps({"deg": at}), flush=True)
for line in sys.stdin:
    words = line.split()
    if words[0] == "read":
        print(json.dumps({"deg": at}), flush=True)
    elif float(words[1]) > 1000:
        at += 12.0
        print(json.dumps({"stuck": "안 움직임", "deg": at}), flush=True)
    else:
        at = float(words[1]) + 0.2
        print(json.dumps({"deg": at}), flush=True)
print(json.dumps({"off": True}), flush=True)
"""


def test_pipe_drive_talks_with_the_turn_server(tmp_path: Path) -> None:
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    drive = tb.PipeDrive([sys.executable, "-I", str(script)], start_s=10.0)
    assert drive.read() == 500.0
    assert drive.turn(590.0) == pytest.approx(590.2)
    with pytest.raises(tb.TableStuck) as stuck:
        drive.turn(1200.0)
    assert stuck.value.deg == pytest.approx(602.2)
    drive.close()
    assert drive.process.wait(5) == 0


def test_pipe_drive_opens_again_when_the_line_is_cut(tmp_path: Path) -> None:
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    drive = tb.PipeDrive([sys.executable, "-I", str(script)], start_s=10.0)
    drive.process.kill()
    drive.process.wait(5)
    assert drive.turn(510.0) == pytest.approx(510.2)
    drive.close()


def test_saved_table_comes_back(tmp_path: Path) -> None:
    drive = Wheel(700.0)
    table = tb.Table(drive, AXIS, HIGH, zero_deg=130.0, say=lambda _: None)
    table.save(tmp_path / "table.json")
    kept = json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))
    assert kept["axis_mm"] == list(AXIS)
    back = tb.Table.load(tmp_path / "table.json", Wheel(340.0), say=lambda _: None)
    assert back.zero_deg == 130.0 and back.deg == pytest.approx(wrap(340.0 - 130.0))


def test_every_turn_is_kept_for_the_next_run(tmp_path: Path) -> None:
    table = tb.Table(Wheel(700.0), AXIS, HIGH, say=lambda text: None)
    table.file = tmp_path / "table.json"
    table.turn_by(90.0)
    drive = tb.FakeDrive(3, AXIS)
    drive.put(json.loads(table.file.read_text(encoding="utf-8"))["servo_deg"])
    back = tb.Table.load(table.file, drive)
    assert back.deg == pytest.approx(table.deg)
    assert drive.true_deg == pytest.approx(790.0 + drive.off_deg)


def test_loose_joints_do_not_turn_the_table() -> None:
    _raw, _, robot = rig()
    q = robot.remember([200.0, 60.0, 150.0, 90.0, 0.0, 0.0], 70.0)
    free = robot.loose(q)
    assert max(abs(a - b) for a, b in zip(free, q, strict=True)) < 1e-3
    assert robot.turn_of_goal(bus.JointsGoal(q_deg=free)) is None
    assert robot.turn_of_goal(bus.JointsGoal(q_deg=q)) == pytest.approx(70.0)


def test_the_tower_is_looked_for_at_its_roof_when_the_table_was_moved() -> None:
    """돌림판을 3 cm 옮겨 두어도, 탑이 어느 쪽을 보고 있어도 윗면의 가운데를 안다."""
    rng = np.random.default_rng(5)
    a = math.radians(33.0)
    flat = rng.uniform(-37.5, 37.5, (3000, 2)) @ np.array(
        [[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]
    )
    roof = np.column_stack([flat + np.array((168.0, 200.0)), rng.normal(236.0, 0.5, 3000)])
    low = np.column_stack([rng.uniform(80.0, 300.0, (3000, 2)), np.full(3000, 5.0)])
    found = tb.roof_center(np.vstack([roof, low]), (200.0, 192.0), 236.2)
    assert found is not None and math.dist(found, (168.0, 200.0)) < 2.0
    assert tb.roof_center(low, (200.0, 192.0), 236.2) is None


def test_side_cameras_stand_on_the_robots_side() -> None:
    """탑의 어느 쪽을 보든 카메라는 팔이 서기 좋은 쪽(셀)에 선다: 판이 그만큼 돌아 있다."""
    _raw, _, robot = rig()

    class Answers(tb.OnTable):
        station = SimpleNamespace(robot=robot)  # type: ignore[assignment]

    for side in (135.0, 315.0, 225.0):
        near = robot.table.at().back(pose(0.0, 0.0, 0.0))
        for arm, camera_deg in zip(Answers().arms(side), tb.CAMERA_SIDE_DEG, strict=True):
            [q_deg] = arm(near)
            assert robot.turn_of(q_deg) + side == pytest.approx(tb.wrap(camera_deg), abs=360.0)
            assert abs(tb.wrap(robot.turn_of(q_deg) + side - camera_deg)) < 1.5


def wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def test_every_new_slot_has_a_way_from_both_sides() -> None:
    """로봇이 놓은 블록은 끝이 탑 밖으로 나온다: 한쪽이 막히면 다른 쪽에서 들어가 놓는다 (12-24 리허설 i1 ~ i3)."""
    rows = json.loads((Path(__file__).parent / "table_poses.json").read_text(encoding="utf-8"))
    places = {tuple(r["at"]) for r in rows["poses"]["jenga/보기/위/14"]}
    assert places == {
        (200.0, 192.0),
        (168.0, 192.0),
        (146.4, 187.2),
    }  # 끝의 것이 12-27 실물의 자리다
    for layer in range(14, 18):
        for index in ("-1", "0", "+1"):
            for way in ("+/+", "+/-", "-/+", "-/-"):
                name = f"jenga/놓기/{layer}/{index}/{way}"
                assert {tuple(r["at"]) for r in rows["poses"].get(name, ())} == places, name
