"""실물 묶음의 답 (2026-12-12): 찾은 탑으로 표의 자세를 FK·IK로 옮겨 다시 넣기, 화면이 붙기 전의 기본 답."""

import math
from pathlib import Path

import numpy as np
from horibot_bus import bus

from horilab_msgs import Pose
from jenga_game.real import ScreenDefaults, place_poses, table_place
from jenga_msgs import CheckCollapse, ConfirmMove, GameStart, PoseTable, StartGame
from jenga_skills import WAIT, grab_start, push_start, tour_view
from jenga_skills.names import place_start
from jenga_tower import carried, load_params
from jenga_tower.params import TowerPlace

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def tcp_of(q: list[float]) -> bus.Pose:
    """가짜 FK: 첫 관절 각마다 다른 끝점 (셀 좌표, mm)."""
    return bus.Pose(xyz_mm=[100.0 + q[0], 150.0, 200.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


class FakeIk:
    """FK는 `tcp_of`, IK는 잡기 자세에는 해가 없고 나머지는 기준 자세에 0.1°를 더한 해."""

    def __init__(self) -> None:
        self.asked: list[tuple[bus.Pose, list[float] | None]] = []
        self.set: dict[str, list[float]] = {}
        self.fingers: list[float | None] = []

    def fk(self, q_deg: list[float]) -> bus.Pose:
        return tcp_of(q_deg)

    def ik(
        self, pose: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]:
        self.asked.append((pose, near_deg))
        near = near_deg or [0.0] * 6
        if near[0] == 30.0:
            return []
        if near[0] == 20.0:
            # 가장 가까운 해는 막히고(첫 관절 20.5 → 부딪힘), 둘째는 팔 꼴이 뒤집혔고, 셋째가 쓸 해다
            return [[20.5, *near[1:]], [180.0, *near[1:]], [21.0, *near[1:]]]
        return [[v + 0.1 for v in near]]

    def path(
        self,
        to: bus.JointsGoal | bus.PoseGoal | bus.NamedGoal,
        *,
        start: bus.JointsGoal | bus.NamedGoal | None = None,
        search: bool = True,
        fingers_mm: float | None = None,
    ) -> tuple[bus.PathAnswer, str | None]:
        assert isinstance(to, bus.JointsGoal) and start is None
        self.fingers.append(fingers_mm)
        found = to.q_deg[0] != 20.5
        return bus.PathAnswer(found=found, direct=found, waypoints_deg=[], bands=[]), None

    def pose_set(self, name: str, q_deg: list[float] | None = None) -> object:
        assert q_deg is not None
        self.set[name] = q_deg
        return None


TABLE = PoseTable(
    made={"tower": "174.6 165.7 2.86, 틈 0 mm"},
    poses_deg={
        push_start(9, -1, 1): [10.0, 1, 2, 3, 4, 5],
        grab_start(9, -1, 1, 1): [30.0, 1, 2, 3, 4, 5],
        place_start(14, 0, 1, -1): [20.0, 1, 2, 3, 4, 5],
        tour_view(1): [40.0, 1, 2, 3, 4, 5],
        WAIT: [50.0, 1, 2, 3, 4, 5],
    },
)
THERE = TowerPlace(center=(0.17605, 0.1646), yaw=math.radians(2.905), layers=13)


def test_the_table_tower_place_is_read_from_its_maker() -> None:
    place = table_place(TABLE, 13)
    assert place is not None
    assert place.center == (0.1746, 0.1657) and math.degrees(place.yaw) == 2.86
    assert table_place(PoseTable(made={}, poses_deg={}), 13) is None


def test_found_tower_carries_each_pose_with_the_tower_through_fk_and_ik() -> None:
    """표의 자세마다 FK 끝점을 탑이 옮겨진 만큼 옮겨 IK(표 관절 각이 기준)로 풀어 다시 넣는다. 해가 없는 잡기는 빼고,
    막힌 해와 팔 꼴이 뒤집힌 해는 건너뛰고, 대기는 탑을 따르지 않아 그대로 둔다."""
    push, grab = push_start(9, -1, 1), grab_start(9, -1, 1, 1)
    place = place_start(14, 0, 1, -1)
    robot = FakeIk()
    placed = place_poses(P, TABLE, THERE, robot)
    assert placed.dropped == [grab]
    assert set(placed.kept) == {push, place, tour_view(1), WAIT}
    assert set(robot.set) == {push, place, tour_view(1)}
    assert robot.set[push] == [10.1, 1.1, 2.1, 3.1, 4.1, 5.1]
    assert robot.set[place][0] == 21.0, "막힌 해와 팔 꼴이 뒤집힌 해는 건너뛴다"
    # 손가락은 그 자세에서 쓰는 폭으로 본다: 밀기는 미는 열림, 놓기는 블록을 쥔 폭, 보기는 지금 폭
    assert set(robot.fingers) == {P.push.open / 1e-3, P.block.thickness / 1e-3, None}
    old = table_place(TABLE, 13)
    assert old is not None
    D = carried(old, THERE)
    here = tcp_of([10.0, 1, 2, 3, 4, 5])
    want = D @ Pose(xyz_mm=list(here.xyz_mm), quat_xyzw=list(here.quat_xyzw)).to_matrix()
    asked = {tuple(near or ()): pose for pose, near in robot.asked}
    got = Pose(xyz_mm=list(asked[(10.0, 1, 2, 3, 4, 5)].xyz_mm), quat_xyzw=[0, 0, 0, 1])
    assert np.allclose(np.array(got.xyz_mm) * 1e-3, want[:3, 3], atol=1e-9)


def test_without_the_table_tower_place_nothing_moves() -> None:
    robot = FakeIk()
    table = PoseTable(made={}, poses_deg=dict(TABLE.poses_deg))
    placed = place_poses(P, table, THERE, robot)
    assert set(placed.kept) == set(TABLE.poses_deg) and not robot.set and not robot.asked


def test_screen_defaults_until_the_screen_joins_the_game() -> None:
    screen = ScreenDefaults(rules="normal@1", first="robot", now_ms=lambda: 1234)
    start = screen.answer(StartGame(rules=["normal@1", "hard@1"]))
    assert isinstance(start, GameStart)
    assert (start.rules, start.first, start.t_ms) == ("normal@1", "robot", 1234)
    collapse = screen.answer(CheckCollapse())
    assert collapse is not None and getattr(collapse, "t_ms", 0) is None
    assert screen.answer(ConfirmMove.model_construct()) is not None
