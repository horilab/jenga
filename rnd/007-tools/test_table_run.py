"""판 도구에 돌림판을 잇는 것 (`table_run`) 시험: 새 판은 축부터 재고, 이어서 하는 판은 앞 판의 것을 쓴다."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import table_run as tr  # pyright: ignore[reportMissingImports]
import tower_table as tb  # pyright: ignore[reportMissingImports]
from arm_error import ArmError  # pyright: ignore[reportMissingImports]
from test_tower_table import Raw  # pyright: ignore[reportMissingImports]
from tool_sight import Shots, render_depth  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import Blocked, Joints, PathTo, SceneSet
from jenga_msgs import Seen
from jenga_tower import JengaParams, TowerGeometry, load_params
from jenga_tower.params import TowerPlace
from jenga_tower.state import TowerState

HERE = Path(__file__).parent
K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])


def quiet(text: str) -> None: ...


def look_down(at_mm: tuple[float, float, float], to_mm: tuple[float, float, float]) -> np.ndarray:
    """at에서 to를 보는 카메라 자세 (셀 [m])."""
    at, to = np.array(at_mm) * 1e-3, np.array(to_mm) * 1e-3
    z = (to - at) / np.linalg.norm(to - at)
    x = np.cross((0.0, 0.0, 1.0), z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, at
    return T


class World:
    """돌아가는 판 위에 선 13층 탑과 그것을 보는 카메라. 돌림판의 축도 탑의 방향도 판 도구는 모른다."""

    def __init__(self, tmp_path: Path, axis: tuple[float, float], blind: int = 0) -> None:
        self.drive = tb.FakeDrive(4, axis)
        self.raw = Raw()
        self.table = tr.open_table(self.drive, tmp_path, None, quiet)
        self.robot = tb.TurnedRobot(self.raw, self.table)
        self.blind = blind
        """처음 이만큼의 장에는 아무것도 안 보인다"""
        self.asked: list[Any] = []
        self.exposed: list[float] = []
        self.camera = look_down((60.0, 40.0, 420.0), (200.0, 192.0, 200.0))
        params: JengaParams = load_params(Path("params") / "jenga.toml")
        there = TowerPlace(center=(0.200, 0.192), yaw=0.0, layers=13)
        params = tr.replace(params, tower=there)
        self.g = SimpleNamespace(
            p=params,
            geom=TowerGeometry(params),
            state=TowerState(t_ms=0, slots=[], top=[], off_tower=[]),
            tower_scene=False,
            fit_poses=self.fit_poses,
        )
        self.moved_to: TowerPlace | None = None
        self.tool = SimpleNamespace(
            ask=self.asked.append,
            note=quiet,
            look_us=None,
            expose=self.exposed.append,
            sight=SimpleNamespace(shots=self.shots),
            best_look=lambda look: look(),
            desk=SimpleNamespace(ask=self.ask_desk),
        )
        self.questions: list[str] = []
        self.play = SimpleNamespace(g=self.g, tool=self.tool, run=self.run)
        data = {
            "made": {"tower": "200 192 0", "base_mm": tb.TOP_MM},
            "poses": {tr.VIEW: [{"turn": 106.0, "q_deg": [60.0, 40.0, 300.0, 0.0, 0.0, 0.0]}]},
            "tool": {},
        }
        self.station = tb.Station(data, self.robot, {})

    def ask_desk(self, what: str, words: dict[str, str], default: str) -> Any:
        self.questions.append(what)
        return SimpleNamespace(word=default)

    def run(self, steps: Any) -> Any:
        value = None
        while True:
            try:
                q = steps.send(value)
            except StopIteration as done:
                return done.value
            self.asked.append(q)
            value = tr.Done()

    def fit_poses(self, place: TowerPlace) -> Any:
        self.moved_to = place
        yield from ()

    def truth(self) -> tb.Turn:
        """판이 정말 있는 곳과 각."""
        drive = self.drive
        return tb.Turn(drive.axis_mm, drive.high_mm, drive.true_deg - drive.zero_deg)

    def shots(self, count: int, tag: str) -> Shots:
        self.blind -= 1
        x, y = self.drive.axis_mm
        T = np.eye(4)
        T[:3, 3] = np.array([x + 5.0, y - 3.0, 13 * 18.17 / 2]) * 1e-3
        T = self.truth().matrix() @ T
        boxes = [] if self.blind >= 0 else [(T, np.array([37.5, 37.5, 13 * 18.17 / 2]) * 1e-3)]
        depth = render_depth(boxes, K, self.camera)
        T_cam = np.linalg.inv(self.table.at().matrix()) @ self.camera
        image = np.zeros((720, 1280), np.uint8)
        return Shots(images=(image,), depths=(depth,), K=K, T_cam=T_cam, t_ms=0)

    def first(self, look: Callable[[Any], Seen] | None = None, last: Path | None = None) -> Any:
        return tr.FirstLook(self.play, self.station, 5.0, (45848.0, 20000.0), look, last)


@pytest.mark.parametrize("axis", [(200.0, 192.0), (172.0, 188.0), (215.0, 210.0)])
def test_the_first_look_finds_the_table(tmp_path: Path, axis: tuple[float, float]) -> None:
    """돌림판을 옮겨 두었고 탑이 어느 쪽을 보는지 몰라도, 네 번 돌려 본 뒤에는 탑이 어디에 어떻게 서 있는지 안다."""
    w = World(tmp_path, axis)
    kept = tmp_path / "last.json"
    first = w.first(last=kept)
    first.cover()
    first.find()
    assert first.done and w.g.tower_scene
    assert math.dist(w.table.axis_mm, axis) < 0.6
    assert w.moved_to is not None and w.moved_to.yaw == 0.0
    # 판이 어디에 서 있든, 믿는 탑의 자리와 방향이 정말 자리와 맞는다
    wrong = tb.TableError(ArmError.draw(0, np.zeros(3)), w.table, w.drive)
    wrong.arm = ArmError(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3))
    for _ in range(3):
        w.table.turn_by(70.0)
        out = wrong.motion(np.eye(4)) @ np.array([*w.moved_to.center, 0.1, 1.0])
        x, y = w.drive.axis_mm
        assert np.linalg.norm(out[:2] * 1e3 - (x + 5.0, y - 3.0)) < 1.0
    assert tr.last_axis(kept) == pytest.approx(w.table.axis_mm)
    kinds = [type(q) for q in w.asked]
    assert kinds[0] is SceneSet and PathTo in kinds
    go = next(q for q in w.asked if isinstance(q, PathTo))
    assert (
        isinstance(go.to, Joints)
        and w.robot.turn_of_goal(tb.bus.JointsGoal(q_deg=list(go.to.q_deg))) is None
    ), "축을 재러 갈 때는 판을 돌리지 않는다"


def test_another_shape_is_tried_when_the_first_does_not_fit(tmp_path: Path) -> None:
    """돌림판이 표를 셈한 두 자리의 가운데쯤에 있다고 믿으면, 먼 쪽에서 셈한 꼴은 위팔이 못 본 탑의 덩어리에 걸린다. 그 하나만 해 보고 판이
    끝났다 (12-24 리허설 g4)."""
    w = World(tmp_path, (184.0, 192.0))
    shapes = [[60.0, 40.0, 300.0, 0.0, 0.0, 0.0], [55.0, 45.0, 300.0, 0.0, 0.0, 0.0]]
    w.station.rows[tr.VIEW] = [{"turn": 106.0, "q_deg": q} for q in shapes]
    tried: list[list[float]] = []

    def ask(q: Any) -> None:
        w.asked.append(q)
        if isinstance(q, PathTo) and isinstance(q.to, Joints):
            tried.append(list(q.to.q_deg))
            if len(tried) == 1:
                raise Blocked(q, "위팔/뒷덮개 ↔ jenga/탑/덩어리")

    w.tool.ask = ask
    first = w.first()
    first.find()
    assert first.done and math.dist(w.table.axis_mm, (184.0, 192.0)) < 0.6
    assert [round(q[0]) for q in tried] == [60, 55]
    w.tool.ask = lambda q: (_ for _ in ()).throw(Blocked(q, "막힘"))
    with pytest.raises(Blocked):
        w.first().find()


def test_a_dark_look_is_taken_again_with_another_exposure(tmp_path: Path) -> None:
    w = World(tmp_path, (200.0, 192.0), blind=3)
    first = w.first()
    first.find()
    assert first.done and w.exposed == [45848.0, 20000.0] and not w.questions


def test_the_run_goes_on_when_the_axis_cannot_be_read(tmp_path: Path) -> None:
    w = World(tmp_path, (200.0, 192.0), blind=99)
    before = w.table.axis_mm
    first = w.first()
    first.find()
    assert first.done and w.questions == ["돌림판의 축을 못 쟀다"]
    assert w.table.axis_mm == before and w.moved_to is None


def test_the_camera_is_put_right_by_the_desk(tmp_path: Path) -> None:
    """팔 셈의 카메라가 기울어 있어도, 인식이 책상 평면으로 바로잡아 준 자리로 축을 잰다."""
    w = World(tmp_path, (200.0, 192.0))
    true = w.camera.copy()
    a = math.radians(1.5)
    tilt = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    made = w.shots

    def tilted(count: int, tag: str) -> Shots:
        shots = made(count, tag)
        T = shots.T_cam.copy()
        T[:3, :3] = T[:3, :3] @ tilt
        return tr.replace(shots, T_cam=T)

    w.tool.sight.shots = tilted
    seen = Seen(t_ms=0, blocks=[], camera=Pose.from_matrix(true))
    w.first(look=lambda q: seen).find()
    assert math.dist(w.table.axis_mm, w.drive.axis_mm) < 0.6


def test_a_run_that_goes_on_keeps_the_table(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    old = World(tmp_path / "a", (190.0, 200.0))
    old.first().find()
    old.table.turn_by(75.0)
    drive = tr.open_drive((190.0, 200.0, 0.0), 4)
    table = tr.open_table(drive, tmp_path / "b", tmp_path / "a", quiet)
    assert table.axis_mm == old.table.axis_mm and table.deg == pytest.approx(old.table.deg)
    assert (tmp_path / "b" / tr.KEPT).is_file()
