"""판 도구(`push_tower`)에 돌림판을 잇는다 (갈래 007, 2026-12-24).

- `open_drive`, `open_table`: 서보와 말하는 줄을 열고, 이어서 하는 판이면 앞 판이 잰 축과 각을 그대로 쓴다.
- `FirstLook`: 새로 쌓은 탑이면 첫 보기 앞에서 판의 축과 탑의 방향을 잰다. 팔은 보기 자세 하나에 서 있고 판만 네 번 돈다. 사람은 돌림판을
  조금 다른 데 두어도 되고 (3 cm 남짓까지 실물 장으로 확인했다), 탑을 판 위에 어느 쪽으로 쌓아도 된다.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_table as tb  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray

from horilab_msgs import Steps, ask
from horilab_robot import Blocked, Done, Joints, PathTo
from horilab_vision.depth import median_depth
from jenga_msgs import Look, Seen
from jenga_skills import LookFailed
from jenga_skills.scene import game_scene
from jenga_tower import TowerGeometry, carried, carry_state
from jenga_tower.params import TowerPlace

F = NDArray[np.float64]
KEPT = "table.json"
"""판 폴더에 남기는 돌림판: 축, 각, 돌린 기록"""
LAST = Path.home() / "horilab-calibration" / "turntable.json"
"""마지막으로 잰 돌림판: 다음 판은 축이 여기 있다고 보고 재기 시작한다"""
VIEW = "jenga/보기/위/14"
"""축을 잴 때 팔이 서는 보기 자세: 바로 위에서 내려다본다. 옆에서 보는 자세(둘레/03)는 아래팔이 탑 곁 9 cm를 지나, 탑이 믿는 자리에서 벗어나 있으면
닿을 수 있다. 여기는 탑이 17층이어도 팔이 그 위에 있다 (시뮬레이션 로봇의 길 보기, 2026-12-24)"""
FINE_MM, FINE_DEG = 3.0, 1.5
"""잰 자리들이 한 축 둘레에 이 안으로 맞으면 잘 잰 것이다. 넘으면 노출을 바꿔 한 번 더 잰다"""
OFF_MM = 4.0
"""리허설: 사람이 탑을 판 가운데에서 이만큼까지 벗어나게 쌓는다 (가정)"""


def open_drive(there: Sequence[float] | None, seed: int = 0) -> tb.Drive:
    """돌림판의 서보. there(리허설에서 가짜 탑이 처음 선 자리와 방향: x, y [mm], 방향 [°])를 주면 가짜다."""
    if there is None:
        return tb.ssh_drive()
    off = np.random.default_rng(seed + 4100).uniform(-OFF_MM, OFF_MM, 2)
    return tb.FakeDrive(seed, (there[0] - off[0], there[1] - off[1]), yaw_deg=there[2])


def last_axis(file: Path | None) -> tuple[float, float]:
    """마지막으로 잰 축의 자리 (없으면 자세 표를 셈한 자리)."""
    try:
        assert file is not None
        x, y = json.loads(file.read_text(encoding="utf-8"))["axis_mm"]
        return float(x), float(y)
    except (AssertionError, OSError, ValueError, KeyError):
        return tb.AXIS_MM


def open_table(
    drive: tb.Drive,
    run_dir: Path,
    before: Path | None,
    say: Callable[[str], None],
    last: Path | None = None,
    axis_mm: Sequence[float] | None = None,
) -> tb.Table:
    """before(이어서 하는 앞 판의 폴더)가 있으면 그 판이 잰 돌림판이고, 없으면 axis_mm(없으면 마지막으로 잰 자리)에서 다시 잴 돌림판이다. 돌릴
    때마다 판 폴더에 적는다."""
    if before is None:
        table = tb.Table(drive, axis_mm or last_axis(last), say=say)
    else:
        kept = before / KEPT
        if isinstance(drive, tb.FakeDrive):
            drive.put(json.loads(kept.read_text(encoding="utf-8"))["servo_deg"])
        table = tb.Table.load(kept, drive, say)
    table.file = run_dir / KEPT
    table.save(table.file)
    return table


class FirstLook:
    """새로 쌓은 탑을 처음 보기 앞: 돌림판의 축이 어디에 있고 탑이 어느 쪽을 보는지 잰다."""

    def __init__(
        self,
        play: Any,
        station: tb.Station,
        margin_mm: float,
        exposures_us: Sequence[float],
        look: Callable[[Look], Seen] | None = None,
        last: Path | None = None,
    ) -> None:
        self.play, self.station, self.margin_mm = play, station, margin_mm
        self.exposures_us = tuple(exposures_us)
        self.look = look
        """인식 (셀 좌표로 답한다): 노출을 고르고, 책상 평면으로 카메라 자리를 바로잡는 데 쓴다. 리허설에는 없다"""
        self.last = last
        self.done = False

    @property
    def table(self) -> tb.Table:
        return self.station.robot.table

    def cover(self) -> None:
        """일어나기 앞: 아직 못 본 탑과 돌림판을 장면에 넣는다."""
        self.station.robot.stand_still(self.margin_mm)
        self.play.tool.ask(tb.unseen_tower(self.play.g.p.tower))

    def find(self) -> None:
        """축을 재고, 믿는 탑과 응용 자세를 거기로 옮긴다. 잘 안 맞으면 노출을 바꿔 다시 재고, 그래도 못 재면 곁에 묻는다."""
        play, robot, tool = self.play, self.station.robot, self.play.tool
        self.stand()
        cloud = partial(self.cloud, self.desk_fix())
        words = {"again": "다시 잰다", "go": "믿는 축으로 가고, 탑은 둘러보며 찾는다"}
        found: tb.Found | None = None
        while found is None:
            for us in self.exposures():
                tool.expose(us)
                new = tb.find_axis(self.table, cloud, play.g.geom.layers, tool.note)
                if found is None or (new is not None and new.left_mm < found.left_mm):
                    found = new
                if found is not None and self.fine(found):
                    break
            if found is None and tool.desk.ask("돌림판의 축을 못 쟀다", words, "go").word == "go":
                self.done = True
                return
        self.table.know(found)
        assert self.table.file is not None
        self.table.save(self.table.file)
        if self.last is not None:
            self.table.save(self.last)
        robot.stand_still(self.margin_mm)
        x, y = (v * 1e-3 for v in found.tower_mm)
        play.run(self.stand_on(TowerPlace(center=(x, y), yaw=0.0, layers=play.g.geom.layers)))
        self.done = True

    def stand(self) -> None:
        """위에서 내려다보는 자세로 간다. 판이 어디 있는지 아직 몰라, 못 본 탑의 덩어리가 팔에 걸리면 다른 자리에서 셈한 꼴로 선다."""
        stuck: Blocked | None = None
        for row in self.station.near(VIEW):
            q_deg = self.station.robot.loose(row["q_deg"])
            try:
                self.play.tool.ask(PathTo(to=Joints(q_deg=q_deg)))
                return
            except Blocked as error:
                stuck = stuck or error
        assert stuck is not None
        raise stuck

    @staticmethod
    def fine(found: tb.Found) -> bool:
        return found.left_mm <= FINE_MM and found.left_deg <= FINE_DEG

    def exposures(self) -> tuple[float, ...]:
        """재 볼 노출들: 인식이 고른 것이 먼저다."""
        first = self.play.tool.look_us or self.exposures_us[0]
        return first, *(us for us in self.exposures_us if us != first)

    def desk_fix(self) -> F | None:
        """선 자리에서, 팔 셈의 카메라 자리(셀)를 책상 평면으로 바로잡은 자리로 옮기는 4×4. 판만 도는 동안에는 그대로다."""
        if self.look is None:
            return None
        tool, turn = self.play.tool, self.table.at()
        thick = self.play.g.p.block.thickness / tb.MM
        q = Look(view=VIEW, what="whole", scene=tb.to_look_at(self.play.g.p.tower, turn, thick))
        try:
            seen = tool.best_look(partial(self.look, q))
        except LookFailed as error:
            tool.note(f"축 재기: 인식이 답하지 않아 팔 셈의 카메라 자리를 그대로 쓴다 ({error})")
            return None
        if seen.camera is None:
            tool.note("축 재기: 책상 평면이 안 보여 팔 셈의 카메라 자리를 그대로 쓴다")
            return None
        shots = tool.sight.shots(1, "tool/table/fix")
        return seen.camera.to_matrix() @ np.linalg.inv(turn.matrix() @ shots.T_cam)

    def cloud(self, fix: F | None, tag: str) -> tuple[F, F] | None:
        """선 자리의 깊이 장: 점들과 카메라 자리 (셀 [mm])."""
        tool = self.play.tool
        try:
            shots = tool.sight.shots(2, f"tool/table/{tag}")
        except Exception as error:
            tool.note(f"{tag}: 깊이 장을 못 받았다 ({type(error).__name__} {error})")
            return None
        T = self.table.at().matrix() @ shots.T_cam
        T = T if fix is None else fix @ T
        return td.cell_points(median_depth(shots.depths), shots.K, T), T[:3, 3] * 1e3

    def stand_on(self, place: TowerPlace) -> Steps[None]:
        """믿는 탑과 응용 자세를 잰 자리로 옮긴다."""
        g = self.play.g
        g.state = carry_state(g.state, carried(g.p.tower, place))
        g.p = replace(g.p, tower=place)
        g.geom = TowerGeometry(g.p)
        yield from ask(game_scene(g.state, g.p), Done)
        g.tower_scene = True
        yield from g.fit_poses(place)
