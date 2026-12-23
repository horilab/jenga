"""방금 놓은 블록의 끝을 밀어 넣기의 시험 (갈래 007).

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_tuck.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_place as tp  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_tuck as tk  # pyright: ignore[reportMissingImports]
from arm_error import ArmError, Truth  # pyright: ignore[reportMissingImports]
from test_tower_place import RULES, P, holding_game  # pyright: ignore[reportMissingImports]

from horilab_msgs import Ask, Pose, run
from horilab_robot import (
    Blocked,
    Chain,
    Checked,
    Grip,
    Guarded,
    GuardedLine,
    Line,
    SceneSet,
    StepChecked,
)
from horilab_robot.fake import FakeRobot
from jenga_msgs import Block
from jenga_skills import Reach
from jenga_skills.fake import FakeWorld
from jenga_tower import TowerGeometry

MM = 1e-3
UP = np.array([0.0, 0.0, 1.0])
OUT_MM = 29.0


class Bench:
    """탑 위의 자리(층 14, index)에 블록을 sign 쪽으로 29 mm 나오게 막 놓고, 도구 축 뒤로 50 mm 물러나 선 팔."""

    def __init__(
        self,
        index: int = 0,
        sign: int = 1,
        way: int = 1,
        off_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        least_mm: float = 0.0,
        trip_mm: float | None = None,
    ) -> None:
        self.world = FakeWorld(P)
        self.geom = geom = TowerGeometry(P)
        for layer, i in geom.slots():
            self.world.add(tp.level(geom.T_cell_slot(layer, i), layer))
        self.axis = geom.axis(14) * sign
        across = np.cross(UP, self.axis)
        B = tp.level(geom.T_cell_slot(14, 0), 14)
        B[:3, 3] += self.axis * OUT_MM * MM + geom.across(14) * index * 27 * MM
        self.believed, self.block = B.copy(), self.world.add(B)
        # 손등이 탑 바깥으로 10° 돌아 있고, 카메라(도구 y)는 탑 쪽이다
        a = math.radians(tp.TURN_DEG)
        z = across * way * math.cos(a) - self.axis * math.sin(a)
        x = UP if np.cross(z, UP) @ self.axis < 0 else -UP
        T = np.eye(4)
        T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
        T[:3, 3] = B[:3, 3] + self.axis * (37.5 - 9.0) * MM - z * 50 * MM
        error = ArmError(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3))
        object.__setattr__(error, "at", lambda T: np.array(off_mm) * MM)
        self.robot = FakeRobot(world=self.world)
        self.robot.tcp, self.robot.width_mm = T, 30.0
        self.said: list[str] = []
        self.truth = Truth(self.world, error, lambda: self.robot.width_mm, self.said.append)
        self.truth.before = T
        self.least_mm, self.trip_mm = least_mm, trip_mm
        self.start = T

    def answer(self, q: Ask) -> Any:
        if isinstance(q, Chain):
            push = next(s for s in q.steps if isinstance(s, GuardedLine))
            to = push.to.to_matrix()
            edge = to[:3, 3] + tk.corner(to, -self.axis)
            left = float((edge - self.geom.center) @ self.axis) / MM - 37.5
            ok = left > self.least_mm
            steps = [StepChecked(ok=ok, why=None if ok else "랙 집이 막혔다")]
            return Checked(passed=ok, steps=steps)
        if isinstance(q, GuardedLine) and self.trip_mm is not None:
            at = self.at() / MM
            go = np.asarray(q.to.xyz_mm) - at
            stop = at + go / np.linalg.norm(go) * self.trip_mm
            part = q.to.model_copy(update={"xyz_mm": stop.tolist()})
            q = q.model_copy(update={"to": part})
            stopped: Any = self.robot.answer(q)
            self.truth.went(q, stopped.tcp.to_matrix())
            return Guarded(tcp=stopped.tcp, tripped=True)
        reply: Any = self.robot.answer(q)
        if isinstance(q, Line | GuardedLine):
            self.truth.went(q, reply.tcp.to_matrix())
        return reply

    def at(self) -> np.ndarray:
        """도구 끝점."""
        assert self.robot.tcp is not None
        return self.robot.tcp[:3, 3]

    def tuck(self) -> np.ndarray | None:
        return run(
            tk.tuck_in(P, self.geom.center, self.believed, "블록", self.said.append), self.answer
        )

    def left_mm(self) -> float:
        """진짜 블록의 끝이 탑 면에서 나온 길이."""
        return tk.sticks_out(self.world.blocks[self.block], self.geom.center, self.axis)

    def turned_deg(self) -> float:
        x = self.world.blocks[self.block][:3, 0]
        return math.degrees(math.acos(min(1.0, abs(float(x @ self.axis)))))


@pytest.mark.parametrize("way", (1, -1))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("index", (-1, 0, 1))
def test_end_that_stands_out_is_pushed_in_straight(index: int, sign: int, way: int) -> None:
    b = Bench(index, sign, way)
    told = b.tuck()
    assert told is not None
    assert b.left_mm() == pytest.approx(tk.LEFT_MM[0], abs=0.5)
    assert b.turned_deg() < 2.0 and not b.truth.hits, b.said
    true = b.world.blocks[b.block]
    assert np.linalg.norm(told[:3, 3] - true[:3, 3]) < 1.0 * MM
    assert b.robot.width_mm > 20.0, "물러난 뒤 도로 벌려 둔다"
    # 손은 블록에서 떨어진 데서 끝난다
    assert float((b.at() - true[:3, 3]) @ b.axis) > 37.5 * MM


@pytest.mark.parametrize("off", [(1.5, 1.5, 1.0), (-1.5, 1.5, -1.0), (1.5, -1.5, 1.0)])
def test_arm_that_is_a_little_off_still_pushes_it_in(off: tuple[float, float, float]) -> None:
    b = Bench(1, 1, -1, off_mm=off)
    told = b.tuck()
    assert told is not None and not b.truth.hits
    assert b.left_mm() < tk.LEFT_MM[0] + 2.5 and b.turned_deg() < 5.0, b.said


def test_fingers_go_only_as_far_as_the_hand_may_come() -> None:
    """랙 집이 탑에 걸리는 자리에서는 길이 있는 만큼만 넣는다."""
    b = Bench(least_mm=9.0)
    assert b.tuck() is not None
    assert b.left_mm() == pytest.approx(10.0, abs=0.6)


def test_nothing_moves_when_there_is_no_way() -> None:
    b = Bench(least_mm=99.0)
    assert b.tuck() is None
    assert b.left_mm() == pytest.approx(OUT_MM) and np.allclose(b.at(), b.start[:3, 3])
    assert any("길이 없다" in said for said in b.said)


def test_block_that_hardly_stands_out_is_left_alone() -> None:
    b = Bench()
    b.believed[:3, 3] -= b.axis * 21 * MM
    assert b.tuck() is None and not b.said


def test_push_that_was_stopped_tells_how_far_it_came() -> None:
    b = Bench(trip_mm=14.0)
    told = b.tuck()
    assert told is not None
    assert b.left_mm() == pytest.approx(OUT_MM - 10.0, abs=0.5)
    assert np.linalg.norm(told[:3, 3] - b.world.blocks[b.block][:3, 3]) < 1.0 * MM


def test_hand_comes_back_the_way_it_went_in_when_the_way_out_is_blocked() -> None:
    b = Bench()
    answer, seen = b.answer, []

    def walled(q: Ask) -> Any:
        if isinstance(q, Line) and any(isinstance(s, GuardedLine) for s in seen) and len(seen) == 4:
            seen.append(q)
            raise Blocked(q, "막혔다")
        if isinstance(q, Line | GuardedLine | Grip):
            seen.append(q)
        return answer(q)

    told = run(tk.tuck_in(P, b.geom.center, b.believed, "블록", b.said.append), walled)
    assert told is not None and b.robot.width_mm > 20.0
    assert float((b.at() - b.believed[:3, 3]) @ b.axis) > 37.5 * MM


# ---- 놓기에 잇기 ----


def test_block_laid_on_the_tower_is_tucked_in_and_the_scene_follows() -> None:
    """놓은 블록을 믿는 탑과 장면에도 밀어 넣은 자리로 둔다: 옛 자리로 두면 손가락이 그 속에 있다고 보고 다음 길이 막힌다."""
    g = holding_game()
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    g.tucks = True
    robot = FakeRobot(world=FakeWorld(P))
    robot.holding = True

    def answer(q: Ask) -> Any:
        if isinstance(q, Chain):
            return Checked(passed=True, steps=[StepChecked(ok=True)])
        return robot.answer(q)

    robot.attached["블록"] = object()  # type: ignore[assignment]
    robot.tcp = g.tcps[next(iter(g.tcps))].to_matrix()
    run(g.place(), answer)
    assert robot.tcp is not None
    block = g.state.top[-1].pose.to_matrix()
    out = tk.out_of(robot.tcp, block)
    assert tk.sticks_out(block, g.geom.center, out) < 10.0
    scene = [q for q in robot.log if isinstance(q, SceneSet)]
    assert scene and any(
        np.allclose(box.pose.to_matrix()[:3, 3], block[:3, 3], atol=1e-6)
        for box in scene[-1].boxes.values()
    )


def test_layer_above_may_be_reached_from_outside_once_the_ends_are_in() -> None:
    """아래 새 층의 끝이 나와 있으면 그 위층은 탑 바깥에서 들어가 놓을 수 없다. 밀어 넣은 층 위는 첫 새 층과 같다."""
    names = [f"jenga/놓기/15/{i}/{s}/-" for i in ("+1", "0", "-1") for s in "+-"]
    ways = {}
    for left in (OUT_MM, 4.0):
        g = tp.ToolGame(P, RULES, Reach.from_names(names))
        g.state, g.tucks = g.leveled(g.state), True
        top = []
        for index, sign in ((-1, 1), (0, -1), (1, 1)):
            B = tp.level(g.geom.T_cell_slot(14, 0), 14)
            B[:3, 3] += g.geom.axis(14) * sign * left * MM + g.geom.across(14) * index * 26 * MM
            top.append(Block(pose=Pose.from_matrix(B)))
        g.state = g.state.model_copy(update={"top": top})
        ways[left] = {(s.index, s.sign) for s in g.spots_for(-1) if s.layer == 15}
        beyond = [abs(tp.place_in(g.geom, s.T_block)[0]) for s in g.spots_for(-1)]
        ways[left, "far"] = min(beyond, default=99.0)
    assert ways[4.0] >= {(1, 1), (-1, -1), (0, 1), (0, -1)}
    assert ways[4.0, "far"] < ways[OUT_MM, "far"]
