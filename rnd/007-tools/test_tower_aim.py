"""물기 직전과 놓기 직전에 가까이서 재어 고치기의 시험 (갈래 007, 2026-12-23): 실물처럼 자세마다 다르게 벗어나는 팔로도 블록의 제자리를 물고,
탑의 제자리에 놓는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_aim.py
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tool_sight as ts  # pyright: ignore[reportMissingImports]
import tower_aim as ta  # pyright: ignore[reportMissingImports]
import tower_near as tn  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from arm_error import ArmError, Truth  # pyright: ignore[reportMissingImports]
from desk import Desk  # pyright: ignore[reportMissingImports]
from test_tower_near import K, speckle  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Ask, Pose, run
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    Checked,
    Done,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    Named,
    PathTo,
    ReadState,
    RobotState,
    SceneSet,
    ToPose,
)
from horilab_vision.depth import median_depth
from jenga_msgs import Block, Seen
from jenga_skills.fake import FakeWorld
from jenga_skills.names import TOWER, grab_start
from jenga_tower import TowerGeometry, load_params, moved
from jenga_tower.top import Box3, overlap

ROOT = Path(__file__).resolve().parents[2]
P = tp.real_params(tp.grip_at(load_params(ROOT / "params" / "jenga.toml"), 9.0))
UP = np.array([0.0, 0.0, 1.0])
HALF = np.array([P.block.length, P.block.width, P.block.thickness]) / 2


def fixed(off_mm: Any) -> ArmError:
    """어디서나 똑같이 벗어나는 팔: 도구 축을 어느 쪽으로 두어도 off_mm."""
    error = ArmError(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3))
    object.__setattr__(error, "at", lambda T: np.asarray(off_mm, float) * 1e-3)
    return error


class Tower:
    """13층 탑에서 블록 하나(와 beside의 블록들)가 나와 있다."""

    def __init__(
        self,
        key: tuple[int, int],
        sign: int,
        out_mm: float,
        error: ArmError,
        beside: tuple[tuple[int, int], ...] = (),
    ) -> None:
        self.world = FakeWorld(P)
        self.geom = TowerGeometry(P)
        self.key, self.sign = key, sign
        self.ids: dict[tuple[int, int], int] = {}
        for layer, index in self.geom.slots():
            out = sign * out_mm * 1e-3 if (layer, index) in (key, *beside) else 0.0
            T = self.geom.T_cell_slot(layer, index, out)
            self.ids[(layer, index)] = self.world.add(tp.level(T, layer))
        self.opened = 30.0
        self.taken = 0
        self.truth = Truth(self.world, error, lambda: self.opened, lambda text: None)
        self.sight = ts.ToolWorld(
            self.world.blocks, HALF, lambda i: None, error=error, hand=self.truth.hand
        )

    def shots(self, tcp: np.ndarray, count: int = 4) -> ts.Shots:
        T_cam = tcp @ hand_eye()
        eye = self.sight.eye(T_cam, tcp)
        label = np.full((720, 1280), -1, np.int32)
        clean, shown = ts.tool_view(self.sight, K, eye, tcp=tcp, label=label)
        boxes = [(T, HALF) for i, T in self.world.blocks.items() if i != self.world.held]
        plain = (110.0 + 6e3 * speckle(0)).astype(np.uint8)
        image = ts.paint_tower(np.stack([plain] * 3, axis=-1), boxes, K, eye, shown)
        self.taken += 1
        depths = ts.like_real(clean, label, np.random.default_rng(self.taken), count)
        return ts.Shots(tuple([image] * count), tuple(depths), K, T_cam, 0)

    def table_start(self, eta: int, inside_mm: float) -> np.ndarray:
        """표의 물기 출발 자세: 도구 축은 블록에 곧게 서고, 끝점은 블록 끝에서 inside_mm 안쪽, 블록 가운데 선의 46 mm 앞이다 (12-23 리허설
        h2 ~ h11의 열여섯 번: 안쪽 15.5 ~ 25, 앞 39 ~ 54, 밑 0 ~ 5.5 mm)."""
        T = self.world.blocks[self.ids[self.key]]
        out = self.geom.axis(self.key[0]) * self.sign
        z, y = self.geom.across(self.key[0]) * eta, -out
        G = np.eye(4)
        G[:3, :3] = np.stack([np.cross(y, z), y, z], axis=1)
        G[:3, 3] = T[:3, 3] + out * (HALF[0] - inside_mm * 1e-3) - z * 46e-3 - UP * 3e-3
        return G


def blocks_of(t: Tower) -> dict[tuple[int, int], np.ndarray]:
    """믿는 탑: 팔이 벗어나 있는 것은 모른다."""
    return {k: t.world.blocks[i].copy() for k, i in t.ids.items()}


def standing(t: Tower, eta: int, inside_mm: float = 20.0) -> np.ndarray:
    """물기 앞에서 재러 서는 끝점."""
    start = t.table_start(eta, inside_mm)
    return ta.behind(start, blocks_of(t), HALF, tp.facing(t.geom, start[:3, 2]), t.key[0])


def see(t: Tower, tcp: np.ndarray, blocks=None) -> tn.Near:
    s, d = t.shots(tcp), tp.facing(t.geom, tcp[:3, 2])
    depth = median_depth(s.depths)
    return tn.look(depth, s.images[-1], K, s.T_cam, blocks or blocks_of(t), HALF, d, t.key[0])


OFFS = ((-7.0, 6.0, 2.0), (5.0, -8.0, -3.0), (9.0, 9.0, 0.0))


@pytest.mark.parametrize("key, sign", [((11, 0), 1), ((10, 0), 1), ((12, 0), -1), ((9, -1), 1)])
@pytest.mark.parametrize("eta", [1, -1])
@pytest.mark.parametrize("opened", [0.0, 30.0])
def test_tower_is_measured_from_behind_the_grab_start(key, sign, eta, opened) -> None:
    """물기 출발 자세보다 물러난 곳에서, 실물만큼 못 읽는 카메라로도 옆과 위를 1 mm, 앞뒤를 2 mm 안으로 잰다."""
    for off in OFFS:
        t = Tower(key, sign, 45.0, fixed(off))
        t.opened = opened
        tcp = standing(t, eta)
        # 물러난 만큼 다시 다가가야 하므로 멀리 가지 않는다: 가운데 블록은 25 ~ 35 mm, 먼 쪽 옆 블록은 55 mm쯤이다
        assert np.linalg.norm(tcp[:3, 3] - t.table_start(eta, 20.0)[:3, 3]) < 60e-3
        near, d = see(t, tcp), tp.facing(t.geom, tcp[:3, 2])
        # 팔이 +로 벗어나 서면 탑은 팔 셈의 좌표로 -에 있다
        want = -np.array(off)
        assert near.side_mm == pytest.approx(float(want @ np.cross(UP, d)), abs=1.0)
        assert near.up_mm == pytest.approx(want[2], abs=1.0)
        assert near.ahead_mm == pytest.approx(float(want @ d), abs=2.0)


@pytest.mark.parametrize("key", [(11, 0), (10, 0)])
@pytest.mark.parametrize("eta", [1, -1])
def test_other_blocks_that_stick_out_do_not_hide_the_height(key, eta) -> None:
    """여러 층에서 가운데 블록이 밀려 있으면 그 층의 끝면 하나는 45 mm 뒤에 있다: 앞면의 자리를 평균으로 셈해 층 사이 줄이 둘만 읽혔고, 11층을
    위아래로 재지 못한 채 물었다 (12-23 리허설 v2·v4·v5·v9)."""
    beside = tuple((k, 0) for k in (11, 10, 9, 8) if k != key[0])
    for off in OFFS:
        t = Tower(key, 1, 45.0, fixed(off), beside=beside)
        near = see(t, standing(t, eta))
        assert near.up_mm == pytest.approx(-off[2], abs=1.0)
        assert near.layers >= 2 and near.seams >= 3


@pytest.mark.parametrize("eta", [1, -1])
@pytest.mark.parametrize("side", [-11.0, -7.0, 7.0, 11.0])
def test_hole_beside_the_corner_block_does_not_hide_the_edge(eta, side) -> None:
    """가운데 블록을 뺀 층에는 모서리 블록 하나(25 mm)만 남는다: 탑이 바깥으로 7 mm 벗어나 보이면 면을 재는 칸의 절반이 그 구멍이라 그 층을
    버렸다 (12-23 리허설 x9: 앞뒤만 읽혀 옆으로 6.3 mm 틀리게 놓았다). 실물 팔은 옆으로 5 ~ 9 mm 벗어나 섰다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    for key in ((12, 0), (10, 0), (8, 0)):
        t.world.blocks.pop(t.ids.pop(key))
    tcp = standing(t, eta)
    d, believed = tp.facing(t.geom, tcp[:3, 2]), blocks_of(t)
    for T in t.world.blocks.values():
        T[:3, 3] += (np.cross(UP, d) * side + d * 3.0) * 1e-3
    near = see(t, tcp, believed)
    assert near.side_mm == pytest.approx(side, abs=1.5)
    assert near.ahead_mm == pytest.approx(3.0, abs=2.0)
    assert near.ends >= 2


@pytest.mark.parametrize("key", [(11, 0), (10, 0)])
@pytest.mark.parametrize("eta", [1, -1])
@pytest.mark.parametrize("inside", [15.5, 20.0, 25.0])
def test_tower_too_close_for_the_camera_is_not_measured(key, eta, inside) -> None:
    """출발 자세에서는 재려는 모서리가 카메라에서 92 mm보다 가깝다: 틀린 값을 믿느니 안 읽힌 것으로 둔다."""
    for off in OFFS:
        t = Tower(key, 1, 45.0, fixed(off))
        near = see(t, t.table_start(eta, inside))
        assert near.side_mm is None and near.ahead_mm is None


@pytest.mark.parametrize(
    "away", [(27.0, 0.0), (-27.0, 0.0), (0.0, 14.0), (0.0, -14.0), (22.0, 5.0)]
)
@pytest.mark.parametrize("eta", [1, -1])
def test_tower_that_is_not_where_it_is_believed_is_not_reached_for(away, eta) -> None:
    """12-13 실물: 밀며 27 mm 끌려간 탑으로 손가락이 그대로 들어가 블록이 떨어졌다. 벗어났다고 보거나 안 읽혀야 하고, 작은 값을 내면 안
    된다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, eta)
    d, believed = tp.facing(t.geom, tcp[:3, 2]), blocks_of(t)
    for T in t.world.blocks.values():
        T[:3, 3] += (np.cross(UP, d) * away[0] + d * away[1]) * 1e-3
    near = see(t, tcp, believed)
    if near.side_mm is None and near.ahead_mm is None:
        return
    with pytest.raises(ta.Elsewhere):
        ta.offset_of(near, d)


# ---- 잰 만큼 옮겨 보내기 ----


OFF = np.array([4.0, -6.0, 2.0]) * 1e-3


def at(x: float, y: float, z: float) -> Pose:
    return Pose(xyz_mm=[x, y, z], quat_xyzw=[0.0, 0.0, 0.0, 1.0])


class Robot:
    """받은 물음을 적고, 간 자리를 답하는 로봇."""

    def __init__(self) -> None:
        self.asked: list[Ask] = []
        self.tcp = at(0.0, 0.0, 0.0)

    def __call__(self, q: Ask) -> object:
        self.asked.append(q)
        if isinstance(q, PathTo):
            self.tcp = q.to.pose if isinstance(q.to, ToPose) else at(9.0, 9.0, 9.0)
            return Moved(tcp=self.tcp)
        if isinstance(q, Line):
            self.tcp = q.to
            return Moved(tcp=q.to)
        if isinstance(q, GuardedLine):
            self.tcp = q.to
            return Guarded(tcp=q.to, tripped=False)
        if isinstance(q, ReadState):
            return RobotState(
                tcp=self.tcp, holding=False, temp_c=[], temp_warn_c=60.0, temp_rest_c=70.0
            )
        return Checked(passed=True, steps=[]) if isinstance(q, Chain) else Done()


STAND = at(100.0, 50.0, 165.0)
"""재러 설 끝점"""
UNDER = tn.Carrier({}, UP)


def found(off, side: float | None = 1.0, ahead: float | None = 1.0, ends=2) -> ta.Found:
    return ta.Found(tn.Near(side, 0.0, None, None, ahead, layers=ends, ends=ends), off)


def aim(
    grab=lambda tcp: OFF,
    front=lambda d, under, before: found(OFF),
    start=lambda name: STAND,
    choose=lambda d, under, seen: None if seen is None else seen.off,
) -> tuple[ta.Aim, Robot]:
    robot = Robot()
    boxes = {"jenga/탑/01/0": Box(pose=at(1.0, 2.0, 3.0), size_mm=[75.0, 25.0, 18.0])}
    scene = SceneSet(group="jenga/탑", boxes=boxes)
    return ta.Aim(robot, lambda: scene, start, grab, front, choose), robot


def go(name: str) -> PathTo:
    return PathTo(to=Named(name=name))


GRAB = "jenga/잡기/11/0/+/옆+"


def test_after_the_grab_start_everything_moves_by_what_was_measured() -> None:
    a, robot = aim()
    a(go(GRAB))
    scene = robot.asked[-1]
    assert isinstance(scene, SceneSet)
    assert scene.boxes["jenga/탑/01/0"].pose.xyz_mm == pytest.approx([5.0, -4.0, 5.0])
    moved = a(Line(to=at(10.0, 20.0, 30.0), exit_to=at(11.0, 20.0, 30.0)))
    sent = robot.asked[-1]
    assert isinstance(sent, Line) and sent.exit_to is not None and isinstance(moved, Moved)
    assert sent.to.xyz_mm == pytest.approx([14.0, 14.0, 32.0])
    assert sent.exit_to.xyz_mm == pytest.approx([15.0, 14.0, 32.0])
    # 게임이 듣는 자리는 믿는 탑의 좌표다
    assert moved.tcp is not None and moved.tcp.xyz_mm == pytest.approx([10.0, 20.0, 30.0])
    state = a(ReadState())
    assert isinstance(state, RobotState) and state.tcp is not None
    assert state.tcp.xyz_mm == pytest.approx([10.0, 20.0, 30.0])
    pulled = a(GuardedLine(to=at(0.0, 0.0, 0.0), speed_mm_s=5.0, load_change_percent=9.0))
    assert isinstance(pulled, Guarded) and pulled.tcp.xyz_mm == pytest.approx([0.0, 0.0, 0.0])
    a(Attach(name="b", box=Box(pose=at(0.0, 0.0, 0.0), size_mm=[1.0, 1.0, 1.0]), mass_g=5.0))
    held = robot.asked[-1]
    assert isinstance(held, Attach) and held.box.pose.xyz_mm == pytest.approx([4.0, -6.0, 2.0])
    a(PathTo(to=ToPose(pose=at(1.0, 1.0, 1.0), near="jenga/놓기/14/0/+/+")))
    over = robot.asked[-1]
    assert isinstance(over, PathTo) and isinstance(over.to, ToPose)
    assert over.to.pose.xyz_mm == pytest.approx([5.0, -5.0, 3.0])
    a(Chain(steps=[Line(to=at(0.0, 0.0, 0.0))]))
    chain = robot.asked[-1]
    assert isinstance(chain, Chain) and isinstance(chain.steps[0], Line)
    assert chain.steps[0].to.xyz_mm == pytest.approx([4.0, -6.0, 2.0])


def test_what_was_measured_ends_at_the_next_view() -> None:
    """놓기 출발 자세로 가는 동안은 그대로이고, 보러 가거나 대기 자세로 가면 도로 0이다: 장면의 탑도 제자리로 온다."""
    a, robot = aim()
    a(go(GRAB))
    a(go("jenga/놓기/14/0/+/+"))
    assert a.off == pytest.approx(OFF)
    n = len(robot.asked)
    a(go("jenga/보기/둘레/03"))
    assert (a.off == 0.0).all() and len(robot.asked) == n + 2
    scene = robot.asked[-1]
    assert isinstance(scene, SceneSet)
    assert scene.boxes["jenga/탑/01/0"].pose.xyz_mm == pytest.approx([1.0, 2.0, 3.0])
    a(Line(to=at(10.0, 20.0, 30.0)))
    sent = robot.asked[-1]
    assert isinstance(sent, Line) and sent.to.xyz_mm == pytest.approx([10.0, 20.0, 30.0])


def test_nothing_measured_means_going_where_it_was_computed() -> None:
    a, robot = aim(grab=lambda tcp: None, front=lambda d, under, before: None)
    a(go(GRAB))
    assert not any(isinstance(q, SceneSet) for q in robot.asked) and (a.off == 0.0).all()
    n = len(robot.asked)
    assert a.look(UP, UNDER) is None
    a.settle(UP, UNDER, None)
    assert len(robot.asked) == n


def test_measuring_place_is_where_the_arm_goes_first() -> None:
    """출발 자세에 들렀다 물러나지 않고, 재러 설 곳으로 바로 간다."""
    stood: list[np.ndarray] = []
    a, robot = aim(grab=lambda tcp: stood.append(tcp) or OFF)
    a(go(GRAB))
    assert robot.asked[0] == PathTo(to=ToPose(pose=STAND, near=GRAB))
    assert [type(q) for q in robot.asked[1:]] == [SceneSet]
    assert stood[0][:3, 3] * 1e3 == pytest.approx(STAND.xyz_mm)


def test_no_way_to_the_measuring_place_means_the_computed_pose() -> None:
    a, robot = aim(grab=lambda tcp: pytest.fail("출발 자세에서는 너무 가까워 재지 않는다"))
    answer = robot.__call__

    def walled(q: Ask) -> object:
        if isinstance(q, PathTo) and isinstance(q.to, ToPose):
            raise Blocked(q, "아래팔 ↔ 벽")
        return answer(q)

    a.answer = walled
    said: list[str] = []
    a.note = said.append
    a(go(GRAB))
    assert robot.asked == [go(GRAB)] and (a.off == 0.0).all()
    # 말없이 넘어가면 재지 않고 문 것을 판 뒤에도 모른다 (12-27 run4)
    assert len(said) == 1 and "잡기/11/0/+/옆+" in said[0] and "아래팔 ↔ 벽" in said[0]


def test_grab_that_is_not_measured_goes_to_the_named_start() -> None:
    a, robot = aim(start=lambda name: None, grab=lambda tcp: pytest.fail("재지 않는다"))
    a(go(GRAB))
    assert robot.asked == [go(GRAB)] and (a.off == 0.0).all()


def test_measuring_before_putting_down_replaces_the_one_from_the_grab() -> None:
    new = np.array([-1.0, 2.0, 0.0]) * 1e-3
    a, robot = aim(front=lambda d, under, before: found(new))
    a(go(GRAB))
    a.settle(UP, UNDER, a.look(UP, UNDER))
    assert a.off == pytest.approx(new) and isinstance(robot.asked[-1], SceneSet)
    # 벗어났지만 얼마나인지 모르면 앞에서 잰 것을 그대로 둔다
    a.front = lambda d, under, before: found(None)
    n = len(robot.asked)
    a.settle(UP, UNDER, a.look(UP, UNDER))
    assert a.off == pytest.approx(new) and len(robot.asked) == n


def test_reading_before_putting_down_is_not_used_until_it_is_chosen() -> None:
    """두 곳에서 다 본 뒤에 정한다. 먼저 본 곳에서 반만 읽은 값으로 곧바로 옮기면, 곁이 물 때 잰 만큼(`go`)이라고 답해도 그 값이 남는다."""
    half = np.array([0.0, 6.0, 0.0]) * 1e-3
    a, robot = aim(front=lambda d, under, before: found(half), choose=lambda d, under, seen: None)
    a(go(GRAB))
    n = len(robot.asked)
    first = a.look(UP, UNDER)
    second = a.look(UP, UNDER, first)
    assert second is not None and a.off == pytest.approx(OFF) and len(robot.asked) == n
    a.settle(UP, UNDER, second)
    assert a.off == pytest.approx(OFF) and len(robot.asked) == n


# ---- 모아서 정하기 ----


def near(side=None, up=None, ahead=None) -> tn.Near:
    return tn.Near(side_mm=side, up_mm=up, ahead_mm=ahead, layers=4, seams=4)


D = np.array([0.0, 1.0, 0.0])
"""도구가 +y를 본다 (옆 = 위 × D = -x)"""


@pytest.mark.parametrize(
    ("seen", "want"),
    [
        (near(-5.0, 2.0, 3.0), (5.0, 3.0, 2.0)),
        (near(None, 2.0, 3.0), (0.0, 3.0, 2.0)),
    ],
)
def test_what_is_seen_is_put_together(seen, want) -> None:
    got = ta.offset_of(seen, D)
    assert got is not None and got * 1e3 == pytest.approx(want)


def test_nothing_seen_is_nothing() -> None:
    assert ta.offset_of(near(), D) is None


@pytest.mark.parametrize("seen", [near(-14.0, 2.0, 3.0), near(1.0, 0.0, 13.0), near(20.0)])
def test_tower_far_from_where_it_is_believed_is_told(seen) -> None:
    with pytest.raises(ta.Elsewhere):
        ta.offset_of(seen, D)


def test_tower_that_looks_higher_is_told_and_not_passed_over() -> None:
    """위아래로 6 mm 넘게 벗어나 재지면 그 값만 0으로 두고 들어가, 7 mm 높은 탑에서 손가락이 아래층 블록을 쳤다 (12-23 리허설 z3)."""
    with pytest.raises(ta.Elsewhere) as told:
        ta.offset_of(near(-5.0, 7.0, 3.0), D)
    assert told.value.off is not None and told.value.sure
    assert told.value.off * 1e3 == pytest.approx((5.0, 3.0, 7.0))
    assert "위아래로 +7.0 mm" in str(told.value)


def looked(side=None, up=None, ahead=None, ends=2, grade=0) -> tn.Near:
    return tn.Near(side, up, None, None, ahead, layers=ends, ends=ends, seams=4, grade=grade)


@pytest.mark.parametrize(
    ("first", "then", "want"),
    [
        # 앞 자리에서 못 읽은 것만 채운다 (12-23 리허설 x9: 안 읽힌 옆을 0으로 두어 6.3 mm 틀렸다)
        (looked(4.0, 1.0, None), looked(None, None, 2.0), (4.0, 1.0, 2.0)),
        (looked(None, None, 2.0), looked(4.0, 1.0, 2.5), (4.0, 1.0, 2.5)),
        # 둘 다 읽혔으면 끝면이 더 많은 층에서 읽힌 것
        (looked(4.0, 1.0, 2.0, 1), looked(5.0, 1.5, 3.0, 3), (5.0, 1.5, 3.0)),
        (looked(4.0, 1.0, 2.0, 3), looked(5.0, 1.5, 3.0, 1), (4.0, 1.5, 2.0)),
        # 층이 몇이든 블록을 받칠 층을 더 잘 읽은 것
        (looked(4.0, None, 2.0, 1, 2), looked(5.0, 1.5, 3.0, 3, 1), (4.0, 1.5, 2.0)),
        (looked(4.0, 1.0, 2.0, 3, 1), looked(5.0, None, 3.0, 1, 3), (5.0, 1.0, 3.0)),
        # 앞 자리에서 읽힌 것이 없으면 지금 것
        (None, looked(4.0, None, None), (4.0, None, None)),
    ],
)
def test_two_looks_are_put_together(first, then, want) -> None:
    near = ta.joined(first, then)
    assert (near.side_mm, near.up_mm, near.ahead_mm) == want


@pytest.mark.parametrize(
    ("near", "whole"),
    [
        (looked(4.0, None, 2.0, 1, 3), True),
        (looked(4.0, 1.0, 2.0, 3, 2), False),
        (looked(4.0, 1.0, 2.0, 3), False),
        (looked(), False),
    ],
)
def test_only_a_full_look_ends_the_looking(near, whole) -> None:
    assert ta.Found(near, ta.offset_of(near, D)).whole is whole


# ---- 물 블록 앞에서 그만두고 다시 둘러보기 ----


def before(tower: Tower, tcp: np.ndarray) -> tuple[Any, Any]:
    """tcp에 선 도구와 게임: `ToolArm.before_grab`이 쓰는 만큼."""
    from types import SimpleNamespace as Space

    from jenga_msgs import Block, Slot

    arm = object.__new__(pt.ToolArm)
    eye = Eye(tower, tcp)
    vars(arm).update(vars(eye))
    vars(arm).update(
        grabs=Counter({tower.key: 1}),
        away=set(),
        unread=False,
        half=HALF,
        bare_us=20000.0,
        world=None,
        shift=np.zeros(3),
        tower_off=np.zeros(3),
        desk=Desk(),
        proven={"물기", "놓기"},
    )
    vars(arm).update(settle=eye.settle, expose=eye.expose, note=eye.note, sight=eye)
    vars(arm).update(robot_tcp=lambda: tcp)
    slots = [
        Block(pose=Pose.from_matrix(T), slot=Slot(layer=k[0], index=k[1]))  # type: ignore[arg-type]
        for k, T in blocks_of(tower).items()
    ]
    pending = (*tower.key, tower.sign)
    return arm, Space(pending=pending, geom=tower.geom, state=Space(slots=slots, top=[]))


@pytest.mark.parametrize("eta", [1, -1])
@pytest.mark.parametrize("key", [(9, -1), (9, 0), (10, 1)])
def test_where_to_stand_is_known_before_the_block_is_pushed(key: tuple[int, int], eta: int) -> None:
    """어느 팔 꼴로 물지는 밀기 전에 정한다. 그때 물어보는 설 자리가, 다 밀고 나서 실제로 가는 자리와 같다: 나온 블록이 카메라에 가장 가까우면 더
    멀리 선다."""
    towers = [Tower(key, 1, out, fixed((0.0, 0.0, 0.0))) for out in (0.0, pt.OUT_MM)]
    start = towers[1].table_start(eta, 20.0)
    d = tp.facing(towers[1].geom, start[:3, 2])
    want = ta.behind(start, blocks_of(towers[1]), HALF, d, key[0])
    for t, out in zip(towers, (0.0, pt.OUT_MM), strict=True):
        arm, g = before(t, start)
        g.out_mm = lambda *_, out=out: out
        stand = arm.stand_for(g, grab_start(*key, 1, eta), Pose.from_matrix(start))
        assert stand.to_matrix() == pytest.approx(want, abs=1e-9)


def test_tower_that_is_elsewhere_is_looked_at_again_once() -> None:
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    for T in t.world.blocks.values():
        T[:3, 3] += np.array([25.0, 0.0, 0.0]) * 1e-3
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    # 다시 둘러본 뒤에도 잴 차례다 (건드리지 않았으니 한 번으로 치지 않는다)
    assert arm.grabs[t.key] == 0
    assert arm.before_grab(g, tcp) is None


@pytest.mark.parametrize(
    "off",
    [
        (13.0, 0.0, 0.0),
        (16.0, 0.0, -5.0),
        (-16.0, 0.0, 0.0),
        (-19.0, 0.0, 4.0),
        (0.0, 0.0, -13.0),
        (0.0, 13.5, 0.0),
    ],
)
def test_offset_that_is_still_there_after_looking_again_is_followed(off) -> None:
    """다시 둘러봐도 그만큼 벗어나 보이면 팔이 그 자세에서 그만큼 틀리게 선 것이다: 셈한 자리로 가면 그만큼 어긋나게 문다. 재는 폭의 끝에
    걸린 것(위의 25 mm)은 얼마나 벗어났는지 모르므로 따르지 않는다. 옆은 양쪽 다 20 mm까지 맞게 읽는다 (12-23 리허설 S1: 옆 15.4, 앞뒤
    -4.7 mm를 두 번 맞게 재고도 셈한 자리로 가서 헛물었다)."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    away = axes_seen(t, tcp).T @ off
    for T in t.world.blocks.values():
        T[:3, 3] += away * 1e-3
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    found = arm.before_grab(g, tcp)
    assert found is not None
    assert found * 1e3 == pytest.approx(away, abs=1.8)


@pytest.mark.parametrize("up", [7.0, -9.0])
def test_height_told_by_the_grooves_is_followed_at_once(up: float) -> None:
    """끝면의 홈으로 층까지 맞게 읽은 높이는 다시 둘러보지 않고 따른다. 실물의 다섯 층에서 7.2 ~ 9.3 mm였다 (12-23)."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    for T in t.world.blocks.values():
        T[2, 3] += up * 1e-3
    found = arm.before_grab(g, tcp)
    assert found is not None
    assert found * 1e3 == pytest.approx([0.0, 0.0, up], abs=1.8)


def test_tower_that_cannot_be_read_is_looked_at_again_once_in_a_run() -> None:
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = t.table_start(1, 20.0)  # 카메라에 너무 가깝다
    arm, g = before(t, tcp)
    arm.sight.shots = dark
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    assert arm.before_grab(g, tcp) is None
    arm.away.clear()
    assert arm.before_grab(g, tcp) is None, "다른 블록 앞에서도 또 둘러보지 않는다"


def dark(count: int, tag: str) -> ts.Shots:
    """아무것도 읽히지 않는 장."""
    image, depth = np.zeros((720, 1280), np.uint8), np.zeros((720, 1280), np.float32)
    return ts.Shots((image,), (depth,), K, np.eye(4), 0)


def axes_seen(t: Tower, tcp: np.ndarray) -> np.ndarray:
    """도구가 보는 쪽에서 본 옆, 위, 앞."""
    d = tp.facing(t.geom, tcp[:3, 2])
    return np.stack([np.cross(UP, d), UP, d])


@pytest.mark.parametrize(
    ("script", "want"),
    [
        ("take", (13.0, 0.0, 0.0)),
        ("go", (0.0, 0.0, 0.0)),
        ("nudge 0 1 -2", (13.0, 1.0, -2.0)),
    ],
)
def test_side_may_choose_where_to_grip_instead_of_a_tour(
    script: str, want: tuple[float, float, float]
) -> None:
    """물기 앞에서 탑이 너무 벗어나 보이면 물러나 탑을 다시 다 봤다 (사용자 12-22: "탑은 앆까 봤잖아 왜 또 둘러보냐고"). 곁이 사진을 보고 그
    자리에서 정할 수 있다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    axes = axes_seen(t, tcp)
    for T in t.world.blocks.values():
        T[:3, 3] += axes[0] * 13e-3
    arm.desk.script.append(script)
    off = arm.before_grab(g, tcp)
    assert axes @ (np.zeros(3) if off is None else off) * 1e3 == pytest.approx(want, abs=1.8)
    assert len(arm.desk.asked) == 1 and not arm.away


@pytest.mark.parametrize("away", [(0.0, 0.0, -14.8), (1.0, 0.0, 14.6)])
def test_side_is_shown_where_the_tower_seems_to_be_however_far_it_is(
    away: tuple[float, float, float],
) -> None:
    """14 mm 넘게 벗어나 재지면 로봇은 그 값을 믿지 않는다. 곁에는 그래도 잰 자리를 보이고, 거기를 물지 고르게 한다 (12-23 리허설 L1: 14.8 mm
    앞이라고 재고도 그림에는 셈한 자리만 그렸고, 고를 말에 잰 자리가 없었다). 답이 없으면 전처럼 한 번 둘러보고, 그다음은 셈한 자리다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    axes = axes_seen(t, tcp)
    for T in t.world.blocks.values():
        T[:3, 3] += axes.T @ away * 1e-3
    drawn = []
    ask = arm.desk.ask
    arm.desk.ask = lambda *a: (drawn.append(axes @ arm.tower_off * 1e3), ask(*a))[1]
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    assert arm.before_grab(g, tcp) is None
    arm.desk.script.append("take")
    off = arm.before_grab(g, tcp)
    assert [row["default"] for row in arm.desk.asked] == ["tour", "go", "go"]
    for seen in (*drawn, axes @ off * 1e3):
        assert seen == pytest.approx(away, abs=1.8)


def test_side_is_asked_at_every_block_when_the_tower_cannot_be_read() -> None:
    """안 읽히는 면 앞에서는 블록마다 묻는다. 답이 없으면 처음 한 번만 다시 둘러보고, 그 뒤로는 셈한 자리로 간다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    arm.sight.shots = dark
    arm.desk.script.extend(["-", "nudge 3 0 -1"])
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    off = arm.before_grab(g, tcp)
    assert off is not None
    assert axes_seen(t, tcp) @ off * 1e3 == pytest.approx((3.0, 0.0, -1.0))
    arm.shift = np.zeros(3)
    assert arm.before_grab(g, tcp) is None
    assert [row["default"] for row in arm.desk.asked] == ["tour", "go", "go"]


@pytest.mark.parametrize(
    ("seen", "script", "want"),
    [
        (looked(None, 1.0, 5.0), "-", (0.0, 1.0, 5.0)),
        (looked(None, 1.0, 5.0), "nudge 6 0 0", (6.0, 1.0, 5.0)),
        (looked(4.0, None, 2.0), "-", (4.0, 0.0, 2.0)),
        (looked(4.0, None, 2.0), "go", (0.0, 0.0, 0.0)),
    ],
)
def test_side_is_asked_when_the_tower_is_half_read_before_the_grip(
    monkeypatch, seen: tn.Near, script: str, want: tuple[float, float, float]
) -> None:
    """물기 앞에서 못 읽은 쪽은 말없이 0으로 두었다. 실물 팔은 옆으로 9, 앞뒤로 7 mm까지 틀리게 선다: 곁이 사진을 보고 채우고, 답이 없으면 전처럼
    읽은 만큼만 옮긴다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    axes = axes_seen(t, tcp)
    monkeypatch.setattr(ta, "measure", lambda *_: ta.Found(seen, ta.offset_of(seen, axes[2])))
    arm.desk.script.append(script)
    off = arm.before_grab(g, tcp)
    [asked] = arm.desk.asked
    assert asked["default"] == "take" and "못 읽었다" in asked["what"]
    assert axes @ (np.zeros(3) if off is None else off) * 1e3 == pytest.approx(want)


def before_placing() -> tuple[Any, Any, np.ndarray]:
    """든 블록을 놓을 탑 앞에 선 도구와 게임, 도구가 보는 쪽에서 본 축들 (옆, 위, 앞)."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    return arm, g, axes_seen(t, tcp)


def chosen(arm: Any, g: Any, axes: np.ndarray, near: tn.Near | None) -> Any:
    """다 보고 읽은 것이 near일 때, 탑이 벗어나 있다고 보고 놓을 양 [mm] (옆, 위, 앞). 물 때 잰 만큼이라고 보면 None이다."""
    off = arm.choose_place(g, axes[2], UNDER, None if near is None else ta.Found(near, None))
    assert off is None or (arm.tower_off == off).all()
    return None if off is None else pytest.approx(axes @ off * 1e3)


def test_side_is_asked_when_the_looks_read_the_tower_only_by_half(monkeypatch) -> None:
    """놓기 앞에서는 다 보고도 옆이나 앞뒤를 못 읽었을 때 묻는다. 위아래는 닿을 때까지 내려가므로 못 읽어도 묻지 않는다."""
    arm, g, axes = before_placing()
    at_grab = arm.tower_off = axes[0] * 3e-3
    half = looked(None, None, 5.0)
    monkeypatch.setattr(ta, "measure", lambda *_: ta.Found(half, ta.offset_of(half, axes[2])))
    assert arm.before_place(g, axes[2], UNDER) is not None
    assert not arm.desk.asked and (arm.tower_off == at_grab).all(), "더 볼 곳이 있다"
    arm.desk.script.extend(["-", "go", "nudge 2 0 0"])
    for want in ((0.0, 0.0, 5.0), None, (2.0, 0.0, 5.0)):
        arm.tower_off = at_grab
        assert chosen(arm, g, axes, half) == want
        assert arm.desk.asked[-1]["default"] == "take" and "못 읽었다" in arm.desk.asked[-1]["what"]
        assert want is not None or (arm.tower_off == at_grab).all()
    assert chosen(arm, g, axes, looked(1.0, None, 5.0)) == (1.0, 0.0, 5.0)
    assert len(arm.desk.asked) == 3


def test_one_layer_that_does_not_carry_the_block_is_not_trusted() -> None:
    """받칠 층이 안 읽히고 다른 층 하나만 읽혔으면, 그 층의 믿는 자리가 틀렸을 수 있다: 그 값으로 옮겨 놓은 블록 둘이 떨어졌다
    (12-23 리허설 w2: 15층, 7.5 ~ 10 mm 틀림). 물 때 잰 만큼이 낫고, 곁이 사진을 보고 고를 수 있다."""
    arm, g, axes = before_placing()
    alone = looked(-4.7, 0.0, 1.0, ends=1, grade=0)
    assert chosen(arm, g, axes, alone) is None
    assert arm.desk.asked[0]["default"] == "go" and "받칠 층" in arm.desk.asked[0]["what"]
    arm.desk.script.append("take")
    assert chosen(arm, g, axes, alone) == (-4.7, 0.0, 1.0)
    # 두 층이 같이 그렇거나, 받칠 층의 모서리 하나라도 읽혔으면 묻지 않는다
    for near in (looked(-4.7, 0.0, 1.0, 2, 0), looked(-4.7, 0.0, 1.0, 1, 1)):
        assert chosen(arm, g, axes, near) == (-4.7, 0.0, 1.0)
    assert len(arm.desk.asked) == 2


@pytest.mark.parametrize(
    ("script", "want", "again"),
    [
        ("-", (3.0, 0.0, 2.0), False),
        ("take", (3.0, 0.0, 2.0), False),
        ("nudge 2 0 0", (5.0, 0.0, 2.0), True),
        ("go", (0.0, 0.0, 0.0), True),
    ],
)
def test_first_reading_before_the_grip_is_shown_before_it_is_used(
    monkeypatch, script: str, want: tuple[float, float, float], again: bool
) -> None:
    """가까이서 재기는 실물에서 돌아 본 적이 없다. 처음 잰 값은 닿기 전에 그림으로 보이고, 곁이 맞다고 하면(답이 없어도) 그 뒤로는 묻지 않는다.
    틀렸다고 고쳐 주면 다음 블록 앞에서 또 묻는다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    arm.proven = set()
    axes = axes_seen(t, tcp)
    seen = looked(3.0, 0.0, 2.0)
    monkeypatch.setattr(ta, "measure", lambda *_: ta.Found(seen, ta.offset_of(seen, axes[2])))
    arm.desk.script.append(script)
    off = arm.before_grab(g, tcp)
    [asked] = arm.desk.asked
    assert asked["default"] == "take" and "처음" in asked["what"]
    assert axes @ (np.zeros(3) if off is None else off) * 1e3 == pytest.approx(want)
    arm.shift = np.zeros(3)
    arm.before_grab(g, tcp)
    assert len(arm.desk.asked) == 1 + again


def test_first_reading_before_the_block_is_put_down_is_shown_before_it_is_used() -> None:
    arm, g, axes = before_placing()
    arm.proven = set()
    seen = looked(3.5, None, 2.0, grade=3)
    arm.desk.script.append("nudge 1 0 0")
    assert chosen(arm, g, axes, seen) == (4.5, 0.0, 2.0)
    assert arm.desk.asked[0]["default"] == "take" and "처음" in arm.desk.asked[0]["what"]
    for asked in (2, 2):  # 고쳐 주었으니 다음 블록에서 또 묻고, 맞다고 하면 그친다
        assert chosen(arm, g, axes, seen) == (3.5, 0.0, 2.0)
        assert len(arm.desk.asked) == asked


def test_looking_again_and_touring_the_tower_are_different_answers() -> None:
    """물기 앞 물음의 "다시 둘러보기"가 어느 물음에서나 쓰는 `look`(사진을 다시)과 같은 낱말이라, 그렇게 답해도 사진만 다시 찍었다."""
    t = Tower((11, 0), 1, 45.0, fixed((0.0, 0.0, 0.0)))
    tcp = standing(t, 1)
    arm, g = before(t, tcp)
    axes = axes_seen(t, tcp)
    for T in t.world.blocks.values():
        T[:3, 3] += axes[0] * 13e-3
    arm.away.add(t.key)
    arm.desk.script.extend(["look", "tour"])
    with pytest.raises(ta.Elsewhere):
        arm.before_grab(g, tcp)
    assert len(arm.desk.asked) == 1 and not arm.desk.script


def test_side_may_say_where_the_tower_is_before_the_block_is_put_down() -> None:
    """놓기 앞에서 탑이 안 읽히면 물 때 잰 만큼만 믿고 놓는다. 다 보고 나서 한 번 묻고, 옮길 양을 주면 거기서 그만큼 더 옮겨 놓는다."""
    arm, g, axes = before_placing()
    arm.sight.shots = dark
    arm.tower_off = axes[0] * 1e-3
    first = arm.before_place(g, axes[2], UNDER)
    second = arm.before_place(g, axes[2], UNDER, first)
    assert second is not None and second.off is None and not arm.desk.asked
    assert arm.choose_place(g, axes[2], UNDER, second) is None
    assert len(arm.desk.asked) == 1 and arm.desk.asked[0]["default"] == "go"
    arm.desk.script.append("nudge 4 0 2")
    assert chosen(arm, g, axes, None) == (5.0, 0.0, 2.0)


@pytest.mark.parametrize("away", [(1.0, 0.0, -15.0), (0.0, 7.0, 0.0)])
def test_side_may_trust_a_far_reading_before_the_block_is_put_down(
    monkeypatch, away: tuple[float, float, float]
) -> None:
    """놓기 앞에서 옆이나 앞뒤로 14 mm, 위아래로 6 mm 넘게 벗어나 재지면 물 때 잰 만큼을 믿고 놓는다. 곁이 사진을 보고 지금 잰 것을 고를 수
    있다."""
    arm, g, axes = before_placing()
    at_grab = arm.tower_off = axes[2] * -5e-3
    near = looked(*away, ends=1, grade=2)
    monkeypatch.setattr(tn, "look", lambda *_, **__: near)
    seen = arm.before_place(g, axes[2], UNDER)
    assert seen is not None and not seen.whole and not arm.desk.asked, "다른 곳에서 더 본다"
    drawn = []
    ask = arm.desk.ask
    arm.desk.ask = lambda *a: (drawn.append(axes @ arm.tower_off * 1e3), ask(*a))[1]
    assert arm.choose_place(g, axes[2], UNDER, seen) is None and (arm.tower_off == at_grab).all()
    assert arm.desk.asked[0]["default"] == "go"
    arm.desk.script.append("take")
    assert chosen(arm, g, axes, seen.near) == away
    assert [off == pytest.approx(away) for off in drawn] == [True, True], "그림의 초록"


def test_reading_that_is_large_but_sure_is_used_before_the_block_is_put_down() -> None:
    """14 mm까지는 크게 벗어나 보여도 그 양이 맞다: 팔이 그 자세에서 그만큼 틀리게 선 것이다."""
    arm, g, axes = before_placing()
    assert chosen(arm, g, axes, looked(13.0, 0.0, 1.0, 2, 3)) == (13.0, 0.0, 1.0)
    assert not arm.desk.asked


def test_rehearsed_arm_that_is_off_grips_as_far_off_as_it_looks() -> None:
    """리허설의 `--arm-off`: 카메라만 벗어나고 손가락은 벗어나지 않으면, 사진대로 옮겨 무는 것이 틀린 답이 된다 (12-23 리허설 L1: 14.8 mm를
    옮겨 물고 12.6 mm 틀렸다)."""
    away = np.array([0.0, 0.0, 0.0])
    error = ArmError(
        np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3), np.array([9e-3, 0, 0])
    )
    t = Tower((11, 0), 1, 45.0, error)
    start = t.table_start(1, 20.0)
    start[:3, 3] += start[:3, 2] * 38e-3  # 손가락이 블록에 들어선 자리
    straight = Tower((11, 0), 1, 45.0, fixed(away))
    gripped = []
    for world, tcp in (
        (straight, start),
        (t, start - np.pad([[9e-3], [0], [0]], ((0, 1), (3, 0)))),
    ):
        assert world.truth.grasp(tcp, "close", 10.0) is not None
        held = world.world._tool_block
        assert held is not None
        gripped.append(held[:3, 3])
    assert gripped[0] == pytest.approx(gripped[1])
    # 멀리서 둘러본 인식에는 들어가지 않는다: 둘러본 뒤에 탑이 옮겨진 것과 같다
    seen = Seen(t_ms=0, blocks=[Block(pose=Pose.from_matrix(np.eye(4)))])
    read = np.array([t.truth.seen(seen, start).blocks[0].pose.xyz_mm for _ in range(200)])
    assert np.median(read, axis=0) == pytest.approx((0.0, 0.0, 0.0), abs=1.0)


# ---- 놓기 전에 탑 앞에 서서 재기 ----


class Eye:
    """`tower_aim.measure`가 쓰는 만큼의 도구."""

    bare_us = 20000.0
    half = HALF

    def __init__(self, tower: Tower, tcp: np.ndarray) -> None:
        self.sight = self
        self.tower, self.tcp = tower, tcp
        self.notes: list[str] = []

    def settle(self) -> bool:
        return True

    def expose(self, us: float) -> None:
        pass

    def shots(self, count: int, tag: str) -> ts.Shots:
        return self.tower.shots(self.tcp, count)

    def note(self, text: str) -> None:
        self.notes.append(text)


def drive(steps, answer):
    try:
        q = next(steps)
        while True:
            q = steps.send(answer(q))
    except StopIteration as end:
        return end.value


TAKEN = ((11, 0), (10, 0), (9, 0), (8, 0))
"""빼는 차례 (오늘 계획)"""


def held_over(
    layers_laid: int, pick: int, turn_deg: float = tp.TURN_DEG
) -> tuple[Tower, tp.ToolGame, Any, np.ndarray, int]:
    """위에 layers_laid개를 놓은 탑과, 다음 블록을 pick번째 자리에 놓으려는 손: (탑, 게임, 자리, 내려놓을 자세, 도구 축). 놓은 것과 든
    것은 탑에서 뺀 것이라 그 자리는 구멍이다."""
    from test_tower_place import game  # pyright: ignore[reportMissingImports]

    from jenga_msgs import Block

    g = game(P)
    gone = TAKEN[: layers_laid + 1]
    left = [b for b in g.state.slots if b.slot is not None and b.slot.key() not in gone]
    g.state = g.state.model_copy(update={"slots": left})
    for _ in range(layers_laid):
        spot = next(iter(g.place_options(None, 1)))[0]
        g.state = g.state.model_copy(
            update={"top": [*g.state.top, Block(pose=Pose.from_matrix(spot.T_block))]}
        )
    spots = [
        (s, e)
        for eta in (1, -1)
        for s, e in g.place_options(None, eta)
        if s.layer == (14 if layers_laid < 3 else 15)
    ]
    spot, eta = spots[pick % len(spots)]
    t = Tower((11, 0), 1, 0.0, fixed((0.0, 0.0, 0.0)))
    for key in gone:
        t.world.blocks.pop(t.ids.pop(key))
    for b in g.state.top:
        t.world.add(b.pose.to_matrix())
    d = g.geom.across(spot.layer) * eta
    # 카메라가 탑 쪽에 오게: 문 끝은 spot.sign 쪽이고, 도구 y는 그 반대쪽을 본다. 손등이 탑에서 멀어지게 turn_deg 돌려 문다
    a = math.radians(turn_deg)
    along = -spot.T_block[:3, 0]
    z = d * math.cos(a) + along * math.sin(a)
    y = along * math.cos(a) - d * math.sin(a)
    G = np.eye(4)
    G[:3, :3] = np.stack([np.cross(y, z), y, z], axis=1)
    G[:3, 3] = spot.T_block[:3, 3] + spot.T_block[:3, 0] * (P.block.length / 2 - 9e-3)
    return t, g, spot, G, eta


def stood_before(
    t: Tower, g: tp.ToolGame, spot: Any, G: np.ndarray
) -> tuple[list[Ask], list[ta.Found | None]]:
    """든 블록을 쥐고 재러 서서 내려놓을 자리 위로 간다: (로봇에 한 물음, 선 곳마다 잰 것)."""
    i = t.world.add(G.copy())
    t.world.held = i
    t.world._tool_block = np.linalg.inv(G) @ spot.T_block
    went: list[Ask] = []
    found: list[ta.Found | None] = []

    def look(d: np.ndarray, under: tn.Carrier, before: ta.Found | None) -> ta.Found | None:
        stand = went[-1]
        assert isinstance(stand, PathTo) and isinstance(stand.to, ToPose)
        eye, layer = Eye(t, stand.to.pose.to_matrix()), tp.middle_seen(g.geom)
        seen = None if before is None else before.near
        found.append(ta.measure(eye, tp.slots_of(g), d, layer, "놓기", seen, under))
        return found[-1]

    def answer(q: Ask) -> object:
        went.append(q)
        return Moved()

    g.aim = look
    hover = tp.hover_over(P, G).to_matrix()
    assert drive(g.near_first(spot)(hover, "jenga/놓기/14/0/+/+"), answer) is True
    assert isinstance(went[-1], Line) and went[-1].to.to_matrix() == pytest.approx(hover)
    return went, found


@pytest.mark.parametrize("laid", [0, 1, 2, 3])
@pytest.mark.parametrize(
    ("pick", "turn"),
    [(0, tp.TURN_DEG), (1, tp.TURN_DEG), (2, tp.TURN_DEG), (3, tp.TURN_DEG), (0, 0)],
)
def test_tower_is_measured_past_the_block_in_the_hand(laid: int, pick: int, turn: float) -> None:
    """든 블록이 화면 가운데를 가리고 카메라가 실물만큼 못 읽어도, 먼저 서는 곳에서 옆과 앞뒤를 2 mm 안으로 잰다. 위아래는 안 읽히면 0으로
    둔다: 내려놓을 때 닿음으로 안다."""
    for off in ((-9.0, 7.0, 2.0), (7.0, -9.0, -3.0)):
        t, g, spot, G, _ = held_over(laid, pick, turn)
        t.truth.error = t.sight.error = fixed(off)
        went, found = stood_before(t, g, spot, G)
        last = found[-1]
        assert last is not None and last.off is not None
        up = 0.0 if last.near.up_mm is None else -off[2]
        assert last.off * 1e3 == pytest.approx((-off[0], -off[1], up), abs=2.0)
        # 재러 서는 곳에서 든 블록은 탑에도 위에 놓인 블록에도 닿지 않는다
        t.truth.error = fixed((0.0, 0.0, 0.0))
        for stand in went[: len(found)]:
            assert isinstance(stand, PathTo) and isinstance(stand.to, ToPose)
            assert t.truth.touched(stand.to.pose.to_matrix()) == ""


@pytest.mark.parametrize("laid", [0, 1, 2, 3])
@pytest.mark.parametrize("pick", [0, 1, 2, 3])
def test_what_carries_the_block_is_what_is_measured(laid: int, pick: int) -> None:
    """손으로 쌓은 탑은 층마다 옆으로 다르다. 12-23 리허설 u3: 13층이 9·11층보다 3.5 mm 비껴 있었는데 9·11층으로 재어, 블록이 7 mm 더
    나오게 놓여 떨어졌다. 받칠 층(14층에 놓을 때는 13층, 15층에 놓을 때는 먼저 놓은 블록들)이 있는 자리를 따라야 한다."""
    for aside in (3.5, -3.5):
        off = np.array([-4.0, 3.0, 1.0])
        t, g, spot, G, _ = held_over(laid, pick)
        t.truth.error = t.sight.error = fixed(off)
        along = spot.T_block[:3, 0]
        for T in t.world.blocks.values():
            if tp.layer_of(T) == spot.layer - 1:
                T[:3, 3] += along * aside * 1e-3
        _, found = stood_before(t, g, spot, G)
        last = found[-1]
        assert last is not None and last.off is not None
        # 따로 놓인 블록들은 모서리 하나로 정한다: 모서리는 바깥으로 1.8 mm까지 넓게 읽힌다
        loose = laid == 3
        want = aside - off @ along
        assert float(last.off @ along) * 1e3 == pytest.approx(want, abs=1.9 if loose else 1.2)
        assert last.whole and len(found) == 1, "한 번만 재면 된다"


@pytest.mark.parametrize("laid", [2, 3])
@pytest.mark.parametrize("pick", [0, 1, 2, 3])
def test_way_from_the_measuring_place_does_not_scrape_the_laid_blocks(laid: int, pick: int) -> None:
    """재고 나서 놓을 자리 위로 가는 길에 든 블록이 먼저 놓은 블록에 가까이 가지 않는다 (12-23 리허설 g2·g4·g5: 15층에 놓으러 비스듬히
    올라가다 14층 블록을 쳤다)."""
    t, g, spot, G, _ = held_over(laid, pick)
    held = np.linalg.inv(G) @ spot.T_block
    tower = [Box3(T, HALF) for T in t.world.blocks.values()]
    tcp = np.eye(4)
    nearest: list[float] = []

    def gap(T: np.ndarray) -> float:
        """든 블록과 탑 사이의 틈 [mm]: 20 mm까지만 본다"""
        box = Box3(T @ held, HALF)
        return next(
            (
                mm
                for mm in np.arange(0.0, 20.0, 0.5)
                if any(overlap(box, b, -mm / 2e3) for b in tower)
            ),
            20.0,
        )

    def answer(q: Ask) -> object:
        nonlocal tcp
        if isinstance(q, PathTo):
            assert isinstance(q.to, ToPose)
            tcp = q.to.pose.to_matrix()
            return Moved()
        assert isinstance(q, Line)
        end = q.to.to_matrix()
        run_mm = np.linalg.norm(end[:3, 3] - tcp[:3, 3]) * 1e3
        steps = np.linspace(0.0, 1.0, max(2, int(run_mm / 3.0)))
        least = min(gap(moved(tcp, (end[:3, 3] - tcp[:3, 3]) * k)) for k in steps)
        # 컨트롤러처럼: 닿아도 된다고 하지 않은 길은 여유 안으로 들지 못한다
        free = any(c.part == "held" and c.other == TOWER for c in q.allowed)
        room = next((m.mm for m in q.margins if m.other == TOWER), 5.0)
        if not free and least < room:
            raise Blocked(q, "쥔 블록이 탑에 가깝다")
        nearest.append(least)
        tcp = end
        return Moved(tcp=q.to)

    g.aim = lambda d, under, before: found(np.zeros(3))
    hover = tp.hover_over(P, G).to_matrix()
    assert run(g.near_first(spot)(hover, "jenga/놓기/14/0/+/+"), answer) is True
    assert tcp == pytest.approx(hover)
    assert min(nearest) >= 4.0


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("first", [None, found(OFF, side=None), found(OFF, ends=1)])
def test_tower_that_was_not_read_is_looked_at_from_another_place(first, blocked: bool) -> None:
    """한 곳에서 못 쟀거나 반만 쟀으면 다른 곳에서 한 번 더 재고 합친다. 거기 설 길이 없으면 선 곳에서 그대로 간다."""
    _, g, spot, G, _ = held_over(0, 0)
    asked: list[Ask] = []
    aimed: list[object] = []
    chose: list[tuple[int, object]] = []

    def answer(q: Ask) -> object:
        asked.append(q)
        if blocked and isinstance(q, PathTo) and aimed:
            raise Blocked(q, "벽")
        return Moved()

    def look(d: np.ndarray, under: tn.Carrier, before: ta.Found | None) -> ta.Found | None:
        aimed.append(before)
        return first

    g.aim, g.aimed = look, lambda d, under, seen: chose.append((len(asked), seen))
    hover = tp.hover_over(P, G).to_matrix()
    assert run(g.near_first(spot)(hover, "jenga/놓기/14/0/+/+"), answer) is True
    assert aimed == ([None] if blocked else [None, first])
    # 다 보고 나서, 놓을 자리로 가기 전에 한 번 정한다
    ways = [i for i, q in enumerate(asked) if isinstance(q, PathTo)]
    assert chose == [(len(ways), first)] and isinstance(asked[len(ways)], Line)
    assert isinstance(asked[-1], Line) and asked[-1].to.to_matrix() == pytest.approx(hover)


@pytest.mark.parametrize("stands", [None, True, False])
@pytest.mark.parametrize("seen", [None, ta.Found(tn.Near(), None)])
def test_block_is_not_let_go_over_a_tower_that_is_gone(
    stands: bool | None, seen: ta.Found | None
) -> None:
    """어느 자리에서도 탑이 하나도 안 읽히면 멀리서 서 있는지 본다. 무너졌으면 놓지 않고, 서 있으면 (보러 간 자리에서) 길을 찾아 놓으러 간다."""
    _, g, spot, G, _ = held_over(0, 0)
    asked: list[Ask] = []

    def answer(q: Ask) -> object:
        asked.append(q)
        return Moved()

    def standing() -> Any:
        yield from ()
        return stands

    chose: list[object] = []
    g.aim, g.standing = lambda d, under, before: seen, standing
    g.aimed = lambda d, under, seen: chose.append(seen)
    steps = g.near_first(spot)(tp.hover_over(P, G).to_matrix(), "jenga/놓기/14/0/+/+")
    if stands is False:
        with pytest.raises(tp.Fallen):
            run(steps, answer)
        assert not chose
    else:
        assert run(steps, answer) is (stands is None)
        assert chose == [seen]
    assert any(isinstance(q, Line) for q in asked) == (stands is None)


@pytest.mark.parametrize("sure", [False, True])
def test_no_way_to_stand_before_the_tower(sure: bool) -> None:
    """재러 설 길이 없으면, 잴 수 있는 자리를 찾는 동안(sure)은 다른 자리로 넘기고 아니면 재지 않고 간다."""
    _, g, spot, G, _ = held_over(0, 0)
    asked: list[Ask] = []

    def answer(q: Ask) -> object:
        asked.append(q)
        raise Blocked(q, "벽")

    g.aimed = lambda *_: pytest.fail("보지 못했다")
    steps = g.near_first(spot, sure)(tp.hover_over(P, G).to_matrix(), "jenga/놓기/14/0/+/+")
    if sure:
        with pytest.raises(Blocked):
            run(steps, answer)
    else:
        assert run(steps, answer) is False
    assert len(asked) == len(tp.PEEKS_MM)
