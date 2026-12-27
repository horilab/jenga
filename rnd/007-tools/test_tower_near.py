"""선 자리에서 도구 끝과 탑의 어긋남을 재고 맞추기의 시험 (갈래 007): 그린 깊이와 그림에서 넣은 어긋남을 되찾는지, 어긋난 팔로도 도구 끝이
끝면 가운데에 오는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_near.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import overlay  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import push_tower as pt  # pyright: ignore[reportMissingImports]
import tool_sight as ts  # pyright: ignore[reportMissingImports]
import tower_feel as tf  # pyright: ignore[reportMissingImports]
import tower_near as tn  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import (
    Blocked,
    Chain,
    Checked,
    Done,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    PathTo,
    SceneSet,
    StepChecked,
)
from jenga_game.game import RobotMove
from jenga_game.module import load_rule_sets
from jenga_msgs import Block
from jenga_skills import TOWER, Reach
from jenga_tower import TowerGeometry, load_params, push_frame
from jenga_tower.rules import Turn
from jenga_tower.top import Box3, box_of, overlap

ROOT = Path(__file__).resolve().parents[2]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
HALF = np.array([P.block.length, P.block.width, P.block.thickness]) / 2
K = np.array([[643.0, 0.0, 635.8], [0.0, 643.0, 358.8], [0.0, 0.0, 1.0]])


def tower() -> dict[tuple[int, int], np.ndarray]:
    out = {}
    for layer in range(1, P.tower.layers + 1):
        for index in (-1, 0, 1):
            T = np.eye(4)
            axis = GEOM.axis(layer)
            T[:3, 0] = axis
            T[:3, 1] = np.cross((0.0, 0.0, 1.0), axis)
            T[:3, 3] = GEOM.slot_center(layer, index)
            out[(layer, index)] = T
    return out


@lru_cache
def speckle(i: int) -> np.ndarray:
    """그림 바탕의 흔들림. 장마다 새로 뽑으면 시험이 느려 돌려 쓴다."""
    return np.random.default_rng(i).normal(0.0, 0.5e-3, (720, 1280)).astype(np.float32)


class Eyes:
    """팔 셈의 끝점에 붙은 카메라로 가짜 세상을 그린다 (실제 카메라는 팔이 어긋난 만큼 옮겨 있다)."""

    def __init__(self, world: ts.ToolWorld, tcp: object, neck: bool = True) -> None:
        self.world, self.tcp, self.neck = world, tcp, neck
        self.taken = 0
        self.tower = 0

    def shots(self, count: int, tag: str) -> ts.Shots:
        T_cam = self.tcp() @ hand_eye()  # type: ignore[operator]
        eye = T_cam.copy()
        eye[:3, 3] += self.world.arm_off_m
        label = np.full((720, 1280), -1, np.int32)
        clean, shown = ts.tool_view(self.world, K, eye, label=label)
        if not self.neck:  # 도구의 깊이가 안 읽히는 장
            clean = np.where(shown, clean, 0.0).astype(np.float32)
        plain = (110.0 + 6e3 * speckle(0)).astype(np.uint8)
        boxes = [(T, self.world.half) for T in self.world.blocks.values()]
        image = ts.paint_tower(np.stack([plain] * 3, axis=-1), boxes, K, eye, shown)
        self.taken += 1
        depths = ts.like_real(clean, label, np.random.default_rng(self.taken), count, self.tower)
        return ts.Shots(tuple([image] * count), tuple(depths), K, T_cam, 0)

    def exposure(self, us: float, gain: float = 16.0) -> None:
        pass


def off_of(d: np.ndarray, side_mm: float, up_mm: float, ahead_mm: float = 0.0) -> np.ndarray:
    """팔이 벗어난 양 [m]: 미는 쪽에서 본 옆, 위, 앞."""
    side = np.cross((0.0, 0.0, 1.0), d)
    return (side * side_mm + np.array([0.0, 0.0, up_mm]) + d * ahead_mm) * 1e-3


def stood(
    key: tuple[int, int], sign: int, up: int, twist: float, off, seat, neck: bool = True, known=None
):
    """key 블록 앞 10 mm에 선 팔이 off만큼 어긋나 있고 도구 끝이 seat만큼 어긋나 물렸을 때의 장과 읽은 어긋남. known: 건네받은 자리에서
    재 둔 seat."""
    blocks = tower()
    frame = push_frame(GEOM, key[0], sign, blocks[key])
    d = frame[:3, 0]
    tcp = pt.tool_pose(frame, -pt.STAND_MM, up, P.block.length, twist)
    tip = tcp.copy()
    tip[:3, 3] += tip[:3, 2] * pt.TIP_BELOW_TCP_MM * 1e-3
    world = ts.ToolWorld(
        dict(enumerate(blocks.values())),
        HALF,
        lambda i: list(blocks)[i],
        arm_off_m=off_of(d, *off),
        seat_m=np.array([*seat, 0.0]) * 1e-3,
    )
    world.move(tip)
    shots = Eyes(world, lambda: tcp, neck).shots(6, "")
    depth = pt.median_depth(shots.depths)
    near = tn.look(depth, shots.images[-1], K, shots.T_cam, blocks, HALF, d, key[0], tip, known)
    return near, d, tip


@pytest.mark.parametrize("key", [(12, 0), (11, 0), (8, 0), (11, -1)])
@pytest.mark.parametrize("up", [1, -1])
def test_near_look_reads_how_far_the_arm_is_off(key: tuple[int, int], up: int) -> None:
    """12-13 실물: 선 자리에서 탑이 믿는 자리보다 옆으로 최대 9 mm, 위아래로 3 mm 어긋나 보였다."""
    for side, high in ((-9.0, 2.0), (9.0, -3.0)):
        near, _, _ = stood(key, 1, up, 0.0, (side, high, 2.0), (0.0, 0.0))
        # 팔이 +로 벗어나 서면 탑은 팔 셈의 좌표로 -에 있다. 옆은 1 mm 남짓까지 틀린다 (실물만큼 못 보는 카메라. 끝면 여유는 8.5 mm)
        assert near.side_mm == pytest.approx(-side, abs=1.2)
        assert near.up_mm == pytest.approx(-high, abs=0.7)
        assert near.tool_side_mm == pytest.approx(0.0, abs=0.8)
        assert near.tool_up_mm == pytest.approx(0.0, abs=0.6)
        assert near.ahead_mm == pytest.approx(-2.0, abs=0.8)


@pytest.mark.parametrize("up", [1, -1], ids=["카메라 왼쪽", "카메라 오른쪽"])
@pytest.mark.parametrize("side", [-21.0, -17.0, -14.0, 14.0, 17.0, 21.0])
def test_tower_far_to_the_side_is_read_where_it_is(side: float, up: int) -> None:
    """믿는 모서리의 둘레만 찾아서, 탑이 카메라에서 먼 쪽으로 더 벗어나 있으면 그 끝의 값(13.6 mm)을 맞는 값처럼 냈고 22 mm면 못 읽었다. 12-27
    실물 판에서 짝수 층의 옆 어긋남이 12.1 ~ 12.6 mm로, 그 끝에 닿기 직전이었다."""
    near, _, _ = stood((8, 0), 1, up, 0.0, (side, 1.0, 3.0), (0.0, 0.0))
    assert near.side_mm == pytest.approx(-side, abs=1.2)
    assert near.ahead_mm == pytest.approx(-3.0, abs=1.2)
    assert near.ends >= tn.MIN_LAYERS and near.seams >= tn.MIN_SEAMS


@pytest.mark.parametrize("key", [(9, 0), (8, 0)])
@pytest.mark.parametrize("high", [-9.0, 7.5, 10.0, -13.0])
def test_height_is_read_by_the_grooves_when_the_arm_is_half_a_layer_off(
    key: tuple[int, int], high: float
) -> None:
    """층 사이 줄은 18 mm마다 똑같아 보인다. 12-23 실물 11층에서 탑이 7 ~ 9 mm 높게 보였고 (돌림판 위의 9층이 그 높이다), 믿는 높이가 그만큼
    틀리면 한 층 아래의 줄을 제 줄로 읽었다. 홈 있는 끝면과 매끈한 옆면이 제 층에 있는지 보면 갈린다."""
    near, _, _ = stood(key, 1, 1, 0.0, (3.0, high, 1.0), (0.0, 0.0))
    assert near.up_mm == pytest.approx(-high, abs=0.8) and near.sure_up
    assert near.side_mm == pytest.approx(-3.0, abs=1.2)
    assert near.ahead_mm == pytest.approx(-1.0, abs=1.0)


def test_height_a_whole_layer_off_is_not_read_as_right() -> None:
    near, _, _ = stood((9, 0), 1, 1, 0.0, (0.0, 18.2), (0.0, 0.0))
    assert near.up_mm is None and not near.sure_up


@pytest.mark.parametrize("twist", [0.0, 8.0, -8.0])
@pytest.mark.parametrize("seat", [(1.5, -2.5), (-1.5, 2.0)])
def test_near_look_reads_a_tool_that_sits_crooked(twist: float, seat: tuple[float, float]) -> None:
    near, d, tip = stood((11, 0), 1, 1, twist, (3.0, -1.0), seat)
    want = tip[:3, 0] * seat[0] + tip[:3, 1] * seat[1]
    side = np.cross((0.0, 0.0, 1.0), d)
    assert near.tool_side_mm == pytest.approx(float(want @ side), abs=0.8)
    assert near.tool_up_mm == pytest.approx(float(want[2]), abs=0.6)
    assert near.side_mm == pytest.approx(-3.0, abs=1.2)


def test_ragged_depth_is_not_taken_for_the_edge_of_the_tower() -> None:
    """층마다 다른 데까지만 깊이가 읽히면 거기가 모서리로 보인다: 층끼리 크게 흩어지면 쓰지 않는다."""
    blocks = tower()
    frame = push_frame(GEOM, 11, 1, blocks[(11, 0)])
    d, side = frame[:3, 0], np.cross((0.0, 0.0, 1.0), frame[:3, 0])
    T_cam = pt.tool_pose(frame, -pt.STAND_MM, 1, P.block.length) @ hand_eye()
    depth = ts.render_depth([(T, HALF) for T in blocks.values()], K, T_cam)
    gray = np.full(depth.shape, 110, np.uint8)
    near = tn.look(depth, gray, K, T_cam, blocks, HALF, d, 11)
    assert near.side_mm == pytest.approx(0.0, abs=0.8) and near.layers >= 3
    toward = 1.0 if float((T_cam[:3, 3] - frame[:3, 3]) @ side) > 0 else -1.0
    v, u = np.mgrid[0:720, 0:1280]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], axis=-1)
    cell = rays * depth[..., None] @ T_cam[:3, :3].T + T_cam[:3, 3]
    layer = np.floor(cell[..., 2] / P.block.thickness).astype(int)
    # 재는 것은 끝면이 보이는 층(하나 걸러 하나)이므로 그 층끼리 흩어지게 한다
    cut = np.array([0.0, 13.0, 2.0, 12.0, 7.0])[layer // 2 % 5]
    out = (cell - frame[:3, 3]) @ side * toward * 1e3 > 37.5 - cut
    ragged = np.where(out, 0.0, depth).astype(np.float32)
    assert tn.look(ragged, gray, K, T_cam, blocks, HALF, d, 11).side_mm is None
    # 앞뒤도 층마다 제각각이면 쓰지 않는다 (12-13 실물 장 하나: 1.8, 9.2, 13.3, 16.6 mm)
    bump = np.array([0.0, 9.0, -8.0, 10.0, -6.0])[layer // 2 % 5]
    uneven = np.where(depth > 0, depth + bump * 1e-3, 0.0).astype(np.float32)
    assert tn.look(uneven, gray, K, T_cam, blocks, HALF, d, 11).ahead_mm is None


def test_tool_that_depth_cannot_see_is_left_to_the_joints() -> None:
    near, _, _ = stood((11, 0), 1, 1, 0.0, (5.0, 0.0), (0.0, 2.0), neck=False)
    assert near.tool_side_mm is None and near.tool_up_mm is None
    assert near.nudge(np.zeros(3))[0] == pytest.approx(-5.0, abs=0.8)


def test_seat_measured_at_the_hand_over_is_used_when_the_neck_is_not_read() -> None:
    """12-22 실물: 도구가 1.8°쯤 비스듬히 걸려 끝이 3 ~ 4 mm 벗어나 보였다 (끝면 여유는 위아래 5 mm)."""
    seat = (2.5, -2.0)
    real, d, tip = stood((11, 0), 1, 1, 0.0, (3.0, -1.0), seat, known=(9.0, 9.0))
    blind, _, _ = stood((11, 0), 1, 1, 0.0, (3.0, -1.0), seat, neck=False, known=seat)
    want = tip[:3, 0] * seat[0] + tip[:3, 1] * seat[1]
    side = np.cross((0.0, 0.0, 1.0), d)
    assert real.tool_here and not blind.tool_here
    for near in (real, blind):
        assert near.tool_side_mm == pytest.approx(float(want @ side), abs=0.8)
        assert near.tool_up_mm == pytest.approx(float(want[2]), abs=0.6)


def test_seat_is_measured_over_the_desk_after_the_hand_over(tmp_path: Path) -> None:
    desk = {}
    for i, (x, y) in enumerate((x, y) for x in range(-150, 500, 75) for y in range(-500, 200, 25)):
        desk[i] = np.eye(4)
        desk[i][:3, 3] = np.array([x, y, -9.0]) * 1e-3
    world = ts.ToolWorld(desk, HALF, lambda i: None, seat_m=np.array([2.5, -2.0, 0.0]) * 1e-3)
    robot: Any = Exact()
    robot.T = pt.down_pose(*pt.AT_MM, pt.TIP_BELOW_TCP_MM + pt.HAND_TIP_MM, pt.HAND_YAW_DEG)
    arm = pt.ToolArm(
        robot, robot, Eyes(world, lambda: robot.T), P, {}, tmp_path, lambda: False, world=world
    )
    world.move(arm.robot_tip())
    assert not arm.tune(0.0), "표식을 그리지 않은 장이다"
    assert arm.seat == pytest.approx((2.5, -2.0), abs=0.8)


@pytest.mark.parametrize(
    ("grip", "other", "rest", "loose", "want"),
    [
        # 두 모서리가 제 폭만큼 떨어져 있으면 둘의 가운데. 블록 사이가 벌어진 층은 제 폭보다 넓다 (문 끝은 +쪽이다)
        (4.0, 5.0, 9.0, False, (4.5, 3)),
        (8.0, 4.0, 9.0, False, (6.0, 3)),
        (4.0, 8.0, 5.0, False, (4.0, 2)),
        # 폭이 다르면 하나는 잘못 읽은 것이다 (12-05 실물 장에서 86층 가운데 12층, 3 ~ 12 mm): 다른 층들과 가까운 쪽
        (4.0, 11.0, 3.0, False, (4.0, 2)),
        (11.0, 4.0, 3.0, False, (4.0, 1)),
        (11.0, 4.0, None, False, None),
        # 하나만 읽혔으면, 다른 층들과 아주 다르지 않을 때만
        (4.0, None, 3.0, False, (4.0, 2)),
        (None, 4.0, 3.0, False, (4.0, 1)),
        (4.0, None, None, False, (4.0, 2)),
        (4.0, None, -2.0, False, None),
        (None, None, 3.0, False, None),
        # 따로 놓인 블록들은 하나하나 따로 벗어나 있다: 문 끝 쪽 블록의 모서리
        (4.0, 5.0, 3.0, True, (4.0, 3)),
        (4.0, 9.0, 3.0, True, (4.0, 3)),
        (None, 4.0, 3.0, True, (4.0, 1)),
    ],
)
@pytest.mark.parametrize("camera", [1.0, -1.0])
def test_layer_that_carries_the_block_is_read_by_its_own_corners(
    monkeypatch, camera: float, grip, other, rest, loose: bool, want
) -> None:
    d = np.array([1.0, 0.0, 0.0])
    side = np.cross((0.0, 0.0, 1.0), d)
    blocks = {(13, i): T for (k, i), T in tower().items() if k == 13}
    T_cam = np.eye(4)
    T_cam[:3, 3] = np.array([*GEOM.center[:2], 0.25]) - d * 0.16 + side * camera * 0.02

    def read(depth_m, K, T_cam, blocks, half_m, d, far=False):
        # 문 끝은 +side 쪽이다: 카메라가 그쪽이면 가까운 모서리가 문 끝 쪽이다
        mm = grip if (camera > 0) != far else other
        return ({}, {}) if mm is None else ({13: mm}, {13: 1.0})

    monkeypatch.setattr(tn, "edge_offsets", read)
    got = tn.carrier_offset(
        np.zeros((2, 2), np.float32), K, T_cam, tn.Carrier(blocks, side, loose), HALF, d, rest
    )
    assert (None if got is None else (got[0], got[2])) == want


@pytest.mark.parametrize(
    ("others", "want"),
    [
        # 리허설 w2: 다른 층은 하나만 읽혔고, 그 층은 믿는 자리가 8 mm 틀렸다. 받칠 층은 바로 읽혔다 (참 3.9)
        ({12: -4.7}, (3.3, 1)),
        # 둘이 같이 그렇다면 받칠 층의 모서리를 잘못 읽었을 수 있다
        ({12: -4.7, 10: -4.1}, (-4.4, 0)),
        ({12: 1.0, 10: 1.4}, (3.3, 1)),
    ],
)
def test_one_other_layer_does_not_overrule_the_layer_that_carries_the_block(
    monkeypatch, others: dict[int, float], want: tuple[float, int]
) -> None:
    """층 하나의 믿는 자리는 틀려 있을 수 있다. 그 하나로 받칠 층의 읽기를 버리면 놓는 블록이 8 mm 빗나가 떨어진다 (12-23 w2)."""
    turned = tower()
    d = turned[(12, 0)][:3, 0]  # 짝수 층은 끝면이 보인다
    side = np.cross((0.0, 0.0, 1.0), d)
    under = tn.Carrier({(14, i): turned[(12, i)] for i in (-1, 0, 1)}, -side)
    T_cam = np.eye(4)
    T_cam[:3, 3] = np.array([*GEOM.center[:2], 0.25]) - d * 0.16 + side * 0.02

    def read(depth_m, K, T_cam, blocks, half_m, d, far=False):
        if blocks is not under.blocks:
            return dict(others), {k: 1.0 for k in others}
        return ({}, {}) if far else ({14: 3.3}, {14: 1.0})

    monkeypatch.setattr(tn, "edge_offsets", read)
    blank = np.zeros((720, 1280), np.float32)
    near = tn.look(blank, blank.astype(np.uint8), K, T_cam, turned, HALF, d, 11, under=under)
    assert near.side_mm is not None
    assert (near.side_mm, near.grade) == (pytest.approx(want[0]), want[1])


def test_what_was_not_read_keeps_the_nudge_learned_before() -> None:
    now = np.array([4.0, -1.0, 2.0])
    near = tn.Near(side_mm=None, up_mm=-2.0, tool_side_mm=1.0, tool_up_mm=0.5, ahead_mm=None)
    assert near.nudge(now).tolist() == [4.0, -2.5, 2.0]
    assert near.tower(now).tolist() == [4.0, -2.0, 2.0]


class Exact:
    """물은 자세에 그대로 서는 로봇. 셈의 끝점을 상태로 낸다."""

    def __init__(self, blocked: int = 0) -> None:
        self.T = np.eye(4)
        self.lines = 0
        self.blocked = blocked
        """이 수만큼의 사슬 물음에 막혔다고 답한다"""

    @property
    def state(self):
        pose = Pose.from_matrix(self.T)
        tcp = Space(xyz_mm=pose.xyz_mm, quat_xyzw=pose.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=[0.0] * 6))

    def answer(self, q) -> Any:
        if isinstance(q, Chain):
            ok = self.blocked <= 0
            self.blocked -= 1
            why = None if ok else "아래팔 ↔ 벽"
            return Checked(passed=ok, steps=[StepChecked(ok=ok, why=why)] * len(q.steps))
        assert isinstance(q, Line | GuardedLine)
        self.T = q.to.to_matrix()
        pose = Pose.from_matrix(self.T)
        if isinstance(q, GuardedLine):
            return Guarded(tcp=pose, tripped=False, load_change_percent=5.0)
        self.lines += 1
        return Moved(tcp=pose)


class Bench:
    """어긋난 팔로 key 블록 앞 STAND_FAR_MM에 섰다."""

    def __init__(self, tmp_path: Path, off, seat, blocked: int = 0, key=(11, 0), goal=38.0):
        self.blocks = tower()
        self.key = key
        self.frame = push_frame(GEOM, key[0], 1, self.blocks[key])
        self.d = self.frame[:3, 0]
        self.robot = Exact(blocked)
        self.world = ts.ToolWorld(
            {i: T.copy() for i, T in enumerate(self.blocks.values())},
            HALF,
            lambda i: list(self.blocks)[i],
            arm_off_m=off_of(self.d, *off),
            seat_m=np.array([*seat, 0.0]) * 1e-3,
        )
        eyes = Eyes(self.world, lambda: self.robot.T)
        bot: Any = self.robot
        self.arm = pt.ToolArm(bot, bot, eyes, P, {}, tmp_path, lambda: False, world=self.world)
        self.arm.on = self.arm.holding = self.arm.tuned = True
        self.arm.proven = {"밀기"}
        self.stand = pt.Stand([0.0] * 6, 1, 0.0, goal + 6.0)
        self.attempt = pt.Attempt(key[0], key[1], 1, "go", goal_mm=goal, room_mm=goal + 6.0)
        self.closest = -math.inf
        """도구 끝이 실제 끝면에 가장 다가간 자리 [mm] (앞이면 음수)"""
        move = self.world.move

        def moved(tip: np.ndarray, tcp: np.ndarray | None = None) -> None:
            move(tip, tcp)
            self.closest = max(self.closest, self.real()[2])

        self.world.move = moved  # type: ignore[method-assign]
        self.arm.line(self.frame, -pt.STAND_FAR_MM, self.stand)

    def real(self) -> tuple[float, float, float]:
        """도구 끝의 실제 자리: 처음 끝면 가운데에서 옆, 위, 미는 쪽 [mm]."""
        assert self.world.tip is not None
        left = np.cross((0.0, 0.0, 1.0), self.d)
        r = (self.world.tip[:3, 3] - self.frame[:3, 3] + self.d * HALF[0]) * 1e3
        return float(r @ left), float(r[2]), float(r @ self.d)

    def centre(self):
        return self.arm.centre(self.attempt, self.frame, self.stand, self.blocks, "t")


@pytest.mark.parametrize("off", [(-6.4, 2.0), (4.5, -3.0), (9.0, 1.0)])
@pytest.mark.parametrize("seat", [(0.0, 0.0), (1.5, -2.0)])
def test_tool_tip_is_brought_to_the_middle_of_the_end_face(tmp_path: Path, off, seat) -> None:
    b = Bench(tmp_path, off, seat)
    assert b.centre() is not None
    side, high, _ = b.real()
    assert abs(side) < 1.6 and abs(high) < 1.6
    # 같은 면에서 다음 블록은 배운 만큼 옮긴 자리에서 시작한다
    assert np.abs(b.arm.nudge).max() > 1e-3


@pytest.mark.parametrize("ahead", [9.0, -9.0])
def test_tool_stands_as_far_from_the_real_face_as_meant(tmp_path: Path, ahead: float) -> None:
    """팔이 앞뒤로 틀리면 재기도 전에 탑을 건드리거나, 블록을 그만큼 덜 민다 (12-22 리허설: 38 mm가 아니라 31 mm)."""
    b = Bench(tmp_path, (3.0, 0.0, ahead), (0.0, 0.0))
    assert b.centre() is not None
    assert b.real()[2] == pytest.approx(-pt.STAND_MM, abs=1.6)
    assert b.closest < -5.0 and not b.attempt.why


@pytest.mark.parametrize("ahead", [7.0, -7.0])
def test_block_is_pushed_as_far_as_meant_and_believed_where_it_is(tmp_path: Path, ahead) -> None:
    b = Bench(tmp_path, (0.0, 0.0, ahead), (0.0, 0.0), goal=12.0)
    game: Any = Space(turn=Space(touched={b.key}))
    b.arm.advance(game, b.attempt, b.frame, b.stand, b.blocks)
    assert b.attempt.verdict == "out"
    i = list(b.blocks).index(b.key)
    out = float((b.world.blocks[i][:3, 3] - b.blocks[b.key][:3, 3]) @ b.d) * 1e3
    # 면의 앞뒤를 0.5 mm쯤 가깝게 읽고 그만큼 덜 민다 (끝면 -2 ~ +1 mm). 그리퍼가 물려면 26 mm, 미는 과녁은 38 mm다
    assert out == pytest.approx(12.0, abs=2.5)
    assert b.attempt.block_mm == pytest.approx(out, abs=2.0)


def test_tool_that_stands_right_is_not_moved(tmp_path: Path) -> None:
    b = Bench(tmp_path, (0.6, -0.5), (0.0, 0.0))
    assert b.centre() is not None
    assert np.abs(b.arm.nudge).max() == 0.0 and b.robot.lines == 2
    assert b.real() == pytest.approx((0.0, 0.0, -pt.STAND_MM), abs=1.0)


def test_height_told_by_the_grooves_is_followed_without_asking(tmp_path: Path) -> None:
    """12-23 실물: 벽 쪽에서 밀 때 위로 6.6 mm를 옮겨야 했는데 6 mm를 넘어 물었다."""
    b = Bench(tmp_path, (0.0, -7.5), (0.0, 0.0))
    assert b.centre() is not None and not b.arm.desk.asked
    assert b.real()[1] == pytest.approx(0.0, abs=1.2)


@pytest.mark.parametrize(
    ("off", "seat"),
    [
        ((13.2, 0.0, 0.0), (0.0, 0.0)),
        ((12.8, 0.6, 1.7), (0.0, 0.0)),
        ((-11.5, 0.0, 0.0), (0.0, 5.0)),
        ((17.0, 0.0, 0.0), (0.0, 0.0)),
        ((0.0, 0.0, 12.8), (0.0, 0.0)),
    ],
    ids=["run4의 8층", "run4의 6층", "비스듬히 물린 도구까지", "더 큰 것", "앞뒤"],
)
def test_large_offset_seen_twice_is_followed_without_asking(
    tmp_path: Path, off: tuple[float, float, float], seat: tuple[float, float]
) -> None:
    """12 mm를 넘으면 잘못 잰 것으로 보고 물었고, 답이 없으면 그 블록을 접었다. 실물에서 그렇게 물은 여섯 번이 다 맞게 잰 것이었다 (12-23 넷,
    12-27 둘). 옮겨 서서 한 번 더 재어 그대로면 스스로 민다."""
    b = Bench(tmp_path, off, seat)
    assert b.centre() is not None and not b.arm.desk.asked
    assert len(b.attempt.near) >= 2 and b.closest < -5.0
    side, high, ahead = b.real()
    assert abs(side) < 1.6 and abs(high) < 1.6 and ahead == pytest.approx(-pt.STAND_MM, abs=1.6)


def test_offset_too_large_to_be_true_is_not_pushed(tmp_path: Path) -> None:
    b = Bench(tmp_path, (-17.0, 0.0), (0.0, 5.0))
    assert b.centre() is None
    assert b.robot.lines == 1 and "너무 크다" in b.attempt.why


@pytest.mark.parametrize(("learned", "asked"), [((0.0, -11.5, 0.0), 0), ((0.0, 2.0, 0.0), 1)])
def test_large_offset_is_believed_when_the_last_push_learned_the_same(
    tmp_path: Path, learned: tuple[float, float, float], asked: int
) -> None:
    """앞 블록을 그렇게 옮겨 밀었으면 다음 블록에서 또 묻지 않는다."""
    b = Bench(tmp_path, (0.0, 12.6), (0.0, 0.0))
    b.arm.learn(b.d, pt.axes_of(b.d).T @ np.array(learned) * 1e-3)
    known = b.arm.learned(b.d)
    assert known is not None
    b.arm.nudge = known
    b.arm.desk.script.extend(["skip"] * asked)
    assert (b.centre() is None) == bool(asked)
    assert len(b.arm.desk.asked) == asked


def test_on_the_table_every_face_starts_from_what_the_last_push_learned(tmp_path: Path) -> None:
    """돌림판에서는 어느 면이든 같은 팔 자세로 민다: 배운 양은 미는 쪽에서 본 것으로 나눈다. 책상에서는 면마다 따로 배운다."""
    arm = Bench(tmp_path, (0.0, 0.0), (0.0, 0.0)).arm
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    arm.learn(x, np.array([0.001, 0.002, 0.003]))  # 앞 1, 왼쪽 2, 위 3 mm
    assert arm.learned(y) is None
    assert arm.learned(x) == pytest.approx([0.001, 0.002, 0.003])
    arm.one_side = True
    arm.learn(x, np.array([0.001, 0.002, 0.003]))
    assert arm.learned(y) == pytest.approx([-0.002, 0.001, 0.003])


def test_shifted_stroke_that_the_arm_cannot_make_asks_for_another_stand(tmp_path: Path) -> None:
    b = Bench(tmp_path, (-6.4, 0.0), (0.0, 0.0), blocked=1)
    with pytest.raises(pt.Restand):
        b.centre()


# ---- 막힌 자리에서 곁에 묻기 ----


@pytest.mark.parametrize(
    ("script", "asked", "side"),
    [
        (["take", "go"], 2, 0.0),
        (["nudge 22", "go"], 2, 0.0),
        # 옮길 때마다 지금 자리에서 더 옮긴다. 옮긴 뒤에 답이 없으면 민다
        (["nudge 15 0 0", "nudge 7"], 3, 0.0),
        (["go"], 1, -22.0),
    ],
)
def test_side_decides_where_to_push_when_the_offset_looks_too_large(
    tmp_path: Path, script: list[str], asked: int, side: float
) -> None:
    """잰 어긋남이 커서 못 미는 블록을 접지 않고 묻는다: 잰 만큼, 사진에서 본 만큼, 아니면 그대로."""
    b = Bench(tmp_path, (-17.0, 0.0), (0.0, 5.0))
    b.arm.desk.script.extend(script)
    assert b.centre() is not None
    assert len(b.arm.desk.asked) == asked
    assert b.real()[0] == pytest.approx(side, abs=1.6)
    assert b.real()[2] == pytest.approx(-pt.STAND_MM, abs=1.6)
    assert b.attempt.nudge_mm is not None and not b.attempt.why


@pytest.mark.parametrize(
    ("script", "asked", "side"),
    [(["-"], 1, -6.4), (["nudge 6.4 0 0", "go"], 2, 0.0), (["skip"], 1, None)],
)
def test_side_is_asked_where_to_push_when_the_tower_cannot_be_read(
    tmp_path: Path, script: list[str], asked: int, side: float | None
) -> None:
    """탑 면이 안 읽히면 말없이 셈한 자리로 밀었다 (12-23 리허설 z2). 실물 팔은 탑 앞에서 옆으로 9 mm까지 틀리게 선다: 곁이 사진을 보고 정하고,
    답이 없을 때만 전처럼 셈한 자리로 민다."""
    b = Bench(tmp_path, (-6.4, 0.0), (0.0, 0.0))
    shots = b.arm.sight.shots

    def unread(count: int, tag: str) -> ts.Shots:
        s = shots(count, tag)
        return replace(s, depths=tuple(np.zeros_like(z) for z in s.depths))

    b.arm.sight.shots = unread
    b.arm.desk.script.extend(script)
    assert (b.centre() is None) == (side is None)
    first = b.arm.desk.asked[0]
    assert len(b.arm.desk.asked) == asked
    assert "안 읽힌다 (옆, 위아래, 앞뒤)" in first["what"]
    assert first["default"] == "go" and "take" not in first["words"]
    if side is not None:
        assert b.real() == pytest.approx((side, 0.0, -pt.STAND_MM), abs=0.3)


@pytest.mark.parametrize(
    ("script", "again"), [(["-"], False), (["go"], False), (["nudge 1 0 0", "go"], True)]
)
def test_first_place_to_push_is_shown_before_the_tool_touches(
    tmp_path: Path, script: list[str], again: bool
) -> None:
    """가까이서 재기는 실물에서 돌아 본 적이 없다. 처음 맞춰 선 자리는 닿기 전에 그림으로 보이고, 고쳐 주지 않으면 그 뒤로는 묻지 않는다."""
    b = Bench(tmp_path, (-6.4, 2.0), (0.0, 0.0))
    b.arm.proven.clear()
    b.arm.desk.script.extend(script)
    assert b.centre() is not None
    first, asked = b.arm.desk.asked[0], len(b.arm.desk.asked)
    assert first["default"] == "go" and "처음" in first["what"] and b.closest < 0.0
    assert asked == len(script)
    b.arm.decided = None
    b.arm.line(b.frame, -pt.STAND_FAR_MM, b.stand)
    assert b.centre() is not None
    assert len(b.arm.desk.asked) == asked + again


def test_place_the_side_chose_is_kept_when_the_arm_has_to_stand_again(tmp_path: Path) -> None:
    """곁이 정한 자리로 못 밀면 다른 자세로 다시 선다: 거기서 또 재거나 묻지 않는다."""
    b = Bench(tmp_path, (-17.0, 0.0), (0.0, 5.0), blocked=1)
    b.arm.desk.script.append("take")
    with pytest.raises(pt.Restand) as stood_again:
        b.centre()
    b.arm.nudge = stood_again.value.nudge
    b.arm.line(b.frame, -pt.STAND_FAR_MM, b.stand)
    assert b.centre() is not None
    assert len(b.arm.desk.asked) == 1 and b.real()[0] == pytest.approx(0.0, abs=1.6)


def test_push_goes_on_when_the_side_says_so(tmp_path: Path) -> None:
    """판단이 틀렸으면 곁이 더 밀게 한다. 그만큼 간 뒤 여전히 그치라고 보면 다시 묻고, 답이 없으면 그친다."""
    steps = []
    for k, script in enumerate((["-"], ["more 5", "-"], ["more", "stop"])):
        b = Laid(tmp_path, (0.0, 0.0, 0.0), drags=True)
        b.arm.desk.script.extend(script)
        a = b.arm.push(b.g, *b.KEY, 1)
        assert a.verdict == "dragged" and len(b.arm.desk.asked) == min(k, 1) + 1
        assert "더 민다" in b.arm.desk.asked[0]["words"]["more"]
        steps.append(a.steps)
    assert steps[1] == steps[0] + 5 and steps[2] == steps[0] + pt.MORE_MM


class Lamp(Eyes):
    """노출만큼 밝은 장을 내는 카메라. room: 탑 밖의 밝기 (탑에만 빛이 드는 어두운 방이면 작다)."""

    def __init__(self, world: ts.ToolWorld, tcp: object, room: float = 1.0) -> None:
        super().__init__(world, tcp)
        self.us, self.room = 10000.0, room
        self.log: list[float] = []

    def exposure(self, us: float, gain: float = 16.0) -> None:
        self.us = us
        self.log.append(us)

    def shots(self, count: int, tag: str) -> ts.Shots:
        s = super().shots(count, tag)
        lit = [np.where(im.min(axis=2, keepdims=True) > 160, 1.0, self.room) for im in s.images]
        light = [
            np.clip(im * part * (self.us / 1.25e4), 0, 255).astype(np.uint8)
            for im, part in zip(s.images, lit, strict=True)
        ]
        return ts.Shots(tuple(light), s.depths, s.K, s.T_cam, s.t_ms)


@pytest.mark.parametrize("room", [1.0, 0.1])
@pytest.mark.parametrize("us", [45848.0, 1000.0, 1e4])
def test_picture_for_the_side_is_not_white_or_black(tmp_path: Path, us: float, room: float) -> None:
    """하얗게 날아가거나 캄캄한 장으로 묻지 않는다: 방이 어두워도, 건드리는 블록 둘레가 보여야 한다. 그 뒤의 읽기가 쓰는 노출은 그대로
    되돌린다."""
    b = Bench(tmp_path, (3.0, 0.0), (0.0, 0.0))
    b.arm.sight = lamp = Lamp(b.world, lambda: b.robot.T, room)
    b.arm.expose(us)
    b.arm.target = (b.blocks, b.key)
    drawn: list[ts.Shots] = []
    sketch = b.arm.sketch
    b.arm.sketch = lambda shots, text="": drawn.append(shots) or sketch(shots, text)  # type: ignore[method-assign]
    b.arm.desk.ask("이대로 민다", {"go": "민다"}, "go")
    assert lamp.log[0] == lamp.log[-1] == us == b.arm.exposed_us
    assert us != 1e4 or len(lamp.log) == 1  # 잘 보이면 다시 찍지 않는다
    [shots] = drawn
    face = overlay.front(b.blocks[b.key], HALF, shots.K, shots.T_cam)
    assert face is not None and (tmp_path / "ask" / "01.jpg").exists()
    u, v = np.rint(face.mean(axis=0)).astype(int)
    near = shots.images[-1][v - 60 : v + 60, u - 60 : u + 60].min(axis=2)
    assert float((near >= 250).mean()) < pt.WHITE_SHARE
    assert float(np.percentile(near, 90)) > pt.DARK_LEVEL


@pytest.mark.parametrize("off", [(0.0, 0.0), (4.0, 2.0), (-3.0, -2.0)])
@pytest.mark.parametrize(
    ("seat", "twist"), [((0.0, 0.0), 0.0), ((2.5, -2.0), 0.0), ((0.0, 0.0), 8.0)]
)
def test_picture_marks_where_the_tool_will_touch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    off: tuple[float, float],
    seat: tuple[float, float],
    twist: float,
) -> None:
    """물을 때 도구 끝은 끝면 앞 10 mm에 떠 있고 카메라는 비스듬히 본다: 끝의 십자는 닿을 자리와 4 mm쯤 어긋나 보인다 (12-23 총연습 D1의 첫
    그림). 곧게 나아가 닿을 자리를 따로 찍어야 곁이 바로 답한다. 도구를 비틀어 서도 나아가는 쪽은 블록의 길이 방향이고, 일부러 옆으로
    비켜 대는 양은 글로 적는다 (12-23 총연습 D2: 8° 비튼 도구의 동그라미가 가운데에서 벗어나 보였다)."""
    b = Bench(tmp_path, off, seat)
    b.stand = replace(b.stand, twist=twist)
    b.arm.line(b.frame, -pt.STAND_FAR_MM, b.stand)
    b.arm.proven.clear()
    b.arm.target = (b.blocks, b.key)
    ask, seen = b.arm.desk.ask, []
    draw, texts, tips = overlay.draw, [], []

    def drew(*args: Any) -> np.ndarray:
        texts.append(args[8])
        tips.append(args[7][:3, 3])
        return draw(*args)

    monkeypatch.setattr(overlay, "draw", drew)

    def asked(what: str, words, default: str):
        hit, K = b.arm.will_touch(), np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]])
        assert hit is not None
        green = b.blocks[b.key][:3, 3] - b.d * HALF[0] + b.arm.tower_off
        left = np.cross((0.0, 0.0, 1.0), b.d)
        seen.append(((hit - green) @ left * 1e3, (hit - green)[2] * 1e3))
        assert (hit - green) @ b.d == pytest.approx(0.0, abs=1e-6)
        gone = hit - b.arm.robot_tip()[:3, 3] - b.arm.tool_off
        assert np.cross(gone, b.d) == pytest.approx(np.zeros(3), abs=1e-9)
        T_cam = b.arm.robot_tcp() @ hand_eye()
        at = overlay.pixels(hit[None], K, T_cam)
        plain = np.full((720, 1280, 3), 100, np.uint8)
        drawn = overlay.paint(
            plain, K, T_cam, b.blocks, HALF, b.key, b.arm.tower_off, b.arm.robot_tip(), hit=hit
        )
        assert at is not None
        u, v = np.rint(at[0]).astype(int)
        ring = drawn[v, u + overlay.HIT_PX - 2 : u + overlay.HIT_PX + 3].reshape(-1, 3)
        assert (ring == overlay.RED).all(axis=1).any()
        return ask(what, words, default)

    b.arm.desk.ask = asked  # type: ignore[method-assign]
    assert b.centre() is not None
    [(side, up)] = seen
    # 8도 비튼 도구는 옆을 0.7 mm쯤 덜 잰다: 깊이 잡음을 스무 번 달리 뽑으면 -0.50 ~ -1.04 mm다
    assert (side, up) == pytest.approx(b.real()[:2], abs=1.3)
    said = f"aims {pt.TWIST_MID_MM * math.sin(math.radians(twist)):+.1f} mm side"
    assert texts and all((said in text) == (twist != 0.0) for text in texts)
    # 십자는 잰 도구 끝이다: 진짜 도구 끝에 얹혀 있으면 도구를 맞게 잰 것이다 (실물에서는 그림에 도구가 보인다)
    tool = b.arm.robot_tip()
    real = tool[:3, 3] + tool[:3, :3] @ np.array([*seat, 0.0]) * 1e-3
    assert max(float(np.linalg.norm(at - real)) for at in tips) < 1.2e-3
    b.arm.on = False
    assert b.arm.will_touch() is None, "맨 손가락은 밀지 않는다"


def test_pictures_of_the_push_are_kept_for_the_side(tmp_path: Path) -> None:
    """묻지 않는 때에도 선 자리와 끝난 자리를 그려 둔다: 곁이 보고 이상하면 끼어든다."""
    b = Laid(tmp_path, (3.0, 0.0, 0.0))
    b.arm.push(b.g, *b.KEY, 1)
    assert len(list(tmp_path.glob("*-stand.jpg"))) == len(list(tmp_path.glob("*-end.jpg"))) == 1
    assert b.arm.target is None and not b.arm.desk.asked


# ---- 위에 놓은 블록 밑에서 밀기 ----


class Under(Exact):
    """장면을 보는 로봇: 쥔 도구 상자가 장면의 블록과 SCENE_MARGIN_MM 안에 있으면 거기서는 어느 길도 시작하지 못한다."""

    def __init__(self) -> None:
        super().__init__()
        self.scene: list[Box3] = []
        self.paths = 0

    def touching(self) -> bool:
        T = self.T.copy()
        T[:3, 3] += T[:3, 2] * ((pt.TIP_BELOW_TCP_MM - pt.TCP_BELOW_TOP_MM) / 2) * 1e-3
        tool = Box3(T, np.array(pt.TOOL_BOX_MM) / 2e3 + pt.SCENE_MARGIN_MM * 1e-3)
        return any(overlap(tool, box, shrink=0.0) for box in self.scene)

    def answer(self, q) -> Any:
        if isinstance(q, SceneSet) and q.group == TOWER:
            self.scene = [
                Box3(b.pose.to_matrix(), np.array(b.size_mm) / 2e3) for b in q.boxes.values()
            ]
        if isinstance(q, PathTo):
            self.paths += 1
            if self.touching():
                raise Blocked(q, "시작 자세가 막혔다: flex_tool ↔ jenga/탑/위/1 (겹쳤다)")
            return Moved(tcp=Pose.from_matrix(self.T))
        return super().answer(q) if isinstance(q, Chain | Line | GuardedLine) else Done()


class Walled:
    """도구 끝이 탑에 들어가 있어 free_mm 물러나야 길을 찾고, wall_mm 넘게 물러나면 팔뚝이 벽에 걸리는 로봇."""

    def __init__(self, free_mm: float, wall_mm: float) -> None:
        self.free, self.wall = free_mm, wall_mm
        self.start = self.T = pt.tool_pose(np.eye(4), 5.0, 1, 0.075)

    @property
    def back(self) -> float:
        return float((self.start[:3, 3] - self.T[:3, 3]) @ self.start[:3, 2]) * 1e3

    @property
    def state(self) -> Any:
        at = Pose.from_matrix(self.T)
        tcp = Space(xyz_mm=at.xyz_mm, quat_xyzw=at.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=[0.0] * 6))

    def answer(self, q: Any) -> Any:
        if isinstance(q, PathTo) and self.back < self.free:
            raise Blocked(q, "시작 자세가 막혔다: flex_tool ↔ jenga/탑/07/0 (겹쳤다)")
        if isinstance(q, Line):
            before, self.T = self.T, q.to.to_matrix()
            if self.back > self.wall:
                self.T = before
                raise Blocked(q, "길의 88% 자리에서 아래팔/뒷덮개 ↔ 안전 평면 벽 (3.0 mm)")
        return Moved(tcp=Pose.from_matrix(self.T))


@pytest.mark.parametrize("free_mm", [3.0, 13.0, 33.0])
def test_tool_stopped_in_the_middle_of_a_push_comes_out_bit_by_bit(
    tmp_path: Path, free_mm: float
) -> None:
    """미는 도중에 팔이 서면 도구 끝이 탑 속에 있다. 한 번에 40 mm를 물러나면 벽에 걸려, 도구를 탑 앞에서 건넸다 (12-23 리허설)."""
    robot: Any = Walled(free_mm, free_mm + 11.0)
    nothing: Any = None
    tool = pt.ToolArm(robot, robot, nothing, P, {}, tmp_path, lambda: False)
    tool.path_to([0.0] * 6)
    assert free_mm <= robot.back <= free_mm + 10.0


class Laid:
    """14층에 옆 블록 둘을 한쪽(-y)으로 나오게 놓은 탑의 12층을, 그쪽에서 도구로 민다. 팔은 off만큼 어긋나 있다."""

    KEY = (12, 0)

    def __init__(self, tmp_path: Path, off, drags: bool = False) -> None:
        rules = load_rule_sets(ROOT / "params" / "rules")
        real = tp.real_params(tp.grip_at(P, 9.0))
        self.g = g = tp.ToolGame(real, rules, Reach.from_names([]))
        g.state = g.leveled(g.state)
        out = tp.overhang_mm(real, True) * 1e-3
        for index in (1, -1):
            T = g.geom.T_cell_slot(14, index, -out)
            g.state.top.append(Block(pose=Pose.from_matrix(tp.level(T, 14))))
        g.turn, g.move = Turn("robot"), RobotMove()
        self.keys = [b.slot.key() for b in g.state.slots if b.slot is not None]
        blocks = [b.pose.to_matrix() for b in [*g.state.slots, *g.state.top]]
        block = g.believed(self.KEY)
        assert block is not None
        self.frame = push_frame(g.geom, 12, 1, block)
        self.robot = Under()
        self.robot.scene = [box_of(T, real) for T in blocks]
        self.world = ts.ToolWorld(
            dict(enumerate(blocks)),
            HALF,
            lambda i: self.keys[i] if i < len(self.keys) else None,
            drags={self.KEY} if drags else set(),
            arm_off_m=off_of(self.frame[:3, 0], *off),
        )
        eyes = Eyes(self.world, lambda: self.robot.T)
        bot: Any = self.robot
        self.arm = arm = pt.ToolArm(
            bot, bot, eyes, real, {}, tmp_path, lambda: False, world=self.world
        )
        arm.on = arm.holding = arm.tuned = True
        arm.proven = {"밀기"}

        def stands(frame, *_: Any, far: float = pt.STAND_FAR_MM, **__: Any):
            self.robot.T = pt.tool_pose(arm.aimed(frame), -far, 1, P.block.length)
            yield pt.Stand([0.0] * 6, 1, 0.0, 44.0)

        arm.stands = stands  # type: ignore[method-assign]
        arm.hand_joints = lambda: [0.0] * 6  # type: ignore[method-assign]


@pytest.mark.parametrize("ahead", [6.0, 0.0, -6.0])
def test_tool_gets_out_from_under_the_blocks_laid_on_top(tmp_path: Path, ahead: float) -> None:
    """12-23 리허설 p2: 위에 놓은 블록이 나와 있는 쪽에서 밀고 30 mm만 물러나니, 장면의 도구 상자가 그 블록과 겹쳐 어느 길도 시작하지
    못했다. 도구를 쥔 채 판이 끝났다. 오늘 계획의 첫 도구 밀기(12층)가 이 자리다."""
    b = Laid(tmp_path, (0.0, 0.0, 0.0))

    def advance(*_: Any) -> None:
        b.arm.nudge = b.frame[:3, 0] * ahead * 1e-3  # 가까이서 재어 옮긴 양

    b.arm.advance = advance  # type: ignore[method-assign]
    for _ in range(2):  # 둘째는 배운 만큼 옮긴 자리에 선다
        b.arm.push(b.g, *b.KEY, 1)
        assert not b.robot.touching(), "선 자리와 물러난 자리에서 길을 찾을 수 있다"
    b.arm.give_back()


def test_tool_that_stands_too_close_backs_out_before_it_looks_for_a_way(tmp_path: Path) -> None:
    b = Laid(tmp_path, (0.0, 0.0, 0.0))
    b.robot.T = pt.tool_pose(b.frame, -10.0, 1, P.block.length)
    assert b.robot.touching()
    b.arm.give_back()
    assert b.robot.paths > 1 and not b.robot.touching()


@pytest.mark.parametrize("room", [25.0, 12.0])
def test_tool_backs_out_as_far_as_it_can_when_the_wall_is_behind(tmp_path: Path, room) -> None:
    """12-23 리허설 r5: 다 민 뒤 30 mm 물러나는 자리에서 아래팔이 벽에 걸려 거절되자, 도구가 탑 속에 든 채 판이 끝났다."""
    b = Bench(tmp_path, (3.0, 0.0), (0.0, 0.0))
    answer = b.robot.answer

    def walled(q):
        if isinstance(q, Line):
            tip = q.to.to_matrix()
            back = float((tip[:3, 3] - b.frame[:3, 3]) @ -b.d) * 1e3
            if back - HALF[0] * 1e3 - pt.TIP_BELOW_TCP_MM > room:
                raise Blocked(q, "아래팔 ↔ 벽")
        return answer(q)

    b.robot.answer = walled  # type: ignore[method-assign]
    b.arm.line(b.frame, 40.0, b.stand)
    b.arm.back_out(b.frame, b.stand, pt.STAND_FAR_MM)
    assert -room - 1.0 <= b.arm.tip_at(b.frame)[0] <= -pt.STAND_MM + 1.0


def test_noise_of_the_plain_sides_does_not_move_the_tower(tmp_path: Path) -> None:
    """탑이 가만한데 옆면의 깊이만 흔들렸으면, 민 블록 말고는 믿는 자리가 그대로다: 위에 놓은 블록도."""
    b = Laid(tmp_path, (0.0, 0.0, 0.0))
    before = [t.pose.to_matrix() for t in [*b.g.state.slots, *b.g.state.top]]
    a = pt.Attempt(*b.KEY, 1, "out", block_mm=40.0)
    adv = tf.Advances(0.0, {(12, 0): 8.0, (12, 1): 0.2, (13, 0): -2.9, (11, 1): -9.6, (13, 1): 2.4})
    b.arm.believe(b.g, b.KEY, 1, b.frame[:3, 0], a, adv)
    gone = [
        np.round((now.pose.to_matrix()[:3, 3] - T[:3, 3]) @ b.frame[:3, 0] * 1e3, 1)
        for T, now in zip(before, [*b.g.state.slots, *b.g.state.top], strict=True)
    ]
    assert gone == [40.0 if k == b.KEY else 0.0 for k in [*b.keys, None, None]]


def test_blocks_laid_on_top_ride_along_with_the_dragged_layers(tmp_path: Path) -> None:
    """끌려간 맨 위층에 얹힌 블록도 같이 갔다: 그대로 믿으면 셋째 블록을 옛 틈에 내려놓는다."""
    b = Laid(tmp_path, (0.0, 0.0, 0.0), drags=True)
    before = [t.pose.to_matrix() for t in b.g.state.top]
    a = b.arm.push(b.g, *b.KEY, 1)
    assert a.verdict == "dragged"
    for k, (T, now) in enumerate(zip(before, b.g.state.top, strict=True)):
        real = b.world.blocks[len(b.keys) + k][:3, 3] - T[:3, 3]
        assert np.linalg.norm(real) > 2e-3
        # 위층은 무늬 없는 옆면으로 읽어 1 ~ 2 mm 틀린다: 놓기 앞에서 다시 잰다
        assert (now.pose.to_matrix()[:3, 3] - T[:3, 3]) * 1e3 == pytest.approx(real * 1e3, abs=2.0)
