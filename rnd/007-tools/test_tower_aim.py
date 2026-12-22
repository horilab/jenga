"""물기 직전과 놓기 직전에 가까이서 재어 고치기의 시험 (갈래 007, 2026-12-23): 실물처럼 자세마다 다르게 벗어나는 팔로도 블록의 제자리를 물고,
탑의 제자리에 놓는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_aim.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tool_sight as ts  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_aim as ta  # pyright: ignore[reportMissingImports]
import tower_near as tn  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from arm_error import ArmError, Truth  # pyright: ignore[reportMissingImports]
from test_tower_near import K, hand_eye, speckle  # pyright: ignore[reportMissingImports]

from horilab_msgs import Ask, Pose, run
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    Checked,
    Done,
    Grip,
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
from jenga_skills.fake import FakeWorld
from jenga_skills.names import TOWER
from jenga_skills.pull import grab_tool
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
    """13층 탑에서 블록 하나가 나와 있다."""

    def __init__(self, key: tuple[int, int], sign: int, out_mm: float, error: ArmError) -> None:
        self.world = FakeWorld(P)
        self.geom = TowerGeometry(P)
        self.key, self.sign = key, sign
        self.ids: dict[tuple[int, int], int] = {}
        for layer, index in self.geom.slots():
            T = self.geom.T_cell_slot(layer, index, sign * out_mm * 1e-3 * ((layer, index) == key))
            self.ids[(layer, index)] = self.world.add(tp.level(T, layer))
        self.opened = 30.0
        self.truth = Truth(self.world, error, lambda: self.opened, lambda text: None)
        self.sight = ts.ToolWorld(
            self.world.blocks, HALF, lambda i: None, error=error, hand=self.truth.hand
        )

    def shots(self, tcp: np.ndarray, count: int = 4) -> ts.Shots:
        T_cam = tcp @ hand_eye()
        eye = self.sight.eye(T_cam, tcp)
        clean, shown = ts.tool_view(self.sight, K, eye, tcp=tcp)
        boxes = [(T, HALF) for i, T in self.world.blocks.items() if i != self.world.held]
        plain = (110.0 + 6e3 * speckle(0)[0]).astype(np.uint8)
        image = ts.paint_tower(np.stack([plain] * 3, axis=-1), boxes, K, eye, shown)
        depths = []
        for n in range(count):
            noise, keep = speckle(1 + n)
            depths.append(np.where((clean > 0) & keep, clean + noise, 0.0).astype(np.float32))
        return ts.Shots(tuple([image] * count), tuple(depths), K, T_cam, 0)

    def approach(self, eta: int) -> np.ndarray:
        """물기 50 mm 앞에 선 끝점. 표의 자세처럼 손목 카메라(도구 +y)가 탑 쪽에 온다."""
        T = self.world.blocks[self.ids[self.key]]
        out = self.geom.axis(self.key[0]) * self.sign
        for up in (UP, -UP):
            G = grab_tool(P, self.geom, self.key[0], self.sign, eta, T, up)
            if float(G[:3, 1] @ out) < 0.0:
                break
        return moved(G, -G[:3, 2] * P.extract.approach)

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


@pytest.mark.parametrize("key, sign", [((11, 0), 1), ((10, 0), 1), ((12, 0), -1), ((9, -1), 1)])
@pytest.mark.parametrize("eta", [1, -1])
@pytest.mark.parametrize("out", [36.0, 45.0])
def test_block_before_the_fingers_is_measured_directly(key, sign, eta, out) -> None:
    """물기 50 mm 앞에서, 벌린 손가락 사이로 보이는 그 블록의 옆면으로 잰다: 길이 쪽, 위, 앞."""
    for off in ((-7.0, 6.0, 2.0), (5.0, -8.0, -3.0)):
        t = Tower(key, sign, out, fixed(off))
        tcp = t.approach(eta)
        s = t.shots(tcp)
        T = t.world.blocks[t.ids[key]]
        end = t.geom.axis(key[0]) * sign
        seen = tn.block_offset(median_depth(s.depths), K, s.T_cam, T, HALF, tcp[:3, 2], end, out)
        assert seen is not None and seen.along_mm is not None and seen.up_mm is not None
        got = end * seen.along_mm + UP * seen.up_mm + seen.into * seen.ahead_mm
        # 팔이 +로 벗어나 서면 블록은 팔 셈의 좌표로 -에 있다
        assert got == pytest.approx(-np.array(off), abs=0.7)


@pytest.mark.parametrize("opened", [0.0, 5.0, 12.0, 30.0])
@pytest.mark.parametrize("inside", [15.5, 20.0, 25.0])
@pytest.mark.parametrize("eta", [1, -1])
def test_end_hidden_by_the_fingers_is_not_taken_for_the_end(opened, inside, eta) -> None:
    """표의 물기 출발 자세에서 오므린 손가락은 블록의 끝을 가린다: 가려진 곳을 끝으로 읽어 첫 블록만 길이로 3 ~ 5 mm 틀렸다 (12-23 리허설
    h4·h5·h9). 30 mm 벌리면 다 보인다."""
    for off in ((-6.0, 3.0, 2.0), (0.0, 0.0, 0.0), (5.0, -5.0, -2.0)):
        t = Tower((11, 0), 1, 45.0, fixed(off))
        t.opened = opened
        tcp = t.table_start(eta, inside)
        s = t.shots(tcp)
        T = t.world.blocks[t.ids[(11, 0)]]
        end = t.geom.axis(11)
        seen = tn.block_offset(median_depth(s.depths), K, s.T_cam, T, HALF, tcp[:3, 2], end, 45.0)
        if opened == 30.0:
            assert seen is not None and seen.along_mm is not None and seen.up_mm is not None
        if seen is not None and seen.along_mm is not None:
            assert seen.along_mm == pytest.approx(-off[0] * float(end[0]), abs=1.0)
        if seen is not None and seen.up_mm is not None:
            assert seen.up_mm == pytest.approx(-off[2], abs=1.0)


def test_turn_of_the_block_is_told() -> None:
    t = Tower((11, 0), 1, 40.0, fixed((3.0, 0.0, 0.0)))
    believed = t.world.blocks[t.ids[t.key]].copy()
    a = math.radians(2.0)
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    t.world.blocks[t.ids[t.key]][:3, :3] = turn @ believed[:3, :3]
    s = t.shots(t.approach(1))
    seen = tn.block_offset(
        median_depth(s.depths),
        K,
        s.T_cam,
        believed,
        HALF,
        UP * 0 + t.approach(1)[:3, 2],
        t.geom.axis(11),
        40.0,
    )
    assert seen is not None and seen.turn_deg == pytest.approx(2.0, abs=0.5)


def test_block_that_is_not_there_is_not_measured() -> None:
    t = Tower((11, 0), 1, 40.0, fixed((0.0, 0.0, 0.0)))
    tcp, T = t.approach(1), t.world.blocks[t.ids[t.key]].copy()
    del t.world.blocks[t.ids[t.key]]
    s = t.shots(tcp)
    end = t.geom.axis(11)
    assert tn.block_offset(median_depth(s.depths), K, s.T_cam, T, HALF, tcp[:3, 2], end, 40) is None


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


def aim(grab=lambda tcp: OFF, front=lambda d, layer: OFF) -> tuple[ta.Aim, Robot]:
    robot = Robot()
    boxes = {"jenga/탑/01/0": Box(pose=at(1.0, 2.0, 3.0), size_mm=[75.0, 25.0, 18.0])}
    return ta.Aim(robot, lambda: SceneSet(group="jenga/탑", boxes=boxes), grab, front, 30.0), robot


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
    a, robot = aim(grab=lambda tcp: None, front=lambda d, layer: None)
    a(go(GRAB))
    assert not any(isinstance(q, SceneSet) for q in robot.asked) and (a.off == 0.0).all()
    n = len(robot.asked)
    assert not a.look(UP, 12) and len(robot.asked) == n


def test_fingers_are_opened_before_measuring() -> None:
    """오므린 손가락은 물 블록의 끝을 가린다 (12-23 리허설: 첫 블록 앞에서는 폭이 0이었다)."""
    seen: list[Ask] = []

    def grab(tcp: np.ndarray) -> np.ndarray:
        seen.extend(robot.asked)
        return OFF

    a, robot = aim(grab=grab)
    a(go(GRAB))
    assert [type(q) for q in seen] == [PathTo, Grip]
    assert isinstance(seen[1], Grip) and seen[1].action == "move" and seen[1].width_mm == 30.0


def test_measuring_before_putting_down_replaces_the_one_from_the_grab() -> None:
    new = np.array([-1.0, 2.0, 0.0]) * 1e-3
    a, robot = aim(front=lambda d, layer: new)
    a(go(GRAB))
    assert a.look(UP, 12) and a.off == pytest.approx(new)
    assert isinstance(robot.asked[-1], SceneSet)


# ---- 모아서 정하기 ----


def near(side=None, up=None, ahead=None) -> tn.Near:
    return tn.Near(side_mm=side, up_mm=up, ahead_mm=ahead, layers=4, seams=4)


D, END = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
"""도구가 +y를 보고, 블록은 +x로 나와 있다 (옆 = 위 × D = -x)"""


def block(along=None, up=None, ahead=0.0) -> tn.BlockSeen:
    return tn.BlockSeen(D, ahead, along, up, 18.0, 0.0)


@pytest.mark.parametrize(
    ("seen", "own", "want"),
    [
        (near(-5.0, 2.0, 3.0), None, (5.0, 3.0, 2.0)),
        # 물 블록으로 잰 것이 먼저, 위는 층 사이 줄이 먼저다
        (near(-5.0, 2.0, 3.0), block(6.5, 3.0, 1.0), (6.5, 1.0, 2.0)),
        (near(-5.0, None, 3.0), block(None, 3.0, 1.0), (5.0, 1.0, 3.0)),
        # 크게 다르면 다른 것을 본 것이다
        (near(-5.0, 2.0, 3.0), block(-4.0, 2.0, -6.0), (5.0, 3.0, 2.0)),
        # 믿을 수 없게 큰 것은 쓰지 않는다
        (near(-14.0, 2.0, 3.0), None, (0.0, 3.0, 2.0)),
        (near(), block(4.0, None, 2.0), (4.0, 2.0, 0.0)),
    ],
)
def test_what_is_seen_is_put_together(seen, own, want) -> None:
    got = ta.agreed(seen, own, D, END)
    assert got is not None and got * 1e3 == pytest.approx(want)


def test_nothing_seen_is_nothing() -> None:
    assert ta.agreed(near(), None, D, None) is None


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


def held_over(layers_laid: int, pick: int) -> tuple[Tower, tp.ToolGame, Any, np.ndarray, int]:
    """위에 layers_laid개를 놓은 탑과, 다음 블록을 pick번째 자리에 놓으려는 손: (탑, 게임, 자리, 내려놓을 자세, 도구 축)."""
    from test_tower_place import game  # pyright: ignore[reportMissingImports]

    from jenga_msgs import Block

    g = game(P)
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
    for b in g.state.top:
        t.world.add(b.pose.to_matrix())
    d = g.geom.across(spot.layer) * eta
    # 카메라가 탑 쪽에 오게: 문 끝은 spot.sign 쪽이고, 도구 y는 그 반대쪽을 본다
    z = d
    y = -spot.T_block[:3, 0]
    G = np.eye(4)
    G[:3, :3] = np.stack([np.cross(y, z), y, z], axis=1)
    G[:3, 3] = spot.T_block[:3, 3] + spot.T_block[:3, 0] * (P.block.length / 2 - 9e-3)
    return t, g, spot, G, eta


@pytest.mark.parametrize("laid", [0, 1, 2, 3])
@pytest.mark.parametrize("pick", [0, 1, 2, 3])
def test_tower_is_measured_past_the_block_in_the_hand(laid: int, pick: int) -> None:
    """든 블록이 화면 가운데를 가려도, 먼저 서는 곳에서 옆과 앞뒤와 위를 1 mm 안으로 잰다."""
    for off in ((-7.0, 6.0, 2.0), (5.0, -8.0, -3.0)):
        t, g, spot, G, _ = held_over(laid, pick)
        t.truth.error = t.sight.error = fixed(off)
        i = t.world.add(G @ np.linalg.inv(np.eye(4)))
        t.world.held = i
        t.world._tool_block = np.linalg.inv(G) @ spot.T_block
        went: list[Ask] = []
        found: list[np.ndarray | None] = []

        def look(d: np.ndarray, layer: int, t=t, g=g, went=went, found=found) -> bool:
            stand = went[-1]
            assert isinstance(stand, PathTo) and isinstance(stand.to, ToPose)
            eye = Eye(t, stand.to.pose.to_matrix())
            blocks = {b.slot.key(): b.pose.to_matrix() for b in g.state.slots if b.slot is not None}
            found.append(ta.measure(eye, blocks, d, layer, "놓기"))
            return True

        def answer(q: Ask, went=went) -> object:
            went.append(q)
            return Moved()

        g.aim = look
        hover = tp.hover_over(P, G).to_matrix()
        assert drive(g.near_first(spot)(hover, "jenga/놓기/14/0/+/+"), answer) is True
        assert isinstance(went[-1], Line) and went[-1].to.to_matrix() == pytest.approx(hover)
        assert found[0] is not None
        assert found[0] * 1e3 == pytest.approx(-np.array(off), abs=1.0)
        # 재러 서는 곳에서 든 블록은 탑에도 위에 놓인 블록에도 닿지 않는다
        stand = went[0]
        assert isinstance(stand, PathTo) and isinstance(stand.to, ToPose)
        t.truth.error = fixed((0.0, 0.0, 0.0))
        assert t.truth.touched(stand.to.pose.to_matrix()) == ""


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

    g.aim = lambda d, layer: True
    hover = tp.hover_over(P, G).to_matrix()
    assert run(g.near_first(spot)(hover, "jenga/놓기/14/0/+/+"), answer) is True
    assert tcp == pytest.approx(hover)
    assert min(nearest) >= 4.0


def test_no_way_to_stand_before_the_tower_means_going_as_before() -> None:
    _, g, spot, G, _ = held_over(0, 0)
    asked: list[Ask] = []

    def answer(q: Ask) -> object:
        asked.append(q)
        raise Blocked(q, "벽")

    steps = g.near_first(spot)(tp.hover_over(P, G).to_matrix(), "jenga/놓기/14/0/+/+")
    assert run(steps, answer) is False
    assert len(asked) == len(tp.PEEKS_MM)
