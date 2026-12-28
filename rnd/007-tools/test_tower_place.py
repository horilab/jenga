"""실물 기록에서 잰 틀림에 맞춘 빼기·놓기의 시험 (갈래 007): 놓을 자리의 여유, 닿을 때까지 내려가기, 탑 높이, 다시 보기.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_place.py
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_aim as ta  # pyright: ignore[reportMissingImports]
import tower_grip as tg  # pyright: ignore[reportMissingImports]
import tower_near as tn  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from desk import Desk, Skip  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, Steps, run
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    Checked,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Lock,
    Locked,
    Moved,
    PathTo,
    ReadState,
    RobotState,
    SceneSet,
    StepChecked,
    ToPose,
    Unlocked,
    WaitUnlock,
)
from jenga_game.module import load_rule_sets
from jenga_msgs import Block, GameStart, Look, Seen, StartGame
from jenga_skills import Reach
from jenga_skills.pull import grab_tool
from jenga_tower import TowerGeometry, load_params
from jenga_tower.params import TowerPlace

ROOT = Path(__file__).resolve().parents[2]
P = tp.real_params(tp.grip_at(load_params(ROOT / "params" / "jenga.toml"), 9.0))
RULES = load_rule_sets(ROOT / "params" / "rules")
PLACES = [
    f"jenga/놓기/{layer}/{index}/{sign}/{eta}"
    for layer in (14, 15)
    for index in ("+1", "0", "-1")
    for sign in "+-"
    for eta in "+-"
]


def game(params=P) -> tp.ToolGame:
    g = tp.ToolGame(params, RULES, Reach.from_names(PLACES))
    g.state = g.leveled(g.state)
    return g


# ---- 놓을 자리 ----


@pytest.mark.parametrize(("grip_mm", "side_mm", "middle_mm"), [(9.0, 11.0, 8.2), (14.0, 8.5, 5.7)])
def test_block_goes_deep_enough_for_the_real_arm(
    grip_mm: float, side_mm: float, middle_mm: float
) -> None:
    """지금까지는 어느 자리든 35 mm 나오게 놓아, 무게 중심이 받침 끝에서 2.5 mm 안이었다 (실물 팔은 3 ~ 8 mm 틀렸다). 옆 자리는 셋째가 들어갈
    틈을 두느라 바깥으로 옮겨, 옆면에서는 6.2 mm 안이다."""
    g = game(tp.grip_at(P, grip_mm))
    seen = set()
    for eta in (1, -1):
        for spot, e in g.place_options(None, eta):
            if spot.layer != 14:
                continue
            seen.add((spot.index, spot.sign, e))
            outside = spot.index != 0 and e * spot.sign * spot.index < 0
            along_mm = side_mm if outside else middle_mm
            across_mm = 6.25 if spot.index else 37.5
            assert spot.margin * 1e3 == pytest.approx(min(along_mm, across_mm), abs=0.2)
            # 그리퍼와 탑 옆면 사이도 길이 방향의 여유와 같은 만큼 떨어진다
            out = (spot.T_block[:3, 3] - g.geom.slot_center(14, spot.index)) @ spot.T_block[:3, 0]
            reach = tp.FINGER_MM if outside else tp.HOUSING_MM
            assert out * 1e3 - grip_mm - reach == pytest.approx(along_mm, abs=0.2)
    assert len(seen) == 12


@pytest.mark.parametrize("key", [(11, 0), (10, 0), (9, -1)])
@pytest.mark.parametrize("eta", [1, -1])
def test_hand_leans_its_back_away_from_the_tower(key: tuple[int, int], eta: int) -> None:
    """12-23 리허설 q3: 탑이 2 mm 옆에 1° 돌아 있자 사람이 밀어 둔 11층을 못 물었다. 곧게 물면 손목 관절이 0°에 가까워 무는 직선에서 풀이가
    끊긴다 (탑 자리 12곳 가운데 4곳). 10° 돌리면 12곳 다 되고, 나와 있어야 하는 길이도 32에서 26 mm로 준다."""
    g = game()
    T = g.geom.T_cell_slot(*key, 45e-3)
    tool = grab_tool(g.p, g.geom, key[0], 1, eta, T, None)
    out = g.geom.axis(key[0])
    assert math.degrees(math.asin(-float(tool[:3, 2] @ out))) == pytest.approx(10.0)


def test_first_choice_is_the_middle_slot() -> None:
    """옆 자리는 무게 중심이 탑 옆면에서 6.2 mm 안이고, 가운데는 길이 쪽 8.2 mm만 본다."""
    g = game()
    for eta in (1, -1):
        spot, _ = next(iter(g.place_options(None, eta)))
        assert (spot.layer, spot.index) == (14, 0)


def test_spots_follow_the_grip() -> None:
    g = game()
    first = next(iter(g.place_options(None, 1)))[0]
    g.p = tp.grip_at(g.p, 14.0)
    assert next(iter(g.place_options(None, 1)))[0].margin < first.margin - 0.8e-3


def lay(g: tp.ToolGame, index: int, inside_mm: float) -> float:
    """새 층의 옆 자리에 블록을 놓되 가운데 쪽으로 inside_mm 어긋나게 둔다: 놓인 옆 자리 [mm]."""
    spot = next(
        s for e in (1, -1) for s, _ in g.place_options(None, e) if (s.layer, s.index) == (14, index)
    )
    T = spot.T_block.copy()
    T[:3, 3] -= g.geom.across(14) * index * inside_mm * 1e-3
    g.state = g.state.model_copy(update={"top": [*g.state.top, tp.Block(pose=Pose.from_matrix(T))]})
    return aside(g, T)


def aside(g: tp.ToolGame, T: np.ndarray) -> float:
    return float((T[:3, 3] - g.geom.slot_center(14, 0)) @ g.geom.across(14)) * 1e3


def room_mm(g: tp.ToolGame, index: int) -> float:
    """새 첫 층의 그 자리에 놓을 블록이 옆으로 틀려도 되는 양: 이웃에 닿기까지와 무게 중심이 탑 옆면에 오기까지 가운데 작은 것."""
    width, half = g.p.block.width * 1e3, g.p.block.length * 1e3 / 2
    laid = [aside(g, b.pose.to_matrix()) for b in g.state.top]
    spots = [
        aside(g, s.T_block)
        for e in (1, -1)
        for s, _ in g.place_options(None, e)
        if (s.layer, s.index) == (14, index)
    ]
    assert spots
    return min(min([half - abs(at), *(abs(at - u) - width for u in laid)]) for at in spots)


@pytest.mark.parametrize("order", [(0, 1, -1), (0, -1, 1), (1, -1, 0), (1, 0, -1), (-1, 0, 1)])
@pytest.mark.parametrize("off_mm", [(0.0, 0.0), (3.0, 3.0), (-3.0, 3.0), (4.0, -2.0)])
def test_every_block_of_the_new_layer_may_be_off_sideways(
    order: tuple[int, int, int], off_mm: tuple[float, float]
) -> None:
    """실물처럼 틀리는 팔을 넣은 12-23 리허설 e2·e4·e5: 앞의 둘은 놓았지만, 셋째는 옆 블록과의 틈이 1.5 ~ 3 mm라 네 번 가운데 세 번 걸려
    떨어졌다. 먼저 놓인 둘이 3 ~ 4 mm씩 틀려 있어도 다음 블록은 옆으로 4 mm까지 틀려도 된다."""
    g = game()
    for index, off in zip(order[:2], off_mm, strict=True):
        assert room_mm(g, index) >= 4.0
        spot = next(
            s
            for e in (1, -1)
            for s, _ in g.place_options(None, e)
            if (s.layer, s.index) == (14, index)
        )
        T = spot.T_block.copy()
        T[:3, 3] += g.geom.across(14) * off * 1e-3
        top = [*g.state.top, tp.Block(pose=Pose.from_matrix(T))]
        g.state = g.state.model_copy(update={"top": top})
    assert room_mm(g, order[2]) >= 3.0


def test_block_is_not_laid_where_it_would_fall() -> None:
    """12-23 리허설 u2: 사람이 15층 옆 자리에 얹은 블록 하나에 걸쳐 16층 가운데에 놓았다. 셈한 여유가 2.0 mm였고, 두 번 놓아 두 번 다 떨어졌다."""
    names = [*PLACES, *(name.replace("/14/", "/16/") for name in PLACES if "/14/" in name)]
    g = tp.ToolGame(P, RULES, Reach.from_names(names))
    g.state = g.leveled(g.state)
    for index in (0, 1, -1):
        lay(g, index, 0.0)
    T = g.geom.T_cell_slot(15, 1)
    T[:3, 3] -= g.geom.across(15) * 6e-3
    g.state = g.state.model_copy(update={"top": [*g.state.top, tp.Block(pose=Pose.from_matrix(T))]})
    rooms = {
        (s.layer, s.index, s.sign, e): s.margin * 1e3
        for eta in (1, -1)
        for s, e in g.place_options(None, eta)
    }
    assert {layer for layer, *_ in rooms} == {15}
    assert min(rooms.values()) >= tp.LEAST_MM


def test_place_with_room_comes_before_a_lower_one_without() -> None:
    g = game()
    spot = next(iter(g.place_options(None, 1)))[0]
    low, high, bad = (
        replace(spot, layer=layer, index=index, margin=mm * 1e-3)
        for layer, index, mm in ((14, 1, 4.0), (15, 0, 8.0), (14, -1, 3.4))
    )
    g.spots_for = lambda eta: [low, high, bad]  # type: ignore[method-assign]
    assert [s for s, _ in g.place_options(None, 1)] == [high, low]


def drag(g: tp.ToolGame, lowest: int, x_mm: float, y_mm: float) -> None:
    """lowest층부터 위가 다 같이 끌려갔다."""
    slots = []
    for b in g.state.slots:
        assert b.slot is not None
        T = b.pose.to_matrix()
        if b.slot.layer >= lowest:
            T[:2, 3] += np.array([x_mm, y_mm]) * 1e-3
        slots.append(b.model_copy(update={"pose": Pose.from_matrix(T)}))
    g.state = g.state.model_copy(update={"slots": slots})


@pytest.mark.parametrize(
    ("drag_mm", "follow_mm"),
    [((1.0, 4.0), (1.0, 4.0)), ((8.0, -3.0), (8.0, -3.0)), ((0.8, -1.0), (0.0, 0.0))],
)
def test_new_layer_goes_where_the_dragged_top_is(
    drag_mm: tuple[float, float], follow_mm: tuple[float, float]
) -> None:
    """12-23 리허설 m2: 12층이 위층을 4 mm 끌고 가자, 제자리에 맞춘 놓는 자리에서는 그리퍼 랙 집이 맨 위층에 닿아 가운데에 못 놓았다. 본
    자리의 흔들림(1 mm쯤)은 따라가지 않는다."""

    def spots(g: tp.ToolGame) -> dict[tuple[int, int, int], np.ndarray]:
        return {
            (s.index, s.sign, e): s.T_block[:2, 3] * 1e3
            for eta in (1, -1)
            for s, e in g.place_options(None, eta)
            if s.layer == 14
        }

    g = game()
    before = spots(g)
    drag(g, 12, *drag_mm)
    after = spots(g)
    assert before.keys() == after.keys() and len(after) == 12
    for k, at in after.items():
        assert at - before[k] == pytest.approx(follow_mm, abs=0.05)


def test_side_block_keeps_away_from_a_middle_block_that_is_off() -> None:
    g = game()
    T = g.geom.T_cell_slot(14, 0)
    T[:3, 3] += g.geom.across(14) * 4e-3
    g.state = g.state.model_copy(update={"top": [tp.Block(pose=Pose.from_matrix(T))]})
    g.state = g.leveled(g.state)
    right = [
        aside(g, s.T_block)
        for e in (1, -1)
        for s, _ in g.place_options(None, e)
        if (s.layer, s.index) == (14, 1)
    ]
    assert right and all(at - 4.0 - g.p.block.width * 1e3 >= 1.0 for at in right)


@pytest.mark.parametrize("inside_mm", [(0.0, 0.0), (2.0, 0.0), (-1.5, 2.0)])
def test_layer_on_top_of_the_new_one_clears_the_blocks_that_stand_out(
    inside_mm: tuple[float, float],
) -> None:
    """12-23 리허설 n3·n4: 14층 옆 블록을 3 mm 바깥에 놓자, 15층을 놓을 때 그리퍼 몸이 그 블록에서 2 mm 앞이라 다 막혔다. 시도를 남긴 채 판이
    끝났다. 아래층이 나온 만큼 더 나오게 놓으면 그리퍼의 틈도 무게 중심의 여유도 첫 새 층과 같다."""
    g = game()
    edges = {1: lay(g, 1, inside_mm[0]), -1: lay(g, -1, inside_mm[1])}
    lay(g, 0, 0.0)
    half = g.p.block.width * 1e3 / 2
    seen = set()
    for eta in (1, -1):
        for spot, e in g.place_options(None, eta):
            if spot.layer != 15:
                continue
            seen.add((spot.index, spot.sign, e))
            way = spot.T_block[:3, 0]
            side = round(float(g.geom.across(14) @ way))
            below = abs(edges[side]) + half
            out = float((spot.T_block[:3, 3] - g.geom.slot_center(15, spot.index)) @ way) * 1e3
            end = out + g.p.block.length * 1e3 / 2
            housing = end - g.p.extract.grip_from_end * 1e3 - tp.HOUSING_MM
            assert housing - below == pytest.approx(8.2, abs=0.2)
            assert spot.margin * 1e3 == pytest.approx(8.2, abs=0.2)
    # 옆 자리는 14층 블록이 치우친 쪽에서는 받치는 곳이 없다: 가운데는 네 가지가 다 있다
    assert sum(index == 0 for index, _, _ in seen) == 4


# ---- 닿을 때까지 내려가기 ----


class Air:
    """놓을 자리 위의 손: 블록이 touch_mm 높이에서 탑에 닿고, 그 전에 false_mm 높이들에서는 한 번씩 헛걸린다."""

    def __init__(
        self, touch_mm: float | None, false_mm: tuple[float, ...] = (), way_back: bool = True
    ) -> None:
        self.touch_mm = touch_mm
        self.way_back = way_back
        self.false_mm = list(false_mm)
        self.z = 0.0
        self.log: list[object] = []
        self.released_mm: float | None = None

    def answer(self, q):
        self.log.append(q)
        if isinstance(q, GuardedLine):
            end = q.to.xyz_mm[2]
            stops = [h for h in self.false_mm if end <= h < self.z]
            if self.touch_mm is not None and end <= self.touch_mm < self.z:
                stops.append(self.touch_mm)
            stop = max(stops, default=None)
            if stop is not None and stop in self.false_mm:
                self.false_mm.remove(stop)
            self.z = end if stop is None else stop
            tcp = Pose(xyz_mm=[0.0, 0.0, self.z], quat_xyzw=[0.0, 0.0, 0.0, 1.0])
            return Guarded(tcp=tcp, tripped=stop is not None)
        if isinstance(q, Line):
            self.z = q.to.xyz_mm[2]
            return Moved(tcp=q.to)
        if isinstance(q, PathTo):
            return Moved()
        if isinstance(q, Chain):
            why = None if self.way_back else "위팔과 카메라가 3 mm"
            return Checked(
                passed=self.way_back, steps=[StepChecked(ok=self.way_back, why=why)] * len(q.steps)
            )
        if isinstance(q, Grip):
            self.released_mm = self.z
            return Gripped(holding=False, width_mm=30.0)
        return Done()


def drive(steps, answer):
    try:
        q = next(steps)
        while True:
            q = steps.send(answer(q))
    except StopIteration as end:
        return end.value


@pytest.mark.parametrize("touch, downs", [(4.0, 2), (1.2, 1), (-1.6, 1), (-3.0, 2)])
def test_descent_stops_where_the_block_touches(touch: float, downs: int) -> None:
    """셈한 높이 가까이에서 걸렸으면 그것으로 되고, 멀면 같은 높이에서 한 번 더 걸려야 닿은 것이다. 늘 두 번 내려가면 블록마다 8초를 더 쓴다
    (12-23 실물 빠르기 리허설 t3)."""
    air = Air(touch)
    air.z = tp.NEAR_MM
    assert drive(tp.touch_down(np.eye(4), None), air.answer) == pytest.approx(touch)
    assert sum(isinstance(q, GuardedLine) for q in air.log) == downs


def test_false_trip_in_the_air_is_not_a_touch() -> None:
    """실물에서는 빈 공중을 내려가는 동안에도 부하가 흔들린다: 한 번 걸린 것으로 놓으면 공중에서 떨어뜨린다."""
    air = Air(-1.0, false_mm=(6.0,))
    air.z = tp.NEAR_MM
    assert drive(tp.touch_down(np.eye(4), None), air.answer) == pytest.approx(-1.0)


def place_with(air: Air, start_off_mm: float = 0.0) -> float | None:
    g = game()
    start = np.eye(4)
    start[0, 3] = start_off_mm * 1e-3
    spot, eta = next(iter(g.place_options(None, 1)))
    spot = replace(spot, T_block=np.eye(4))
    return drive(
        tp.put_down(g.p, spot, eta, "블록", np.eye(4), Pose.from_matrix(start), lambda _: None),
        air.answer,
    )


def test_hand_stands_right_above_the_place_first() -> None:
    """표의 출발 자세 위에 서면 그리퍼가 실제로 놓을 때보다 탑에 2.5 mm 가까워, 셋째 블록부터 그 차이로 막혔다."""
    air = Air(1.0)
    place_with(air, start_off_mm=-2.5)
    stand = next(q for q in air.log if isinstance(q, PathTo)).to
    assert isinstance(stand, ToPose)
    lines = [q.to.xyz_mm for q in air.log if isinstance(q, Line | GuardedLine)]
    assert stand.pose.xyz_mm[:2] == pytest.approx(lines[1][:2], abs=1e-6)
    assert stand.pose.xyz_mm[2] > lines[0][2]


def test_block_is_let_go_without_pressing_on_it() -> None:
    """누른 채 손가락을 벌리면 탑 밖으로 나온 끝이 눌려 블록이 뒤집힌다."""
    air = Air(1.0)
    assert place_with(air) == pytest.approx(1.0)
    assert air.released_mm == pytest.approx(1.0 + tp.RELIEF_MM)


def test_block_is_let_go_near_the_computed_height_when_no_touch_is_felt() -> None:
    air = Air(None)
    assert place_with(air) is None
    assert air.released_mm == pytest.approx(tp.NO_TOUCH_MM)


def test_block_is_not_lowered_where_the_hand_cannot_leave() -> None:
    """놓은 뒤에야 물러날 길이 없는 것을 알면 손가락이 블록을 둘러싼 채 갇힌다."""
    air = Air(1.0, way_back=False)
    with pytest.raises(Blocked, match="물러날 길이 없다"):
        run(
            tp.put_down(
                game().p,
                replace(next(iter(game().place_options(None, 1)))[0], T_block=np.eye(4)),
                1,
                "블록",
                np.eye(4),
                Pose.from_matrix(np.eye(4)),
                lambda _: None,
            ),
            air.answer,
        )
    assert air.released_mm is None
    assert not any(isinstance(q, GuardedLine) for q in air.log)


def test_guards_are_above_the_load_noise_of_the_real_arm() -> None:
    """12-12·13 실물 기록: 빈 공중에서 15 ~ 67 mm 곧게 가면 부하가 7.6 ~ 12.4 %, 5 mm/s 밑 8초 토막은 10.8 %까지 바뀐다."""
    assert P.extract.guard_load_change_percent > 1.5 * 12.4
    assert tp.TOUCH_PERCENT > 10.8
    ratio = 0.5  # 실물 컨트롤러의 속도 비율
    assert (tp.NEAR_MM + tp.LOW_MM) / (tp.SLOW_MM_S * ratio) <= 8.0


# ---- 탑의 높이 ----


def test_heights_come_from_the_measured_thickness_not_from_the_photo() -> None:
    """실물 둘러보기의 블록 높이는 ±3 mm, 어떤 보기에서는 6 mm까지 틀린다: 그대로 밀면 도구 끝이 이웃 층에 닿는다."""
    g = game()
    slots = list(g.state.slots)
    T = slots[34].pose.to_matrix()
    T[2, 3] -= 5.0e-3
    tilt = math.radians(2.4)
    T[:3, :3] = T[:3, :3] @ np.array(
        [[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]]
    )
    slots[34] = slots[34].model_copy(update={"pose": Pose.from_matrix(T)})
    above = g.geom.T_cell_slot(14, 1)
    above[2, 3] += 6.0e-3
    seen = g.state.model_copy(
        update={"slots": slots, "top": [Block(pose=Pose.from_matrix(above), confidence=0.5)]}
    )
    fixed = g.leveled(seen)
    for b in fixed.slots:
        assert b.slot is not None
        M = b.pose.to_matrix()
        assert M[2, 3] * 1e3 == pytest.approx((b.slot.layer - 0.5) * 18.17, abs=0.01)
        assert M[2, 2] == pytest.approx(1.0)
        nominal = g.geom.T_cell_slot(b.slot.layer, b.slot.index)
        assert np.allclose(M[:2, 3], nominal[:2, 3]) and np.allclose(M[:3, 0], nominal[:3, 0])
    assert fixed.top[0].pose.xyz_mm[2] == pytest.approx(13.5 * 18.17, abs=0.01)
    assert any(spot.layer == 14 for spot, _ in g.place_options(None, 1))


# ---- 읽은 자리의 흔들림 ----


def reading(g: tp.ToolGame, offs_mm: dict[tuple[int, int], tuple[float, float]]) -> tp.TowerState:
    """본 블록들: 지금 믿는 자리에서 그만큼 벗어나 읽혔다."""
    slots = []
    for b in g.state.slots:
        assert b.slot is not None
        if b.slot.key() in offs_mm:
            T = b.pose.to_matrix()
            T[:2, 3] += np.array(offs_mm[b.slot.key()]) * 1e-3
            slots.append(b.model_copy(update={"pose": Pose.from_matrix(T), "confidence": 0.5}))
    return g.state.model_copy(update={"slots": slots, "top": [], "off_tower": []})


def places(g: tp.ToolGame) -> dict[tuple[int, int], np.ndarray]:
    return {
        b.slot.key(): np.asarray(b.pose.xyz_mm, float) for b in g.state.slots if b.slot is not None
    }


@pytest.mark.parametrize("drag_mm", [(0.0, 0.0), (0.0, 5.0)])
@pytest.mark.parametrize("bias_mm", [(0.0, 0.0), (1.4, -1.2)])
def test_shaky_readings_do_not_bend_the_tower(
    drag_mm: tuple[float, float], bias_mm: tuple[float, float]
) -> None:
    """실물 판 열 개에서 한 번 읽은 블록 자리는 반듯한 탑에서 σ 2.1 ~ 2.4 mm로 흔들렸다. 그것을 그대로 믿는 탑에 넣으면 층마다 자리가 달라져,
    가까이서 잰 벗어남이 6 mm까지 틀렸다 (12-23 리허설 w4·w9). 밀며 끌려간 층은 밀 때 잰 만큼 옮겨진 채다."""
    g = game()
    drag(g, 9, *drag_mm)
    before = places(g)
    rng = np.random.default_rng(3)
    for _ in range(20):
        keys = rng.permutation(sorted(before))[:8]
        noise = np.clip(rng.normal(0.0, 2.3, (8, 2)), -6.0, 6.0) + bias_mm
        seen = {
            (int(k), int(i)): (float(a), float(b))
            for (k, i), (a, b) in zip(keys, noise, strict=True)
        }
        run(g.accept(reading(g, seen), complete=False), lambda q: Done())
    after = places(g)
    assert before.keys() == after.keys()
    for k, at in after.items():
        assert at == pytest.approx(before[k], abs=0.01), k


def test_block_that_really_moved_is_where_it_is_read() -> None:
    g = game()
    before = places(g)
    seen = {(9, 0): (14.0, 1.0), (7, 1): (0.5, 6.5), (7, -1): (-1.0, 7.0), (11, 1): (2.0, -4.0)}
    still = {(13, 0): (1.0, -1.5), (12, 1): (-2.0, 0.5), (10, -1): (0.5, 1.0), (8, 0): (-1.0, 0.0)}
    run(g.accept(reading(g, seen | still), complete=False), lambda q: Done())
    after = places(g)
    # 홀로 14 mm, 한 층에서 둘이 같은 쪽으로 6.5 mm 벗어나 읽힌 것은 옮겨진 것이고, 홀로 4 mm는 흔들림이다
    moved = {k: seen[k] for k in ((9, 0), (7, 1), (7, -1))}
    for k, at in after.items():
        assert (at - before[k])[:2] == pytest.approx(moved.get(k, (0.0, 0.0)), abs=0.01), k


def test_block_read_where_none_was_believed_stands_with_its_layer() -> None:
    g = game()
    drag(g, 9, 0.0, 5.0)
    seen = reading(g, {(11, 0): (2.0, -2.5)})
    want = places(g)[(11, 0)]
    g.state = g.state.model_copy(
        update={"slots": [b for b in g.state.slots if b.slot is None or b.slot.key() != (11, 0)]}
    )
    run(g.accept(seen, complete=False), lambda q: Done())
    assert places(g)[(11, 0)] == pytest.approx(want, abs=0.01)


# ---- 밀 블록 ----


def test_block_the_fingers_cannot_push_stays_a_candidate() -> None:
    """12-13 실물 자리 하나(-3.74°)에서는 손가락으로 미는 자세가 짝수 층에 하나도 남지 않는다. 미는 것은 도구라, 물어 빼는
    자세만 있으면 후보다."""
    grabs = [f"jenga/잡기/12/0/+/옆{eta}" for eta in "+-"]
    g = tp.ToolGame(P, RULES, Reach.from_names([*PLACES, *grabs]))
    assert not g.reach.removable()
    run(g.accept(g.state), lambda q: Done())
    assert g.reach.removable() == {(12, 0)}
    assert g.ways(12, 0)


# ---- 탑 속의 헛것 ----


def test_block_read_inside_the_tower_is_not_an_obstacle() -> None:
    """12-22 실물 판 1: 둘레 03 장이 9·10층 속에 12°·18° 기운 블록 둘을 냈다. 그 자리 블록을 이번 둘러보기에서 못 봐(믿던 블록으로 둠)
    겹침 거르기(본 블록하고만 견줌)를 지나, 장면에서 빼는 길을 막는 블록이 됐다. 책상에 놓인 블록과 탑에 기댄 블록은 남는다."""
    place = replace(P.tower, center=(0.1694, 0.1960), yaw=math.radians(0.12))
    g = tp.ToolGame(replace(P, tower=place), RULES, Reach.from_names(PLACES))

    def tilted(xyz_mm: list[float], deg: float) -> Block:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, -1.0, 0.0], [c, 0.0, -s], [s, 0.0, c]])
        T[:3, 3] = np.array(xyz_mm) * 1e-3
        return Block(pose=Pose.from_matrix(T), confidence=0.2)

    ghosts = [tilted([145.6, 198.2, 165.9], 12.3), tilted([170.0, 198.5, 162.9], 17.7)]
    desk = tilted([240.0, 196.0, 9.0], 0.0)
    leaning = tilted([169.4, 254.0, 34.0], 65.0)
    seen = g.state.model_copy(update={"slots": [], "off_tower": [*ghosts, desk, leaning]})
    scenes: list[SceneSet] = []

    def answer(q):
        if isinstance(q, SceneSet):
            scenes.append(q)
        return Done()

    run(g.accept(seen, complete=False), answer)
    assert len(g.state.slots) == 39
    assert g.state.off_tower == [desk, leaning]
    assert sum("떨어진" in name for name in scenes[-1].boxes) == 2


# ---- 민 뒤 다시 보기 ----


def test_block_read_inside_a_placed_block_is_not_counted_on_top() -> None:
    """위에 놓은 블록 속에 하나를 더 읽으면 놓은 수가 하나 늘어, 되지 않은 판이 된 것으로 적힌다 (12-22 리허설)."""
    g = game()
    T = g.geom.T_cell_slot(14, 1, 11e-3)
    T[2, 3] = 13.5 * tp.REAL_THICKNESS_MM * 1e-3
    ghost = T.copy()
    ghost[:3, 3] += T[:3, 1] * 9e-3 + [0.0, 0.0, 5e-3]
    placed = Block(pose=Pose.from_matrix(T), confidence=0.9)
    said: list[str] = []
    g.say = said.append
    state = g.state.model_copy(
        update={"top": [Block(pose=Pose.from_matrix(ghost), confidence=0.2), placed]}
    )
    assert g.without_ghosts(state).top == [placed]
    assert len(said) == 1


def test_recheck_looks_at_four_places_and_measures_the_tower_shift() -> None:
    names = [*PLACES, *(f"jenga/보기/둘레/{k:02d}" for k in range(1, 9))]
    g = tp.ToolGame(P, RULES, Reach.from_names(names))
    there = TowerGeometry(
        replace(P, tower=replace(P.tower, center=(P.tower.center[0] + 3e-3, P.tower.center[1])))
    )
    blocks = [
        Block(pose=Pose.from_matrix(there.T_cell_slot(k, i)), confidence=0.6)
        for k in (12, 13)
        for i in (-1, 0, 1)
    ]
    views = []

    def answer(q):
        if isinstance(q, Look):
            views.append(q.view)
            return Seen(t_ms=1, blocks=blocks)
        return Moved()

    found = drive(g.recheck(), answer)
    assert [v[-2:] for v in views] == ["01", "03", "04", "06"]
    assert found is not None
    assert found[0] == pytest.approx(3.0, abs=0.1) and found[1] == pytest.approx(0.0, abs=0.1)
    assert (
        drive(g.recheck(), lambda q: Seen(t_ms=1, blocks=[]) if isinstance(q, Look) else Moved())
        is None
    )
    # 탑이 -10° 돌면 둘레 자세 01, 03, 08이 빠진다: 남은 것으로 네 곳을 채운다
    left = [*PLACES, *(f"jenga/보기/둘레/{k:02d}" for k in (2, 4, 5, 6, 7))]
    turned = tp.ToolGame(P, RULES, Reach.from_names(left))
    views.clear()
    assert drive(turned.recheck(), answer) is not None
    assert [v[-2:] for v in views] == ["02", "04", "05", "06"]


# ---- 실물에서 본 블록으로 ----


def records() -> list[Path]:
    """이 PC에 남은 실물 판의 물음과 답 (git 밖). 없으면 비어 있다."""
    for folder in ROOT.parents:
        found = sorted(folder.glob("records/games/2026-12-[12][23]_*_real-*/moves.jsonl"))
        if found:
            return found
    return []


@pytest.mark.parametrize("path", records(), ids=lambda p: p.parent.name)
def test_real_looks_give_blocks_to_push_and_deep_spots(path: Path) -> None:
    import replay_look as rl  # pyright: ignore[reportMissingImports]
    from tower_look import QuickGame  # pyright: ignore[reportMissingImports]

    heard = rl.replies(path)
    if heard is None:
        pytest.skip("둘러보기를 마치지 못한 판")
    g, play = rl.play_of(heard, ROOT / "params", QuickGame, cloud=rl.clouds(path.parent, heard))
    assert all(tp.buried(g.p, g.state.slots, b) < 0.1 for b in g.state.off_tower)
    todo = play.candidates()
    assert len(todo) >= 3
    for layer, index, sign in todo:
        T = g.believed((layer, index))
        assert T is not None
        options = [
            next(iter(g.place_options(g.expected_held(layer, index, s, eta, T), eta)))[0]
            for s, eta in g.ways(layer, index)
            if s == sign
        ]
        # 가운데 자리는 8.2, 옆 자리는 6.2 mm다 (이 기록들은 가운데에 놓는 자세가 없는 탑 자리도 있던 옛 자세 표로 돌았다)
        assert max(o.margin for o in options) >= 6.2e-3


def test_play_keeps_the_grip_that_was_used_until_the_block_is_down(tmp_path: Path) -> None:
    """14 mm를 물고 9 mm로 셈하면 놓는 자리가 5 mm 어긋난다."""
    g = game()
    grips: list[float] = []

    class Tool:
        def note(self, text: str) -> None:
            pass

    class Stub(tp.ToolGame):
        def extract(self) -> Steps[None]:
            if self.p.extract.grip_from_end > 10e-3:
                self.hand = "블록"
            yield from ()

        def place(self) -> Steps[bool]:
            grips.append(self.p.extract.grip_from_end * 1e3)
            self.hand = None
            self.move.placed = (14, 1, 1)
            yield from ()
            return True

    stub = Stub(g.p, RULES, g.reach)
    play = pt.Play(stub, Tool(), lambda steps: list(steps))  # type: ignore[arg-type]
    play.new_turn()
    stub.pending = (11, 0, 1)
    assert play.take_out("11층 +0")
    assert grips == [14.0]
    assert stub.p.extract.grip_from_end * 1e3 == pytest.approx(9.0)


# ---- 리허설의 가짜 탑 ----


@pytest.mark.parametrize("layer_mm", [18.17, 18.35])
def test_rehearsal_tower_stands_as_high_as_its_blocks(layer_mm: float) -> None:
    """가짜 사람은 시작할 때 탑을 반듯이 한다: 그때 층 두께 18 mm로 되돌아가, 12-22 16:53 리허설 둘은 13층에서 2.1 mm 낮은
    탑을 돌았다."""
    args = argparse.Namespace(
        misses=0,
        arm_off=(0.0, 0.0, 0.0),
        errors=None,
        seat=(0.0, 0.0),
        rehearse=(180.5, 167.0, 1.9),
        slips="",
        drags="",
        person="",
        layer_mm=layer_mm,
    )
    answer, world, _ = pt.rehearsal(args, P, RULES, real=None)
    answer(StartGame(rules=["normal@1"]))
    heights = sorted({round(float(T[2, 3]) * 1e3, 2) for T in world.blocks.values()})
    assert len(world.blocks) == 39 and len(heights) == 13
    assert heights[-1] == pytest.approx(12.5 * layer_mm, abs=0.05)


# ---- 못 물었거나 문 뒤에 막혔을 때 ----

TOUR = [f"jenga/보기/둘레/{k:02d}" for k in range(1, 9)]
GRABS = [f"jenga/잡기/11/0/{sign}/옆{eta}" for sign in "+-" for eta in "+-"]
GRABS += [f"jenga/밀기/11/0/{sign}" for sign in "+-"]


class Arm:
    """묻는 대로 움직이는 로봇. 문 뒤의 지킴이 직선은 처음 blocked번 길이 막힌다."""

    def __init__(self, blocked: int = 0) -> None:
        self.blocked = blocked
        self.tcp = Pose.from_matrix(np.eye(4))
        self.holding = False
        self.held: str | None = None
        """장면에서 손에 붙인 것"""
        self.log: list[object] = []

    def answer(self, q) -> Any:
        self.log.append(q)
        if isinstance(q, Attach):
            self.held = q.name
        if isinstance(q, Detach):
            assert self.held == q.name, "붙이지 않은 것을 떼라고 했다"
            self.held = None
        if isinstance(q, GuardedLine):
            if self.holding and self.blocked:
                self.blocked -= 1
                raise Blocked(q, "쥔 블록이 걸린다")
            self.tcp = q.to
            return Guarded(tcp=q.to, tripped=False)
        if isinstance(q, Line):
            self.tcp = q.to
            return Moved(tcp=q.to)
        if isinstance(q, PathTo):
            return Moved()
        if isinstance(q, Grip):
            self.holding = q.action == "close"
            return Gripped(holding=self.holding, width_mm=18.0)
        if isinstance(q, ReadState):
            return RobotState(
                tcp=self.tcp,
                holding=self.holding,
                temp_c=[None] * 7,
                temp_warn_c=60.0,
                temp_rest_c=70.0,
            )
        if isinstance(q, Lock):
            return Locked(t_ms=0)
        if isinstance(q, WaitUnlock):
            return Unlocked(t_ms=0)
        return Done()


class Notes:
    """도구를 쥐지 않은 팔 (bot이 로봇이다)."""

    on = holding = False

    def __init__(self, bot: Any = None, *script: str) -> None:
        self.bot = bot
        self.desk = Desk(script=script)
        self.shift = np.zeros(3)
        self.grabs = Counter[tuple[int, int]]()
        self.target: Any = None
        self.rows: list[dict[str, Any]] = []

    def note(self, text: str) -> None:
        pass

    def pulled(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    def ask(self, q: object) -> None:
        pass


class Down(tp.ToolGame):
    """놓기는 늘 되는 게임."""

    def place(self) -> Steps[bool]:
        self.hand = None
        self.move.placed = (14, 1, 1)
        yield from ()
        return True


def test_block_is_put_back_when_the_way_out_is_blocked_after_the_grip() -> None:
    """문 채로 다음 길을 찾으면 든 블록이 탑에 걸려 모든 길이 막히고, 판이 블록을 문 채 끝난다."""
    g = Down(P, RULES, Reach.from_names([*PLACES, *GRABS]))
    g.state = g.leveled(g.state)
    arm = Arm(blocked=1)
    tool = Notes(arm)
    play = pt.Play(g, tool, lambda steps: run(steps, arm.answer))  # type: ignore[arg-type]
    play.new_turn()
    g.pending = (11, 0, 1)
    assert play.take_out("11층 +0")
    # 길이 막혀 풀어 놓은 것이 당기기의 숫자 기록에 끝으로 남는다 (갈래 008이 그 당기기의 끝으로 읽는다)
    ends = [(r["layer"], r["index"], r["end"]) for r in tool.rows if r["what"] == "end"]
    assert ends == [(11, 0, "blocked")]
    stuck = next(i for i, q in enumerate(arm.log) if isinstance(q, GuardedLine))
    then = [q for q in arm.log[stuck + 1 :] if not isinstance(q, ReadState)]
    assert isinstance(then[0], Grip) and then[0].action == "release"
    assert isinstance(then[1], Detach) and isinstance(then[2], Line)
    assert isinstance(then[3], PathTo)
    # 다음에는 더 안쪽을 문다
    grabs = [
        arm.log[i - 1] for i, q in enumerate(arm.log) if isinstance(q, Grip) and q.action == "close"
    ]
    T = g.geom.axis(11)
    along = [float(np.asarray(q.to.xyz_mm) @ T) for q in grabs if isinstance(q, Line)]
    assert len(along) == 2 and along[0] - along[1] == pytest.approx(5.0, abs=0.01)


class Sticky(Arm):
    """내려가다 touch_mm 높이에서 닿는 로봇. 쥔 블록이 탑에 닿아 있으면 컨트롤러처럼 탑에 닿는 것을 허락한 직선만 지난다. 닿은 뒤 첫
    움직임은 한 번 막힌다 (12-22 리허설 d3)."""

    def __init__(self, g: tp.ToolGame) -> None:
        super().__init__()
        self.holding, self.held = True, g.hand
        self.stuck = 1
        self.touching = False

    def answer(self, q):
        self.log.append(q)
        if isinstance(q, GuardedLine):
            self.tcp, self.touching = q.to, q.speed_mm_s == tp.SLOW_MM_S
            return Guarded(tcp=q.to, tripped=self.touching)
        if isinstance(q, PathTo | Line) and self.touching:
            held = isinstance(q, Line) and any(c.part == "held" for c in q.allowed)
            if not held:
                raise Blocked(q, "시작 자세가 막혔다: 쥔 블록 ↔ 탑 (겹쳤다)")
            if self.stuck:
                self.stuck -= 1
                raise Blocked(q, "일부러 막음")
        if isinstance(q, Line):
            self.touching = self.holding and q.to.xyz_mm[2] <= self.tcp.xyz_mm[2]
            self.tcp = q.to
            return Moved(tcp=q.to)
        if isinstance(q, Chain):
            return Checked(passed=True, steps=[StepChecked(ok=True)] * len(q.steps))
        if isinstance(q, Grip) and q.action == "release":
            self.touching = False
        self.log.pop()
        return super().answer(q)


def holding_game() -> tp.ToolGame:
    """블록을 쥐었고, 어느 놓기 출발 자세로도 놓을 수 있는 게임."""
    g = game()
    g.hand, g.held, g.eta = "블록", np.eye(4), 1
    g.tcps = {
        tp.place_start(s.layer, s.index, s.sign, e): Pose.from_matrix(s.T_block)
        for eta in (1, -1)
        for s, e in g.place_options(None, eta)
    }
    return g


def test_block_that_touched_the_tower_is_lifted_before_the_next_place() -> None:
    """닿은 채로는 어떤 길도 시작하지 못한다: 들지 않고 다음 자리를 찾으면 다 막히고, 판이 블록을 쥔 채 섰다."""
    g = holding_game()
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    arm = Sticky(g)
    run(g.place(), arm.answer)
    assert g.hand is None and g.move.placed is not None and not arm.holding


class Beside(Arm):
    """막 뺀 블록이 같은 층의 나와 있는 블록 옆에 붙어 있는 로봇. 믿는 자리로는 둘이 겹쳐 있어, 쥔 블록이 닿는 것을 허락한 직선으로 뺀
    쪽으로 clear_mm 넘게 물러나기 전에는 어떤 길도 시작하지 못한다."""

    def __init__(self, g: tp.ToolGame, start: Any, out: Any, clear_mm: float) -> None:
        super().__init__()
        self.holding, self.held = True, g.hand
        self.tcp = Pose.from_matrix(start)
        self.start, self.out, self.clear_mm = start[:3, 3].copy(), out, clear_mm
        self.free = False

    def answer(self, q):
        gone = float((self.tcp.to_matrix()[:3, 3] - self.start) @ self.out) / tp.MM
        self.free = self.free or gone >= self.clear_mm - 1e-6
        if isinstance(q, PathTo | Line) and not self.free:
            if not (isinstance(q, Line) and any(c.part == "held" for c in q.allowed)):
                self.log.append(q)
                raise Blocked(q, "시작 자세가 막혔다: jenga/탑/09/-1 ↔ jenga/탑/09/0 (겹쳤다)")
        if isinstance(q, Chain):
            return Checked(passed=True, steps=[StepChecked(ok=True)] * len(q.steps))
        return super().answer(q)


def pulled_out_beside(out_mm: float, other: int = 0) -> tuple[tp.ToolGame, Any, Any]:
    """9층 -1을 막 뺀 게임: 그 블록의 안쪽 끝이 탑에서 PULL_CLEAR_MM 나와 있고, 같은 층의 other 자리(0이 바로 옆인 가운데) 블록은
    같은 쪽으로 out_mm 나와 있다. (게임, 도구 끝점 자세, 뺀 쪽)"""
    g = holding_game()
    key = (9, -1)
    out = g.geom.axis(key[0])
    slots = []
    for block in g.state.slots:
        assert block.slot is not None
        if block.slot.key() == key:
            continue
        if block.slot.key() == (key[0], other):
            T = tp.moved(block.pose.to_matrix(), out * out_mm * tp.MM)
            block = block.model_copy(update={"pose": Pose.from_matrix(T), "protrusion_mm": out_mm})
        slots.append(block)
    g.state = g.state.model_copy(update={"slots": slots})
    g.move.extracted = key
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    start = tp.moved(g.geom.T_cell_slot(*key), out * (P.block.length + tp.PULL_CLEAR_MM * tp.MM))
    return g, start, out


def first_move(arm: Arm) -> Any:
    return next(q for q in arm.log if not isinstance(q, ReadState))


def test_block_pulled_out_beside_a_half_out_neighbour_backs_straight_out_before_it_is_carried() -> (
    None
):
    """12-25 리허설 dk6a: 9층 가운데가 40 mm 나온 채 그 옆 블록을 빼자, 믿는 자리로는 쥔 블록이 나와 있는 블록과 겹쳐 놓을 길이 하나도
    시작되지 않았고 판이 블록을 쥔 채 끝났다 (no_place)."""
    g, start, out = pulled_out_beside(40.0)
    arm = Beside(g, start, out, 40.0 - tp.PULL_CLEAR_MM)
    run(g.place(), arm.answer)
    assert g.hand is None and g.move.placed is not None and not arm.holding
    first = first_move(arm)
    assert isinstance(first, Line) and any(c.part == "held" for c in first.allowed)
    gone = np.asarray(first.to.xyz_mm) - start[:3, 3] / tp.MM
    # 쥔 블록의 안쪽 끝이 나와 있는 블록의 끝을 BESIDE_CLEAR_MM 지나도록, 뺀 줄을 따라 곧게
    assert float(gone @ out) == pytest.approx(
        40.0 + tp.BESIDE_CLEAR_MM - tp.PULL_CLEAR_MM, abs=0.01
    )
    assert float(np.linalg.norm(gone - out * (gone @ out))) < 0.01


def test_block_pulled_out_with_no_neighbour_sticking_out_is_carried_from_where_it_is() -> None:
    g, start, out = pulled_out_beside(0.0)
    arm = Beside(g, start, out, 0.0)
    run(g.place(), arm.answer)
    assert g.hand is None and g.move.placed is not None
    assert isinstance(first_move(arm), PathTo)


def test_block_pulled_out_two_places_from_a_half_out_block_is_carried_from_where_it_is() -> None:
    """한 자리 건너의 블록은 25 mm 떨어져 있다: 나와 있어도 쥔 블록과 겹칠 일이 없다."""
    g, start, out = pulled_out_beside(40.0, other=1)
    arm = Beside(g, start, out, 0.0)
    run(g.place(), arm.answer)
    assert g.hand is None and g.move.placed is not None
    assert isinstance(first_move(arm), PathTo)


def test_block_already_carried_off_its_row_is_not_backed_out_again() -> None:
    """놓다가 막혀 다시 놓는 때: 블록은 이미 뺀 줄을 떠나 있다. 거기서 '뺀 쪽'으로 밀면 엉뚱한 데로 간다."""
    g, start, out = pulled_out_beside(40.0)
    up = tp.moved(start, np.array([0.0, 0.0, 1.0]) * 6 * P.block.thickness)
    arm = Beside(g, up, out, 0.0)
    run(g.place(), arm.answer)
    assert g.hand is None and g.move.placed is not None
    assert isinstance(first_move(arm), PathTo)


class Walled(Sticky):
    """탑을 재러 내려설 길이 walls의 놓기 출발 자세 둘레에서는 막힌 로봇 (None이면 어디서나)."""

    def __init__(self, g: tp.ToolGame, walls: set[str] | None) -> None:
        super().__init__(g)
        self.stuck, self.walls = 0, walls

    def answer(self, q):
        if isinstance(q, PathTo) and isinstance(q.to, ToPose):
            low = q.to.pose.xyz_mm[2] < 13.5 * tp.REAL_THICKNESS_MM
            if low and (self.walls is None or q.to.near in self.walls):
                self.log.append(q)
                raise Blocked(q, "아래팔 ↔ 벽")
        return super().answer(q)


def test_place_where_the_tower_can_be_measured_comes_first() -> None:
    """12-23 리허설 x4·x5: 여유가 같은 두 자리 가운데 재러 설 곳이 없는 쪽을 먼저 골라, 재지 않고 놓았다 (남은 여유 1.9 mm)."""
    g = holding_game()
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    options = [
        (s, tp.place_start(s.layer, s.index, s.sign, e)) for s, e in g.place_options(g.held, 1)
    ]
    arm = Walled(g, {options[0][1]})
    run(g.place(), arm.answer)
    spot = next(s for s, name in options if name != options[0][1])
    assert g.move.placed == (spot.layer, spot.index, spot.sign)


def test_place_with_room_is_used_unmeasured_before_a_tight_one_that_can_be_measured() -> None:
    """12-23 리허설 u2: 여유 8.3 mm인 15층은 재러 설 곳이 없다고 넘기고, 잴 수 있다는 까닭으로 여유 2.0 mm인 자리에 놓아 떨어뜨렸다."""
    g = holding_game()
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    wide, other = [s for s, _ in g.place_options(g.held, 1)][:2]
    tight = replace(other, margin=4e-3)
    g.spots_for = lambda eta: [tight, wide] if eta == 1 else []  # type: ignore[method-assign]
    run(g.place(), Walled(g, {tp.place_start(wide.layer, wide.index, wide.sign, 1)}).answer)
    assert g.move.placed == (wide.layer, wide.index, wide.sign)


def test_block_is_still_placed_when_the_tower_can_be_measured_from_nowhere() -> None:
    g = holding_game()
    g.end_turn = lambda: iter(())  # type: ignore[method-assign, assignment]
    spot = next(iter(g.place_options(g.held, 1)))[0]
    run(g.place(), Walled(g, None).answer)
    assert g.move.placed == (spot.layer, spot.index, spot.sign)


def test_block_in_hand_is_lifted_and_handed_over_when_the_work_is_given_up() -> None:
    g = holding_game()
    arm = Sticky(g)
    arm.touching, arm.stuck = True, 0
    play = pt.Play(g, Notes(arm), lambda steps: run(steps, arm.answer))  # type: ignore[arg-type]
    play.back_off()
    assert g.hand is None and not arm.holding
    # 건넨 블록은 장면에서도 뺀다: 손가락 둘레에 남으면 거기서는 어느 길도 시작하지 못한다
    scene = arm.log[-1]
    assert isinstance(scene, SceneSet) and "블록" not in scene.boxes


def test_block_that_was_laid_counts_though_the_way_back_is_blocked() -> None:
    """손가락을 벌린 뒤 물러나다 막히면 블록은 손이 아니라 탑 위에 있다. 전에는 놓은 것을 세지 않고, 손에 없는 블록을 받으라고 사람을 불렀다."""
    g = holding_game()
    arm = Sticky(g)
    arm.stuck = 0
    answer = arm.answer

    def walled(q: Any) -> Any:
        fingers = isinstance(q, Line) and any(c.part == "fingers" for c in q.allowed)
        if fingers and q.speed_mm_s is None:
            arm.log.append(q)
            raise Blocked(q, "그리퍼 ↔ 이웃")
        return answer(q)

    play = pt.Play(g, Notes(arm), lambda steps: run(steps, walled))  # type: ignore[arg-type]
    play.new_turn()
    g.hand, g.held, g.pending = "블록", np.eye(4), (11, 0, 1)

    def extract() -> Steps[None]:
        yield from ()

    g.extract = extract  # type: ignore[method-assign]
    assert play.one("11층 +0", lambda: play.take_out("11층 +0")) is None
    assert play.result.placed == ["11층 +0"] and len(g.state.top) == 1
    assert g.hand is None and not any(isinstance(q, Lock) for q in arm.log)
    assert isinstance(arm.log[-1], PathTo)  # 물러나 대기 자세로 갔다


# ---- 빼기와 놓기가 막혔을 때 곁에 묻기 ----


class Hard(tp.ToolGame):
    """물기는 misses번 헛물고, 놓기는 stuck번 막히는 게임. 물 때마다 그때의 옮길 양을 적는다."""

    misses = stuck = 0
    tool: Any = None

    def extract(self) -> Steps[None]:
        self.shifts = [*getattr(self, "shifts", []), self.tool.shift.tolist()]
        if self.misses:
            self.misses -= 1
            self.pending = None
        else:
            assert self.pending is not None
            self.took(self.pending[:2])  # 건드린 것으로는 물기 전에 적혀 있다 (`Play.touched`)
        yield from ()

    def place(self) -> Steps[bool]:
        yield from ()
        assert self.report.result is None, "앞의 놓기가 남긴 끝을 지우고 다시 놓는다"
        if self.stuck:
            self.stuck -= 1
            self.lose("robot", "no_place")
        else:
            self.hand = None
            self.move.placed = (14, 1, 1)
        return True


def hard(misses: int = 0, stuck: int = 0, *script: str) -> tuple[pt.Play, Hard, Notes]:
    g = Hard(P, RULES, Reach.from_names([*PLACES, *GRABS]))
    g.state, g.misses, g.stuck = g.leveled(g.state), misses, stuck
    arm = Arm()
    tool = g.tool = Notes(arm, *script)
    tool.grabs[(11, 0)] = 2
    play = pt.Play(g, tool, lambda steps: run(steps, arm.answer))  # type: ignore[arg-type]
    play.new_turn()
    g.pending = (11, 0, 1)
    return play, g, tool


@pytest.mark.parametrize(
    ("script", "shifts"),
    [
        (["again"], [[0.0] * 3] * 3),
        (["nudge 3 0 -2"], [[0.0] * 3, [0.0] * 3, [3.0, 0.0, -2.0]]),
    ],
)
def test_side_may_send_the_fingers_once_more(script: list[str], shifts: list[list[float]]) -> None:
    """두 깊이로 다 헛물면 블록을 접었다. 사진을 본 곁이 다시 물게 하거나 옮길 양을 주면 그만큼 옮겨 문다."""
    play, g, tool = hard(2, 0, *script)
    assert play.take_out("11층 +0")
    assert g.shifts == shifts and tool.grabs[(11, 0)] == 0, "다시 잰 뒤에 문다"
    assert len(tool.desk.asked) == 1 and not tool.shift.any() and tool.target is None


def test_shift_is_not_carried_to_the_next_block() -> None:
    """옮길 양은 그 블록에만 쓴다: 옮겨 물다 도중에 접어도 다음 블록은 잰 자리로 문다."""
    play, g, tool = hard(2, 0, "nudge 3 0 0")
    whole = g.extract

    def cut() -> Steps[None]:
        yield from whole()
        if tool.shift.any():
            raise Skip("곁에서 접으라고 했다")

    g.extract = cut  # type: ignore[method-assign]
    with pytest.raises(Skip):
        play.take_out("11층 +0")
    play.new_turn()
    g.pending, g.hand = (10, 0, 1), None
    assert play.take_out("10층 +0") and g.shifts[-1] == [0.0, 0.0, 0.0]


def test_block_is_left_when_the_side_does_not_answer() -> None:
    play, g, tool = hard(9)
    assert play.take_out("11층 +0") is False
    assert len(g.shifts) == len(pt.GRIP_FROM_END_MM) and len(tool.desk.asked) == 1


def test_side_may_send_the_block_to_the_top_once_more() -> None:
    """놓을 길이 다 막히면 블록을 사람에게 건넸다. 곁이 고친 뒤 다시 놓게 할 수 있다: 무는 자리의 값은 그대로 둔다."""
    play, g, tool = hard(0, 2, "again", "again")
    assert play.take_out("11층 +0") and play.result.placed == ["11층 +0"]
    assert len(tool.desk.asked) == 2 and g.hand is None
    play, g, tool = hard(0, 9)
    assert play.take_out("11층 +0") is False
    assert g.hand is None and not play.result.placed and len(tool.desk.asked) == 1


def test_pull_that_was_stopped_goes_on_when_the_side_says_so() -> None:
    """빼다 지킴이에 서면 쥔 블록을 바로 놓았다 (12-13 실물). 헛걸림이면 쥔 채로 이어서 당긴다."""
    q = GuardedLine.model_construct(to=Pose.from_matrix(np.eye(4)))
    there = Guarded(tcp=Pose.from_matrix(np.eye(4)), tripped=False)
    hit = there.model_copy(update={"tripped": True})
    g: Any = Space(pending=(11, 0, 1), hand=None)

    def pull(script: list[str], replies: list[Guarded]) -> tuple[Any, list[Any], Notes]:
        sent: list[Any] = []
        tool = Notes(None, *script)

        def answer(asked: Any) -> Any:
            sent.append(asked)
            return replies[len(sent) - 1]

        return pt.pulling(answer, g, tool)(q), sent, tool

    done, sent, tool = pull(["go", "go"], [hit, hit, there])
    assert not done.tripped and sent == [q] * 3 and len(tool.desk.asked) == 2
    done, sent, tool = pull([], [hit])
    assert done.tripped and len(sent) == 1 and len(tool.desk.asked) == 1
    # 내려놓을 때(든 채)와 탑에서 떨어져 있을 때 닿은 것은 묻지 않는다
    for g.pending, g.hand in (((11, 0, 1), "블록"), (None, None)):
        done, sent, tool = pull(["go"], [hit])
        assert done.tripped and not tool.desk.asked
    # 당기는 쪽이 지킴이에 선 것을 스스로 받는 동안에도 묻지 않는다 (빼기 전의 연습)
    g.pending, g.hand = (11, 0, 1), None
    tool = Notes(None, "go")
    got = pt.pulling(lambda asked: hit, g, tool, lambda: True)(q)
    assert got.tripped and not tool.desk.asked


def test_shift_the_side_chose_is_added_to_what_was_measured(tmp_path: Path, monkeypatch) -> None:
    g = game()
    g.pending = (11, 0, 1)
    d = g.geom.across(11)
    near = tn.Near(side_mm=1.0, up_mm=0.0, tool_side_mm=None, tool_up_mm=None, ahead_mm=0.0)
    off = np.cross((0.0, 0.0, 1.0), d) * 1e-3
    monkeypatch.setattr(ta, "measure", lambda *_: ta.Found(near, off))
    nothing: Any = None
    arm = pt.ToolArm(nothing, nothing, nothing, P, {}, tmp_path, lambda: False)
    arm.shift = np.array([2.0, -1.0, 4.0])
    tcp = np.eye(4)
    tcp[:3, 2] = d
    found = arm.before_grab(g, tcp)
    assert found is not None
    axes = np.stack([np.cross((0.0, 0.0, 1.0), d), (0.0, 0.0, 1.0), d])
    assert axes @ found * 1e3 == pytest.approx([3.0, -1.0, 4.0])
    assert arm.target is not None and arm.target[1] == (11, 0)
    arm.close()


@pytest.mark.parametrize("out_mm", [22.0, 38.0, 50.0])
def test_block_is_pulled_all_the_way_out_however_far_it_was_pushed(out_mm: float) -> None:
    """사람이 22 mm만 밀어 둔 블록도 끝이 탑을 다 벗어난 뒤에 들어 올린다."""
    g = Down(P, RULES, Reach.from_names([*PLACES, *GRABS]))
    out = g.geom.T_cell_slot(11, 0, out_mm * 1e-3)
    slots = [
        b.model_copy(update={"pose": Pose.from_matrix(out)})
        if b.slot is not None and b.slot.key() == (11, 0)
        else b
        for b in g.state.slots
    ]
    g.state = g.leveled(g.state.model_copy(update={"slots": slots}))
    arm = Arm()
    play = pt.Play(g, Notes(arm), lambda steps: run(steps, arm.answer))  # type: ignore[arg-type]
    g.pending = (11, 0, 1)
    assert play.take_out("11층 +0")
    grab = next(q for q in arm.log if isinstance(q, Line) and q.speed_mm_s is not None).to
    end = [q for q in arm.log if isinstance(q, GuardedLine)][-1].to
    moved_mm = np.linalg.norm(np.subtract(end.xyz_mm, grab.xyz_mm))
    assert moved_mm - (75.0 - out_mm) == pytest.approx(10.0, abs=0.1)


def test_the_pull_is_done_the_way_the_game_was_given(monkeypatch) -> None:
    """배운 당기기를 끼우면 무는 데까지 넘어간다. 끼우지 않으면 규칙이다."""
    given: list[Any] = []

    def seeing(*told: Any, **more: Any) -> Steps[tg.Taken]:
        given.append(told[-1])
        yield from ()
        return tg.Taken("held", np.eye(4))

    monkeypatch.setattr(tp, "pull_seeing", seeing)
    way: Any = object()
    for puller in (None, way):
        g = Down(P, RULES, Reach.from_names([*PLACES, *GRABS]))
        g.state = g.leveled(g.state)
        eyes: Any = object()
        g.eyes, g.pending = eyes, (11, 0, 1)
        g.engine.touch(g.turn, (11, 0), g.state)
        if puller is not None:
            g.puller = puller
        run(g.extract(), Arm().answer)
    assert given == [None, way]


def test_block_pushed_out_but_missed_is_pulled_once_more_without_the_tool() -> None:
    """다 밀어 낸 블록을 두 번 다 못 물면, 다시 둘러본 자리로 한 번 더 빼 본다. 도구를 또 끼우고 다른 블록을 미는 것보다 먼저다."""
    log: list[str] = []

    class Stub(tp.ToolGame):
        def extract(self) -> Steps[None]:
            log.append(f"빼기 {self.p.extract.grip_from_end * 1e3:.0f}")
            if log.count("둘러보기") > 1:
                assert self.pending is not None
                self.took(self.pending[:2])
            else:
                self.pending = None
            yield from ()

        def place(self) -> Steps[bool]:
            self.hand = None
            self.move.placed = (14, 1, 1)
            yield from ()
            return True

    class Tool(Notes):
        def waiting(self) -> bool:
            return True

        def take(self, meanwhile) -> None:
            log.append("도구")
            meanwhile()

        def give_back(self) -> None:
            pass

    class Play(pt.Play):
        def look(self) -> None:
            log.append("둘러보기")

        def candidates(self) -> list[tuple[int, int, int]]:
            return [(11, 0, 1)]

        def push_some(self, todo, tries, need=1):
            self.result.tries += 1
            self.left.append((11, 0, 1))
            self.g.engine.touch(self.g.turn, (11, 0), self.g.state)
            return [pt.Attempt(11, 0, 1, "out")]

        def look_after_push(self, keys) -> None:
            pass

    replies: dict[type, object] = {
        StartGame: GameStart(rules="normal@1", first="robot", t_ms=0),
        WaitUnlock: Unlocked(t_ms=0),
        ReadState: RobotState(
            tcp=None, holding=False, temp_c=[None] * 7, temp_warn_c=60.0, temp_rest_c=70.0
        ),
    }
    stub: Any = Stub(P, RULES, Reach.from_names([*PLACES, *GRABS]))
    stub.state = stub.leveled(stub.state)
    tool: Any = Tool(Space(held=None))
    play = Play(stub, tool, lambda steps: run(steps, lambda q: replies.get(type(q), Moved())))
    play.play(tries=1, blocks=1)
    assert log == ["둘러보기", "도구", "빼기 9", "빼기 14", "둘러보기", "빼기 9", "둘러보기"]
    assert play.result.tries == 1 and play.result.placed == ["11층 +0"]


def test_rehearsal_human_takes_the_block_that_has_no_place() -> None:
    """가짜 사람이 받지 않으면 가짜 손가락이 그 블록을 문 채라, 그 뒤로는 어떤 블록도 물리지 않는다 (12-22 리허설)."""
    args = argparse.Namespace(
        rehearse=[175.0, 169.0, 0.91],
        layer_mm=18.17,
        slips="",
        drags="",
        person="",
        misses=0,
        arm_off=(0.0, 0.0, 0.0),
        errors=None,
        seat=(0.0, 0.0),
    )
    silent = Space(answer=lambda q: None, bot=Space(answer=lambda q: None))
    answer, world, _ = pt.rehearsal(args, P, RULES, real=silent)
    answer(StartGame(rules=["normal@1"]))
    g = game()
    place = TowerPlace(center=(0.175, 0.169), yaw=math.radians(0.91), layers=13)
    there = TowerGeometry(replace(P, tower=place))

    def grip(layer: int) -> object:
        T = there.T_cell_slot(layer, 0)
        T[2, 3] = (layer - 0.5) * 18.17e-3
        tcp = grab_tool(P, there, layer, 1, 1, T, None)
        answer(Line(to=Pose.from_matrix(tcp)))
        return answer(Grip(action="close", width_mm=0.0))

    first = grip(11)
    assert isinstance(first, Gripped) and first.holding
    answer(
        Attach(
            name="블록", box=Box(pose=Pose.from_matrix(np.eye(4)), size_mm=[1, 1, 1]), mass_g=1.0
        )
    )
    g.hand = "블록"
    arm: Any = Notes(Space(held="블록"))
    play = pt.Play(g, arm, lambda steps: run(steps, answer))  # type: ignore[arg-type]
    play.run(play.hand_block())
    assert len(world.blocks) == 38
    second = grip(9)
    assert isinstance(second, Gripped) and second.holding


def test_block_seen_again_after_a_miss_keeps_the_counted_height() -> None:
    """못 문 뒤 다시 본 사진 한 장의 높이는 3 mm쯤 틀린다: 그 높이로 물면 위나 아래 블록에 손가락이 걸린다."""
    g = tp.ToolGame(P, RULES, Reach.from_names([*PLACES, *TOUR]))
    g.state = g.leveled(g.state)
    before = g.believed((11, 0))
    assert before is not None
    T = before.copy()
    T[:3, 3] += g.geom.axis(11) * 4e-3 + np.array([0.0, 0.0, 3e-3])
    seen = Seen(t_ms=1, blocks=[Block(pose=Pose.from_matrix(T))])
    replies: dict[type, object] = {Look: seen, SceneSet: Done()}
    found = run(g.look_again((11, 0), 1), lambda q: replies.get(type(q), Moved()))
    assert found is not None
    assert found[2, 3] == pytest.approx(before[2, 3], abs=1e-6)
    assert (found[:3, 3] - before[:3, 3]) @ g.geom.axis(11) * 1e3 == pytest.approx(4.0, abs=0.1)
    assert g.believed((11, 0)) == pytest.approx(found)


def test_photos_for_the_model_and_for_the_record_have_their_own_exposure(tmp_path: Path) -> None:
    """빼는 동안의 장은 탑 앞에서 고른 짧은 노출로 남긴다: 그 노출로 인식 모델이 보면 어두워 블록을 못 찾는다."""
    log: list[object] = []

    class Sight:
        def exposure(self, us: float, gain: float = 16.0) -> None:
            log.append(us)

        def shots(self, count: int, tag: str) -> None:
            log.append("장")

    def model(q: object) -> object:
        log.append(type(q).__name__)
        dark = log[-2] == pt.LOOK_EXPOSURES_US[1]
        block = Block(pose=Pose.from_matrix(np.eye(4)), confidence=0.9 if dark else 0.5)
        return Seen(t_ms=1, blocks=[block] * 3)

    tool = pt.ToolArm(None, None, Sight(), P, {}, tmp_path, lambda: False)  # type: ignore[arg-type]
    tool.near_us = 5000.0
    answer = pt.watched(model, tool)
    answer(Look(view=TOUR[0], what="whole"))
    answer(Look(view=TOUR[1], what="whole"))
    answer(Grip(action="close", width_mm=0.0))
    answer(Look(view=TOUR[0], what="whole"))
    near, (first, second) = 5000.0, pt.LOOK_EXPOSURES_US
    # 첫 보기는 두 노출로 보고, 블록이 더 잘 보인 노출(여기서는 둘째)을 그 뒤로 쓴다
    assert log == [first, "Look", second, "Look", "Look", near, "장", "Grip", "장", second, "Look"]
    tool.close()


def test_run_is_played_with_the_rules_it_asked_for() -> None:
    """12-23 리허설 k4: 노말 규칙(한 차례 다섯 번)으로 시작한다고 묻고는 목록의 첫 규칙(하드, 한 번)으로 두었다. 민 블록이 하나라도 안
    나오면 남은 후보가 없는 줄 알고 시도를 남긴 채 판을 끝냈다."""
    g = game()

    def answer(q):
        if isinstance(q, StartGame):
            return GameStart(rules="normal@1", first="robot", t_ms=0)
        assert isinstance(q, WaitUnlock)
        return Unlocked(t_ms=0)

    tool = argparse.Namespace(note=lambda _: None, desk=Desk())
    play = pt.Play(g, tool, lambda steps: run(steps, answer))  # type: ignore[arg-type]
    play.one = lambda name, do: None  # type: ignore[method-assign] (탑을 못 봤다: 판이 바로 끝난다)
    play.play(tries=5, blocks=2)
    assert g.engine.rules.label == "normal@1"
    for key in ((12, 0), (11, 0), (10, 0)):
        g.engine.touch(g.turn, key, g.state)
    assert (9, 0) in g.engine.candidates(g.turn, g.state)


@pytest.mark.parametrize(("bumped_mm", "tours"), [(0.0, 0), (6.0, 1)])
def test_tower_we_dragged_ourselves_is_not_toured_again(bumped_mm: float, tours: int) -> None:
    """12-23 리허설 m1: 미는 동안 위층이 5 mm 끌려간 것을 재어 두고도, 돌려준 뒤 "탑이 옮겨졌다"며 아홉 곳을 다시 둘러봤다. 끌고 간 만큼은
    빼고 본다. 그보다 더 옮겨졌으면(사람 손) 다 둘러본다."""
    g = game()
    toured: list[int] = []

    class Play(pt.Play):
        def look(self) -> None:
            toured.append(1)

    play = Play(g, Notes(), lambda steps: run(steps, lambda q: Done()))  # type: ignore[arg-type]
    play.seen_drift = g.top_drift()
    drag(g, 9, 0.0, 5.0)

    def recheck():
        yield from ()
        return (5.0 + bumped_mm, 0.1)

    g.recheck = recheck  # type: ignore[method-assign]
    play.look_after_push([(9, 0)])
    assert len(toured) == tours
