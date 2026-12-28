"""한두 곳에서 보고 이어 가기의 시험 (갈래 007): 실물 판의 사진·깊이 기록과, 실물 카메라 자리에서 그린 깊이로 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_look.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import replay_look as rl  # pyright: ignore[reportMissingImports]
import tower_depth as td  # pyright: ignore[reportMissingImports]
import tower_look as tl  # pyright: ignore[reportMissingImports]
from test_tower_depth import X, Y, seen, slot  # pyright: ignore[reportMissingImports]
from test_tower_place import PLACES, RULES, P, records  # pyright: ignore[reportMissingImports]
from test_tower_turn import fit, on_top, shot, side, tour  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, run
from horilab_robot import (
    Blocked,
    Done,
    Joints,
    Moved,
    Named,
    PathTo,
    Posed,
    SceneSet,
    ToolPoses,
    Unlocked,
    WaitUnlock,
)
from jenga_msgs import Block, Look, PlaceTower, Seen, SeenQuality, TowerPlaced
from jenga_skills import LookFailed, Reach
from jenga_tower import TowerGeometry
from jenga_tower.params import TowerPlace

TOUR = [f"jenga/보기/둘레/{k:02d}" for k in range(1, 9)]
GRABS = [
    f"jenga/{kind}/{layer:02d}/0/+{side}"
    for layer in (7, 9, 10, 11, 12)
    for kind, side in (("잡기", "/옆+"), ("잡기", "/옆-"), ("밀기", ""))
]
NAMES = [*PLACES, *TOUR, *GRABS, "jenga/보기/위/13", "jenga/대기"]
TOWER = TowerPlace(center=(X * 1e-3, Y * 1e-3), yaw=math.radians(0.12), layers=13)


class World:
    """탑 하나를 실물 카메라 자리(둘레/03, 04)에서 보는 로봇. 다른 보기 자세에서는 깊이가 없다."""

    def __init__(self, outs: dict[tuple[int, int], float] | None = None, **scene: Any) -> None:
        self.outs = outs or {}
        self.scene = scene
        self.blind = False
        """인식 모델이 아무것도 못 본다"""
        self.log: list[Any] = []
        self.checked: list[str] = []
        self.closed: set[str] = set()
        """길까지 보면 못 가는 자세"""

    turned = False
    """탑이 믿는 방향에서 90° 돌아 서 있고, 인식은 홀수 층의 블록 몇 개만 흐릿하게 본다 (12-28 실물)"""
    dropped: tuple[str, ...] = ()
    """탑에 맞춰 옮기지 못한 자세"""
    depth_off = np.zeros(3)
    """깊이로 본 탑이 인식으로 본 탑과 이만큼 다르다 [mm, 셀]: 팔이 믿는 자리에 서지 않았다"""

    def answer(self, q: Any) -> Any:
        self.log.append(q)
        if isinstance(q, Look):
            yaw = TOWER.yaw + (math.pi / 2 if self.turned else 0.0)
            there = TowerGeometry(replace(P, tower=replace(TOWER, yaw=yaw)))
            blocks = [
                Block(
                    pose=Pose.from_matrix(there.T_cell_slot(k, i)),
                    confidence=0.35 if self.turned else 0.6,
                )
                for k in ((11, 13) if self.turned else (12, 13))
                for i in (-1, 0, 1)
            ]
            return Seen(t_ms=1, blocks=[] if self.blind else blocks)
        if isinstance(q, PlaceTower):
            kept = [n for n in NAMES if n not in self.dropped]
            return TowerPlaced(kept=kept, dropped=list(self.dropped))
        if isinstance(q, ToolPoses):
            return Posed(tcp={})
        return Done() if isinstance(q, SceneSet) else Moved()

    def cloud(self, view: str, camera: Any) -> tuple[Any, Any] | None:
        n = view[-2:]
        if n not in ("03", "04"):
            return None
        points, eye = seen(n, self.outs, **self.scene)
        if self.turned:
            c = np.array([X, Y, 0.0])
            points, eye = ((v - c) @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + c for v in (points, eye))
        return points + self.depth_off, eye + self.depth_off

    def dry(self, name: str, *_: Any) -> str:
        self.checked.append(name)
        return "막힘" if name in self.closed else ""

    @property
    def views(self) -> list[str]:
        return [q.view[-2:] for q in self.log if isinstance(q, Look)]


def quick(world: World) -> Any:
    g: Any = tl.QuickGame(P, RULES, Reach.from_names(NAMES))
    g.state = g.leveled(g.state)
    g.cloud, g.dry_grab, g.dry_place = world.cloud, world.dry, world.dry
    g.said = []
    g.say = g.said.append
    return g


def look(g: Any, world: World) -> None:
    run(g.accept(run(g.look_around(), world.answer)), world.answer)


# ---- 실물 기록 ----


@pytest.mark.parametrize("path", records(), ids=lambda p: p.parent.name)
def test_two_real_views_are_enough(path: Path) -> None:
    """실물 판은 아홉 곳을 도는 데 125초를 썼다. 두 곳에서 그친 탑 자리가 아홉 곳을 다 본 것과 맞고, 멀쩡한 탑에서 나온 블록을 지어내지
    않는다."""
    heard = rl.replies(path)
    if heard is None or len(heard.seen) < 5:
        pytest.skip("아홉 곳을 다 둘러본 판이 아니다")
    folder = Path(__file__).resolve().parents[2] / "params"
    looked: list[str] = []
    cloud = rl.clouds(path.parent, heard)

    def counted(view: str, camera: Any) -> Any:
        looked.append(view[-2:])
        return cloud(view, camera)

    g, _ = rl.play_of(heard, folder, tl.QuickGame, cloud=counted)
    whole, _ = rl.play_of(heard, folder)
    assert looked == ["03", "04"] and g.outs == {}
    off = np.hypot(*(np.array(g.p.tower.center) - whole.p.tower.center)) * 1e3
    assert off < 3.0 and abs(math.degrees(g.p.tower.yaw - whole.p.tower.yaw)) < 2.0


# ---- 보기 ----


def test_first_look_is_two_places_and_later_looks_one() -> None:
    world = World()
    g = quick(world)
    look(g, world)
    assert world.views == ["03", "04"]
    assert g.p.tower.center == pytest.approx(TOWER.center, abs=1e-6)
    world.log.clear()
    g.hunting = False
    look(g, world)
    assert world.views == ["03"]
    assert not any(
        isinstance(q, PlaceTower) for q in world.log
    )  # 그대로면 자세를 다시 옮기지 않는다


def test_arm_that_stands_off_tours_the_tower_only_once() -> None:
    """팔이 14 mm 틀리게 선 리허설(12-23 L2)은 인식과 깊이가 볼 때마다 그만큼 달라, 블록을 놓을 때마다 아홉 곳을 다 돌았다 (97초). 둘 다
    앞에 같은 곳에서 본 것과 같으면 탑은 그대로다."""
    world = World()
    world.depth_off = np.array([-14.0, 0.0, 0.0])
    g = quick(world)
    look(g, world)
    assert len(world.views) == 9
    g.hunting = False
    for _ in range(2):
        world.log.clear()
        look(g, world)
        assert world.views == ["03"]
        assert not any(isinstance(q, PlaceTower) for q in world.log)
    # 깊이로 본 탑이 정말 옮겨졌으면 다시 다 본다
    world.depth_off = np.array([-8.0, 0.0, 0.0])
    world.log.clear()
    look(g, world)
    assert len(world.views) == 9


def test_view_that_cannot_follow_the_tower_is_used_as_it_was() -> None:
    """12-22 탑 자리에서는 가장 잘 보이는 둘레/03을 탑에 맞춰 옮길 수 없다. 옮기지 않은 자세로도 탑이 다 보인다."""
    world = World()
    world.dropped = (TOUR[2], "jenga/잡기/12/0/+/옆+")
    g = quick(world)
    look(g, world)
    assert TOUR[2] in g.reach.tour and (12, 0, 1, 1) not in g.reach.grab
    world.log.clear()
    g.hunting = False
    look(g, world)
    assert world.views == ["03"]


def test_model_that_sees_nothing_is_replaced_by_depth() -> None:
    """실물 왼쪽 눈 장은 탑이 하얗게 날아가 있다. 인식이 아무것도 못 봐도, 깊이로 푼 자리가 두 곳에서 서로 맞으면 그것으로 이어 간다. 12-23 실물
    run1은 여덟 곳의 깊이가 다 풀렸는데도 끝까지 돌아 2분을 썼다 (먼저 본 두 곳의 가운데가 여덟 곳의 것과 3 mm 안이었다)."""
    world = World()
    world.blind = True
    g = quick(world)
    look(g, world)
    assert world.views == ["03", "04"] and not g.lost
    x, y = (v * 1e3 for v in g.p.tower.center)
    assert math.hypot(x - X, y - Y) < 1.0
    # 다시 볼 때는 앞에 같은 곳에서 본 것과 같으면 한 곳이다
    g.hunting = False
    world.log.clear()
    look(g, world)
    assert world.views == ["03"] and not g.lost
    assert not any(isinstance(q, PlaceTower) for q in world.log)


def test_dim_blocks_tell_which_way_the_layers_lie() -> None:
    """탑은 90°마다 같은 꼴이라 깊이만으로는 층의 방향을 모른다. 12-28 실물은 90° 돌아 선 탑을 믿던 방향으로 두어, 나와 있던 두 블록을 "떨어진
    블록"으로 치고 하나도 못 물었다. 자리를 풀기에는 모자란 블록 열여덟 개의 길이 방향은 모두 한쪽을 가리켰다."""
    world = World({(11, 0): 38.0, (10, 0): 34.0})
    world.turned = True
    g = quick(world)
    look(g, world)
    assert world.views == ["03", "04"] and not g.lost
    assert math.degrees(g.p.tower.yaw) == pytest.approx(90.12, abs=0.5)
    assert g.ready_blocks() == [(11, 0, 1), (10, 0, 1)]
    assert g.state.off_tower == []


def test_real_blocks_of_the_turned_tower() -> None:
    """12-28 실물의 두 보기에서 인식이 낸 블록 (x, y, z [mm], 방향 [°], 믿음)."""
    read = [
        (123.0, 188.3, 227.4, -90.0, 0.27),
        (146.0, 188.4, 227.2, -89.9, 0.30),
        (170.9, 187.5, 226.7, -89.6, 0.10),
        (148.6, 211.4, 207.7, -1.7, 0.07),
        (123.7, 188.7, 187.3, 87.6, 0.38),
        (173.2, 188.8, 149.2, 89.4, 0.48),
        (124.0, 189.1, 146.0, 90.0, 0.35),
        (140.0, 126.6, 119.1, 83.8, 0.52),
        (200.5, 188.9, 173.3, -143.4, 0.57),
        (172.7, 187.1, 184.2, -93.8, 0.36),
    ]
    blocks = []
    for x, y, z, yaw, sure in read:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        T = np.array([[c, -s, 0, x / 1e3], [s, c, 0, y / 1e3], [0, 0, 1, z / 1e3], [0, 0, 0, 1.0]])
        blocks.append(Block(pose=Pose.from_matrix(T), confidence=sure))
    place = TowerPlace(center=(0.1468, 0.1872), yaw=math.radians(-1.1), layers=13)
    assert tl.layer_way(blocks, place) < -2.0
    assert tl.layer_way(blocks, replace(place, yaw=math.radians(88.9))) > 2.0


def quality(washed: float) -> Any:
    return SeenQuality(pixels=9000, depth_read=0.9, washed=washed)


def seen_by_light(answers: dict[float, tuple[float, float]], look_us: float | None = None) -> Any:
    """노출마다 (블록의 믿음, 하얗게 날아간 몫)을 답하는 인식과, 그것으로 보는 팔."""
    tool: Any = pt.ToolArm.__new__(pt.ToolArm)
    tool.now, tool.look_us, tool.asked = 0.0, look_us, []
    tool.note = lambda text: None

    def expose(us: float) -> None:
        tool.now = us

    def look() -> Seen:
        tool.asked.append(tool.now)
        sure, washed = answers[tool.now]
        block = Block(pose=Pose(xyz_mm=[0, 0, 0], quat_xyzw=[0, 0, 0, 1]), confidence=sure)
        return Seen(t_ms=1, blocks=[block] * 3, quality=quality(washed))

    tool.expose, tool.look = expose, look
    return tool


def test_washed_picture_is_not_chosen_even_if_it_is_surer() -> None:
    """12-28 실물: 46 ms는 57 %가 날아간 채 믿음 1.7, 20 ms는 6 %에 1.5였다."""
    tool = seen_by_light({45848.0: (0.57, 0.57), 20000.0: (0.5, 0.06)})
    tool.best_look(tool.look)
    assert tool.look_us == 20000.0


def test_view_that_is_washed_is_looked_at_again_with_less_light() -> None:
    lights = {20000.0: (0.4, 0.5), 10000.0: (0.6, 0.1), 5000.0: (0.4, 0.0)}
    tool = seen_by_light(lights, look_us=20000.0)
    seen = tool.look_well(tool.look)
    assert seen.quality.washed == 0.1 and tool.look_us == 10000.0
    tool.asked.clear()
    tool.look_well(tool.look)
    assert tool.asked == [10000.0]


def test_depths_that_do_not_agree_are_not_enough() -> None:
    """두 곳의 깊이가 서로 다르면 더 본다."""
    world = World()
    world.blind = True
    g = quick(world)
    cloud = world.cloud

    def apart(view: str, camera: Any) -> Any:
        found = cloud(view, camera)
        if found is None or not view.endswith("04"):
            return found
        return found[0] + np.array([9.0, 0.0, 0.0]), found[1] + np.array([9.0, 0.0, 0.0])

    g.cloud = apart
    look(g, world)
    assert len(world.views) == 9


def test_broken_camera_moves_on_to_the_next_place() -> None:
    world = World()
    g = quick(world)
    tries: list[str] = []

    def answer(q: Any) -> Any:
        if isinstance(q, Look):
            tries.append(q.view[-2:])
            if q.view.endswith("03"):
                raise LookFailed("장이 오지 않았다")
        return world.answer(q)

    g.hunting = False
    run(g.look_around(), answer)
    assert tries == ["03", "04"]


# ---- 사람이 밀어 둔 블록 ----


def test_block_pushed_out_by_hand_is_ready_to_pull() -> None:
    world = World({(11, 0): 38.0, (10, 0): 34.0, (12, 1): 12.0})
    g = quick(world)
    look(g, world)
    assert g.ready_blocks() == [(11, 0, 1), (10, 0, 1)]
    T = g.believed((11, 0))
    moved = (T[:3, 3] - g.geom.slot_center(11, 0)) @ g.geom.axis(11) * 1e3
    assert moved == pytest.approx(38.0, abs=1.5)
    assert T[2, 3] * 1e3 == pytest.approx(10.5 * td.LAYER_MM, abs=0.1)


def test_block_the_robot_cannot_take_is_told_and_left() -> None:
    world = World({(8, 0): -38.0, (11, 0): 20.0})
    g = quick(world)
    look(g, world)
    assert g.ready_blocks() == []
    told = " / ".join(g.said)
    assert "8층 +0" in told and "자세가 없다" in told and "나와야 문다" in told


def test_model_reading_the_same_block_as_fallen_is_not_an_obstacle() -> None:
    """나온 블록을 인식이 "떨어진 블록"으로 내면, 그대로 두면 물러 가는 길을 막는다."""
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    T = g.geom.T_cell_slot(11, 0, 36e-3)
    g.state = g.state.model_copy(update={"off_tower": [Block(pose=Pose.from_matrix(T))]})
    run(g.put_outs(), world.answer)
    assert g.state.off_tower == []


# ---- 위에 놓은 블록 ----


def test_laid_block_that_fell_is_not_counted_on_top() -> None:
    """놓은 뒤 떨어진 블록을 위에 있는 것으로 세어, 셋째가 떨어져도 넷을 올렸다고 답했다 (12-23 실물처럼 틀리는 리허설 e0 ~ e5)."""
    world = World(above=[(14, 1, 11.0)])
    g = quick(world)
    look(g, world)
    stands, fell = (Pose.from_matrix(slot(14, i, 11.0)) for i in (1, -1))
    g.state = g.state.model_copy(update={"top": [Block(pose=stands), Block(pose=fell)]})
    g.hunting = False
    look(g, world)
    assert len(g.state.top) == 1 and g.state.top[0].pose.xyz_mm == pytest.approx(
        stands.xyz_mm, abs=6.0
    )
    assert [p.xyz_mm for p in g.fell] == [fell.xyz_mm]
    assert any("떨어졌다" in text for text in g.said)
    look(g, world)
    assert g.fell == [] and len(g.state.top) == 1


# ---- 사람이 둔 수 ----

SIDES = [(f"옆/{deg:.0f}", [deg, 0.0, 0.0, 0.0, 0.0, 0.0]) for deg in (135.0, 315.0, 225.0)]


class Table(World):
    """사람과 번갈아 두는 탑: 둘레와 옆에서 본다."""

    def __init__(self, gone: Any = (), tops: Any = (), outs: Any = None) -> None:
        super().__init__(outs)
        self.gone, self.tops = set(gone), list(tops)
        self.shut: set[str] = set()
        """못 가는 옆 자리"""
        self.hidden: set[str] = set()
        """가서 봐도 탑 자리가 안 풀리는 옆 자리"""
        self.fallen = False
        """탑이 무너져 아무것도 안 보인다"""

    def answer(self, q: Any) -> Any:
        if isinstance(q, PathTo) and isinstance(q.to, Joints):
            assert [m.mm for m in q.margins] == [tl.SIDE_ROOM_MM]  # 옆에서는 탑 곁을 지난다
            if f"옆/{q.to.q_deg[0]:.0f}" in self.shut:
                raise Blocked(q, "막혔다")
        if isinstance(q, Look) and self.fallen:
            self.log.append(q)
            return Seen(t_ms=1, blocks=[])
        return super().answer(q)

    def cloud(self, view: str, camera: Any) -> tuple[Any, Any] | None:
        n = view.rsplit("/", 1)[-1]
        if self.fallen or n not in ("03", "04", "135", "315", "225"):
            return None
        T = tour(n) if len(n) == 2 else side(float(n))
        points, eye = shot(T, self.gone, self.outs, self.tops)
        return (points[:50] if view in self.hidden else points), eye

    @property
    def side_looks(self) -> list[str]:
        return [q.view for q in self.log if isinstance(q, Look) and q.view.startswith("옆/")]


def facing(world: Table) -> Any:
    """탑을 한 번 보고 사람에게 차례를 넘긴 게임."""
    g = quick(world)
    look(g, world)
    assert g.hunting  # 로봇이 나와 있던 블록을 막 놓고 넘긴 때도 그렇다
    g.give_turn()
    world.log.clear()
    return g


@pytest.mark.parametrize("key", [(1, 1), (4, 0), (7, -1), (9, 1), (12, -1)])
def test_person_took_one_and_put_it_on_top(key: tuple[int, int]) -> None:
    world = Table()
    g = facing(world)
    T = on_top(1, 6.0, -18.0, 5.0)[0]
    world.gone, world.tops = {key}, [T]
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.clear and seen.gone == [key]
    assert len(world.views) - len(world.side_looks) == 1 and len(world.side_looks) <= 2
    (top,) = g.state.top
    xy = np.array(top.pose.xyz_mm[:2]) - T[:2, 3] * 1e3
    assert math.hypot(*xy) < 4.0 and top.pose.xyz_mm[2] == pytest.approx(13.5 * td.LAYER_MM, abs=1)
    turn = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    got = top.pose.to_matrix()
    off = math.degrees(math.atan2(got[1, 0], got[0, 0])) - turn
    assert abs((off + 90.0) % 180.0 - 90.0) < 3.0
    assert key in g.state.slot_keys()  # 뺀 자리는 곁이 본 뒤에 뺀다
    run(g.take_in(seen.gone), world.answer)
    assert g.state.slot_keys() == set(g.geom.slots()) - {key}


def test_second_turn_adds_to_what_is_known() -> None:
    """앞에 빠진 자리와 앞에 놓은 블록은 다시 세지 않는다."""
    world = Table()
    g = facing(world)
    first = on_top(1, 4.0, 26.0, 0.0)[0]
    world.gone, world.tops = {(11, 0)}, [first]
    run(g.take_in(run(g.their_move(SIDES), world.answer).gone), world.answer)
    g.give_turn()
    world.gone, world.tops = {(11, 0), (11, 1)}, [first, on_top(1, -6.0, -24.0, -4.0)[0]]
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.clear and seen.gone == [(11, 1)] and len(g.state.top) == 2


def test_nothing_done_reads_as_the_same() -> None:
    world = Table(gone={(10, 0)}, tops=[on_top(1, 4.0, 1.0, 0.0)[0]])
    g = facing(world)
    g.state = g.state.model_copy(
        update={
            "slots": [b for b in g.state.slots if b.slot.key() != (10, 0)],
            "top": [Block(pose=Pose.from_matrix(world.tops[0]))],
        }
    )
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.same and seen.unread == [] and world.side_looks == [n for n, _ in SIDES]


def test_side_that_cannot_be_reached_is_left_out() -> None:
    world = Table()
    g = facing(world)
    world.shut = {"옆/135"}
    world.gone, world.tops = {(5, 1)}, [on_top(1, 0.0, 0.0, 0.0)[0]]
    assert run(g.their_move(SIDES), world.answer).gone == [(5, 1)]
    assert "옆/135" not in world.side_looks


def test_taken_block_is_told_even_when_the_new_one_is_not_seen() -> None:
    """위에 놓은 것이 안 보이면 또렷하지 않다: 뺀 자리만 안다."""
    world = Table()
    g = facing(world)
    world.gone = {(8, 0)}
    seen = run(g.their_move(SIDES), world.answer)
    assert not seen.clear and seen.gone == [(8, 0)] and seen.laid == []


def test_tall_tower_is_looked_at_from_aside_first() -> None:
    """새 층이 두 층 넘게 쌓이면 바로 위에서 보는 곳(04, 05)에서는 탑 자리가 안 풀리고, 비스듬히 보는 곳(03, 06, 02)에서는 풀린다."""
    g = facing(Table())
    assert [v[-2:] for v in g.views()][:3] == ["03", "06", "02"]


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_lump_over_the_tower_is_one_laid_block_higher(level: int) -> None:
    """사람이 두고 난 뒤의 덩어리는 눕혀 얹은 블록 하나만큼만 높다: 두 층을 더 높였더니 늘 보던 자리가 막혀 네 곳을 더 돌았다 (12-23 리허설 q1)."""
    world = Table()
    g = facing(world)
    tops = [on_top(k, 0.0, 0.0, 90.0 * (k % 2))[0] for k in range(1, level + 1)]
    g.state = g.state.model_copy(
        update={"top": [Block(pose=Pose.from_matrix(T)) for T in tops]},
    )
    assert g.levels() == level

    def answer(q: Any) -> Any:
        return Unlocked(t_ms=1) if isinstance(q, WaitUnlock) else world.answer(q)

    run(g.human_turn(), answer)
    (box,) = [q for q in world.log if isinstance(q, SceneSet)][-1].boxes.values()
    high = box.pose.xyz_mm[2] + box.size_mm[2] / 2
    assert 3.0 <= high - (13 + level + 1) * td.LAYER_MM <= 10.0


def test_tower_seen_from_above_is_not_lost_when_no_side_shows_it(monkeypatch: Any) -> None:
    """옆에서 한 곳도 못 읽었어도 위에서 깊이로 탑이 풀렸으면 탑은 서 있다: 무너졌다고 판을 마쳤다 (12-24 리허설 e1)."""
    world = Table()
    g = facing(world)
    world.gone, world.tops = {(11, -1)}, [on_top(1, 29.0, -6.0, 0.0)[0]]
    world.hidden = {name for name, _ in SIDES}
    monkeypatch.setattr(tl.tt, "ends", lambda *a: [])  # 위에서는 끝면이 가파르게 보여 못 읽는다
    seen = run(g.their_move(SIDES), world.answer)
    assert not seen.lost and not seen.clear and len(seen.laid) == 1
    assert world.side_looks == [name for name, _ in SIDES]


def test_taken_block_is_the_only_slot_that_cannot_be_read(monkeypatch: Any) -> None:
    """새 블록이 놓였는데 빈자리가 안 보이고, 세 쪽에서 봐도 모르는 자리가 하나뿐이면 거기서 뺀 것이다."""
    world = Table()
    g = facing(world)
    world.gone, world.tops = {(12, -1)}, [on_top(1, 4.0, 26.0, 0.0)[0]]
    seen_ends = g.ends_in
    monkeypatch.setattr(
        g, "ends_in", lambda *a: [e for e in seen_ends(*a) if (e.layer, e.index) != (12, -1)]
    )
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.clear and seen.gone == [(12, -1)] and seen.unread == []
    assert world.side_looks == [name for name, _ in SIDES]


def test_more_places_are_tried_only_while_no_side_was_read() -> None:
    """세 쪽 다음의 자리들 (같은 쪽의 다른 높이와 거리)은 아직 어느 옆에서도 못 읽었을 때만 간다."""
    more = [*SIDES, *SIDES]
    world = Table()  # 바뀐 것이 없다
    g = facing(world)
    assert run(g.their_move(more), world.answer).same
    assert world.side_looks == [name for name, _ in SIDES]
    world = Table()
    g = facing(world)
    world.shut = {name for name, _ in SIDES[:2]}
    world.hidden = {SIDES[2][0]}
    assert not run(g.their_move(more), world.answer).lost
    assert world.side_looks == [SIDES[2][0]] * 2


def test_fallen_tower_ends_the_look_after_three_places() -> None:
    world = Table()
    g = facing(world)
    world.fallen = True
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.lost and len(world.views) == tl.LOST_LOOKS


@pytest.mark.parametrize("stands", [2, 6, 9, 11, 12])
def test_tower_that_lost_its_upper_layers_reads_as_fallen(stands: int) -> None:
    """위가 무너져도 인식은 남은 아래층으로 탑 자리를 낸다. 깊이로는 어디서도 탑이 안 풀리는데 바뀐 것이 없다고 읽고 차례를 다시 넘겼다 (12-23
    리허설 u3)."""
    world = Table()
    g = facing(world)
    world.gone = {(k, i) for k in range(stands + 1, 14) for i in (-1, 0, 1)}
    seen = run(g.their_move(SIDES), world.answer)
    assert seen.lost and not seen.clear
    assert len(world.views) - len(world.side_looks) == tl.LOST_LOOKS


def places(world: Table) -> list[str]:
    """간 보기 자세들."""
    goals = [q.to for q in world.log if isinstance(q, PathTo)]
    return [to.name[-2:] for to in goals if isinstance(to, Named)]


def test_tower_that_cannot_be_read_from_near_is_looked_at_from_afar() -> None:
    """놓기 앞에서 하나도 안 읽히면 앞에 깊이로 풀리던 자리에서 본다: 서 있으면 한 곳이면 되고, 위가 무너졌으면 어디서도 안 풀린다. 전에는 무너진 탑
    위 96 mm에서 블록을 놓았다 (12-24 리허설 l3)."""
    world = Table()
    g = facing(world)
    assert run(g.standing(), world.answer) is True
    assert places(world) == ["03"] and not g.lost
    world.gone = {(k, i) for k in range(11, 14) for i in (-1, 0, 1)}
    world.log.clear()
    assert run(g.standing(), world.answer) is False
    assert places(world) == ["03", "04"] and g.lost


def test_tower_is_not_called_fallen_when_it_could_not_be_looked_at() -> None:
    """깊이 장을 못 얻었거나 갈 길이 없으면 무너졌는지 모른다: 서 있다고 본다."""
    world = Table()
    g = facing(world)
    g.cloud = lambda view, camera: None
    assert run(g.standing(), world.answer) is True and not g.lost

    def shut(q: Any) -> Any:
        raise Blocked(q, "벽")

    assert run(g.standing(), shut) is True and not g.lost


def test_look_ends_after_three_places_when_the_depth_no_longer_shows_the_tower() -> None:
    """앞에 깊이로 풀리던 탑이 세 곳에서 안 풀리면 여덟 곳을 다 돌지 않는다."""
    world = Table()
    g = quick(world)
    look(g, world)
    world.gone = {(k, i) for k in range(9, 14) for i in (-1, 0, 1)}
    world.log.clear()
    look(g, world)
    assert len(world.views) == tl.LOST_LOOKS and not g.clouds


@pytest.mark.parametrize("deg", [135.0, 315.0, 225.0])
def test_nothing_sticks_out_when_seen_from_the_side(deg: float) -> None:
    points, eye = shot(side(deg), {(3, 1), (8, 0), (11, -1)}, tops=[on_top(1, 14.0, 20.0, 4.0)[0]])
    assert td.sticking_out(points, fit(points, eye, above=1), 13) == []


def test_removing_the_last_support_is_unsafe() -> None:
    """한쪽 블록만 남은 층에서 가운데를 빼면 탑이 넘어간다."""
    g = quick(World())
    whole = g.stands_without((7, 0))
    assert whole == pytest.approx(37.5, abs=1.0)
    side_gone = g.state.model_copy(
        update={"slots": [b for b in g.state.slots if b.slot.key() != (7, -1)]}
    )
    g.state = side_gone
    assert g.stands_without((7, 0)) < 0.0  # 끝 블록 하나로는 못 받친다
    assert g.stands_without((7, 1)) == pytest.approx(12.5, abs=1.0)  # 가운데 하나로는 받친다
    assert g.stands_without((9, 0)) > tl.stands_without(side_gone, g.p, (7, 0))


def leaning(g: Any, missing: set[tuple[int, int]], out_mm: float) -> Any:
    """missing이 빠지고, 위에 놓인 블록 셋이 홀수 층의 -1 자리 쪽으로 out_mm 치우친 탑."""
    whole = {b.slot.key(): b.pose.to_matrix() for b in g.state.slots}
    aside = whole[(13, -1)][:3, 3] - whole[(13, 0)][:3, 3]
    tops = []
    for index in (-1, 0, 1):
        T = whole[(12, index)].copy()
        T[:3, 3] += aside / np.linalg.norm(aside) * out_mm * 1e-3
        T[2, 3] += 2 * td.LAYER_MM * 1e-3
        tops.append(Block(pose=Pose.from_matrix(T)))
    slots = [b for b in g.state.slots if b.slot.key() not in missing]
    return g.state.model_copy(update={"slots": slots, "top": tops})


def test_a_weak_layer_above_does_not_forbid_the_blocks_below_it() -> None:
    """12-23 리허설 r2: 사람이 9층 옆 블록을 뺐고 위에 놓인 블록이 그쪽으로 치우쳤다. 9층 아래의 블록은 빼도 9층이 그대로인데, 모두 위험하다고
    하고 판을 그만뒀다."""
    g = quick(World())
    g.state = leaning(g, {(9, -1), (11, 0), (12, 0)}, 35.0)
    assert g.stands_without((10, 0)) < 8.0
    assert min(g.stands_without((8, 0)), g.stands_without((7, 0))) > 20.0


def test_push_high_above_a_weak_layer_tips_the_tower_first() -> None:
    g = quick(World())
    assert min(g.steadiness((k, 0)) for k in range(4, 13)) > tl.STEADY
    g.state = leaning(g, {(4, -1)}, 35.0)
    assert g.steadiness((5, 0)) > g.steadiness((7, 0)) > g.steadiness((9, 0))
    assert g.steadiness((9, 0)) < tl.STEADY
    assert (
        g.steadiness((8, 0)) > tl.STEADY
    )  # 약한 층의 블록과 나란히 미는 것은 그 층을 넘어뜨리지 않는다


def test_block_goes_to_the_side_that_keeps_the_tower_up() -> None:
    """한쪽이 빠진 층 위에서는 놓는 쪽에 따라 탑이 넘어갈 수 있다."""
    g = quick(World())
    g.state = leaning(g, {(9, -1), (11, 0), (12, 0)}, 25.0)
    at = g.believed((13, 0))[:2, 3]
    aside = g.believed((13, -1))[:2, 3] - at
    now = tl.stands_with(g.state, g.p, at)
    assert tl.stands_with(g.state, g.p, at + aside) < now - 0.5
    assert tl.stands_with(g.state, g.p, at - aside) > now + 0.5


# ---- 쓸 자세만 길까지 ----


def test_only_the_poses_to_be_used_are_checked() -> None:
    """실물 판은 자세 100여 개를 다 길까지 보느라 팔이 선 채 46 ~ 83초를 썼다."""
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    assert world.checked == []
    assert g.secure(11, 0, 1)
    assert len(world.checked) == 2  # 물 자세 하나, 놓을 자세 하나
    assert g.secure(11, 0, 1) and len(world.checked) == 2


def test_pose_that_cannot_be_reached_is_replaced_before_the_block_is_in_the_hand() -> None:
    """놓을 자세가 막힌 것을 블록을 든 뒤에 알면 놓을 곳이 없다."""
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    T = g.believed((11, 0))
    first = next(iter(g.place_options(g.expected_held(11, 0, 1, 1, T), 1)))
    name = tl.place_start(first[0].layer, first[0].index, first[0].sign, first[1])
    world.closed = {name, "jenga/잡기/11/0/+/옆+"}
    assert g.secure(11, 0, 1)
    assert (1, 1) not in g.ways(11, 0) and (1, -1) in g.ways(11, 0)
    world.closed = {"jenga/잡기/11/0/+/옆-"}
    g.secured.clear()
    assert not g.secure(11, 0, 1)


def gripping(g: Any, eta: int, camera_in: bool) -> Pose:
    """11층 가운데를 + 쪽에서 물려고 서는 도구 끝점: 카메라(도구 y의 + 쪽)가 탑 쪽에 오거나 바깥쪽에 온다."""
    out = g.geom.axis(11)
    z = np.cross([0.0, 0.0, 1.0], out) * eta
    y = -out if camera_in else out
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = g.geom.slot_center(11, 0)
    return Pose.from_matrix(T)


BITE = {eta: f"jenga/잡기/11/0/+/옆{'+' if eta > 0 else '-'}" for eta in (1, -1)}


def test_block_is_gripped_with_the_camera_on_the_tower_side() -> None:
    """12-24 리허설 e2: 카메라가 탑 바깥쪽에 온 채로 물어 옆면도 위층도 안 보였고, 끌려온 위층을 모른 채 빼서 탑이 무너졌다."""
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    g.tcps = {BITE[1]: gripping(g, 1, False), BITE[-1]: gripping(g, -1, True)}
    assert not g.sees_tower(11, 0, 1, 1) and g.sees_tower(11, 0, 1, -1)
    assert g.secure(11, 0, 1)
    assert world.checked[0] == BITE[-1] and BITE[1] not in world.checked


def test_other_arm_shape_brings_its_own_tool_pose() -> None:
    """막힌 팔 꼴을 다른 것으로 바꾸면 손의 방향도 바뀔 수 있다: 물기와 놓기를 그 방향으로 셈해 해 본다."""
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    shapes = [gripping(g, -1, False), gripping(g, -1, True)]
    g.tcps = {BITE[1]: gripping(g, 1, False), BITE[-1]: shapes[0]}
    g.forms = lambda name: iter(shapes if name == BITE[-1] else [g.tcps.get(name)])
    rolls: list[float] = []

    def dry_grab(name: str, steps: Any) -> str:
        at = steps[0].to.to_matrix()
        rolls.append(float(at[:3, 1] @ g.geom.axis(11)))
        return "막힘" if name == BITE[1] or len(rolls) < 3 else ""

    g.dry_grab = dry_grab
    assert g.secure(11, 0, 1)
    assert g.tcps[BITE[-1]] is shapes[1] and g.sees_tower(11, 0, 1, -1)
    assert rolls[-2] > 0.9 and rolls[-1] < -0.9  # 걸음마다 그 꼴의 방향이다


def test_poses_moved_to_the_tower_again_are_checked_again() -> None:
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    assert g.secure(11, 0, 1)
    run(g.fit_poses(g.p.tower), world.answer)
    before = len(world.checked)
    assert g.secure(11, 0, 1) and len(world.checked) == before + 2


def test_block_pushed_by_hand_is_checked_as_far_as_it_is_out() -> None:
    """12-23 리허설 e1: 24 mm 나온 블록을 도구로 민 것처럼 38 mm로 보고 된다고 했다. 실제로는 그리퍼가 아래층에 걸려 두 번 헛손질했다."""
    world = World({(11, 0): 24.0, (10, 0): 38.0})
    g = quick(world)
    look(g, world)
    outs: list[float] = []

    def dry_grab(name: str, steps: Any) -> str:
        bite = steps[1].to.to_matrix()[:3, 3]
        face = g.geom.slot_center(11, 0) + g.geom.axis(11) * P.block.length / 2
        outs.append(round(float((bite - face) @ g.geom.axis(11)) * 1e3))
        return "걸린다" if outs[-1] < 20 else ""

    g.dry_grab = dry_grab
    ways = g.ways(11, 0)
    assert not g.secure(11, 0, 1, pushed=False)
    assert all(out < 20 for out in outs)
    # 지금 길이로 안 되는 것이지 자세가 못 쓰는 것이 아니다: 도구로 더 밀어 내면 된다
    assert g.ways(11, 0) == ways and g.secure(11, 0, 1)
    assert outs[-1] == pytest.approx(29.0, abs=1.5)  # 38 mm 나온 블록의 끝에서 9 mm


# ---- 다시 보기 ----


def test_recheck_is_one_depth_picture() -> None:
    world = World()
    g = quick(world)
    look(g, world)
    world.log.clear()
    world.outs = {(9, 0): 36.0}
    shift = run(g.recheck(), world.answer)
    assert shift is not None and shift[0] < 0.6 and shift[1] < 0.5
    goes = [q.to.name for q in world.log if isinstance(q, PathTo) and isinstance(q.to, Named)]
    assert goes == [TOUR[2]] and world.views == []


def test_missed_block_is_measured_again_by_depth() -> None:
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    world.outs = {(11, 0): 31.0}  # 손가락에 밀려 들어갔다
    T = run(g.look_again((11, 0), 1), world.answer)
    assert T is not None
    moved = (T[:3, 3] - g.geom.slot_center(11, 0)) @ g.geom.axis(11) * 1e3
    assert moved == pytest.approx(31.0, abs=1.5)


def test_arm_goes_from_the_top_straight_to_the_next_look() -> None:
    """놓은 뒤 대기 자세에 들렀다 가면 블록마다 10초를 더 쓴다."""
    world = World()
    assert run(quick(world).end_turn(), world.answer) is True
    assert world.log == []
