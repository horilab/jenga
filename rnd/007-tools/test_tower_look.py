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

import replay_look as rl  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_depth as td  # pyright: ignore[reportMissingImports]
import tower_look as tl  # pyright: ignore[reportMissingImports]
from test_tower_depth import X, Y, seen, slot  # pyright: ignore[reportMissingImports]
from test_tower_place import PLACES, RULES, P, records  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, run
from horilab_robot import Done, Moved, Named, PathTo, Posed, SceneSet, ToolPoses
from jenga_msgs import Block, Look, PlaceTower, Seen, TowerPlaced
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

    dropped: tuple[str, ...] = ()
    """탑에 맞춰 옮기지 못한 자세"""
    depth_off = np.zeros(3)
    """깊이로 본 탑이 인식으로 본 탑과 이만큼 다르다 [mm, 셀]: 팔이 믿는 자리에 서지 않았다"""

    def answer(self, q: Any) -> Any:
        self.log.append(q)
        if isinstance(q, Look):
            there = TowerGeometry(replace(P, tower=TOWER))
            blocks = [
                Block(pose=Pose.from_matrix(there.T_cell_slot(k, i)), confidence=0.6)
                for k in (12, 13)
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
    if heard is None:
        pytest.skip("둘러보기를 마치지 못한 판")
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
    """실물 왼쪽 눈 장은 탑이 하얗게 날아가 있다. 인식이 아무것도 못 봐도, 다른 자리를 다 본 뒤 깊이로 푼 자리로 이어 간다."""
    world = World()
    world.blind = True
    g = quick(world)
    look(g, world)
    assert len(world.views) == 9
    x, y = (v * 1e3 for v in g.p.tower.center)
    assert math.hypot(x - X, y - Y) < 1.0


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
