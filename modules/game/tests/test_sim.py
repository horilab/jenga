"""시뮬레이션 길 (jenga_game.sim): 닿음이 드는 물음만 블록 세상으로 답하고 나머지는 버스 쪽으로 보낸다. 버스 쪽은 가짜 로봇
(움직임만, 세상 없음)으로 바꿔 끼워, 처음 쌓기 흐름이 이 길로 끝까지 도는지와 참값 인식의 치우침·흩어짐을 본다. 실제
시뮬레이션 컨트롤러와 로봇 모듈로 도는 것은 걸음 3의 시뮬레이션 판이 본다."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Ask, Pose, run
from horilab_policy import load_spec
from horilab_robot import Grip, Guarded, GuardedLine, Line
from horilab_robot.fake import FakeRobot
from jenga_game import BUILT, REFILL, build_tower
from jenga_game.fake import PICK_AREA_FULL, FakeHuman, FakePolicies
from jenga_game.sim import SimRobot
from jenga_msgs import JudgeRequest, Look
from jenga_skills.fake import FakePerception, Fakes, fake_table
from jenga_tower import TowerGeometry, load_params, place_target
from jenga_tower.params import SimValues

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
FIVE = replace(P, tower=replace(P.tower, layers=5))
QUIET = replace(
    FIVE.sim, far_bias=0.0, far_sigma=0.0, far_yaw_sigma=0.0, near_sigma=0.0, near_yaw_sigma=0.0
)
JUDGE = load_spec(ROOT / "params" / "policies" / "judge-0.toml")


class Motion:
    """버스 쪽 자리: 가짜 로봇이 움직이기만 한다 (블록 세상을 모른다)."""

    def __init__(self) -> None:
        _, poses = fake_table(FIVE)
        self.robot = FakeRobot(poses=poses)

    def answer(self, q: Ask) -> object:
        return self.robot.answer(q)

    def tcp(self) -> Pose | None:
        T = self.robot.tcp
        return None if T is None else Pose.from_matrix(T)


def sim_set(
    values: SimValues = QUIET, prefill: int = PICK_AREA_FULL
) -> tuple[SimRobot, Motion, Fakes]:
    fakes = Fakes(FIVE)  # 블록 세상과 가짜 사람이 쓰는 자리 (그 가짜 로봇은 쓰지 않는다)
    fakes.world.fill_pick_area(prefill)
    human = FakeHuman(fakes, supply=15 - prefill)
    motion = Motion()
    perception = FakePerception(
        fakes.world, clock=lambda: motion.robot.time_s, noise=values, seed=3
    )
    sim = SimRobot(
        motion, fakes.world, human=human, perception=perception, clock=motion.robot.now_ms
    )
    return sim, motion, fakes


def test_fifteen_blocks_are_stacked_through_the_sim_path() -> None:
    sim, motion, fakes = sim_set()
    policies = FakePolicies([JUDGE], 0)

    def answer(q: Ask) -> object:
        return policies.answer(q) if isinstance(q, JudgeRequest) else sim.answer(q)

    report = run(build_tower(FIVE), answer)
    geom = TowerGeometry(FIVE)
    slots = fakes.world.tower_slots()
    assert set(slots) == set(geom.slots()) and report.placed == 15
    for (layer, index), i in slots.items():
        target = place_target(geom, FIVE, layer, index)[:3, 3]
        assert fakes.world.blocks[i][:3, 3] == pytest.approx(target, abs=1e-6)
    assert sim.locks == [REFILL, REFILL, BUILT]
    sent = motion.robot.log
    # 닿음이 드는 물음은 버스 쪽에 가지 않는다: 지킴이 직선은 직선으로, 잡기·풀기는 폭 옮기기로
    assert not any(isinstance(q, GuardedLine) for q in sent)
    assert {q.action for q in sent if isinstance(q, Grip)} == {"move"}


def test_a_guarded_line_stops_where_the_held_block_touches() -> None:
    """든 블록이 내려가다 닿는 곳까지만 직선을 보낸다: 닿았다고 답하고 끝점은 닿은 곳이다."""
    sim, motion, fakes = sim_set()
    world = fakes.world
    (i,) = world.pick_area()[:1]
    T = world.blocks[i]
    above = T.copy()
    above[2, 3] += 0.030
    world.held, world._tool_block = i, np.eye(4)  # 블록 가운데를 끝점으로 30 mm 들었다
    world.blocks[i] = above.copy()
    motion.robot.tcp = above.copy()
    down = above.copy()
    down[2, 3] -= 0.050
    got = sim.answer(
        GuardedLine(to=Pose.from_matrix(down), speed_mm_s=3.0, load_change_percent=10.0)
    )
    assert isinstance(got, Guarded)
    line = motion.robot.log[-1]
    assert isinstance(line, Line) and line.speed_mm_s == 3.0
    assert got.tripped and got.tcp.xyz_mm[2] == pytest.approx(above[2, 3] * 1000 - 30.0, abs=0.01)


def test_the_pick_area_view_is_biased_and_the_near_view_is_tight() -> None:
    _, _, fakes = sim_set(FIVE.sim)
    world = fakes.world
    perception = FakePerception(world, noise=FIVE.sim, seed=7)
    truth = {i: world.blocks[i][:2, 3] for i in world.pick_area()}
    seen = perception.answer(Look(view="jenga/보기/집는자리", what="pick_area"))
    off = np.array([b.pose.to_matrix()[:2, 3] for b in seen.blocks]) - np.array(
        list(truth.values())
    )
    assert np.linalg.norm(off.mean(axis=0)) == pytest.approx(FIVE.sim.far_bias, abs=0.0015)
    i, xy = next(iter(truth.items()))
    T = world.blocks[i].copy()
    T[:2, 3] += [0.008, -0.004]  # 먼 보기만큼 틀린 과녁
    near = perception.answer(Look(view="가까운", what="near", target=Pose.from_matrix(T))).near
    assert near is not None and near.found and near.groove_mm is not None
    assert np.linalg.norm(
        np.array(near.groove_mm) / 1000 - xy
    ) < 4 * FIVE.sim.near_sigma * math.sqrt(2)


def test_the_near_view_misses_empty_and_flipped_blocks() -> None:
    _, _, fakes = sim_set()
    world = fakes.world
    perception = FakePerception(world, noise=QUIET)
    empty = np.eye(4)
    empty[:3, 3] = [0.5, 0.5, 0.009]
    seen = perception.answer(Look(view="가까운", what="near", target=Pose.from_matrix(empty)))
    assert seen.near is not None and seen.near.why == "no_block"
    i = world.pick_area()[0]
    world.blocks[i] = world.blocks[i] @ np.diag([1.0, -1.0, -1.0, 1.0])  # 뒤집힘
    seen = perception.answer(
        Look(view="가까운", what="near", target=Pose.from_matrix(world.blocks[i]))
    )
    assert seen.near is not None and seen.near.why == "groove_edges"


def test_a_placed_block_is_measured_against_its_aim() -> None:
    _, _, fakes = sim_set()
    world = fakes.world
    geom = TowerGeometry(FIVE)
    aim = place_target(geom, FIVE, 1, -1)
    neighbour = place_target(geom, FIVE, 1, 0)
    world.add(neighbour)
    real = aim.copy()
    real[:3, 3] += aim[:3, 0] * 0.0006 - aim[:3, 1] * 0.0008
    world.add(real)
    look = Look(
        view="놓은 뒤",
        what="placed",
        target=Pose.from_matrix(aim),
        neighbours=[Pose.from_matrix(neighbour)],
    )
    placed = FakePerception(world, noise=QUIET).answer(look).placed
    assert placed is not None and placed.found and placed.neighbours == 1
    assert placed.in_photo_mm == pytest.approx([0.6, -0.8], abs=1e-6)
