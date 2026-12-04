"""처음 쌓기 흐름을 가짜 셋으로 끝까지 돌린다 (0003의 8의 시험할 경우: 쌓기, 어디서든).

사람(`Human`)은 잠금의 까닭대로 가짜 세상에 한다: 집는 자리 채우기, 흩어진 블록 치우기, 탑 반듯하게 하기.
"""

from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose, run
from horilab_robot import GuardedLine, Line, Named, PathTo, Resume, StopCause, TakeControl
from jenga_game import (
    BUILT,
    CANNOT_PICK,
    CANNOT_PLACE,
    REFILL,
    SIDE_FIRST,
    STRAIGHTEN,
    TIDY,
    StackReport,
    build_tower,
)
from jenga_msgs import Block
from jenga_skills import WAIT
from jenga_skills.fake import Fakes
from jenga_tower import TowerGeometry, fit_block, load_params, place_target

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
FULL = 5
"""가짜 집는 자리에 한 번에 들어가는 블록 수."""


class Human:
    """잠금이 걸리면 사람이 하는 일."""

    def __init__(self, f: Fakes, supply: int) -> None:
        self.f = f
        self.supply = supply
        """아직 집는 자리에 두지 않은 블록 수"""
        self.refills = 0
        self.topple_on_refill: dict[int, int] = {}
        """몇 번째 채우기에서 몇 층부터 탑을 쳐서 무너뜨리는지"""

    def __call__(self, reason: str) -> None:
        world = self.f.world
        if reason == REFILL:
            self.refills += 1
            n = min(FULL - len(world.pick_area()), self.supply)
            world.fill_pick_area(n)
            self.supply -= n
            if self.refills in self.topple_on_refill:
                world.topple(self.topple_on_refill[self.refills])
        elif reason == TIDY:
            slots = set(world.tower_slots().values())
            loose = [i for i in world.tower_view() if i not in slots]
            world.remove(loose)
            self.supply += len(loose)
        elif reason in {STRAIGHTEN.format(layer=k) for k in range(1, 16)}:
            world.straighten()
        elif reason == SIDE_FIRST.format(layer=15):
            centre = world.tower_slots()[(15, 0)]
            world.remove([centre])
            self.supply += 1


def setup(prefill: int = FULL, built: int = 0, **robot: object) -> tuple[Fakes, Human]:
    f = Fakes(P, **robot)
    for layer in range(1, built + 1):
        for index in (-1, 0, 1):
            f.world.add(place_target(GEOM, P, layer, index))
    f.world.fill_pick_area(prefill)
    human = Human(f, supply=45 - 3 * built - prefill)
    f.robot.human = human
    return f, human


def build(f: Fakes) -> StackReport:
    return run(build_tower(P), f.answer)


def assert_built(f: Fakes) -> None:
    """45자리에 블록이 하나씩, 놓으려던 자리에 있고, 탑 둘레에 흩어진 블록이 없다."""
    slots = f.world.tower_slots()
    assert set(slots) == set(GEOM.slots())
    for (layer, index), i in slots.items():
        target = place_target(GEOM, P, layer, index)[:3, 3]
        assert f.world.blocks[i][:3, 3] == pytest.approx(target, abs=1e-6)
    assert set(f.world.tower_view()) <= set(slots.values())
    assert f.robot.locked == BUILT and f.robot.at == WAIT
    assert all(at == WAIT for _, at in f.robot.locks), "잠금은 늘 대기 자세에서 건다"


def stack_starts(f: Fakes) -> list[str]:
    return [
        q.to.name
        for q in f.robot.log
        if isinstance(q, PathTo) and isinstance(q.to, Named) and q.to.name.startswith("jenga/쌓기/")
    ]


def test_builds_all_45_blocks_refilling_the_pick_area() -> None:
    f, human = setup()
    report = build(f)
    assert_built(f)
    assert report.placed == 45 and report.replaced == 0
    assert report.locks == [REFILL] * 8 + [BUILT]
    assert human.supply == 0
    assert stack_starts(f)[:3] == ["jenga/쌓기/01/0", "jenga/쌓기/01/-1", "jenga/쌓기/01/+1"]
    assert stack_starts(f)[-3:] == ["jenga/쌓기/15/+1", "jenga/쌓기/15/0", "jenga/쌓기/15/-1"]


def test_continues_a_tower_that_is_partly_built() -> None:
    f, _ = setup(built=5)
    report = build(f)
    assert_built(f)
    assert report.placed == 30


def test_a_misplaced_block_is_picked_and_placed_again() -> None:
    f, _ = setup()
    f.world.place_errors = [None, (0.0, 0.006, 0.0)]  # 1층 -1 자리가 6 mm 어긋난다
    report = build(f)
    assert_built(f)
    assert report.replaced == 1


def test_after_two_failed_replacements_the_human_straightens() -> None:
    f, _ = setup()
    turned = (0.0, 0.0, 0.15)  # 8.6° 돌아간다
    f.world.place_errors = [None, turned, None, turned, turned]  # 1층 -1 자리만 세 번 다
    report = build(f)
    assert_built(f)
    assert report.replaced == 2
    assert STRAIGHTEN.format(layer=1) in report.locks


def test_a_collapse_while_stacking_is_tidied_and_rebuilt() -> None:
    f, human = setup()
    human.topple_on_refill = {3: 3}  # 세 번째 채우기 때 사람이 탑을 쳐서 3층부터 무너진다
    report = build(f)
    assert_built(f)
    assert TIDY in report.locks
    assert report.placed > 45


def test_slips_are_retried_then_handed_to_the_human() -> None:
    f, _ = setup()
    f.world.slips = 3 + 1  # 세 번 내리 놓쳐 사람에게 맡기고, 그 뒤 한 번 더 놓쳤다가 다시 잡는다
    report = build(f)
    assert_built(f)
    assert report.locks.count(CANNOT_PICK) == 1


def test_touching_high_three_times_hands_over() -> None:
    f, _ = setup()
    f.world.high_contacts = 3
    report = build(f)
    assert_built(f)
    assert CANNOT_PLACE.format(layer=1) in report.locks


def test_a_side_slot_blocked_by_its_centre_is_handed_over() -> None:
    f, _ = setup(prefill=3, built=14)
    f.world.add(place_target(GEOM, P, 15, 0))  # 사람이 15층 가운데를 먼저 놓았다
    report = build(f)
    assert_built(f)
    assert report.locks[0] == SIDE_FIRST.format(layer=15)


def test_the_heat_gate_rests_on_the_way() -> None:
    f, _ = setup(temp_c=40.0, heat_per_motion_c=0.1, cool_per_s_c=0.005)
    report = build(f)
    assert_built(f)
    assert report.rests > 0
    assert "heat" not in report.stops


@pytest.mark.parametrize("cause", ["stop", "protective", "heat", "takeover"])
def test_stops_are_recovered_through_the_exit_line(cause: StopCause) -> None:
    stops: dict[int, StopCause] = {n: cause for n in (7, 30, 31, 95, 160, 333)}
    f, _ = setup(stops=stops)
    report = build(f)
    assert_built(f)
    assert report.stops == [cause] * len(stops)
    log = f.robot.log
    exits = 0
    for r, q in enumerate(log):
        if not isinstance(q, Resume):
            continue
        assert isinstance(log[r + 1], TakeControl)
        stopped = log[r - 1]
        if isinstance(stopped, Line | GuardedLine) and stopped.exit_to is not None:
            exit_line = log[r + 2]
            assert isinstance(exit_line, Line) and exit_line.to == stopped.exit_to
            exits += 1
    assert exits > 0


def test_choose_takes_the_highest_block_first() -> None:
    from jenga_game import choose

    flat = Block(pose=Pose(xyz_mm=[150.0, -150.0, 9.0], quat_xyzw=[0, 0, 0, 1]))
    leaning = Block(pose=Pose(xyz_mm=[180.0, -150.0, 15.0], quat_xyzw=[0, 0.1, 0, 0.995]))
    assert choose([flat, leaning]) == 1
    sure = flat.model_copy(update={"confidence": 1.0})
    unsure = flat.model_copy(update={"confidence": 0.5})
    assert choose([unsure, sure]) == 1
    assert fit_block(GEOM, P, flat) is None  # 집는 자리의 블록은 탑 자리에 맞지 않는다
    assert np.isfinite(leaning.pose.to_matrix()).all()
