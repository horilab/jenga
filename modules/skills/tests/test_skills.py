"""솜씨를 가짜 셋으로 돌린다: 보기, 홈으로 집기, 틈을 두고 쌓기, 옆으로 들어와 쌓기, 놓지 않고 나오기."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose, run
from horilab_robot import DESK, Attach, Contact, Grip, GuardedLine, Line, Named, PathTo
from jenga_msgs import Block, Look
from jenga_skills import PICK_AREA, PICK_VIEW, TOWER, look, pick, pick_name, stack
from jenga_skills.fake import Fakes
from jenga_tower import TowerGeometry, load_params, place_target

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
# 옆으로 들어와 놓는 자리가 있는 탑 (15층 탑의 15층 왼쪽 끝처럼). 13층 탑에는 없다
SIDE = replace(P, build=replace(P.build, side_approach=frozenset({(13, 1)})))


def held_block(f: Fakes) -> str:
    """집는 자리에 블록 하나를 두고 집어 든다. 장면 이름을 낸다."""
    (i,) = f.world.fill_pick_area(1)
    name = pick_name(0)
    block = Block(pose=Pose.from_matrix(f.world.blocks[i]))
    assert run(pick(block, name, PICK_AREA, P), f.answer)
    return name


def build_up_to(f: Fakes, layers: int) -> None:
    for layer in range(1, layers + 1):
        for index in (-1, 0, 1):
            f.world.add(place_target(GEOM, P, layer, index))


def test_look_stands_precisely_then_asks() -> None:
    f = Fakes(P)
    f.world.fill_pick_area(3)
    seen = run(look(PICK_VIEW, "pick_area"), f.answer)
    assert len(seen.blocks) == 3
    first, second = f.robot.log[:2]
    assert isinstance(first, PathTo) and first.precise and first.to == Named(name=PICK_VIEW)
    assert second == Look(view=PICK_VIEW, what="pick_area")


def test_pick_puts_closed_fingers_into_the_groove_and_lifts() -> None:
    f = Fakes(P)
    name = held_block(f)
    assert f.world.held is not None and f.robot.holding
    assert name in f.robot.attached
    attach = next(q for q in f.robot.log if isinstance(q, Attach))
    assert attach.mass_g == pytest.approx(11.93)  # 든 짐 (horibot 0050의 8)
    grips = [q.action for q in f.robot.log if isinstance(q, Grip)]
    assert grips == ["move", "expand"]
    into, up = [q for q in f.robot.log if isinstance(q, Line)]
    assert into.allowed == [Contact(part="fingers", other=name)]
    assert into.to.xyz_mm[2] == pytest.approx(13.5)  # 블록 윗면 18 mm에서 4.5 mm 아래
    assert up.to.xyz_mm[2] == pytest.approx(13.5 + 30.0)
    assert Contact(part="held", other=PICK_AREA) in up.allowed


def test_pick_lets_go_and_comes_out_when_it_slips() -> None:
    f = Fakes(P)
    (i,) = f.world.fill_pick_area(1)
    f.world.slips = 1
    block = Block(pose=Pose.from_matrix(f.world.blocks[i]))
    assert not run(pick(block, pick_name(0), PICK_AREA, P), f.answer)
    assert f.world.held is None and not f.robot.holding
    grips = [q.action for q in f.robot.log if isinstance(q, Grip)]
    assert grips == ["move", "expand", "move"]  # 쥔 것이 없으면 풀지 않고 폭만 모은다
    last = f.robot.log[-1]
    assert isinstance(last, Line) and last.to.xyz_mm[2] == pytest.approx(13.5 + 30.0)


def test_stack_puts_the_block_on_its_target_with_the_gap() -> None:
    f = Fakes(P)
    f.world.add(place_target(GEOM, P, 1, 0))
    name = held_block(f)
    block = f.world.held
    assert run(stack(1, 1, name, GEOM, P), f.answer) == "placed"
    assert block is not None and f.world.held is None
    assert f.world.blocks[block][:3, 3] == pytest.approx([0.170, 0.206, 0.009])
    assert name in f.robot.scene[TOWER]
    down = next(q for q in f.robot.log if isinstance(q, GuardedLine))
    assert Contact(part="held", other=DESK) in down.allowed
    assert f.robot.tcp is not None and f.robot.tcp[2, 3] == pytest.approx(0.0135 + 0.012)


def test_the_side_slot_comes_in_from_the_centre_side() -> None:
    f = Fakes(SIDE)
    build_up_to(f, 12)
    name = held_block(f)
    block = f.world.held
    n = len(f.robot.log)
    assert run(stack(13, 1, name, GEOM, SIDE), f.answer) == "placed"
    start, beside = [q for q in f.robot.log[n:] if isinstance(q, Line)][:2]
    place = place_target(GEOM, SIDE, 13, 1)[:3, 3] * 1e3
    tcp = place + np.array([0.0, 0.0, 9.0 - 4.5])
    assert start.to.xyz_mm == pytest.approx(tcp + np.array([0.0, -30.0, 3.0]))
    assert beside.to.xyz_mm == pytest.approx(tcp + np.array([0.0, 0.0, 3.0]))
    assert beside.exit_to == start.to
    assert block is not None
    assert f.world.blocks[block][:3, 3] == pytest.approx(place * 1e-3)


def test_touching_too_high_keeps_the_block() -> None:
    f = Fakes(P)
    f.world.add(place_target(GEOM, P, 1, 0))  # 놓을 자리에 블록이 이미 있다
    name = held_block(f)
    assert run(stack(1, 0, name, GEOM, P), f.answer) == "high"
    assert f.robot.holding and f.world.held is not None
    assert name in f.robot.attached


def test_no_support_keeps_the_block() -> None:
    f = Fakes(P)
    build_up_to(f, 1)
    name = held_block(f)
    assert run(stack(3, 0, name, GEOM, P), f.answer) == "no_contact"  # 2층이 없다
    assert f.robot.holding
    assert f.robot.tcp is not None
    above = place_target(GEOM, P, 3, 0)[2, 3] + 0.009 - 0.0045 + 0.012
    assert f.robot.tcp[2, 3] == pytest.approx(above)


def test_fake_perception_sees_only_the_top_of_the_tower() -> None:
    f = Fakes(P)
    build_up_to(f, 3)
    f.world.add(place_target(GEOM, P, 4, 0))
    seen = run(look("jenga/보기/위/04", "tower"), f.answer)
    heights = sorted({round(b.pose.xyz_mm[2], 3) for b in seen.blocks})
    assert heights == [63.0]  # 4층 가운데 블록 하나가 3층을 덮는다
    assert np.isclose(seen.blocks[0].pose.xyz_mm[0], 170.0)
