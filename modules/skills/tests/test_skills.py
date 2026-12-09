"""솜씨를 가짜 셋으로 돌린다: 보기, 집기 v2(가까운 보기로 홈을 찾아 두 단으로 넣기), 쌓기 v2(셈한 자리에 세 단으로 놓고
위에서 재기), 놓지 않고 나오기 (0003의 9의 걸음 3)."""

from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Ask, Pose, run
from horilab_robot import (
    DESK,
    Attach,
    Chain,
    Contact,
    Detach,
    Grip,
    GuardedLine,
    Ik,
    Joints,
    Line,
    Named,
    PathTo,
    ToPose,
)
from jenga_msgs import Block, Look, Seen
from jenga_skills import NEAR_VIEW, PICK_AREA, PICK_VIEW, TOWER, look, pick, pick_name, stack
from jenga_skills.fake import Fakes
from jenga_tower import TowerGeometry, load_params, moved, place_target

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
TOP_TCP_MM = 18.0 - 4.5
"""책상에 누운 블록의 홈을 잡은 도구 끝점 높이: 윗면 18 mm에서 4.5 mm 아래"""


def one_block(f: Fakes, off_mm: tuple[float, float] = (0.0, 0.0)) -> tuple[int, Block]:
    """집는 자리에 블록 하나: (세상 번호, 장면이 아는 자세(off_mm만큼 틀린 먼 보기))."""
    (i,) = f.world.fill_pick_area(1)
    T = f.world.blocks[i].copy()
    T[:2, 3] += np.array(off_mm) * 1e-3
    return i, Block(pose=Pose.from_matrix(T))


def held_block(f: Fakes) -> str:
    """집는 자리에 블록 하나를 두고 집어 든다. 장면 이름을 낸다."""
    _, block = one_block(f)
    name = pick_name(0)
    assert run(pick(block, name, PICK_AREA, P), f.answer).held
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


def test_pick_finds_the_groove_near_and_puts_the_fingers_in() -> None:
    """먼 보기가 (6, −4) mm 틀린 블록: 가까운 보기로 고친 홈에 손가락이 들어가 어깨가 윗면에 얹혀 서고, 벌려 잡아 든다."""
    f = Fakes(P)
    i, block = one_block(f, (6.0, -4.0))
    name = pick_name(0)
    picked = run(pick(block, name, PICK_AREA, P), f.answer)
    assert picked.held and f.world.held == i and name in f.robot.attached
    assert picked.measured["near_shift_mm"] == pytest.approx(7.21, abs=0.01)
    assert picked.measured["below_mm"] == pytest.approx(9.5, abs=0.01)
    looks = [q for q in f.robot.log if isinstance(q, Look)]
    assert [(q.view, q.what, q.target) for q in looks] == [(NEAR_VIEW, "near", block.pose)]
    down = next(q for q in f.robot.log if isinstance(q, GuardedLine))
    assert down.allowed == [Contact(part="fingers", other=name)]
    truth = f.world.blocks[i][:3, 3] * 1e3
    assert down.to.xyz_mm[:2] == pytest.approx(truth[:2], abs=1e-6), "고친 홈 위로 내려간다"
    attach = next(q for q in f.robot.log if isinstance(q, Attach))
    assert attach.mass_g == pytest.approx(11.93)
    assert [q.action for q in f.robot.log if isinstance(q, Grip)] == ["move", "expand"]
    lift = f.robot.log[-1]
    assert isinstance(lift, Line) and lift.to.xyz_mm[2] == pytest.approx(TOP_TCP_MM + 30.0)
    assert Contact(part="held", other=DESK) in lift.allowed


def test_a_near_view_without_the_block_ends_the_pick_with_its_reason() -> None:
    f = Fakes(P)
    _, block = one_block(f, (25.0, 0.0))  # 먼 보기가 과녁 창(15 mm) 밖으로 틀렸다
    picked = run(pick(block, pick_name(0), PICK_AREA, P), f.answer)
    assert picked.outcome == "no_block" and picked.near is not None and not picked.held
    assert not any(isinstance(q, GuardedLine) for q in f.robot.log), "내려가지 않는다"


def test_a_slipping_grasp_lets_go_and_comes_out() -> None:
    f = Fakes(P)
    _, block = one_block(f)
    f.world.slips = 1
    picked = run(pick(block, pick_name(0), PICK_AREA, P), f.answer)
    assert picked.outcome == "missed" and f.world.held is None and not f.robot.holding
    assert [q.action for q in f.robot.log if isinstance(q, Grip)] == ["move", "expand", "move"]
    last = f.robot.log[-1]
    assert isinstance(last, Line) and last.to.xyz_mm[2] == pytest.approx(TOP_TCP_MM + 9.5 + 40.0)


def test_a_missed_groove_stops_on_the_top_and_does_not_spread() -> None:
    """가까운 보기가 홈을 4 mm 틀리게 냈다: 손끝이 윗면에 닿아 서서(윗면 아래 0 mm) 벌리지 않고 올라온다."""
    f = Fakes(P)
    _, block = one_block(f)

    def answer(q: Ask) -> object:
        reply = f.answer(q)
        if isinstance(reply, Seen) and reply.near is not None and reply.near.block_mm:
            x, y = reply.near.block_mm
            near = reply.near.model_copy(
                update={"block_mm": [x + 4.0, y], "groove_mm": [x + 4.0, y]}
            )
            return reply.model_copy(update={"near": near})
        return reply

    picked = run(pick(block, pick_name(0), PICK_AREA, P), answer)
    assert picked.outcome == "missed" and picked.measured["below_mm"] == pytest.approx(
        0.0, abs=0.01
    )
    assert [q.action for q in f.robot.log if isinstance(q, Grip)] == ["move"]


def test_stack_places_the_side_block_and_measures_it_against_its_neighbour() -> None:
    f = Fakes(P)
    f.world.add(place_target(GEOM, P, 1, 0))
    name = held_block(f)
    block = f.world.held
    aim = place_target(GEOM, P, 1, 1)
    centre = place_target(GEOM, P, 1, 0)
    placed = run(stack(aim, name, GEOM, P, layer=1, side=True, neighbours=[centre]), f.answer)
    assert placed.outcome == "placed" and block is not None and f.world.held is None
    assert f.world.blocks[block][:3, 3] == pytest.approx([0.170, 0.206, 0.009])
    assert name in f.robot.scene[TOWER] and any(isinstance(q, Detach) for q in f.robot.log)
    downs = [q for q in f.robot.log if isinstance(q, GuardedLine)][1:]  # 집기의 홈 넣기는 뺀다
    assert [d.speed_mm_s for d in downs] == [P.stack.mid_speed * 1e3, P.stack.descend_speed * 1e3]
    assert Contact(part="held", other=DESK) in downs[-1].allowed
    look_after = [q for q in f.robot.log if isinstance(q, Look)][-1]
    assert look_after.what == "placed" and look_after.neighbours == [Pose.from_matrix(centre)]
    assert placed.seen is not None and placed.seen.found and placed.seen.neighbours == 1
    assert placed.measured["placed_along_mm"] == pytest.approx(0.0, abs=1e-6)


def test_the_finger_direction_that_turns_the_wrist_less_is_chosen() -> None:
    """놓는 자세 둘(도구 축 반 바퀴)의 IK 해를 지금 관절 각과 견준다: 가짜 기구학은 J6가 도구 x의 방향이다."""
    f = Fakes(P)
    name = held_block(f)
    tool_x = f.robot.tcp[:3, 0].copy() if f.robot.tcp is not None else None
    aim = place_target(GEOM, P, 1, 0)
    n = len(f.robot.log)
    placed = run(stack(aim, name, GEOM, P, layer=1, side=False, neighbours=[]), f.answer)
    assert placed.outcome == "placed"
    assert len([q for q in f.robot.log[n:] if isinstance(q, Ik)]) == 2
    path = [q for q in f.robot.log if isinstance(q, PathTo)][-1]
    assert path.keep is not None and path.keep.max_deg == pytest.approx(4.0)
    goal = path.to.pose.to_matrix()  # type: ignore[union-attr]
    assert tool_x is not None and float(goal[:3, 0] @ tool_x) > 0.0


def test_touching_too_high_keeps_the_block() -> None:
    f = Fakes(P)
    f.world.add(place_target(GEOM, P, 1, 0))  # 놓을 자리에 블록이 이미 있다
    name = held_block(f)
    aim = place_target(GEOM, P, 1, 0)
    placed = run(stack(aim, name, GEOM, P, layer=1, side=False, neighbours=[]), f.answer)
    assert placed.outcome == "high" and placed.seen is None
    assert f.robot.holding and f.world.held is not None and name in f.robot.attached


def test_a_side_block_on_the_neighbour_edge_hops_out_and_places() -> None:
    """옆 자리를 이웃 쪽으로 2 mm 틀리게 겨눴다 (틈 1 mm라 이웃 모서리에 얹힌다): 올라가 탑 바깥으로 2 mm 비켜 놓는다."""
    f = Fakes(P)
    f.world.add(place_target(GEOM, P, 1, 0))
    name = held_block(f)
    block = f.world.held
    target = place_target(GEOM, P, 1, 1)
    aim = moved(target, -GEOM.across(1) * 0.002)
    placed = run(stack(aim, name, GEOM, P, layer=1, side=True, neighbours=[]), f.answer)
    assert placed.outcome == "placed" and placed.measured["hop_mm"] == pytest.approx(2.0)
    assert block is not None
    assert f.world.blocks[block][:3, 3] == pytest.approx(target[:3, 3], abs=1e-6)


def test_no_support_keeps_the_block() -> None:
    f = Fakes(P)
    build_up_to(f, 1)
    name = held_block(f)
    aim = place_target(GEOM, P, 3, 0)  # 2층이 없다
    placed = run(stack(aim, name, GEOM, P, layer=3, side=False, neighbours=[]), f.answer)
    assert placed.outcome == "no_contact" and f.robot.holding
    assert f.robot.tcp is not None
    above = aim[2, 3] + 0.009 - 0.0045 + P.stack.clear
    assert f.robot.tcp[2, 3] == pytest.approx(above)


def test_fake_perception_sees_only_the_top_of_the_tower() -> None:
    f = Fakes(P)
    build_up_to(f, 3)
    f.world.add(place_target(GEOM, P, 4, 0))
    seen = run(look("jenga/보기/위/04", "tower"), f.answer)
    heights = sorted({round(b.pose.xyz_mm[2], 3) for b in seen.blocks})
    assert heights == [63.0]  # 4층 가운데 블록 하나가 3층을 덮는다
    assert np.isclose(seen.blocks[0].pose.xyz_mm[0], 170.0)


def test_a_pick_whose_nearer_arm_is_blocked_goes_with_the_other() -> None:
    """지금 관절에 가까운 팔 꼴로는 내려가는 직선이 사슬 검사에 막힌다 (몸 쪽 블록): 다른 손가락 방향의 해로 간다."""
    f = Fakes(P)
    refused: list[float] = []

    def chain_ok(chain: Chain) -> bool:
        assert isinstance(chain.start, Joints)
        if not refused:
            refused.append(chain.start.q_deg[5])
            return False
        return True

    f.robot.chain_ok = chain_ok
    _, block = one_block(f)
    assert run(pick(block, pick_name(0), PICK_AREA, P), f.answer).held
    path = next(q for q in f.robot.log if isinstance(q, PathTo))
    assert isinstance(path.to, ToPose) and path.to.near_deg is not None
    assert abs((path.to.near_deg[5] - refused[0]) % 360.0 - 180.0) < 1e-6, (
        "반 바퀴 돌린 손가락 방향"
    )


def test_without_a_passing_arm_the_pick_does_not_move() -> None:
    f = Fakes(P)
    f.robot.chain_ok = lambda chain: False
    _, block = one_block(f)
    picked = run(pick(block, pick_name(0), PICK_AREA, P), f.answer)
    assert picked.outcome == "blocked"
    assert not any(isinstance(q, PathTo | Line | GuardedLine) for q in f.robot.log)
