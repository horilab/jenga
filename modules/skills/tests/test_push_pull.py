"""밀기, 빼기, 탑 위에 놓기를 가짜 셋으로 돌린다 (0003의 3): 끝면까지 다가가 밀기, 빡빡하면 지킴이에 서기, 나온 끝을
옆에서 물어 빼기, 못 물면 벌려 나오기, 탑 위에 눕혀 놓기, 높이 닿으면 든 채 나오기."""

from pathlib import Path

import pytest

from horilab_msgs import run
from horilab_robot import Attach, Grip, GuardedLine, Line, Named, PathTo
from jenga_skills import (
    TOWER,
    Pusher,
    grab_start,
    place_start,
    place_top,
    pull_out,
    push_start,
    slot_name,
)
from jenga_skills.fake import Fakes, fake_table
from jenga_tower import (
    T_block_side,
    TopSpot,
    TowerGeometry,
    load_params,
    place_target,
    top_spots,
)

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
REACH, POSES = fake_table(P)
LAYER, INDEX, SIGN, ETA = 6, 0, 1, 1
NAME = slot_name(LAYER, INDEX)


def built() -> tuple[Fakes, int]:
    """다 쌓은 탑과, 밀 블록의 번호."""
    f = Fakes(P, poses=POSES)
    for layer, index in GEOM.slots():
        f.world.add(place_target(GEOM, P, layer, index))
    i = f.world.block_at(LAYER, INDEX)
    assert i is not None
    return f, i


def pushed(f: Fakes, i: int) -> Pusher:
    pusher = Pusher(P, GEOM, LAYER, INDEX, SIGN, NAME)
    run(pusher.approach(f.world.blocks[i].copy(), 5.0), f.answer)
    run(pusher.push(P.push.depth, 5.0, 4.0), f.answer)
    run(pusher.retract(), f.answer)
    return pusher


def held(f: Fakes, i: int) -> None:
    pushed(f, i)
    T = f.world.blocks[i].copy()
    assert run(pull_out(P, GEOM, LAYER, INDEX, SIGN, ETA, T, NAME, []), f.answer) == "held"


def spot() -> TopSpot:
    return next(
        top_spots(
            GEOM, P, GEOM.built_state(), overhang=P.top.overhang, allowed=REACH.can_place(ETA)
        )
    )


def test_the_push_opens_wide_comes_to_the_end_face_and_pushes_the_depth() -> None:
    f, i = built()
    before = f.world.blocks[i][:3, 3].copy()
    pusher = pushed(f, i)
    grip, path, standoff, contact = f.robot.log[:4]
    assert isinstance(grip, Grip) and grip.width_mm == pytest.approx(58.0)
    assert isinstance(path, PathTo) and path.precise
    assert path.to == Named(name=push_start(LAYER, INDEX, SIGN))
    assert isinstance(standoff, Line) and isinstance(contact, Line)
    assert contact.exit_to == standoff.to, "나가는 직선은 끝면 앞으로 거꾸로다"
    assert pusher.pushed_mm == pytest.approx(38.0)
    out = (f.world.blocks[i][:3, 3] - before) @ GEOM.axis(LAYER)
    assert out == pytest.approx(P.push.depth)


def test_a_tight_block_stops_the_guard_and_moves_after_backing_off() -> None:
    f, i = built()
    f.world.loads[i] = [9.0, 1.0]
    before = f.world.blocks[i].copy()
    pusher = Pusher(P, GEOM, LAYER, INDEX, SIGN, NAME)
    run(pusher.approach(before.copy(), 5.0), f.answer)
    first = run(pusher.push(P.push.depth, 5.0, 4.0), f.answer)
    assert first.tripped and first.load_change_percent == pytest.approx(9.0)
    assert f.world.blocks[i] == pytest.approx(before)
    assert pusher.pushed_mm == pytest.approx(0.0, abs=1e-6)
    run(pusher.back_off(), f.answer)
    second = run(pusher.push(P.push.depth, 2.5, 4.0), f.answer)
    assert not second.tripped and pusher.pushed_mm == pytest.approx(38.0)


def test_the_pushed_end_is_held_from_the_side_and_pulled_out() -> None:
    f, i = built()
    held(f, i)
    assert f.world.held == i and f.robot.holding and NAME in f.robot.attached
    log = f.robot.log
    start = next(q for q in log if isinstance(q, PathTo) and "잡기" in str(q.to))
    assert start.to == Named(name=grab_start(LAYER, INDEX, SIGN, ETA))
    grips = [q for q in log if isinstance(q, Grip)]
    assert [(g.action, g.width_mm) for g in grips[-2:]] == [("move", 30.0), ("close", 0.0)]
    attach = next(q for q in log if isinstance(q, Attach))
    assert attach.mass_g == pytest.approx(11.93)
    pull = log[-1]
    assert isinstance(pull, GuardedLine) and pull.exit_to == pull.to, "쥐고 빼다 서면 마저 뺀다"
    assert f.world.block_at(LAYER, INDEX) is None


def test_a_missed_grab_opens_and_backs_out() -> None:
    f, i = built()
    pushed(f, i)
    f.world.slips = 1
    T = f.world.blocks[i].copy()
    assert run(pull_out(P, GEOM, LAYER, INDEX, SIGN, ETA, T, NAME, []), f.answer) == "missed"
    assert not f.robot.holding and f.world.held is None
    assert [q.action for q in f.robot.log if isinstance(q, Grip)][-2:] == ["close", "move"]
    assert isinstance(f.robot.log[-1], Line)


def test_the_held_block_is_laid_on_top_of_the_tower() -> None:
    f, i = built()
    held(f, i)
    target = spot()
    assert run(place_top(P, target, ETA, NAME), f.answer) == "placed"
    assert f.world.held is None and NAME in f.robot.scene[TOWER]
    assert f.world.blocks[i][:3, 3] == pytest.approx(target.T_block[:3, 3], abs=1e-6)
    path = next(q for q in f.robot.log if isinstance(q, PathTo) and "놓기" in str(q.to))
    assert path.to == Named(name=place_start(target.layer, target.index, target.sign, ETA))
    back = f.robot.log[-1]
    T_place = target.T_block @ T_block_side(P, ETA)
    behind = T_place[:3, 3] - T_place[:3, 2] * P.top.retreat
    assert isinstance(back, Line) and back.to.xyz_mm == pytest.approx(behind * 1e3, abs=1e-3)


def test_touching_high_on_top_keeps_the_block() -> None:
    f, i = built()
    held(f, i)
    f.world.high_contacts = 1
    assert run(place_top(P, spot(), ETA, NAME), f.answer) == "high"
    assert f.robot.holding and f.world.held == i and NAME in f.robot.attached
