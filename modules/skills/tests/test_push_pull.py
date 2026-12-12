"""밀기, 빼기, 탑 위에 놓기를 가짜 셋으로 돌린다 (0003의 3): 끝면까지 다가가 밀기, 빡빡하면 지킴이에 서기, 나온 끝을
옆에서 물어 빼기, 못 물면 벌려 나오기, 탑 위에 눕혀 놓기, 높이 닿으면 든 채 나오기. 2026-12-09 리허설에서 찾은 것:
출발 자세의 도구 x가 아래면 그쪽으로 물고 놓기, 밀기·놓기 동안 탑 묶음 여유, 정밀하게 서기가 막히면 그냥 가기.
2026-12-12 리허설 15에서 찾은 것: 놓기는 문 때의 블록과 도구의 관계를 그대로 쓴다."""

from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Ask, Pose, run
from horilab_robot import (
    Attach,
    Blocked,
    Grip,
    Gripped,
    GuardedLine,
    Line,
    Margin,
    Named,
    PathTo,
    ToPose,
)
from jenga_skills import (
    TOWER,
    Pull,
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
    TOOL_TURN,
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


PUSH_MARGIN = [Margin(other=TOWER, mm=P.push.tower_margin * 1e3)]
TOP_MARGIN = [Margin(other=TOWER, mm=P.top.tower_margin * 1e3)]


def built(poses: dict[str, Pose] = POSES) -> tuple[Fakes, int]:
    """다 쌓은 탑과, 밀 블록의 번호."""
    f = Fakes(P, poses=poses)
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


def held(f: Fakes, i: int) -> Pull:
    pushed(f, i)
    T = f.world.blocks[i].copy()
    pull = run(pull_out(P, GEOM, LAYER, INDEX, SIGN, ETA, T, NAME, []), f.answer)
    assert pull.outcome == "held"
    return pull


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
    # 끝면에 닿은 뒤로만 탑 묶음 여유를 줄인다 (깊이 밀면 그리퍼가 위아래 층에 2.0 mm까지 온다)
    push, retract = f.robot.log[4:6]
    assert isinstance(push, GuardedLine) and isinstance(retract, Line)
    assert [q.margins for q in (path, standoff, contact, push, retract)] == [
        [],
        [],
        PUSH_MARGIN,
        PUSH_MARGIN,
        PUSH_MARGIN,
    ]


def test_a_blocked_precise_start_goes_there_plainly() -> None:
    """정밀하게 서기가 막히면(움직이기 전에 답이 온다) 그냥 가서 곧게 고쳐 선다 (2026-12-09 리허설, 4층)."""
    f, i = built()
    blocked: list[PathTo] = []

    def answer(q: Ask) -> object:
        if isinstance(q, PathTo) and q.precise:
            blocked.append(q)
            raise Blocked(q, "다가가는 몫이 책상 안전 평면에 걸린다")
        return f.answer(q)

    pusher = Pusher(P, GEOM, LAYER, INDEX, SIGN, NAME)
    run(pusher.approach(f.world.blocks[i].copy(), 5.0), answer)
    path = next(q for q in f.robot.log if isinstance(q, PathTo))
    assert len(blocked) == 1 and not path.precise and path.to == blocked[0].to
    assert run(pusher.push(P.push.depth, 5.0, 4.0), answer).tripped is False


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


def test_a_held_grab_is_kept_whatever_the_width() -> None:
    """2026-12-13 06:54 실물: 반대쪽에서 물어 holding인데 폭이 16.26 mm라, 두께 18 ± 1 mm 가정(설정에 "가정"이라 적힌
    값)이 잘못 문 것으로 보고 놓았다. 폭은 판단에 쓰지 않고, 3 mm 당겨 본 뒤에도 쥐고 있으면 마저 뺀다 (갈래 001)."""
    f, i = built()
    pushed(f, i)

    def answer(q: Ask) -> object:
        got = f.answer(q)
        if isinstance(q, Grip) and q.action == "close" and isinstance(got, Gripped) and got.holding:
            return got.model_copy(update={"width_mm": 16.26})
        return got

    T = f.world.blocks[i].copy()
    pull = run(pull_out(P, GEOM, LAYER, INDEX, SIGN, ETA, T, NAME, []), answer)
    assert pull.outcome == "held"
    assert f.world.held == i and f.robot.holding and NAME in f.robot.attached
    log = f.robot.log
    close = next(k for k, q in enumerate(log) if isinstance(q, Grip) and q.action == "close")
    grab = log[close - 1]
    assert isinstance(grab, Line) and isinstance(grab.to, Pose)
    first, out = [q for q in log[close:] if isinstance(q, GuardedLine)]
    at = grab.to.to_matrix()[:3, 3]
    assert np.linalg.norm(first.to.to_matrix()[:3, 3] - at) == pytest.approx(3e-3, abs=1e-6)
    assert np.linalg.norm(out.to.to_matrix()[:3, 3] - at) == pytest.approx(P.extract.pull)


def test_a_missed_grab_opens_and_backs_out() -> None:
    f, i = built()
    pushed(f, i)
    f.world.slips = 1
    T = f.world.blocks[i].copy()
    assert (
        run(pull_out(P, GEOM, LAYER, INDEX, SIGN, ETA, T, NAME, []), f.answer).outcome == "missed"
    )
    assert not f.robot.holding and f.world.held is None
    assert [q.action for q in f.robot.log if isinstance(q, Grip)][-2:] == ["close", "move"]
    assert isinstance(f.robot.log[-1], Line)


def test_the_held_block_is_laid_on_top_of_the_tower() -> None:
    f, i = built()
    pull = held(f, i)
    target = spot()
    assert run(place_top(P, target, ETA, NAME, pull.held), f.answer) == "placed"
    assert f.world.held is None and NAME in f.robot.scene[TOWER]
    assert f.world.blocks[i][:3, 3] == pytest.approx(target.T_block[:3, 3], abs=1e-6)
    path = next(q for q in f.robot.log if isinstance(q, PathTo) and "놓기" in str(q.to))
    assert path.to == Named(name=place_start(target.layer, target.index, target.sign, ETA))
    back = f.robot.log[-1]
    T_place = target.T_block @ T_block_side(P, ETA)
    behind = T_place[:3, 3] - T_place[:3, 2] * P.top.retreat
    assert isinstance(back, Line) and back.to.xyz_mm == pytest.approx(behind * 1e3, abs=1e-3)
    # 출발 자세 뒤의 직선만 탑 묶음 여유를 줄인다 (든 블록과 그리퍼가 탑에 2.6 mm까지 온다). 출발 자세까지의 관절
    # 이동은 지킴이가 없어 장면의 여유 그대로다
    placing = f.robot.log[f.robot.log.index(path) :]
    moves = [q for q in placing if isinstance(q, PathTo | Line | GuardedLine)]
    assert [q.margins for q in moves] == [[], TOP_MARGIN, TOP_MARGIN, TOP_MARGIN]


def test_a_start_pose_with_the_tool_x_down_grabs_and_places_turned_on_the_tool_axis() -> None:
    """설계 자세 표의 옆 잡기·놓기 출발 자세는 도구 x가 아래다 (2026-12-09 리허설): 반 바퀴 돌린 같은 잡기로 물고
    놓아, 출발 자세에서 무는 자리까지 손목(J6)을 돌리지 않는다."""
    target = spot()
    turned = dict(POSES)
    for name in (
        grab_start(LAYER, INDEX, SIGN, ETA),
        place_start(target.layer, target.index, target.sign, ETA),
    ):
        turned[name] = Pose.from_matrix(POSES[name].to_matrix() @ TOOL_TURN)
    f, i = built(turned)
    pull = held(f, i)
    into = [q for q in f.robot.log if isinstance(q, Line)][-1]
    assert into.to.to_matrix()[2, 0] < -0.99, "무는 자리로 들어가는 직선도 도구 x가 아래"
    assert run(place_top(P, target, ETA, NAME, pull.held), f.answer) == "placed"
    assert f.world.blocks[i][:3, 3] == pytest.approx(target.T_block[:3, 3], abs=1e-6)
    lines = [q for q in f.robot.log if isinstance(q, Line | GuardedLine)]
    assert all(q.to.to_matrix()[2, 0] < -0.99 for q in lines[-3:]), "놓는 직선도 도구 x가 아래"


def test_the_place_keeps_the_grab_and_refuses_a_start_with_the_fingers_the_other_way() -> None:
    """2026-12-12 리허설 15: 손가락이 아래로 벌어진 잡기 출발 자세로 물고 위로 벌어진 놓기 출발 자세로 놓는 자세를
    셈해, 블록이 도구의 반대쪽에 와 탑 밖 80 mm에 놓였다. 놓기는 문 때의 관계를 그대로 쓰고, 그 관계로는 손목을 반
    바퀴 돌려야 하는 출발 자세면 놓지 않고 막힘으로 낸다 (든 채, 출발 자세 뒤로는 움직이지 않는다). 관계를 모르는 옛
    셈(출발 자세의 도구 x만 따르기)은 블록을 탑 밖에 둔다."""
    target = spot()
    turned = dict(POSES)
    grab = grab_start(LAYER, INDEX, SIGN, ETA)
    turned[grab] = Pose.from_matrix(POSES[grab].to_matrix() @ TOOL_TURN)
    f, i = built(turned)
    pull = held(f, i)
    with pytest.raises(Blocked, match="반 바퀴"):
        run(place_top(P, target, ETA, NAME, pull.held), f.answer)
    assert isinstance(f.robot.log[-1], PathTo), "출발 자세 뒤로는 움직이지 않는다"
    assert f.robot.holding and f.world.held == i
    # 옛 셈: 놓기 출발 자세의 도구 x를 따라 물 때와 반대로 돌린 자세로 내려가 블록이 탑 밖에서 닿지 않는다
    assert run(place_top(P, target, ETA, NAME), f.answer) == "no_contact"
    # 놓기 출발 자세도 손가락이 아래로 벌어지면 그대로 놓인다
    start = place_start(target.layer, target.index, target.sign, ETA)
    f.robot.poses[start] = Pose.from_matrix(POSES[start].to_matrix() @ TOOL_TURN)
    assert run(place_top(P, target, ETA, NAME, pull.held), f.answer) == "placed"
    assert f.world.blocks[i][:3, 3] == pytest.approx(target.T_block[:3, 3], abs=1e-6)


def test_touching_high_on_top_keeps_the_block() -> None:
    f, i = built()
    held(f, i)
    f.world.high_contacts = 1
    assert run(place_top(P, spot(), ETA, NAME), f.answer) == "high"
    assert f.robot.holding and f.world.held == i and NAME in f.robot.attached


def test_a_known_start_is_approached_from_above_in_its_arm_shape() -> None:
    """2026-12-12 리허설 18: 놓기 출발 자세(놓는 자리 20 mm 위)에서 든 블록 밑은 같은 층 이웃 블록 윗면과 2 mm라, 출발
    자세로 바로 가는 길 찾기가 장면 여유 3 mm에 막혔다. 출발 자세의 끝점을 알면 그보다 15 mm 위에 그 팔 꼴로(기준 자세는
    출발 자세) 먼저 서고 곧게 내려와 놓는다. 그 위로 가는 길이 막히면 출발 자세로 바로 간다."""
    from jenga_skills.top import HOVER

    target = spot()
    start = place_start(target.layer, target.index, target.sign, ETA)
    f, i = built()
    pull = held(f, i)
    assert run(place_top(P, target, ETA, NAME, pull.held, POSES[start]), f.answer) == "placed"
    assert f.world.blocks[i][:3, 3] == pytest.approx(target.T_block[:3, 3], abs=1e-6)
    path = next(q for q in f.robot.log if isinstance(q, PathTo) and isinstance(q.to, ToPose))
    assert isinstance(path.to, ToPose) and path.to.near == start
    rise = (np.array(path.to.pose.xyz_mm) - np.array(POSES[start].xyz_mm)) * 1e-3
    assert rise == pytest.approx([0.0, 0.0, HOVER], abs=1e-9)
    after = f.robot.log[f.robot.log.index(path) + 1]
    assert isinstance(after, Line), "그 위에서 곧게 내려온다"

    f, i = built()
    pull = held(f, i)

    def answer(q: Ask) -> object:
        if isinstance(q, PathTo) and isinstance(q.to, ToPose):
            raise Blocked(q, "그 위에 IK 해가 없다 (시험)")
        return f.answer(q)

    assert run(place_top(P, target, ETA, NAME, pull.held, POSES[start]), answer) == "placed"
    path = next(q for q in reversed(f.robot.log) if isinstance(q, PathTo))
    assert path.to == Named(name=start), "막히면 출발 자세로 바로 간다"
