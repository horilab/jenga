"""처음 쌓기 흐름을 가짜 셋으로 끝까지 돌린다 (0003의 8의 시험할 경우: 쌓기, 어디서든).

사람(`FakeHuman`)은 잠금의 까닭대로 가짜 세상에 한다: 집는 자리 채우기, 흩어진 블록 치우기, 탑 반듯하게 하기, 집는
자리의 뒤집히거나 선 블록 눕히기. 집을 블록은 판단 정책 0판(`params/policies/judge-0.toml`)이 고른다 (프로세스 안).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import run
from horilab_policy import load_spec
from horilab_robot import GuardedLine, Line, PathTo, Resume, StopCause, TakeControl, ToPose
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
from jenga_game.fake import PICK_AREA_FULL, FakeHuman, FakePolicies
from jenga_msgs import NEAR_HIGH, Attempt, JudgeRequest, Look, NearFound
from jenga_scene import same_scene
from jenga_skills import WAIT
from jenga_skills.fake import Fakes
from jenga_tower import JengaParams, TowerGeometry, load_params, place_target
from jenga_tower.pick import pick_spots

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
# 옆으로 들어와 놓는 자리가 있는 탑 (15층 탑의 15층 왼쪽 끝처럼). 13층 탑에는 없다
SIDE = replace(P, build=replace(P.build, side_approach=frozenset({(13, 1)})))
JUDGE = load_spec(ROOT / "params" / "policies" / "judge-0.toml")
MM = 1e-3
TOP_TCP_MM = 18.0 - 4.5
"""책상에 누운 블록의 홈을 잡은 도구 끝점 높이"""


def setup(
    prefill: int = PICK_AREA_FULL, built: int = 0, params: JengaParams = P, **robot: object
) -> tuple[Fakes, FakeHuman]:
    f = Fakes(params, **robot)
    for layer in range(1, built + 1):
        for index in (-1, 0, 1):
            f.world.add(place_target(GEOM, P, layer, index))
    f.world.fill_pick_area(prefill)
    human = FakeHuman(f, supply=39 - 3 * built - prefill)
    f.robot.human = human
    return f, human


def build(f: Fakes, params: JengaParams = P, seed: int = 0) -> StackReport:
    policies = FakePolicies([JUDGE], seed)

    def answer(q: object) -> object:
        return policies.answer(q) if isinstance(q, JudgeRequest) else f.answer(q)  # type: ignore[arg-type]

    return run(build_tower(params), answer)


def assert_no_repeat(report: StackReport) -> None:
    """같은 장면에서 실패한 집기를 다시 하지 않았다 (사람에게 맡긴 뒤로는 앞 실패를 잊는다: 지문이 비었다)."""
    failed: list[tuple[str, str]] = []
    for t in report.tried:
        if not t.key.startswith("pick:") or not t.fingerprint:
            continue
        assert not any(k == t.key and same_scene(fp, t.fingerprint) for k, fp in failed), t
        if not t.ok:
            failed.append((t.key, t.fingerprint))


NEAR_WHY = {
    "no_block",
    "groove_weak",
    "groove_edges",
    "outer_edges",
    "far_from_target",
    "not_found",
}
"""집기 v2: 가까운 보기가 홈을 못 찾은 까닭이 시도의 결과다"""
OUTCOMES = {
    "pick_place": {"placed", "missed", "high", "no_contact", "blocked", "stopped"} | NEAR_WHY,
    "view": {"seen", "stopped"},
    "hand_over": {"handed_over", "stopped"},
}


def assert_attempts(f: Fakes, report: StackReport) -> list[Attempt]:
    """시도 기록: 판단이 고른 시도마다 하나씩 차례 번호가 붙고, 시도의 꼴에 맞는 결과와 사람의 까닭이 남는다."""
    out = [q for q in f.robot.log if isinstance(q, Attempt)]
    assert [a.n for a in out] == list(range(1, report.attempts + 1))
    for a in out:
        assert a.choice == a.ranked[0]
        assert a.outcome in OUTCOMES[a.choice.kind], a.outcome
        assert a.ok == (a.outcome in {"placed", "seen", "handed_over"})
        assert (a.human is not None) == (a.outcome in {"handed_over", "stopped"})
    assert sum(a.outcome == "placed" for a in out) <= report.placed
    return out


def assert_built(f: Fakes) -> None:
    """39자리에 블록이 하나씩, 놓으려던 자리에 있고, 탑 둘레에 흩어진 블록이 없다."""
    slots = f.world.tower_slots()
    assert set(slots) == set(GEOM.slots())
    for (layer, index), i in slots.items():
        target = place_target(GEOM, P, layer, index)[:3, 3]
        assert f.world.blocks[i][:3, 3] == pytest.approx(target, abs=1e-6)
    assert set(f.world.tower_view()) <= set(slots.values())
    assert f.robot.locked == BUILT and f.robot.at == WAIT
    assert all(at == WAIT for _, at in f.robot.locks), "잠금은 늘 대기 자세에서 건다"


def test_builds_all_39_blocks_refilling_the_pick_area() -> None:
    f, human = setup()
    report = build(f)
    assert_built(f)
    assert report.placed == 39 and report.replaced == 0
    assert report.locks == [REFILL] * 7 + [BUILT]
    assert human.supply == 0
    picks = [a for a in assert_attempts(f, report) if a.choice.kind == "pick_place"]
    assert [a.outcome for a in picks] == ["placed"] * 39
    assert all(a.goal is not None and a.choice.slot == a.goal for a in picks)
    goals = [a.goal.key() for a in picks if a.goal is not None]
    assert goals[:3] == [(1, 0), (1, -1), (1, 1)] and goals[-3:] == [(13, 0), (13, -1), (13, 1)]
    # 놓은 뒤 위 보기로 잰 어긋남이 시도 기록에 든다 (가짜 세상은 겨눈 자리에 놓는다)
    assert all(a.measured["placed_along_mm"] == 0.0 for a in picks[1:])


def test_continues_a_tower_that_is_partly_built() -> None:
    f, _ = setup(built=5)
    report = build(f)
    assert_built(f)
    assert report.placed == 24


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
    assert report.placed > 39


def test_a_missed_block_is_not_grabbed_again_in_the_same_scene() -> None:
    """놓친 블록은 장면이 그대로면 다시 집지 않고 다른 블록을 집는다: 네 번 놓쳐도 사람에게 맡기지 않는다."""
    f, _ = setup()
    f.world.slips = 3 + 1
    report = build(f)
    assert_built(f)
    assert CANNOT_PICK not in report.locks
    assert sum(1 for t in report.tried if t.key.startswith("pick:") and not t.ok) == 4
    assert_no_repeat(report)
    assert [a.outcome for a in assert_attempts(f, report)].count("missed") == 4


def test_when_every_block_slips_the_judge_hands_over_with_reasons_then_continues() -> None:
    f, _ = setup()
    f.world.slips = PICK_AREA_FULL + 2
    report = build(f)
    assert_built(f)
    assert report.locks.count(CANNOT_PICK) == 1
    assert report.cannot and all("같은 장면에서 이미 실패" in r for r in report.cannot[0])
    assert_no_repeat(report)
    handed = [a for a in assert_attempts(f, report) if a.choice.kind == "hand_over"]
    assert [(a.outcome, a.human) for a in handed] == [("handed_over", CANNOT_PICK)]


def test_touching_high_three_times_hands_over() -> None:
    f, _ = setup()
    f.world.high_contacts = 3
    report = build(f)
    assert_built(f)
    assert CANNOT_PLACE.format(layer=1) in report.locks
    assert (
        assert_attempts(f, report)[0].outcome == "high"
    )  # 든 채 다시 놓기는 판단이 고른 시도가 아니다


def test_a_side_slot_blocked_by_its_centre_is_handed_over() -> None:
    f, _ = setup(prefill=3, built=12, params=SIDE)
    f.world.add(place_target(GEOM, SIDE, 13, 0))  # 사람이 13층 가운데를 먼저 놓았다
    report = build(f, SIDE)
    assert_built(f)
    assert report.locks[0] == SIDE_FIRST.format(layer=13)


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
    log = [q for q in f.robot.log if not isinstance(q, Attempt)]  # 기록은 로봇에 가지 않는다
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
    cut = [a for a in assert_attempts(f, report) if a.outcome == "stopped"]
    assert cut and all(a.human == f"멈춤 ({cause})" for a in cut)


def flipped_at(f: Fakes, spot: int) -> int:
    """집는 자리 spot번 칸에 뒤집힌 블록 (홈이 아래)."""
    T = pick_spots(P)[spot].copy()
    T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return f.world.add(T)


def leaning_on(f: Fakes, lower: int) -> int:
    """lower(집는 자리 칸의 블록: 길이가 셀 y 쪽)의 -y 끝 위 모서리에 밑면이 걸친 25° 기운 블록 (낮은 끝은 책상에)."""
    L = f.world.blocks[lower]
    t, half = P.block.thickness, P.block.length / 2
    th = np.radians(25.0)
    x_a = np.array([0.0, np.cos(th), np.sin(th)])  # 낮은 끝(-y) → 높은 끝
    z_a = np.array([0.0, -np.sin(th), np.cos(th)])
    edge = L[:3, 3] + np.array([0.0, -half, t / 2])
    T = np.eye(4)
    T[:3, :3] = np.stack([x_a, np.cross(z_a, x_a), z_a], 1)
    T[:3, 3] = edge - (t / np.sin(th) - half) * x_a + t / 2 * z_a
    return f.world.add(T)


def test_a_flipped_block_is_left_until_the_human_lays_it_flat() -> None:
    f, _ = setup(prefill=PICK_AREA_FULL - 1)
    flipped_at(f, PICK_AREA_FULL - 1)
    report = build(f)
    assert_built(f)
    assert report.locks.count(CANNOT_PICK) == 1
    assert any("뒤집혀" in r for r in report.cannot[0])
    assert_no_repeat(report)


def test_the_leaning_block_is_taken_before_the_block_it_leans_on() -> None:
    f, _ = setup(prefill=PICK_AREA_FULL - 1)
    lower = f.world.pick_area()[0]
    leaning_on(f, lower)
    report = build(f)
    assert_built(f)
    picked = [t.key for t in report.tried if t.key.startswith("pick:") and t.ok]
    # 장면 번호: 처음 본 차례대로 0부터 (가짜 인식은 블록을 놓은 차례로 낸다), 기댄 블록이 맨 뒤
    assert picked.index("pick:4") < picked.index("pick:0")
    assert_no_repeat(report)


def test_fifteen_blocks_of_mixed_shapes_are_stacked_by_the_judge() -> None:
    """5층 15개: 뒤집힌 블록, 기댄 블록과 그 받침, 붙은 둘(틈 0.5 mm)이 섞인 집는 자리에서 쌓는다."""
    five = replace(P, tower=replace(P.tower, layers=5))
    f, human = setup(prefill=3, params=five)
    f.world.blocks[f.world.pick_area()[1]][0, 3] -= 0.0015  # 0번 칸 블록에 붙인다
    flipped_at(f, 3)
    leaning_on(f, f.world.pick_area()[0])
    human.supply = 15 - 5
    report = run_five(f, five)
    assert report.placed == 15
    assert report.locks.count(CANNOT_PICK) == 1
    assert_no_repeat(report)
    assert_attempts(f, report)


def run_five(f: Fakes, params: JengaParams) -> StackReport:
    report = build(f, params)
    slots = f.world.tower_slots()
    assert set(slots) == {(layer, index) for layer in range(1, 6) for index in (-1, 0, 1)}
    return report


def test_a_block_not_found_up_close_is_seen_from_higher_and_then_picked() -> None:
    """가까운 보기가 첫 블록의 홈을 한 번 못 찾는다 (가림): 판단이 다른 블록이 없어 그 블록을 더 위에서 다시 보는 후보를
    고르고, 거기서 찾은 블록은 그 높이에서 다시 보고 집는다 (걸음 3)."""
    one = replace(P, tower=replace(P.tower, layers=1))
    f, _ = setup(prefill=1, params=one, motion_s=1.0)
    f.robot.human = FakeHuman(f, supply=2)
    hidden = [True]

    def answer(q: object) -> object:
        reply = f.answer(q)  # type: ignore[arg-type]
        if isinstance(q, Look) and q.what == "near" and hidden[0]:
            hidden[0] = False
            return reply.model_copy(update={"near": NearFound(found=False, why="groove_weak")})  # type: ignore[union-attr]
        return reply

    policies = FakePolicies([JUDGE], 0)
    report = run(
        build_tower(one),
        lambda q: policies.answer(q) if isinstance(q, JudgeRequest) else answer(q),  # type: ignore[arg-type]
    )
    assert report.placed == 3
    keys = [(t.key, t.outcome) for t in report.tried]
    assert ("pick:0", "groove_weak") in keys and (f"view:{NEAR_HIGH}0", "found") in keys
    assert keys.index(("pick:0", "groove_weak")) < keys.index((f"view:{NEAR_HIGH}0", "found"))
    assert ("pick:0", "held") in keys
    near_views = [
        q.to.pose.xyz_mm[2]  # type: ignore[union-attr]
        for q in f.robot.log
        if isinstance(q, PathTo) and isinstance(q.to, ToPose)
    ]
    high = TOP_TCP_MM + 9.5 + P.pick.near / MM + P.pick.near_high / MM
    assert near_views[:3] == pytest.approx([high - 30.0, high, high]), (
        "첫 보기, 더 위에서 보기, 그 높이에서 집기"
    )
