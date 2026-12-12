"""판을 가짜 셋으로 끝까지 둔다 (0003의 2, 8의 시험할 경우, 0004): 차례 넘기기, 빡빡한 블록, 노말의 다섯째와 하드,
실수로 넘기기, 무너짐(알림, 알리지 않음, 로봇이 놓은 블록), 멈춤에서 이어 가기, 판의 끝.

사람(`FakeHuman`)은 사람 차례마다 블록 하나를 빼서 탑 위에 놓고, 시험이 정하면 다른 일을 한다 (`plan`). 정책은
params/policies의 정책 0판을 씨앗을 정한 난수로 프로세스 안에서 돌린다.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from horilab_msgs import Ask, run
from horilab_policy import load_spec
from horilab_robot import Grip, GuardedLine, Line, PathTo, Resume, StopCause, TakeControl
from jenga_game import GAME_OVER, HUMAN_TURN, TAKE_BLOCK, GameReport, play_game
from jenga_game.fake import GameFakes, TurnPlan
from jenga_game.game import WINNER
from jenga_msgs import (
    CheckCollapse,
    ConfirmFallen,
    ConfirmMove,
    SelectRequest,
    Side,
    SkillRequest,
)
from jenga_skills import WAIT, slot_name
from jenga_tower import RuleSet, load_params, load_rules

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
NORMAL = load_rules(ROOT / "params" / "rules" / "normal.toml")
HARD = load_rules(ROOT / "params" / "rules" / "hard.toml")
RULES = {r.label: r for r in (NORMAL, HARD)}
SPECS = [load_spec(ROOT / "params" / "policies" / f"{n}-0.toml") for n in ("select", "skill")]


def setup(
    rules: RuleSet = NORMAL,
    first: Side = "robot",
    plan: Iterable[TurnPlan] = (),
    stops: dict[int, StopCause] | None = None,
) -> GameFakes:
    g = GameFakes(P, rules=rules, first=first, policies=SPECS, stops=stops)
    g.human.plan = list(plan)
    return g


def play(g: GameFakes, answer: Callable[[Ask], object] | None = None) -> GameReport:
    report = run(play_game(P, RULES, g.reach), answer or g.answer)
    result = report.result
    assert result is not None
    locks = g.robot.locks
    assert all(at == WAIT for _, at in locks), "잠금은 늘 대기 자세에서 건다"
    assert locks[-1][0] == GAME_OVER.format(winner=WINNER[result.loser])
    assert g.robot.locked is None and not g.robot.holding, "판이 끝나면 사람이 치우고 푼다"
    return report


def asked[A: Ask](g: GameFakes, kind: type[A]) -> list[A]:
    return [q for q in g.robot.log if isinstance(q, kind)]


def tight(g: GameFakes, *loads: float) -> None:
    """로봇이 밀 수 있는 블록을 모두 빡빡하게: 밀 때마다 loads를 차례로 읽는다."""
    for layer, index in g.reach.removable():
        i = g.world.block_at(layer, index)
        assert i is not None
        g.world.loads[i] = list(loads)


@pytest.mark.parametrize(("rules", "first"), [(NORMAL, "robot"), (HARD, "human")])
def test_a_whole_game_alternates_turns_until_someone_loses(rules: RuleSet, first: Side) -> None:
    g = setup(rules, first)
    report = play(g)
    assert report.rules == rules.label and report.first == first
    assert report.result is not None and report.result.reason != "collapse"
    human_turns = [r for r, _ in g.robot.locks].count(HUMAN_TURN)
    assert human_turns >= 3
    assert len(report.human_moves) == g.human.turns == len(report.robot_turns) - (first == "robot")
    placed = [m for m in report.robot_turns if m.placed is not None]
    assert len(placed) >= 3 and all(m.extracted is not None for m in placed)
    assert all(m.placed is not None and m.placed[0] > 13 for m in placed)
    assert len(g.policies.decisions) == len(asked(g, SelectRequest)) + len(asked(g, SkillRequest))
    if report.result.reason == "no_place":
        assert TAKE_BLOCK in [r for r, _ in g.robot.locks], "든 블록은 사람에게 건넨다"
    # 빼는 동안 쥔 블록은 같은 층 이웃에도 닿아도 된다 (틈 1 mm로 붙어 있어 미끄러져 나온다, 2026-12-09)
    layer, index = placed[0].extracted or (0, 0)
    pulls = [q for q in asked(g, GuardedLine) if q.allowed and q.allowed[0].part == "held"]
    allowed = {c.other for c in pulls[0].allowed}
    same = {slot_name(layer, k) for k in (-1, 0, 1) if k != index}
    assert same <= allowed and slot_name(layer, index) not in allowed


def test_a_tower_built_elsewhere_is_found_and_played() -> None:
    """사람이 탑을 값 파일의 자리가 아닌 곳에 쌓았다 (12-12: 설계 자리에서 16 mm, 2.9°). 로봇은 처음 다시 보기에서 본
    블록으로 탑을 찾아 탑 자리를 바꾸고 응용 자세를 옮긴 뒤(`PlaceTower`), 그 자리에서 빼고 놓으며 판을 끝까지 둔다."""
    import math
    from dataclasses import replace

    from jenga_msgs import PlaceTower
    from jenga_tower import TowerGeometry, carried
    from jenga_tower.params import TowerPlace

    g = setup(NORMAL, "robot")
    there = TowerPlace(
        center=(P.tower.center[0] + 0.015, P.tower.center[1] - 0.012),
        yaw=P.tower.yaw + math.radians(3.0),
        layers=P.tower.layers,
    )
    D = carried(P.tower, there)
    g.world.params = replace(P, tower=there)
    g.world.geom = TowerGeometry(g.world.params)
    for i, T in list(g.world.blocks.items()):
        g.world.blocks[i] = D @ T
    report = play(g)
    placed = asked(g, PlaceTower)
    assert placed, "탑을 찾아 자세를 옮겨야 한다"
    found = report.places[0].place
    assert math.hypot(found.center[0] - there.center[0], found.center[1] - there.center[1]) < 0.001
    assert abs(found.yaw - there.yaw) < math.radians(0.3)
    assert any(m.extracted is not None for m in report.robot_turns), "찾은 자리에서 블록을 뺀다"


def test_the_human_loses_when_no_block_is_left_to_touch() -> None:
    """사람이 뺄 수 있는 층(1~12층)에 블록이 남지 않으면 로봇은 사람 차례를 열지 않고 사람이 진다 (0004의 2)."""
    g = setup(NORMAL, "robot")
    for layer in range(1, 13):
        for index in (-1, 0, 1):
            if (layer, index) != (5, 0):
                i = g.world.block_at(layer, index)
                assert i is not None
                del g.world.blocks[i]
    report = play(g)
    assert report.result is not None
    assert (report.result.loser, report.result.reason) == ("human", "no_candidate")
    assert [m.extracted for m in report.robot_turns] == [(5, 0)]
    assert HUMAN_TURN not in [r for r, _ in g.robot.locks]


def pushes(g: GameFakes) -> list[GuardedLine]:
    return [q for q in asked(g, GuardedLine) if _kind(q) == "push"]


def test_tight_blocks_are_left_until_the_fifth_which_is_pushed_again_slower() -> None:
    g = setup(NORMAL, "robot")
    tight(g, 9.0, 1.0)
    report = play(g)
    first = report.robot_turns[0]
    assert len(first.touched) == 5 and first.extracted == first.touched[-1]
    assert [p.tripped for p in report.probes[:6]] == [True] * 5 + [False]
    assert [q.speed_mm_s for q in pushes(g)[:6]] == [5.0] * 5 + [2.5]
    musts = [q.last_attempt for q in asked(g, SkillRequest) if q.probe is None][:5]
    assert musts == [False] * 4 + [True]


def test_on_hard_the_first_block_must_come_out() -> None:
    g = setup(HARD, "robot")
    tight(g, 9.0, 9.0, 1.0)
    report = play(g)
    first = report.robot_turns[0]
    assert len(first.touched) == 1 and first.extracted == first.touched[0]
    assert [p.tripped for p in report.probes[:3]] == [True, True, False]


def test_a_block_that_never_moves_loses_the_game_on_hard() -> None:
    g = setup(HARD, "robot")
    tight(g, 9.0)
    report = play(g)
    assert report.result is not None and report.result.loser == "robot"
    assert report.result.reason == "stuck"
    assert len(report.probes) == P.push.max_retries + 1
    assert len(report.robot_turns) == 1


def test_a_mistaken_end_of_turn_is_confirmed_and_handed_back() -> None:
    g = setup(NORMAL, "robot", plan=["move", "mistake"])
    report = play(g)
    assert report.mistakes == 1
    assert len(asked(g, ConfirmMove)) == 1
    assert report.robot_turns[2].touched == [], "옮긴 블록이 없으면 두지 않고 다시 넘긴다"
    locks = [r for r, _ in g.robot.locks]
    assert locks[1:4] == [HUMAN_TURN] * 3  # 처음 것은 쌓기를 마친 잠금이다


def test_a_reported_collapse_loses_for_the_side_on_turn() -> None:
    g = setup(NORMAL, "robot", plan=["move", "topple"])
    report = play(g)
    assert report.result is not None
    assert (report.result.loser, report.result.reason) == ("human", "collapse")
    assert report.result.t_ms == g.screen.reports[0]
    assert len(report.robot_turns) == 3 and report.robot_turns[2].touched == []
    assert not asked(g, ConfirmFallen), "알림이 있으면 다시 묻지 않는다"


def test_an_unreported_collapse_is_seen_and_confirmed() -> None:
    g = setup(NORMAL, "human", plan=["topple_silent"])
    report = play(g)
    assert report.result is not None
    assert (report.result.loser, report.result.reason) == ("human", "collapse")
    (confirm,) = asked(g, ConfirmFallen)
    assert len(confirm.blocks) >= 3
    assert len(asked(g, CheckCollapse)) == 1


def test_a_collapse_reported_mid_turn_stops_the_robot_and_it_loses() -> None:
    g = setup(NORMAL, "robot")

    def answer(q: Ask) -> object:
        reply = g.answer(q)
        if isinstance(q, GuardedLine) and _kind(q) == "pull" and not g.screen.reports:
            g.screen.reports.append(g.robot.now_ms())  # 빼는 동안 사람이 "무너졌다"를 누른다
        return reply

    report = play(g, answer)
    assert report.result is not None
    assert (report.result.loser, report.result.reason) == ("robot", "collapse")
    assert report.result.t_ms == g.screen.reports[0]
    (turn,) = report.robot_turns
    assert turn.extracted is not None and turn.placed is None, "다음 솜씨로 가지 않는다"
    assert TAKE_BLOCK in [r for r, _ in g.robot.locks]


def test_a_block_the_robot_drops_off_the_tower_loses_for_the_robot() -> None:
    g = setup(NORMAL, "robot")
    g.world.falls = 1
    g.screen.fell = "robot"
    report = play(g)
    assert report.result is not None
    assert (report.result.loser, report.result.reason) == ("robot", "collapse")
    assert len(report.robot_turns) == 1 and len(asked(g, ConfirmFallen)) == 1


def _kind(q: GuardedLine) -> str:
    """지킴이 있는 직선의 갈래: 밀기(손가락이 블록에 닿아도 된다), 빼기(나가는 직선이 마저 빼기), 탑 위에 놓기."""
    if q.exit_to == q.to:
        return "pull"
    return "push" if q.allowed and q.allowed[0].part == "fingers" else "place"


def first_motion(g: GameFakes, match: str) -> int:
    """멈춤 없이 둔 판에서 match 갈래의 지킴이 있는 직선이 몇 번째 움직임 물음인지 (1부터)."""
    moves = [q for q in g.robot.log if isinstance(q, PathTo | Line | GuardedLine)]
    for n, q in enumerate(moves, start=1):
        if isinstance(q, GuardedLine) and _kind(q) == match:
            return n
    raise AssertionError(f"{match} 움직임이 없다")


@pytest.mark.parametrize(
    ("match", "cause"),
    [("push", "stop"), ("pull", "protective"), ("place", "takeover"), ("pull", "heat")],
)
def test_a_stop_mid_skill_is_recovered_and_the_game_goes_on(match: str, cause: StopCause) -> None:
    clean = setup(NORMAL, "robot")
    play(clean)
    n = first_motion(clean, match)
    g = setup(NORMAL, "robot", stops={n: cause})
    report = play(g)
    assert report.stops == [cause]
    log = g.robot.log
    r = next(k for k, q in enumerate(log) if isinstance(q, Resume))
    assert isinstance(log[r + 1], TakeControl)
    stopped = log[r - 1]
    assert isinstance(stopped, GuardedLine) and stopped.exit_to is not None
    exit_line = log[r + 2]
    assert isinstance(exit_line, Line) and exit_line.to == stopped.exit_to
    first = report.robot_turns[0]
    assert first.extracted is not None and first.placed is not None, "멈춘 차례도 마저 둔다"
    if match == "pull":
        assert first.touched == [first.extracted], "빼다 섰으면 나가는 직선이 빼기를 마친다"
        grips = [q.action for q in log[r:] if isinstance(q, Grip)]
        assert grips[0] == "release", "든 블록을 다시 물지 않고 놓으러 간다"


def test_a_blocked_approach_leaves_the_block_untouched_and_picks_another() -> None:
    """처음 고른 블록으로 가는 길이 막히면(로봇 모듈이 거절) 건드리지 않은 것이라 이 차례에는 다른 블록을 고른다 (0003의 2,
    12-12 시뮬레이션 리허설: 막힘 하나에 판이 죽었다)."""
    from horilab_robot import Blocked, Named
    from jenga_skills.names import push_start

    g = setup(NORMAL, "robot")
    first: list[str] = []

    def answer(q: Ask) -> object:
        if (
            isinstance(q, PathTo)
            and isinstance(q.to, Named)
            and q.to.name.startswith("jenga/밀기/")
            and (not first or q.to.name == first[0])
        ):
            first.append(q.to.name)
            raise Blocked(q, "끝 자세가 막혔다 (시험)")
        return g.answer(q)

    report = play(g, answer)
    assert first and report.blocked, "막힌 길을 남긴다"
    blocked = first[0]
    assert all(
        not (m.touched and push_start(m.touched[0][0], m.touched[0][1], 1) == blocked)
        for m in report.robot_turns[:1]
    )
    assert any(m.extracted is not None for m in report.robot_turns), "다른 블록을 뺀다"


def test_place_starts_with_the_fingers_either_way_still_lay_the_block_on_the_tower() -> None:
    """2026-12-12 리허설 15: 실물 자세 표의 잡기 출발 자세는 손가락이 거의 다 아래로, 놓기 출발 자세는 위·아래가 섞여
    벌어진다. 출발 자세의 도구 x만 따라 놓으면 블록이 도구의 반대쪽에 와 탑 밖에 놓인다. 로봇은 출발 자세의 끝점을
    묻고(`ToolPoses`, 움직이지 않는다) 든 블록과 손가락 쪽이 맞는 놓기 출발 자세만 골라 탑 위에 놓는다."""
    from horilab_msgs import Pose
    from horilab_robot import ToolPoses
    from jenga_tower import TOOL_TURN

    g = setup(NORMAL, "robot")
    for name, pose in list(g.robot.poses.items()):
        if name.startswith("jenga/잡기/") or (
            name.startswith("jenga/놓기/") and name.endswith("/-")
        ):
            g.robot.poses[name] = Pose.from_matrix(pose.to_matrix() @ TOOL_TURN)
    report = play(g)
    assert asked(g, ToolPoses), "출발 자세의 끝점을 묻는다"
    turns = [m for m in report.robot_turns if m.extracted is not None]
    assert turns and all(m.placed is not None for m in turns), "뺀 블록은 다 탑 위에 놓는다"
    assert not any("놓기" in b for b in report.blocked), (
        "손가락 쪽이 반대인 출발 자세로는 가지 않는다"
    )


def test_blocks_that_could_not_be_placed_after_pulling_are_not_pushed() -> None:
    """2026-12-12 리허설 16·17: 4층 가운데는 −쪽 옆−로만 빼는데, 그 문 관계와 맞는 14층 놓기 출발 자세가 없어 밀고 뺀 뒤
    든 블록을 건네고 졌다. 로봇은 블록을 고르기 전에 빼면 놓을 자리가 있는지(잡기 출발 자세의 끝점으로 셈한 문 관계와
    맞는 놓기 출발 자세)를 보고, 없으면 그 블록을 밀지 않는다. 여기서는 표에 옆+ 잡기와 도구 축 + 놓기만 남기고 놓기
    출발 자세의 손가락을 다 반대로 돌렸다 (블록이 대칭이라 다른 도구 축의 놓기는 맞을 수 있어 뺀다)."""
    from horilab_msgs import Pose
    from jenga_skills import Reach
    from jenga_tower import TOOL_TURN

    g = setup(NORMAL, "robot")
    g.reach = Reach.from_names(
        n
        for n in g.reach.names
        if not (n.startswith("jenga/잡기/") and n.endswith("옆-"))
        and not (n.startswith("jenga/놓기/") and n.endswith("/-"))
    )
    for name, pose in list(g.robot.poses.items()):
        if name.startswith("jenga/놓기/"):
            g.robot.poses[name] = Pose.from_matrix(pose.to_matrix() @ TOOL_TURN)
    report = play(g)
    assert report.result is not None and report.result.loser == "robot"
    assert not report.robot_turns[0].touched, "놓을 수 없는 블록은 밀지 않는다"
    assert not asked(g, GuardedLine), "어떤 블록도 밀지 않는다"


def test_a_missed_grab_looks_at_the_out_end_again_from_a_tour_view() -> None:
    """실물 자세 표에는 끝면 보기 자세가 없어, 잡기는 믿는 자세(민 거리)로 문다. 블록이 믿는 것보다 8 mm 덜 나와 있으면
    (12-09 실물: 실제 끝면이 셈보다 6 ~ 8 mm 멀었다) 첫 물기는 빈 곳이다. 못 문 뒤에는 다시 보기 자세에서 나온 끝을 다시
    보고 그 자세로 다시 문다 ([extract] retries)."""
    from jenga_skills import Reach
    from jenga_skills.names import _PATTERNS

    g = setup(NORMAL, "robot")
    g.reach = Reach.from_names(n for n in g.reach.names if not n.startswith("jenga/보기/끝면/"))
    slid: list[str] = []

    def answer(q: Ask) -> object:
        if isinstance(q, PathTo) and not slid:
            m = _PATTERNS["grab"].fullmatch(getattr(q.to, "name", ""))
            if m is not None:
                layer, index = int(m.group(1)), {"-1": -1, "0": 0, "+1": 1}[m.group(2)]
                sign = 1 if m.group(3) == "+" else -1
                i = g.world.block_at(layer, index)
                assert i is not None
                g.world.blocks[i][:3, 3] -= g.world.geom.axis(layer) * sign * 0.008
                slid.append(q.to.name)  # type: ignore[union-attr]
        return g.answer(q)

    report = play(g, answer)
    assert slid, "블록 하나가 믿는 것보다 덜 나와 있다"
    assert report.looks_again and "길이 -8.0" in report.looks_again[0], report.looks_again
    first = report.robot_turns[0]
    assert first.extracted is not None, "다시 본 자세로 물어 뺀다"


def test_blocks_the_real_far_view_misses_stay_in_the_scene() -> None:
    """실물 먼 보기는 탑의 블록을 다 보지 못한다 (12-12 탑 재기 8곳에서 39개 가운데 22개). 못 본 블록을 빠진 것으로 믿으면
    로봇 모듈 장면에서 그 블록이 빠져 길 찾기가 그 자리로 지나가고, 규칙과 놓을 자리가 구멍 난 탑으로 셈한다. 다 보지
    못한 보기(`Seen.complete` 거짓)에서는 못 본 블록을 믿던 자리에 그대로 둔다."""
    from horilab_robot import SceneSet
    from jenga_msgs import Look, Seen
    from jenga_skills import TOWER

    g = setup(NORMAL, "robot")

    def answer(q: Ask) -> object:
        reply = g.answer(q)
        if isinstance(q, Look) and q.what == "whole" and isinstance(reply, Seen):
            # 아래 일곱 층은 보이지 않는다 (가려짐)
            shown = [b for b in reply.blocks if b.pose.xyz_mm[2] > 7 * P.block.thickness * 1e3]
            return reply.model_copy(update={"blocks": shown, "complete": False})
        return reply

    report = play(g, answer)
    towers = [q for q in asked(g, SceneSet) if q.group == TOWER]
    first = towers[0]
    assert len(first.boxes) == 39, "못 본 블록도 장면에 둔다"
    assert any(m.extracted is not None and m.placed is not None for m in report.robot_turns)


def test_looks_without_frames_are_recorded_and_the_game_goes_on() -> None:
    """보기 모듈이 장을 못 받으면(카메라·인식 오류, `LookFailed`) 위험이 아니라 실패다: 다시 보기는 그 자세를 건너뛰고
    (둘레 보기로 본다), 놓은 뒤 맨 위 보기는 실패로 남기고 넘긴다 (jenga CLAUDE.md "큰 방향" 2·3). 전에는 판이 그 자리에서
    죽었다. 여기서는 맨 위를 보는 자세가 늘 장을 못 받는다."""
    from jenga_msgs import Look
    from jenga_skills import LookFailed

    g = setup(NORMAL, "robot")
    failed: list[str] = []

    def answer(q: Ask) -> object:
        if isinstance(q, Look) and q.view.startswith("jenga/보기/위/"):
            failed.append(q.view)
            raise LookFailed(f"{q.view}: 장을 못 받음 (시험)")
        return g.answer(q)

    report = play(g, answer)
    assert len(failed) >= 2 and report.look_errors, "실패로 남긴다"
    assert any(m.extracted is not None and m.placed is not None for m in report.robot_turns)


WATCHED = [(7, -1), (8, 1), (9, -1)]
"""보며 밀기 시험에서 그리퍼 톡 자세를 주는 옆 블록"""


def watched_setup() -> GameFakes:
    """그리퍼 톡 자세가 있는 옆 블록 셋을 더한 가짜 셋. 톡 자세는 탑 위 허공이라 가짜 세상의 블록을 밀지 않고, 걸음
    장의 움직임은 시험이 답한다."""
    from horilab_msgs import Pose
    from jenga_skills import Reach, tap_view

    g = GameFakes(P, rules=NORMAL, first="robot", policies=[*SPECS, PUSH])
    taps = {tap_view(layer, index, sign) for layer, index in WATCHED for sign in (1, -1)}
    g.reach = Reach.from_names(set(g.reach.names) | taps)
    cx, cy = P.tower.center
    for name in taps:
        g.robot.poses[name] = Pose(
            xyz_mm=[cx * 1e3, cy * 1e3, 900.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0]
        )
    return g


def watched_answer(
    g: GameFakes, tight: Callable[[int], bool], blocked: Callable[[int], bool]
) -> Callable[[Ask], object]:
    """톡 자세의 장: 앞 장은 그대로, 걸음 장은 n번째 보며 밀기(tight(n)이면 위층이 과녁과 같이 1 mm, 아니면 과녁만
    걸음마다 0 → 1 → 3 → 5 → 10 mm)로 답한다. blocked(n)이면 그 보며 밀기의 첫 지킴이 직선을 막는다."""
    from horilab_robot import Blocked
    from jenga_msgs import BlockMove, Look, Seen
    from jenga_skills.names import _PATTERNS

    state = {"n": 0, "looks": 0}
    loose = [0.0, 1.0, 3.0, 5.0, 10.0]

    def answer(q: Ask) -> object:
        if isinstance(q, Look) and _PATTERNS["tap"].fullmatch(q.view):
            g.robot.log.append(q)
            if q.what == "before":
                state["n"] += 1
                state["looks"] = 0
                return Seen(t_ms=g.robot.now_ms(), still=True)
            layer = int(_PATTERNS["tap"].fullmatch(q.view).groups()[0])  # type: ignore[union-attr]
            k = state["looks"]
            state["looks"] += 1
            n = state["n"]
            target = 1.0 if tight(n) else loose[min(k, len(loose) - 1)]
            upper = 1.0 if tight(n) else 0.0
            assert q.scene is not None
            moves = []
            for b in q.scene.blocks:
                if b.slot is None:
                    continue
                if b.slot.layer == layer - 1:
                    moves.append(
                        BlockMove(block=b.id, u_mm=0.0, v_mm=0.0, spread_mm=0.1, pixels=5000)
                    )
                elif b.slot.layer == layer + 1:
                    moves.append(
                        BlockMove(block=b.id, u_mm=upper, v_mm=0.0, spread_mm=0.1, pixels=5000)
                    )
            mine = next(
                b.id
                for b in q.scene.blocks
                if b.slot is not None and b.slot.key() == watched_key(q.view)
            )
            moves.append(BlockMove(block=mine, u_mm=target, v_mm=0.0, spread_mm=0.1, pixels=5000))
            return Seen(t_ms=g.robot.now_ms(), still=True, moves=moves)
        if isinstance(q, GuardedLine) and blocked(state["n"]) and state["looks"] == 0 and q.allowed:
            raise Blocked(q, "보며 밀기의 지킴이 직선이 막혔다 (시험)")
        return g.answer(q)

    return answer


def watched_key(view: str) -> tuple[int, int]:
    from jenga_skills.names import _INDEX_OF, _PATTERNS

    m = _PATTERNS["tap"].fullmatch(view)
    assert m is not None
    return int(m.groups()[0]), _INDEX_OF[m.groups()[1]]


PUSH = load_spec(ROOT / "params" / "policies" / "push-0.toml")


def test_watched_pushes_ask_the_push_policy_leave_a_tight_block_and_push_a_loose_one_out() -> None:
    """그리퍼 톡 자세가 있는 옆 블록은 보며 밀고 걸음마다 밀기 정책에 묻는다 (0007의 1, 걸음 2). 첫 블록은 위층이 과녁과
    같이 밀려(빡빡함) 정책이 그만이라 하고 이 시도를 접는다. 다음 블록은 과녁만 움직여 톡 자세에서 갈 수 있는 끝까지 간 뒤
    밀기 자세에서 마저 밀어 빼고 탑 위에 놓는다."""
    from jenga_msgs import PushStepRequest

    g = watched_setup()
    report = play(g, watched_answer(g, tight=lambda n: n == 1, blocked=lambda n: False))
    first = report.robot_turns[0]
    assert report.pushes[0].endswith("stopped, 1걸음"), report.pushes
    assert any(p.split(":")[1].strip().startswith("reached") for p in report.pushes[1:2]), (
        report.pushes
    )
    assert first.touched[0] in WATCHED and first.extracted == first.touched[1], (
        "빡빡한 블록은 두고 다음을 뺀다"
    )
    assert first.placed is not None
    asked_steps = asked(g, PushStepRequest)
    assert (
        asked_steps
        and asked_steps[0].readings == []
        and asked_steps[0].pushed_mm == pytest.approx(-3.0)
    )
    pushes_out = [q for q in asked(g, GuardedLine) if _kind(q) == "push"]
    assert pushes_out, "밀기 자세에서 마저 민다"


def test_a_blocked_grab_keeps_the_game_from_pushing_out_blocks_of_the_same_kind() -> None:
    """빼는 길이 막힌 물기 꼴(층의 홀짝, 자리, 미는 쪽, 무는 쪽)과 같은 꼴의 블록은 그 판에서 더 밀어 내지 않는다 (12-12
    리허설 3: 같은 꼴 넷을 차례로 끝까지 밀고 넷 다 빼는 길이 막혀 38 mm 나온 채 남았다). 여기서는 홀수 층 −1 블록의
    물기가 다 막힌다: 같은 꼴은 한 번씩만 해 본다."""
    from horilab_robot import Blocked, Named, PathTo
    from jenga_skills.names import _INDEX_OF, _PATTERNS, _SIGN_OF

    g = watched_setup()
    inner = watched_answer(g, tight=lambda n: False, blocked=lambda n: False)
    tried: list[tuple[int, int, int]] = []

    def answer(q: Ask) -> object:
        if isinstance(q, PathTo) and isinstance(q.to, Named):
            m = _PATTERNS["grab"].fullmatch(q.to.name)
            if m is not None and int(m.group(1)) % 2 == 1 and _INDEX_OF[m.group(2)] == -1:
                tried.append((int(m.group(1)), _SIGN_OF[m.group(3)], _SIGN_OF[m.group(4)]))
                raise Blocked(q, "빼는 길이 막혔다 (시험)")
        return inner(q)

    report = play(g, answer)
    kinds = [(sign, eta) for _, sign, eta in tried]
    assert tried and len(kinds) == len(set(kinds)), tried
    assert any(b.startswith("빼기 ") for b in report.blocked), report.blocked


def test_a_watched_push_blocked_after_touching_is_a_failed_attempt_and_the_game_goes_on() -> None:
    """보며 밀기에서 블록에 닿은 뒤 지킴이 직선이 막혔다 (12-12 판 2는 이것으로 판이 꺼졌다): 실패한 시도로 남기고 이
    차례에 그 자리를 다시 고르지 않고 이어 간다."""
    g = watched_setup()
    report = play(g, watched_answer(g, tight=lambda n: False, blocked=lambda n: n == 1))
    first = report.robot_turns[0]
    assert any("닿은 뒤" in b for b in report.blocked), report.blocked
    assert (
        len(first.touched) >= 2
        and first.extracted is not None
        and first.extracted != first.touched[0]
    )
