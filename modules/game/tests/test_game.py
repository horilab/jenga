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
