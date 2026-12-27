"""당기기의 칸과 손짓 (`pull_cells.py`)의 시험: 물리 없이, 손짓마다 시키는 움직임과 적어 두는 것이 맞는지."""

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_cells as pc  # noqa: E402
import senses as sn  # noqa: E402

CELL = pc.CELLS.index


def bitten(rise: float = 0.0, tilt: float = 0.0, flex: float = 0.4) -> pc.Pull:
    pull = pc.Pull(layer=7, side=0.0, bitten=38.7, above=0.3, flex=flex)
    pull.saw(None, rise, tilt)
    return pull


def test_it_stops_where_the_run_program_stops() -> None:
    """서는 데는 트윈으로 옮긴 실물 판 프로그램(`extract.Program`)과 같다."""
    way = ex.Program()
    for total in (32.3, 41.0, 24.0, 12.0):
        way.total, sent = total, 0.0
        while total - sent > 0.6:
            assert pc.next_step(sent, total) == pytest.approx(way.step_mm(sent))
            sent += pc.next_step(sent, total)


def test_the_cells_hold_what_was_seen() -> None:
    pull = bitten(rise=-0.8, tilt=-1.1)
    x = pull.cells()
    assert x.shape == (len(pc.CELLS),) and np.isfinite(x).all()
    assert (x[CELL("sent")], x[CELL("left")]) == (0.0, pytest.approx(32.3))
    assert (x[CELL("rise")], x[CELL("tilt")]) == (pytest.approx(-0.8), pytest.approx(-1.1))
    assert pull.order(pc.STRAIGHT) == pc.Order(run=3.0)
    pull.saw({"+1 out": 2.0, "-1 out": 1.8}, -1.3, -1.2)
    pull.order(pc.STRAIGHT)
    pull.saw({"+1 out": 4.8}, -1.7, -1.4)
    x = pull.cells()
    assert (x[CELL("sent")], x[CELL("run")], x[CELL("stops")]) == (7.0, 4.0, 2.0)
    assert (x[CELL("now +1 out")], x[CELL("sum +1 out")]) == (
        pytest.approx(4.8),
        pytest.approx(6.8),
    )
    assert (x[CELL("saw -1 out")], x[CELL("sum -1 out")]) == (0.0, pytest.approx(1.8))
    assert bitten(flex=math.nan).cells()[CELL("saw flex")] == 0.0


def test_only_the_end_faces_next_to_the_block_are_learned_from() -> None:
    """두 층 떨어진 면은 실물 장에서 거의 안 읽힌다 (12-27): 읽혀 와도 칸에 넣지 않는다."""
    assert pc.FACES == ("+1 out", "+1 mid", "-1 out", "-1 mid")
    pull = bitten()
    pull.order(pc.STRAIGHT)
    pull.saw({"+2": 3.0, "+1 out": 1.0}, 0.0, 0.0)
    assert pull.got == {"+1 out": 1.0} and pull.sum["+1 out"] == 1.0
    assert not [c for c in pc.CELLS if "2" in c]


def test_a_block_pushed_in_an_earlier_game_has_no_push_to_remember() -> None:
    """앞 판에서 밀어 둔 블록은 밀 때 본 것이 없다: 그 칸 셋을 비운 것과 같다."""
    x = pc.Pull(layer=7, side=0.0, bitten=42.0, above=0.0, flex=math.nan).cells()
    assert [x[CELL(c)] for c in pc.FROM_PUSH] == [0.0, 0.0, 0.0]
    assert pc.FROM_PUSH == ("above", "flex", "saw flex")


def test_a_turned_block_is_turned_back_without_pulling() -> None:
    pull = bitten(tilt=-1.2)
    assert pull.mask()[pc.SQUARE]
    assert pull.order(pc.SQUARE) == pc.Order(roll=1.2)
    pull.saw(None, 0.0, 0.05)
    assert pull.sent == 0.0 and pull.rolled == 1.2 and not pull.mask()[pc.SQUARE]
    far = bitten(tilt=-5.0)
    assert far.order(pc.SQUARE).roll == pc.SQUARE_MOST_DEG


def test_height_is_set_in_place_first_and_along_the_way_later() -> None:
    pull = bitten(rise=0.9)
    assert pull.order(pc.LEVEL) == pc.Order(lift=pytest.approx(-0.9), run=3.0)  # type: ignore[arg-type]
    pull.saw({}, -0.4, 0.0)
    assert pull.order(pc.LEVEL) == pc.Order(climb=pytest.approx(0.4), run=4.0)  # type: ignore[arg-type]
    assert pull.nudge == pytest.approx(-0.5)


def test_putting_it_back_starts_over() -> None:
    pull = bitten(rise=0.3)
    assert not pull.mask()[pc.BACK_LOW]
    pull.order(pc.STRAIGHT)
    pull.saw({"+1 out": 2.9}, 0.3, 0.6)
    assert pull.mask()[[pc.BACK_LOW, pc.BACK_HIGH, pc.BACK_SQUARE]].all()
    assert pull.order(pc.BACK_SQUARE) == pc.Order(back=True, roll=pytest.approx(-0.6))  # type: ignore[arg-type]
    assert (pull.sent, pull.run, pull.tries) == (0.0, 0.0, 1)
    assert not pull.got and not any(pull.sum.values())
    pull.order(pc.STRAIGHT)
    pull.saw({}, 0.3, 0.0)
    assert pull.order(pc.BACK_LOW) == pc.Order(back=True, lift=-0.5)
    pull.tries = pc.TRIES_MOST
    pull.order(pc.STRAIGHT)
    assert not pull.mask()[pc.BACK_LOW]


def test_the_hand_keeps_within_its_limits() -> None:
    pull = bitten()
    pull.nudge, pull.rolled = -pc.DEEPEST_MM, pc.ROLLED_MOST_DEG
    m = pull.mask()
    assert not m[pc.LOWER] and m[pc.HIGHER] and not m[pc.NOSE_UP] and m[pc.NOSE_DOWN]
    pull.saw(None, 1.0, -1.0)
    assert pull.order(pc.LEVEL).lift == 0.0 and pull.order(pc.SQUARE).roll == 0.0


def test_the_rest_goes_in_one_run() -> None:
    pull = bitten()
    assert pull.order(pc.REST) == pc.Order(run=pytest.approx(32.3))  # type: ignore[arg-type]
    assert pull.sent == pytest.approx(pull.total)
    assert pull.order(pc.STRAIGHT).run == 3.0  # 셈한 만큼 당겼는데 덜 나왔다


ALL = {"+1 out": 2.9, "+1 mid": 2.8, "-1 out": 0.1, "-1 mid": 0.0}
"""3 mm를 당겼더니 위층이 다 따라왔다"""
ONE = {"+1 out": 2.9, "+1 mid": 0.1, "-1 out": 0.1, "-1 mid": 0.0}
"""한 블록만 따라왔다"""


def test_the_rule_is_told_by_what_the_cells_have_seen() -> None:
    """되돌리기 규칙(`pull_ways.Unroll`)은 물리를 모르고 본 것만으로 고른다: 트윈과 실물 판이 같은 규칙을 쓴다. 각을 한 번 되돌리고, 위층이 따라오면
    도로 넣고 낮춘 뒤 다시 한 번 되돌리고, 세 번 낮춰도 다 따라오면 놓고 한 블록만 따라오면 그냥 뺀다."""
    pull = bitten(tilt=-1.2)
    assert pull.ruled() == pc.SQUARE
    pull.order(pc.SQUARE)
    pull.saw(None, 0.0, -0.6)  # 덜 되돌아갔어도 두 번 되돌리지는 않는다
    assert pull.ruled() == pc.STRAIGHT
    pull.saw(None, 0.8, -0.6)
    assert pull.ruled() == pc.LEVEL
    pull.order(pc.STRAIGHT)
    pull.saw(ALL, 0.0, 0.0)
    assert pull.said == "all" and pull.ruled() == pc.BACK_LOW
    pull.order(pc.BACK_LOW)
    pull.saw(None, 0.0, -1.0)
    assert pull.said == "" and pull.ruled() == pc.SQUARE
    pull.order(pc.STRAIGHT)
    pull.saw({n: 0.1 for n in ALL}, 0.0, 0.0)
    assert pull.said == "" and pull.ruled() == pc.STRAIGHT
    pull.tries = pc.TRIES_MOST
    for faces, act in ((ALL, pc.LET_GO), (ONE, pc.STRAIGHT)):
        pull.order(pc.STRAIGHT)
        pull.saw(faces, 0.0, 0.0)
        assert pull.said and pull.ruled() == act


def test_a_rule_that_goes_on_never_lets_go() -> None:
    """놓을 때를 배우는 바탕(`unroll-on`): 세 번 낮춰도 위층이 다 따라오는 데서 놓지 않고 곧게 이어 간다. 나머지는 되돌리기 규칙과 같다."""
    pull = bitten(tilt=-1.2)
    assert pull.ruled("unroll-on") == pull.ruled("unroll") == pull.ruled() == pc.SQUARE
    pull.order(pc.STRAIGHT)
    pull.saw(ALL, 0.0, 0.0)
    assert pull.ruled("unroll-on") == pull.ruled() == pc.BACK_LOW
    pull.tries = pc.TRIES_MOST
    assert (pull.ruled(), pull.ruled("unroll-on")) == (pc.LET_GO, pc.STRAIGHT)


def test_what_followed_is_forgotten_once_it_is_put_back() -> None:
    """조금씩 따라온 것은 합쳐서 본다. 도로 넣으면 처음부터 센다."""
    little = {"+1 out": 1.2, "+1 mid": 0.0, "-1 out": 0.0, "-1 mid": 0.0}
    pull = bitten()
    pull.order(pc.STRAIGHT)
    pull.saw(little, 0.0, 0.0)
    assert pull.said == ""
    pull.order(pc.BACK_SQUARE)
    pull.saw(None, 0.0, 0.0)
    pull.order(pc.STRAIGHT)
    pull.saw(little, 0.0, 0.0)
    assert pull.said == ""
    pull.order(pc.STRAIGHT)
    pull.saw(little | {"+1 out": 1.6}, 0.0, 0.0)
    assert pull.said == "one"


def gains(
    folder: Path,
    margin: float = 0.15,
    spread: float = 0.0,
    base: Any = "unroll",
    tried: Any = None,
    **gain: float,
) -> Path:
    """늘 같은 이득을 말하는 망 둘 (손짓의 이름 → 이득)."""
    n = len(pc.CELLS) + len(pc.ACTS)
    kept: dict[str, object] = {"nets": 2, "layers": 1, "mean": np.zeros(n), "scale": np.ones(n)}
    for k in range(2):
        b = np.array([gain.get(str(i), -1.0) for i in range(len(pc.ACTS))])
        kept |= {f"w{k}_0": np.zeros((len(pc.ACTS), n)), f"b{k}_0": b + (spread if k else -spread)}
    kept |= {"base": base, "margin": margin, "doubt": 1.0}
    kept["cells"] = json.dumps([*pc.CELLS, *pc.RULED])
    if tried is not None:
        kept["tried"] = np.isin(np.arange(len(pc.ACTS)), tried)
    np.savez(folder / "q.npz", **kept)  # type: ignore[arg-type]
    return folder / "q.npz"


def test_a_gesture_nobody_tried_is_never_made(tmp_path: Path) -> None:
    """배운 자료에 없는 손짓의 이득은 모른다: 망이 무엇이라 하든 고르지 않는다. 이득이 같으면 규칙을 따른다."""
    rng = np.random.default_rng(0)
    nothing = {str(a): 0.0 for a in range(len(pc.ACTS))}

    def act(**more: Any) -> int:
        file = gains(tmp_path, margin=0.0, **(nothing | more))
        return pc.chosen(sn.QPolicy(file), bitten(tilt=-1.2), rng)

    low, let = {str(pc.LOWER): 0.9}, {str(pc.LET_GO): 0.2}
    assert act() == pc.SQUARE and act(**low) == pc.LOWER
    assert act(tried=(pc.LET_GO,), **low) == pc.SQUARE
    assert act(tried=(pc.LET_GO,), **(low | let)) == pc.LET_GO


def test_it_leaves_the_rule_only_for_a_gain_beyond_the_margin(tmp_path: Path) -> None:
    """규칙에서 벗어날 이득을 배운 망(`pull_fork.py`): 이득이 여유를 넘을 때만, 할 수 있는 손짓으로만 벗어난다. 망들이 갈리면 그만큼 낮춰 본다."""
    rng = np.random.default_rng(0)
    low, back = str(pc.LOWER), str(pc.BACK_LOW)

    def act(pull: pc.Pull, **told: float) -> int:
        return pc.chosen(sn.QPolicy(gains(tmp_path, **told)), pull, rng)

    assert act(bitten(), **{low: 0.2}) == pc.LOWER
    assert act(bitten(), **{low: 0.1}) == pc.STRAIGHT
    assert act(bitten(tilt=-1.2), **{low: 0.1}) == pc.SQUARE
    assert act(bitten(), **{back: 0.9}) == pc.STRAIGHT  # 아직 도로 넣을 것이 없다
    assert act(bitten(), spread=0.1, **{low: 0.2}) == pc.STRAIGHT


def test_a_net_measures_its_gain_from_the_rule_it_was_taught_with(tmp_path: Path) -> None:
    """이어 가는 바탕으로 배운 망은 놓을 이득이 여유를 넘을 때만 놓는다: 넘지 않으면 이어 간다."""
    rng = np.random.default_rng(0)
    for gain, want in ((0.1, pc.STRAIGHT), (0.2, pc.LET_GO)):
        pull = bitten()
        pull.order(pc.STRAIGHT)
        pull.saw(ALL, 0.0, 0.0)
        pull.tries = pc.TRIES_MOST
        net = sn.QPolicy(gains(tmp_path, base="unroll-on", **{str(pc.LET_GO): gain}))
        assert pc.chosen(net, pull, rng) == want


def test_the_gain_net_knows_what_the_rule_would_do() -> None:
    """규칙에 견준 이득이니, 망은 규칙이 고를 손짓도 본다."""
    x = bitten(tilt=-1.2).cells()
    seen = pc.with_rule(x, pc.SQUARE)
    assert seen.shape == (len(pc.CELLS) + len(pc.ACTS),) and (seen[: len(x)] == x).all()
    assert np.flatnonzero(seen[len(x) :]).tolist() == [pc.SQUARE]
