"""당기기의 칸과 손짓 (`pull_cells.py`)의 시험: 물리 없이, 손짓마다 시키는 움직임과 적어 두는 것이 맞는지."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_cells as pc  # noqa: E402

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
