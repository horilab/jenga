"""먼저 꽉 물어 손을 맞추는 법의 시험 (`pull_ways.Flush`): 위층이 딸려 오는 까닭인 "손과 블록이 어긋난 각"을 그 블록에서 재어 없앤다."""

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_ways as pw  # noqa: E402
from test_bite import pressed  # noqa: E402
from test_pull_ways import record  # noqa: E402, F401


def bitten(
    r: pw.Record, side: float, newton: float | None = None
) -> tuple[ex.Attempt, tuple[float, float]]:
    """손이 0.6 mm 높고 1.4° 숙은 채 문 시도 (문턱 안이라 판 프로그램이 그대로 무는 어긋남)와, 오므리기 바로 앞에 손에 달린 눈이 읽은 것."""
    hidden = r.hidden | {
        "high_mm": 0.6,
        "roll_off": -1.4,
        "roll_bias": 0.0,
        "pinch": 1.0,
        "side": side,
    }
    at = pw.restored(replace(r, hidden=hidden), ex.Traces.load())
    at.pinch = newton
    seen: list[tuple[float, float]] = []
    high = at._ends

    def ends() -> float:  # 오므리기 앞뒤에 한 번씩 부른다
        seen.append(pw.in_palm(at))
        return high()

    at._ends = ends  # type: ignore[method-assign]
    at.bite()
    del at._ends
    at._note(ex.GRIP)
    assert not at.done and len(seen) == 2
    return at, seen[0]


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_firm_bite_shows_where_the_block_sits_flush(
    record: pw.Record,  # noqa: F811
    side: float,
) -> None:
    """꽉 문 블록은 손가락 가운데에, 손가락과 나란히 앉는다: 손에 달린 눈에는 어긋남이 0으로 읽히고, 풀면 처음 어긋남이 그대로 읽힌다."""
    at, (low, askew) = bitten(record, side)
    assert low < -0.35 and askew > 0.9, "손이 높으면 블록은 낮게, 손이 숙었으면 블록은 들려 보인다"
    high, deg = pw.in_palm(at)
    assert abs(high) < 0.15 and abs(deg) < 0.25
    at.w.close_to(at.clear, 0.01)
    at._settle()
    assert pw.in_palm(at) == pytest.approx((low, askew), abs=0.1)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_flush_bite_leaves_the_block_as_it_lay(
    record: pw.Record,  # noqa: F811
    side: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """꽉 물어 본 자리에 손을 맞추고 약하게 다시 물면, 블록은 거의 돌지 않고 손도 어긋나 있지 않다. 그냥 약하게 물면 손은 어긋난 채다."""
    monkeypatch.setattr(ex.Around, "said", lambda *_: "")
    monkeypatch.setattr(pw, "PALM_READ", (0.0, 0.0))
    light, _ = bitten(record, side, 3.0)
    left = pw.in_palm(light)[1]
    assert abs(left) > 0.7, "약하게만 물면 블록이 손가락에 덜 붙어, 손이 어긋난 채 남는다"
    at, _ = bitten(record, side)
    way = pw.WAYS["flush"]()
    assert isinstance(way, pw.Flush)
    way(at, np.random.default_rng(0))
    assert at.sent == 3.0 and not at.done
    assert way.fit is not None
    high, deg = way.fit
    assert abs(high) < 0.15 and abs(deg) < 0.25
    assert abs(pw.in_palm(at)[1]) < 0.35 * abs(left)
    assert abs(at.pitch) < 0.4
    assert pressed(at) == pytest.approx(3.0, rel=0.35)


def test_the_hand_is_lined_up_with_a_coarse_arm(
    record: pw.Record,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """실물 팔은 시킨 만큼 정확히 가지 않는다 (서보 한 칸이 손끝에서 0.46 mm다): 옮긴 뒤 다시 읽어, 맞을 때까지 세 번까지 옮긴다."""
    monkeypatch.setattr(pw, "PALM_READ", (0.0, 0.0))
    monkeypatch.setattr(pw, "HAND_STEP", (0.25, 0.1))
    left, moves = [], []
    for seed in range(6):
        at, _ = bitten(record, 1.0)
        at.rng = np.random.default_rng(seed)
        asked: list[float] = []
        turn = at.roll

        def roll(deg: float, asked: list[float] = asked, turn: Any = turn) -> None:
            asked.append(deg)
            turn(deg)

        at.roll = roll  # type: ignore[method-assign]
        way = pw.Flush(lambda *_: None)
        way.line_up(at)
        assert way.fit is not None
        left.append(way.fit)
        moves.append(len(asked))
    assert max(moves) > 1 and max(moves) <= 3, "거친 팔이면 한 번에 안 맞는 때가 있다"
    high, deg = np.abs(np.array(left)).T
    assert np.median(high) < pw.FIT_MM + 0.05 and np.median(deg) < pw.FIT_DEG + 0.1


@pytest.mark.parametrize("name", ["flush", "flush-on"])
def test_a_player_can_bite_flush(name: str) -> None:
    """탑째로 두는 견줌도 같은 이름으로 고른다. 처음에는 꽉 물어야 하므로 무는 힘은 이름에 붙이지 않는다."""
    player = ex.chooser(f"rule|middle|way={name}", np.random.default_rng(0))
    assert isinstance(player, ex.Parts) and player.pull is not None
    assert isinstance(player.pull(), pw.Flush)
    assert player.squaring == (ex.CLOSE_DEG, 0.0, None)
    assert player.pull() is not player.pull()


def test_after_lining_up_it_pulls_on_without_letting_go() -> None:
    """flush-on은 손을 맞춘 뒤 규칙대로 낮추고 되돌리되, 위층이 따라온다고 놓지는 않는다."""
    way = pw.WAYS["flush-on"]()
    assert isinstance(way, pw.Flush) and way.newton == 3.0
    assert getattr(way.then, "base", "") == "unroll-on"
