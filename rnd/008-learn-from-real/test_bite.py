"""무는 순간의 시험 (`extract.Attempt.bite`): 12-27 실물에서 위층이 딸려 온 까닭(손가락이 블록을 제 각도로 돌린다)이 트윈에 원인으로 들어 있다."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_ways as pw  # noqa: E402
import tower_world as tw  # noqa: E402
from test_pull_ways import bitten, record, two_frames  # noqa: E402, F401


def held(
    r: pw.Record,
    off: float = 0.0,
    side: float = 1.0,
) -> ex.Attempt:
    """손이 블록보다 off도 기운 채(+면 나온 끝을 들려고 한다) 오므린 시도."""
    hidden = r.hidden | {"high_mm": 0.0, "roll_off": off, "roll_bias": 0.0, "side": side}
    at = pw.restored(replace(r, hidden=hidden), ex.Traces.load())
    at.bite()
    at._note(ex.GRIP)
    assert not at.done
    return at


def test_the_hand_stands_as_the_block_lies(record: pw.Record) -> None:  # noqa: F811
    """나온 끝이 처진 블록에는 손도 그만큼 낮게, 그만큼 숙여 선다. 남은 차(`roll_off`)는 그 위에 얹힌다."""
    at = pw.restored(record, ex.Traces.load())
    out = ex.flat(record.held[at.slot][:3, 0])
    T = record.held[at.slot].copy()
    tip = np.radians(3.0)
    across = np.cross(out, at.up)
    turn = np.cos(tip) * np.eye(3) + (1 - np.cos(tip)) * np.outer(across, across)
    turn -= np.sin(tip) * np.cross(np.eye(3), across)  # out이 아래로 간다
    turn = turn if (turn @ out)[2] < 0 else turn.T
    T[:3, :3] = turn @ T[:3, :3]
    along = T[:3, 0] * np.sign(T[:3, 0] @ out)
    for side in (1.0, -1.0):
        at.hidden |= {"side": side, "high_mm": 0.0, "toward_deg": 0.0, "past_mm": 0.0}
        R, where = at.grasp(T, 0.0)
        assert abs(float(R[:, 1] @ along)) == pytest.approx(1.0, abs=1e-6)
        way = where - T[:3, 3]
        reach = tw.LENGTH / 2 - at.hidden["bite_mm"] * 1e-3
        assert way == pytest.approx(along * reach - at.up * ex.LOW_MM * 1e-3, abs=1e-7)
        R, _ = at.grasp(T, 1.0)
        got = R[:, 1] * np.sign(R[:, 1] @ out)
        assert np.degrees(np.arcsin(got[2])) == pytest.approx(-3.0 + 1.0, abs=1e-6)


def test_pads_turn_the_block_they_hold_askew(record: pw.Record) -> None:  # noqa: F811
    """기운 손가락이 오므리면 블록이 그 각도로 돈다 (실물 물기 다섯 가운데 넷에서 남은 차의 0.6 ~ 1.4배로 돌았다)."""
    straight = held(record).pitch
    assert abs(straight) < 0.25
    for side in (1.0, -1.0):
        assert held(record, 1.2, side).pitch == pytest.approx(1.0, abs=0.45)
        assert held(record, -1.2, side).pitch == pytest.approx(-1.0, abs=0.45)


def test_turning_the_hand_brings_the_block_back(record: pw.Record) -> None:  # noqa: F811
    for side in (1.0, -1.0):
        at = held(record, -1.2, side)
        was = at.pitch
        at.roll(-was)
        assert abs(at.pitch) < 0.5 * abs(was)


def test_what_the_program_leaves_when_it_squares_up() -> None:
    """판 프로그램은 읽은 차가 문턱 안이면 그대로 오므린다: 읽기의 치우침만이 아니라 문턱만큼의 차도 남는다."""
    assert ex.squared(1.0, 0.0, 1.5) == 1.0
    assert ex.squared(2.0, 0.3, 1.5) == pytest.approx(-0.3)
    assert ex.squared(1.0, 0.3, 0.3) == pytest.approx(-0.3)
    assert ex.squared(-1.0, 0.3, 0.3, aim=0.8) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    draws = [ex.roll_of(rng) for _ in range(4000)]
    now, tight = (
        np.std([ex.squared(d["roll_off"], d["roll_bias"], c) for d in draws])
        for c in (ex.CLOSE_DEG, 0.3)
    )
    assert tight == pytest.approx(0.7, abs=0.05) and now > tight + 0.1


def pressed(at: ex.Attempt) -> float:
    """두 손가락이 누르는 힘의 평균 [N]: 서보 하나가 두 손가락을 같이 움직여, 실물에서 아는 것은 합뿐이다."""
    return float(np.abs(at.w.data.actuator_force[:2]).mean())


def test_a_light_bite_stops_at_its_force_and_turns_the_block_less(record: pw.Record) -> None:  # noqa: F811
    """힘을 적어 주면 그 힘에서 선다. 약하게 물면 기운 손가락이 블록을 덜 돌린다: 돌리는 힘은 무는 힘에 패드의 너비를 곱한 것까지다."""
    turned = {}
    for newton in (None, 3.0):
        hidden = record.hidden | {
            "high_mm": 0.0,
            "roll_off": -1.4,
            "roll_bias": 0.0,
            "pinch": 1.0,
        }
        at = pw.restored(replace(record, hidden=hidden), ex.Traces.load())
        at.pinch = newton
        at.bite()
        at._note(ex.GRIP)
        assert not at.done
        turned[newton] = at.pitch
        if newton:
            assert pressed(at) == pytest.approx(newton, rel=0.15)
        else:
            assert pressed(at) > 5.0
    assert abs(turned[3.0]) < 0.7 * abs(turned[None])


def test_a_light_bite_is_not_the_same_force_every_time(record: pw.Record) -> None:  # noqa: F811
    """실물 서보는 힘을 어림으로만 안다 (부하 한 눈금이 0.8 %이고 톱니에 마찰이 있다): 시키는 힘은 같아도 시도마다 다르게 문다."""
    for share in (0.6, 1.5):
        hidden = record.hidden | {"high_mm": 0.0, "pinch": share}
        at = pw.restored(replace(record, hidden=hidden), ex.Traces.load())
        at.pinch = 3.0
        at.bite()
        assert pressed(at) == pytest.approx(3.0 * share, rel=0.15)
    draws = [ex.roll_of(np.random.default_rng(i))["pinch"] for i in range(2000)]
    low, middle, high = np.percentile(draws, [5, 50, 95])
    assert middle == pytest.approx(1.0, abs=0.05)
    assert 0.5 < low < 0.7 and 1.5 < high < 1.8


def test_an_old_record_draws_its_roll_from_its_seed(record: pw.Record) -> None:  # noqa: F811
    """2026-12-27까지의 기록에는 이 값이 없다: 되살릴 때마다 같은 값을, 시도마다 다른 값을 쓴다."""
    traces = ex.Traces.load()
    drawn = ("roll_off", "roll_bias", "pinch")
    old = {k: v for k, v in record.hidden.items() if k not in drawn}
    a, b = (pw.restored(replace(record, hidden=old), traces).hidden for _ in range(2))
    c = pw.restored(replace(record, hidden=old, attempt=2), traces).hidden
    assert all(a[k] == b[k] and a[k] != c[k] for k in drawn)
    rng = np.random.default_rng([record.seed, record.attempt, 27])
    # 힘은 두 각 뒤에 뽑는다: 앞서 견준 물기의 기운 양이 그대로다
    assert a["roll_off"] == float(rng.normal(0.0, ex.ROLL_OFF_DEG))


def test_the_eyes_see_how_far_the_hand_fell_short() -> None:
    """손이 관절로 셈한 만큼 가지 못하면(당기는 힘에 팔이 휜다) 모든 면이 그만큼 같이 따라온 것처럼 읽힌다."""

    def read(went: float) -> float:
        at = two_frames({}, 4.0, went)
        told = [ex.Around(np.random.default_rng(i)).faces(at) for i in range(60)]  # type: ignore[arg-type]
        return float(np.mean([v for t in told for v in t.values()]))

    assert read(4.0) == pytest.approx(0.0, abs=0.1)
    assert read(2.5) == pytest.approx(1.5, abs=0.1)


def test_the_name_of_a_way_says_how_the_hand_is_squared() -> None:
    assert pw.squaring("program") == ("program", ex.CLOSE_DEG, 0.0, None)
    assert pw.squaring("program@0.3") == ("program", 0.3, 0.0, None)
    net = "pull=D:/a/pull-1/q.npz"
    assert pw.squaring(f"{net}@0.3+0.8") == (net, 0.3, 0.8, None)
    assert pw.squaring("unroll@~3") == ("unroll", ex.CLOSE_DEG, 0.0, 3.0)
    assert pw.squaring("unroll@0.3+0.8~1.5") == ("unroll", 0.3, 0.8, 1.5)
    assert pw.label("pull=D:/a/pull-1/q.npz@0.3+0.8") == "pull-1@0.3+0.8"
    assert pw.label("program@0.3") == "program@0.3"


def test_a_hand_that_unrolls_levels_the_block_before_it_pulls(
    record: pw.Record,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ex.Around, "said", lambda *_: "")
    at = held(record, -1.4)
    was = at.pitch
    assert was < -0.7
    way = pw.WAYS["unroll"]()
    way(at, np.random.default_rng(0))
    assert at.sent == 3.0 and abs(at.pitch) < 0.6 * abs(was)


def test_a_pressed_block_is_raised_not_lowered(record: pw.Record) -> None:  # noqa: F811
    """12-27 run5b: 나온 끝이 눌려 있는데 위층이 따라오자 손을 더 낮춰 더 눌렀다."""
    pressed = held(record, -1.4)
    assert ex.lift_mm(pressed.reads) < 0.0
    pw.Both().lower(pressed, 0.5)
    assert pressed.nudge > 0.0
    lifted = bitten(record, 1.5)
    assert ex.lift_mm(lifted.reads) > 0.4
    pw.Both().lower(lifted, 0.5)
    assert lifted.nudge == -0.5


def test_a_player_can_pull_by_any_way() -> None:
    """탑째로 두는 견줌(`extract.py run --who`)도 물기 견줌과 같은 이름으로 당기는 법을 고른다."""
    rng = np.random.default_rng(0)
    player = ex.chooser("rule|middle|way=unroll@0.3", rng)
    assert isinstance(player, ex.Parts) and player.pull is not None
    assert isinstance(player.pull(), pw.Unroll) and player.squaring == (0.3, 0.0, None)
    now = ex.chooser("rule|middle|program", rng)
    assert isinstance(now, ex.Parts) and now.pull is ex.Program
    assert now.squaring == (ex.CLOSE_DEG, 0.0, None)
