"""당기기 단계를 실물 판 프로그램의 눈으로 읽는 것의 시험 (`senses.Senses(eyes="real")`).

실물 판 프로그램(갈래 007 `tower_grip.Around.step`)은 당기는 걸음마다 앞 장과 견줘 위아래 층이 따라온 양만 읽는다: 걸음이
`CLEAR_RUN_MM`보다 길면 못 읽고, 블록과 옆 블록은 당기는 동안 재지 않는다. 트윈의 읽기가 실물 걸음을 옮긴 것
(`real_judge.pull_part`)과 같은 짜임인지, 옵션을 주지 않으면 전과 똑같은지를 지킨다. 물리를 돌리지 않는다."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import real_judge as rj  # noqa: E402
import senses as sn  # noqa: E402

F = NDArray[np.float64]
R = sn.READ.index
PUSHES = 6
SENT = [0.0, 3.0, 6.0, 14.0, 17.0]
ABOVE = [1.0, 1.5, 1.7, 4.2, 4.4]
BELOW = [0.2, 0.2, 0.3, 0.3, 0.3]
"""3 mm 걸음 둘, 8 mm 걸음 하나(그 사이에 위층이 2.5 mm 끌려왔다), 3 mm 걸음 하나. 첫 줄은 문 뒤다"""


def truth(sent: list[float], above: list[float], below: list[float]) -> F:
    """참값의 줄들: 밀기 여섯 걸음 뒤에 당기기 줄들. 위아래 층은 미는 동안 가만히 있고, 옆 블록은 당기는 동안 2 mm 간다."""
    c = ex.COLS.index
    rows = np.zeros((PUSHES + len(sent), len(ex.COLS)))
    rows[:PUSHES, c("phase")] = sn.PUSHING
    rows[:PUSHES, c("sent")] = rows[:PUSHES, c("went")] = 3.0 + 4.0 * np.arange(PUSHES)
    rows[:PUSHES, c("block")] = 4.0 * np.arange(PUSHES)
    rows[PUSHES:, c("phase")] = sn.PULLING
    rows[PUSHES:, c("sent")] = rows[PUSHES:, c("went")] = sent
    rows[PUSHES:, c("block")] = rows[PUSHES - 1, c("block")] + np.asarray(sent)
    rows[PUSHES:, c("above")] = above
    rows[PUSHES:, c("below")] = below
    rows[PUSHES:, c("beside")] = 2.0
    rows[PUSHES:, c("width")] = 16.6
    return rows


def real_eyes(seed: int, pull_step: float = 0.0, pull_lost: float = 0.0) -> sn.Senses:
    """실물 눈. 재는 잡음은 따로 주지 않으면 없다: 짜임만 본다."""
    noise = replace(sn.Noise(), pull_step=pull_step, pull_lost=pull_lost)
    return sn.Senses(np.random.default_rng(seed), noise, eyes="real")


def levels(push: F) -> dict[str, float]:
    """밀기 끝에 읽은 값 (끝 세 걸음의 가운데: 값 망의 칸과 `real_judge.pull_part`가 보는 것)."""
    return {k: sn._mid(push[-3:, R(k)]) for k in ("above", "below", "beside")}


def test_real_eyes_read_only_what_followed_on_short_pull_steps() -> None:
    out = real_eyes(3).read(truth(SENT, ABOVE, BELOW), ex.COLS)
    push, pull = out[:PUSHES], out[PUSHES:]
    level = levels(push)
    # 문 뒤의 줄은 밀기 끝에 읽은 값이다. 그 뒤로 짧은 걸음에서 따라온 양만 더해 가고, 8 mm 걸음은 못 읽는다
    assert pull[:, R("above")] - level["above"] == pytest.approx([0.0, 0.5, 0.7, 0.7, 0.9])
    assert pull[:, R("below")] - level["below"] == pytest.approx([0.0, 0.0, 0.1, 0.1, 0.1])
    # 블록과 옆 블록은 당기는 동안 재지 않는다
    assert np.isnan(pull[:, R("block")]).all()
    assert pull[:, R("beside")] == pytest.approx(level["beside"])


def test_a_step_as_long_as_the_eye_can_tell_is_still_read() -> None:
    far = sn.CLEAR_RUN_MM
    out = real_eyes(3).read(truth([0.0, far, 2 * far + 0.1], [0.0, 1.0, 3.0], [0.0] * 3), ex.COLS)
    level = levels(out[:PUSHES])
    assert out[PUSHES:, R("above")] - level["above"] == pytest.approx([0.0, 1.0, 1.0])


def test_the_default_eyes_and_the_push_reads_stay_as_they_were() -> None:
    rows = truth(SENT, ABOVE, BELOW)
    old = sn.Senses(np.random.default_rng(3)).read(rows, ex.COLS)
    # 옵션을 주지 않으면 12-25 새벽의 코드와 같은 숫자다 (난수 차례를 건드리지 않는다: 도는 줄들이 이 파일을 읽는다)
    assert float(np.nansum(old)) == pytest.approx(REFERENCE_SUM, abs=1e-9)
    assert np.isfinite(old[PUSHES:, R("block")]).any()
    new = real_eyes(3, sn.Noise().pull_step, sn.Noise().pull_lost).read(rows, ex.COLS)
    np.testing.assert_array_equal(old[:PUSHES], new[:PUSHES])
    same = [R(k) for k in ("phase", "sent", "at", "flex", "end_up", "width", "nudge")]
    np.testing.assert_array_equal(old[PUSHES:][:, same], new[PUSHES:][:, same])


REFERENCE_SUM = 524.6107399499048
"""`truth(SENT, ABOVE, BELOW)`를 씨앗 3의 기본 눈으로 읽은 것의 합 (옵션을 넣기 전의 코드로 셈했다)"""


def test_one_row_at_a_time_reads_like_all_at_once() -> None:
    # 환경은 걸음마다 한 줄씩 읽고, 학습 기록은 시도를 통째로 읽는다
    eyes = real_eyes(5)
    one = np.array([eyes.read(row, ex.COLS)[0] for row in truth(SENT, ABOVE, BELOW)])
    level = levels(one[:PUSHES])
    assert one[PUSHES:, R("above")] - level["above"] == pytest.approx([0.0, 0.5, 0.7, 0.7, 0.9])
    assert one[PUSHES:, R("below")] - level["below"] == pytest.approx([0.0, 0.0, 0.1, 0.1, 0.1])
    assert np.isnan(one[PUSHES:, R("block")]).all()
    assert one[PUSHES:, R("beside")] == pytest.approx(level["beside"])


def test_the_noise_of_a_pull_step_and_the_frames_that_do_not_read() -> None:
    sent = [3.0 * i for i in range(41)]
    rows = truth(sent, [0.0] * 41, [0.0] * 41)
    # 걸음마다의 잡음은 쌓인다: 가만히 있는 위층도 걸음마다 조금씩 간 것처럼 읽힌다
    out = real_eyes(7, pull_step=0.3).read(rows, ex.COLS)
    steps = np.diff(out[PUSHES:, R("above")])
    assert 0.2 < float(steps.std()) < 0.4
    # 장이 하나도 안 읽히면 밀기 끝의 값 그대로다
    blind = real_eyes(7, pull_step=0.3, pull_lost=1.0).read(rows, ex.COLS)
    assert np.ptp(blind[PUSHES:, R("above")]) == 0.0
    # 밀기 줄은 잡음을 켜도 같다 (제 난수를 따로 쓴다)
    np.testing.assert_array_equal(out[:PUSHES], real_eyes(7).read(rows, ex.COLS)[:PUSHES])


def test_a_real_pull_and_a_twin_pull_through_real_eyes_fill_the_same_cells() -> None:
    rows = truth([0.0, 3.0, 11.0, 14.0], [0.0, 0.5, 3.0, 3.2], [0.0, 0.0, 0.0, 0.1])
    twin = real_eyes(9).read(rows, ex.COLS)
    pushed = twin[:PUSHES]
    grasp = {
        "width_mm": 16.6,
        "rise0": 0.0,
        "how": "held",
        "moves": [
            {
                "what": "step",
                "at": 3.0,
                "run": 3.0,
                "upper": 0.5,
                "lower": 0.0,
                "rise": 0.0,
                "low": 0.0,
            },
            {
                "what": "step",
                "at": 11.0,
                "run": 8.0,
                "upper": None,
                "lower": None,
                "rise": 0.0,
                "low": 0.0,
            },
            {
                "what": "step",
                "at": 14.0,
                "run": 3.0,
                "upper": 0.2,
                "lower": 0.1,
                "rise": 0.0,
                "low": 0.0,
            },
        ],
    }
    part, _, _ = rj.pull_part(grasp, pushed.tolist())
    real = np.array(part, dtype=np.float64)
    # 같은 칸이 비고(블록), 위아래 층과 옆 블록은 같은 값이다
    np.testing.assert_array_equal(np.isnan(real), np.isnan(twin[PUSHES:]))
    for key in ("above", "below", "beside"):
        assert twin[PUSHES:, R(key)] == pytest.approx(real[:, R(key)])
    # 값 망이 받는 당기기 칸 가운데 위층·옆 블록·아래층의 칸이 같다
    a = sn.features(np.vstack([pushed, real]), 7, 0)
    b = sn.features(twin, 7, 0)
    assert a[[29, 30, 31, 33, 34, 35, 36, 37, 38]] == pytest.approx(
        b[[29, 30, 31, 33, 34, 35, 36, 37, 38]], abs=1e-6
    )


def tried(straight: bool) -> tuple[F, dict[str, object]]:
    """빼기 환경이 적는 꼴의 시도 하나: 밀고, 물고, 당겼다."""
    c = ex.COLS.index
    rows = truth(SENT, ABOVE, BELOW)
    rows[1:PUSHES, c("action")] = ex.PUSH4
    rows[PUSHES, c("action")] = ex.GRIP
    rows[PUSHES + 1 :, c("action")] = [ex.PULL, ex.PULL, ex.PULL_FAR, ex.PULL]
    rows[:, c("mask")] = float(2 ** len(ex.ACTIONS) - 1)
    meta: dict[str, object] = {
        "result": "out",
        "over_mm": 0.0,
        "layer": 7,
        "place": 0,
        "seed": 1,
        "straight": straight,
    }
    return rows, meta


def test_a_try_is_turned_into_steps_through_the_eyes_it_is_told() -> None:
    import extract_fit as ef

    rows, meta = tried(straight=True)
    twin = ef.one((rows, meta, ex.COLS, 2, 11, sn.Reward()))
    real = ef.one((rows, {**meta, "read_eyes": "real"}, ex.COLS, 2, 11, sn.Reward()))
    pulling = twin["x"][:, 0] == 1.0
    assert pulling.sum() == 2 * 4
    # 밀기 걸음의 칸은 같다
    np.testing.assert_array_equal(twin["x"][~pulling], real["x"][~pulling])
    # 당기기 걸음: 실물 눈은 옆 블록을 재지 않아 그 칸이 0이고, 블록의 칸은 당긴 양이다
    assert (real["x"][pulling][:, [36, 37]] == 0.0).all()
    assert (twin["x"][pulling][:, 36] != 0.0).any()
    np.testing.assert_allclose(real["x"][pulling][:, 31], real["x"][pulling][:, 29])


def test_only_the_tries_that_went_straight_are_read_through_real_eyes(tmp_path: Path) -> None:
    import json

    import extract_fit as ef

    both = [tried(straight=False), tried(straight=True)]
    np.savez(
        tmp_path / "part-0000001.npz",
        rows=np.concatenate([r for r, _ in both]).astype(np.float32),
        first=np.cumsum([0] + [len(r) for r, _ in both]),
        cols=json.dumps(ex.COLS),
        meta=json.dumps([m for _, m in both]),
    )
    d = ef.dataset([str(tmp_path)], 1, 1, sn.Reward(), eyes="real")
    assert [m.get("read_eyes") for m in d["meta"]] == [None, "real"]
    pulling = d["x"][:, 0] == 1.0
    looked, straight = pulling & (d["group"] == 0), pulling & (d["group"] == 1)
    assert (d["x"][straight][:, 36] == 0.0).all()
    assert (d["x"][looked][:, 36] != 0.0).any()
    # 옵션을 주지 않으면 어느 시도도 실물 눈으로 읽지 않는다
    plain = ef.dataset([str(tmp_path)], 1, 1, sn.Reward())
    assert all("read_eyes" not in m for m in plain["meta"])
    assert (plain["x"][straight][:, 36] != 0.0).any()
