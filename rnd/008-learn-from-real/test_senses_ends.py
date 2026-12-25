"""끝면이 보이는 위층만 읽는 눈(`senses.Ends`)의 시험.

판의 눈(갈래 007)은 블록마다 앞면의 깊이로 간 양을 잰다. 끝면(줄무늬)이 보이는 층은 ±0.3 mm 안으로 읽히고 긴 옆면(민무늬)만
보이는 층은 튄다 (12-23 실물 밀기 여섯). 값 망이 받는 위층 읽기를 끝면 층만으로 내는 눈이 실물 기록을 읽는 것(`eye_layers.above`)과
같은 셈을 하는지, 켜지 않으면 다른 읽기가 전과 똑같은지를 지킨다. 물리를 돌리지 않는다."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import eye_layers as el  # noqa: E402
import senses as sn  # noqa: E402

F = NDArray[np.float64]
QUIET = replace(sn.Noise(), end=0.0, end_bias=0.0, end_wrong=0.0, end_dim=0.0)
"""틀림이 없는 눈: 셈만 본다"""


def eyes(
    layer: int, seed: int = 0, noise: sn.Noise = QUIET, gone: frozenset[ex.Slot] = frozenset()
) -> sn.Ends:
    """13층 탑(gone의 블록은 빠졌다)에서 layer층을 미는 동안의 눈."""
    there = [s not in gone for s in ex.ORDER]
    return sn.Ends(np.random.default_rng(seed), ex.ORDER, there, layer, noise)


def moved(steps: int, by: dict[int, float], gone: frozenset[ex.Slot] = frozenset()) -> F:
    """블록마다 미는 쪽으로 간 양 (걸음, 39): by의 층은 걸음마다 그만큼씩 더 간다. 빠진 블록은 nan이다."""
    out = np.zeros((steps, len(ex.ORDER)))
    for j, (k, i) in enumerate(ex.ORDER):
        out[:, j] = by.get(k, 0.0) * np.arange(steps)
        if (k, i) in gone:
            out[:, j] = np.nan
    return out


def test_reads_the_end_face_layer_that_went_farthest() -> None:
    # 8층을 민다. 10층은 걸음마다 0.5, 12층은 1.0 mm씩 끌려온다: 더 간 12층의 값이다
    out = eyes(8).read(moved(6, {10: 0.5, 12: 1.0}))
    assert np.allclose(out, 1.0 * np.arange(6))


def test_long_side_layers_are_not_read() -> None:
    # 9층·11층·13층은 긴 옆면만 보이는 층이다: 거기만 끌려오면 끝면 층의 읽기에는 안 보인다
    out = eyes(8).read(moved(6, {9: 2.0, 11: 2.0, 13: 2.0}))
    assert np.allclose(out, 0.0)


def test_layers_below_are_the_reference() -> None:
    # 탑이 통째로 3 mm 밀려도(아래층도 같이 간다) 위층이 아래층에 견주어 간 양은 0이다: 판의 눈은 아래층의 가운데 값을 뺀다
    whole = moved(5, dict.fromkeys(range(1, 14), 3.0))
    assert np.allclose(eyes(8).read(whole), 0.0)
    whole[:, [j for j, (k, _) in enumerate(ex.ORDER) if k == 10]] += 2.0
    assert np.allclose(eyes(8).read(whole), 2.0)


def test_no_end_face_layer_above_is_unread() -> None:
    # 13층 탑의 12층을 밀면 위에는 긴 옆면 층 하나뿐이다
    assert np.isnan(eyes(12).read(moved(4, {13: 3.0}))).all()
    # 11층을 밀 때 13층에 블록이 하나만 남았으면 견줄 블록이 없다
    alone = frozenset({(13, -1), (13, 1)})
    assert np.isnan(eyes(11, gone=alone).read(moved(4, {13: 3.0}, alone))).all()


def test_same_sum_as_the_real_record_reader() -> None:
    """걸음마다의 값은 판 기록을 읽는 함수(`eye_layers.above`)에 그 걸음의 블록 읽기를 넣은 것과 같다."""
    rng = np.random.default_rng(4)
    truth = rng.normal(0.0, 2.0, (7, len(ex.ORDER)))
    out = eyes(7).read(truth)
    for t in range(len(truth)):
        base = float(np.median([truth[t, j] for j, (k, _) in enumerate(ex.ORDER) if k < 7]))
        faces = {f"{k}/{i:+d}": float(truth[t, j] - base) for j, (k, i) in enumerate(ex.ORDER)}
        assert out[t] == pytest.approx(el.above(faces, 7, "end", el.AGREE_MM))


def test_still_blocks_read_within_what_the_real_eye_showed() -> None:
    """가만한 탑: 읽기는 실물의 가만한 끝면 층만큼만 흔들린다 (12-23 실물: 층의 값이 -0.4 ~ 0.1 mm. 블록 하나는 1.45 mm까지).
    층들 가운데 가장 큰 값을 내므로 가운데 값은 0보다 조금 위다: 끌림으로 볼 크기(1 mm)보다 훨씬 작아야 한다."""
    reads = np.concatenate([eyes(8, seed, sn.Noise()).read(moved(20, {})) for seed in range(200)])
    got = reads[~np.isnan(reads)]
    assert len(got) > 0.9 * len(reads)
    assert abs(float(np.median(got))) < 0.3 and float(np.percentile(np.abs(got), 99)) < 1.5


def test_dragged_layer_is_read_near_its_true_advance() -> None:
    """10층과 12층이 5 mm 끌려왔다: 읽기는 5 mm 둘레다 (값 망이 끌림을 가를 수 있는 크기)."""
    truth = moved(2, {10: 5.0, 12: 5.0})[1:]
    reads = np.array([eyes(8, seed, sn.Noise()).read(truth)[0] for seed in range(300)])
    got = reads[~np.isnan(reads)]
    assert len(got) > 0.9 * len(reads)
    assert float(np.percentile(got, 5)) > 4.0 and float(np.median(got)) == pytest.approx(
        5.0, abs=0.3
    )


def test_reading_step_by_step_goes_on_where_it_left() -> None:
    """걸음을 하나씩 읽어도 끊기는 블록은 같은 걸음부터 끊긴다 (판의 걸음마다 읽는 쪽과 기록을 한꺼번에 읽는 쪽이 같은 눈이다)."""
    noise = replace(QUIET, end_dim=1.0, end_dim_from=(4, 5), end_dim_lost=1.0)
    truth = moved(8, {10: 1.0, 12: 1.0})
    whole = eyes(8, 1, noise).read(truth)
    one = eyes(8, 1, noise)
    each = np.array([one.read(truth[t])[0] for t in range(len(truth))])
    assert np.isnan(whole[4:]).all() and not np.isnan(whole[:4]).any()
    assert np.array_equal(np.isnan(whole), np.isnan(each))


def rows_of(steps: int) -> F:
    c = ex.COLS.index
    rows = np.zeros((steps, len(ex.COLS)))
    rows[:, c("phase")] = sn.PUSHING
    rows[:, c("sent")] = rows[:, c("went")] = 3.0 + np.arange(steps)
    rows[:, c("flex")] = 0.3
    rows[:, c("block")] = np.arange(steps)
    rows[:, c("above")] = 4.0
    return rows


def test_senses_swap_only_the_above_reading() -> None:
    """눈을 켜면 위층 칸만 끝면 층의 읽기가 되고, 다른 칸은 켜지 않았을 때와 한 숫자도 다르지 않다 (난수 차례가 그대로다)."""
    r = sn.READ.index
    rows, truth = rows_of(9), moved(9, {10: 0.5, 12: 0.5})
    for seed in range(6):
        plain = sn.Senses(np.random.default_rng(seed)).read(rows, ex.COLS)
        seen = sn.Senses(np.random.default_rng(seed), ends=eyes(8, seed)).read(rows, ex.COLS, truth)
        others = [j for j in range(len(sn.READ)) if j != r("above")]
        assert np.array_equal(plain[:, others], seen[:, others], equal_nan=True)
        assert np.allclose(seen[:, r("above")], 0.5 * np.arange(9))


def test_senses_with_the_eye_need_the_blocks() -> None:
    with pytest.raises(ValueError, match="블록"):
        sn.Senses(np.random.default_rng(0), ends=eyes(8)).read(rows_of(3), ex.COLS)


def test_side_look_keeps_its_own_reading() -> None:
    """돌림판을 돌려 옆에서 본 걸음은 가로 자리로 읽는다: 층의 꼴과 상관없이 참값 둘레다 (끝면 층의 눈으로 덮지 않는다)."""
    r, c = sn.READ.index, ex.COLS.index
    rows = rows_of(5)
    rows[-1, c("phase")] = sn.LOOKING
    out = sn.Senses(np.random.default_rng(2), ends=eyes(8, 2)).read(rows, ex.COLS, moved(5, {}))
    assert np.allclose(out[:-1, r("above")], 0.0)
    assert out[-1, r("above")] == pytest.approx(4.0, abs=1.5)
