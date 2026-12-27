"""휘는 손끝 읽기의 시험 (가짜 장). 실물 장을 대신하지 않는다: 셈이 맞는지만 본다.

uv run pytest build/wt/007-tools/rnd/007-tools -n 0
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)


@pytest.fixture(params=[0.0, -155.0])
def priors(request: pytest.FixtureRequest) -> list[fr.MarkPrior]:
    return fr.load_priors(request.param)


def test_priors_are_three_lines_per_face(priors: list[fr.MarkPrior]) -> None:
    levels = sorted((m.face, m.level) for m in priors)
    assert levels == sorted((f, lv) for f in ("+x", "-x") for lv in fr.LEVELS)
    for m in priors:
        assert 10.0 < 2 * m.half < 25.0  # 3 mm 줄
        assert 3.0 < m.width < 9.0  # 1.2 mm 홈
        assert float(m.z1 @ m.across) > 2.0  # 1 mm 휨이 2화소 넘게


def test_finds_marks_moved_by_tens_of_pixels(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    r = reader.read(fr.synth(priors, shift=(27.0, -33.0)))
    assert r.ok, r.why
    at = reader.placing
    assert at is not None and (at.u, at.v) == pytest.approx((27.0, -33.0), abs=1.5)
    assert at.turn_deg == pytest.approx(0.0, abs=0.5)
    assert all(r.sets[face].ok for face in reader.faces)


@pytest.mark.parametrize("step", [1.0, 3.0])
def test_the_grid_reads_what_the_points_read(priors: list[fr.MarkPrior], step: float) -> None:
    """넓은 찾기는 옮김의 격자를 한 번에 읽는다: 자리마다 따로 읽은 것과 같아야 한다 (그림의 가장자리에서도)."""
    img = fr.gray_of(fr.synth(priors, shift=(5.0, -4.0)))
    us = 0.3 + step * np.arange(-9, 10, dtype=np.float64)
    vs = -0.7 + step * np.arange(-6, 7, dtype=np.float64)
    U, V = (x.ravel() for x in np.meshgrid(us, vs, indexing="ij"))
    for m in fr.Placing(0.0, 0.0, 3.0).of(priors):
        for at in (m.center, np.array([3.0, 2.0])):
            grid = fr.darkness_grid(img, at, m, m.along, m.across, us, vs)
            alone = fr.darkness(img, at + np.stack([U, V], axis=1), m)
            assert grid.ravel() == pytest.approx(alone, abs=2e-3)


# 2026-12-27 실물 판: 도구가 손 안에서 5 ~ 7도 돌아가 물려 두 벌이 그림에서 반대쪽으로 밀렸다. 벌마다 따로 옮기기만 해 보던
# 읽개는 한 줄 간격쯤 틀린 자리를 표식으로 받아들였고, 두 번째 도구 차례의 밀기 일곱에서 휨을 한 번도 읽지 못했다.
TURNED = fr.Placing(4.0, -3.0, 6.0)


def test_finds_a_tool_held_turned(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    rest = [reader.read(fr.synth(TURNED.of(priors), seed=k)) for k in range(6)]
    assert all(r.sets[f].ok for r in rest for f in reader.faces), rest[0].why
    at = reader.placing
    assert at is not None
    assert (at.u, at.v, at.turn_deg) == pytest.approx((4.0, -3.0, 6.0), abs=1.0)
    zero = fr.zero_of(reader, rest)
    for face in reader.faces:
        assert zero.ruler_ratio[face] == pytest.approx(1.0, abs=0.05)
    for d in (0.0, 0.5, 1.5, 2.9):
        r = reader.read(fr.synth(TURNED.of(priors), deflection_mm=d, seed=50 + int(d * 10)))
        got = fr.deflection(r, zero)
        assert got == {f: pytest.approx(d, abs=0.06) for f in reader.faces}


@pytest.mark.parametrize(
    ("face", "ink", "bg", "noise"),
    [(34.0, 12.0, 8.0, 1.5), (120.0, 40.0, 40.0, 2.0), (300.0, 90.0, 190.0, 2.0)],
    ids=["5000 us", "20000 us", "80000 us (흰 데가 날아감)"],
)
def test_reads_at_every_exposure(
    priors: list[fr.MarkPrior], face: float, ink: float, bg: float, noise: float
) -> None:
    reader = fr.Reader(priors)
    r = reader.read(fr.synth(TURNED.of(priors), face=face, ink=ink, bg=bg, noise=noise))
    assert all(r.sets[f].ok for f in reader.faces), r.why


def test_one_hidden_set_follows_the_other(priors: list[fr.MarkPrior]) -> None:
    """한 벌이 가려도 다른 벌이 잡은 자리로 같이 간다: 가림이 걷히면 바로 다시 읽힌다."""
    held = TURNED.of(priors)
    shown = [m for m in held if m.face == "+x"]
    reader = fr.Reader(priors)
    r = reader.read(fr.synth(held, hide=("-x",)))
    assert r.ok and r.sets["+x"].ok and not r.sets["-x"].ok
    for m in shown:
        assert r.sets["+x"].centers[m.level] == pytest.approx(m.center.tolist(), abs=1.5)
    again = reader.read(fr.synth(held, seed=1))
    assert all(again.sets[f].ok for f in reader.faces), again.why


def test_a_lost_reader_starts_over(priors: list[fr.MarkPrior]) -> None:
    """표식이 안 보인 장에서 맞춘 자리는 이어 가지 않는다: 가까이서 다시 볼 때 처음부터 넓게 찾는다."""
    lost = fr.Reader(priors)
    assert not lost.read(fr.synth(priors, inked=False)).ok
    assert lost.placing is None
    far = fr.Placing(-38.0, 25.0, -5.0)
    near = lost.near(14.0, 0.0)
    r = near.read(fr.synth(far.of(fr.load_priors(0.0))))
    assert all(r.sets[f].ok for f in near.faces), r.why


def test_near_keeps_the_turn_at_another_angle(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    assert reader.read(fr.synth(TURNED.of(priors))).ok
    for j6 in (0.0, -155.0):
        other = reader.near(14.0, j6)
        r = other.read(fr.synth(fr.Placing(8.0, 2.0, 7.0).of(fr.load_priors(j6)), seed=3))
        assert all(r.sets[f].ok for f in other.faces), r.why
        at = (
            other.placing
        )  # 셈한 자리에서 잰 것이라, 여기서 다시 이어 가도 앞서 찾은 돎을 잃지 않는다
        assert at is not None
        assert (at.u, at.v, at.turn_deg) == pytest.approx((8.0, 2.0, 7.0), abs=1.0)
        third = other.near(14.0, j6)
        last = third.read(fr.synth(fr.Placing(9.0, 1.0, 9.0).of(fr.load_priors(j6)), seed=4))
        assert all(last.sets[f].ok for f in third.faces), last.why


def test_found_again_while_bent(priors: list[fr.MarkPrior]) -> None:
    """밀다가 자리를 잃으면 덩이가 휜 채로 다시 찾는다."""
    reader = fr.Reader(priors)
    zero = fr.zero_of(reader, [reader.read(fr.synth(TURNED.of(priors), seed=k)) for k in range(5)])
    slipped = fr.Placing(-9.0, 6.0, 4.0).of(priors)
    got = {}
    for k in range(6):
        got = fr.deflection(reader.read(fr.synth(slipped, deflection_mm=2.0, seed=20 + k)), zero)
    assert set(got) == set(reader.faces)


def test_reads_deflection_after_zero(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    rest = [reader.read(fr.synth(priors, shift=(8.0, 5.0), seed=k)) for k in range(10)]
    zero = fr.zero_of(reader, rest)
    for face in reader.faces:
        assert zero.ruler_ratio[face] == pytest.approx(1.0, abs=0.05)
    for d in (0.0, 0.5, 1.0, 2.0, 2.9, 1.0, 0.0):
        r = reader.read(fr.synth(priors, shift=(8.0, 5.0), deflection_mm=d, seed=100 + int(d * 10)))
        got = fr.deflection(r, zero)
        assert set(got) == set(reader.faces), r.why
        for face, mm in got.items():
            assert mm == pytest.approx(d, abs=0.05), (face, d)


def test_still_frames_read_steady(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    frames = [reader.read(fr.synth(priors, seed=k, noise=3.0)) for k in range(30)]
    zero = fr.zero_of(reader, frames)
    values = [fr.mean_mm(fr.deflection(r, zero)) for r in frames]
    assert all(v is not None for v in values)
    assert float(np.std([v for v in values if v is not None])) < 0.03


def test_blank_tool_is_not_read(priors: list[fr.MarkPrior]) -> None:
    reader = fr.Reader(priors)
    r = reader.read(fr.synth(priors, inked=False))
    assert not r.ok
    assert "흐림" in r.why
