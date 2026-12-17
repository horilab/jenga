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
    for face in reader.faces:
        assert reader.registered[face] == pytest.approx([27.0, -33.0], abs=1.5)
        assert r.sets[face].ok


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
