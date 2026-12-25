"""빼기 환경이 위층을 끝면이 보이는 층만으로 읽게 하는 것의 시험 (`extract.py`의 `run --ends`, `senses.Ends`).

- 눈을 켜도 물리와 다른 읽기는 한 숫자도 달라지지 않는다 (위층 칸만 바뀐다).
- 그 칸은 트윈의 블록 자세에서 실물 기록과 같은 셈(`eye_layers.above`)으로 낸 값이다.
- 값 망이 배운 눈과 시도의 눈이 다르면 조용히 돌지 않고 멈춘다.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import eye_layers  # noqa: E402
import relive as rl  # noqa: E402
import senses as sn  # noqa: E402
import tower_world as tw  # noqa: E402

WORLD = "ends-grip"
STROKES = (ex.PUSH1, ex.PUSH4, ex.PUSH1, ex.PUSH4, ex.PUSH1, ex.LEAVE)
ABOVE = sn.READ.index("above")


def attempt(ends: bool, slot: ex.Slot = (8, 0), seed: int = 900001) -> ex.Attempt:
    ex._init(ends=ends)
    try:
        return ex.Attempt(
            tw.draw_real(np.random.default_rng(seed), rl.WORLDS[WORLD][0]),
            slot,
            1.0,
            np.random.default_rng([seed, 8]),
            WORLD,
            ex.Traces.load(),
        )
    finally:
        ex._init()


def played(ends: bool, slot: ex.Slot = (8, 0), quiet: bool = False) -> tuple[ex.Attempt, Any]:
    at = attempt(ends, slot)
    if quiet:
        eyes = at.senses.ends
        assert eyes is not None
        eyes.bias[:], eyes.off[:], eyes.shake[:] = 0.0, 0.0, 0.0
        eyes.dim_from[:] = np.iinfo(np.int64).max
    for action in STROKES:
        at.step(action)
    return at, at.pack()


def test_the_eyes_change_only_the_read_of_the_layers_above() -> None:
    _, old = played(False)
    _, new = played(True)
    np.testing.assert_array_equal(old["rows"], new["rows"])
    np.testing.assert_array_equal(old["poses"], new["poses"])
    rest = [i for i in range(len(sn.READ)) if i != ABOVE]
    np.testing.assert_array_equal(old["reads"][:, rest], new["reads"][:, rest])
    assert not np.array_equal(old["reads"][:, ABOVE], new["reads"][:, ABOVE], equal_nan=True)
    assert not old["meta"]["ends"] and new["meta"]["ends"]


def test_the_read_is_the_end_layers_of_the_twin_as_the_real_record_is_read() -> None:
    """잡음을 끈 눈은 트윈의 블록 자세에서 낸 값 그대로다: 미는 층보다 아래 블록들의 가운데 값을 빼고, 끝면이 보이는 위층
    (두 층, 네 층 위)의 블록들을 `eye_layers.above`로 읽는다."""
    at, got = played(True, quiet=True)
    layer = at.layer
    pushing = got["rows"][:, ex.COLS.index("phase")] == ex.PUSHING
    pushing[0] = False  # 첫 줄은 시도를 만들 때 (잡음을 끄기 전에) 읽힌다
    assert pushing.sum() >= 5
    for k in np.flatnonzero(pushing):
        gone = {}
        for i, s in enumerate(ex.ORDER):
            if s not in at.t.poses and s != at.slot:
                continue
            first = at.start[s][:3, 3] if s in at.start else got["poses"][k, i, :3]
            gone[s] = float((got["poses"][k, i, :3] - first) @ at.u) * 1e3
        base = float(np.median([v for s, v in gone.items() if s[0] < layer]))
        faces = {
            f"{s[0]}/{s[1]:+d}": v - base
            for s, v in gone.items()
            if s[0] > layer and (s[0] - layer) % 2 == 0
        }
        want = eye_layers.above(faces, layer, "end", eye_layers.AGREE_MM)
        assert got["reads"][k, ABOVE] == pytest.approx(want, abs=1e-3)


def test_a_push_with_no_end_layer_above_reads_nothing() -> None:
    """12층을 밀면 위에 끝면이 보이는 층이 없다 (13층은 긴 옆면이다): 위층 칸은 비고, 값 망의 칸에는 0으로 들어간다."""
    at, got = played(True, slot=(12, 0))
    pushing = got["rows"][:, ex.COLS.index("phase")] == ex.PUSHING
    assert np.isnan(got["reads"][pushing, ABOVE]).all()
    x = sn.features(got["reads"][pushing], at.layer, at.slot[1])
    assert (x[11:15] == 0.0).all()


def test_a_net_taught_with_other_eyes_stops_the_attempt() -> None:
    at = cast(ex.Attempt, SimpleNamespace(senses=SimpleNamespace(ends=None)))
    seen = cast(ex.Attempt, SimpleNamespace(senses=SimpleNamespace(ends=object())))
    old, new = (cast(sn.QPolicy, SimpleNamespace(ends=e)) for e in (False, True))
    ex.same_eyes(old, at)
    ex.same_eyes(new, seen)
    with pytest.raises(ValueError, match="눈"):
        ex.same_eyes(new, at)
    with pytest.raises(ValueError, match="눈"):
        ex.same_eyes(old, seen)


def test_the_net_file_says_which_eyes_it_was_taught_with(tmp_path: Path) -> None:
    size = sn.SIZE
    net = {
        "nets": 1,
        "layers": 1,
        "w0_0": np.zeros((9, size)),
        "b0_0": np.zeros(9),
        "mean": np.zeros(size),
        "scale": np.ones(size),
    }
    np.savez(tmp_path / "old.npz", **net)
    np.savez(tmp_path / "new.npz", **net, ends=True)
    assert not sn.QPolicy(tmp_path / "old.npz").ends
    assert sn.QPolicy(tmp_path / "new.npz").ends
