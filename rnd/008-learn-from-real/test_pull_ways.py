"""당기는 법 가르기의 시험 (`pull_ways.py`): 되살린 탑이 기록과 같고, 법마다 쓰는 사본이 서로를 건드리지 않아야 짝 견줌이 된다."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_ways as pw  # noqa: E402
import relive as rl  # noqa: E402
import senses as sn  # noqa: E402
import tower_world as tw  # noqa: E402

SEED, WORLD, SLOT = 900000, "ends-grip", (9, 0)
OUT_MM = 38.0


@pytest.fixture(scope="module")
def record() -> pw.Record:
    """9층 가운데 블록이 38 mm 밀려 나와 있고, 3층 가운데 블록은 앞서 빠진 탑."""
    t = tw.draw_real(np.random.default_rng(SEED), rl.WORLDS[WORLD][0])
    before = {s: T.copy() for s, T in t.poses.items() if s != (3, 0)}
    u = ex.flat(before[SLOT][:3, 0])
    held = {s: T.copy() for s, T in before.items()}
    held[SLOT][:3, 3] += u * OUT_MM * 1e-3
    rows = np.zeros((4, len(ex.COLS)))
    rows[:, ex.COLS.index("phase")] = ex.PUSHING
    rows[-1, ex.COLS.index("block")] = OUT_MM
    return pw.Record(
        seed=SEED,
        attempt=1,
        world=WORLD,
        slot=SLOT,
        u=u,
        hidden={
            "high_mm": 0.2,
            "width_mm": 16.6,
            "side": 1.0,
            "bite_mm": 9.5,
            "past_mm": 3.0,
            "toward_deg": 10.0,
            "palm": 1.5,
        },
        before=before,
        held=held,
        rows=rows,
        reads=np.zeros((4, len(sn.READ))),
        result="out",
        ends=True,
    )


def test_a_pose_comes_back_from_the_row_it_was_written_in() -> None:
    row = np.zeros((len(ex.ORDER), 7), np.float32)
    T = tw.pose(0.1, 0.2, 0.05, 0.4)
    row[5, :3], row[5, 3:] = T[:3, 3], tw.quat(T[:3, :3])
    (got,) = pw.poses_of(row).items()
    assert got[0] == ex.ORDER[5]
    assert got[1] == pytest.approx(T, abs=1e-6)


def test_pairs_are_counted_with_the_chance_of_the_split() -> None:
    a = [True] * 7 + [False] * 3 + [True] * 20 + [False] * 18
    b = [False] * 7 + [True] * 3 + [True] * 20 + [False] * 18
    only_a, only_b, p = pw.paired(a, b)
    assert (only_a, only_b) == (7, 3)
    assert p == pytest.approx(0.34, abs=0.01)
    assert pw.paired(a, a) == (0, 0, 1.0)


def test_the_tower_is_the_one_in_the_record(record: pw.Record) -> None:
    at = pw.restored(record, ex.Traces.load())
    assert (3, 0) not in at.t.poses and (3, 0) not in at.t.thick
    assert at.t.poses[SLOT] == pytest.approx(record.held[SLOT])
    fresh = tw.draw_real(np.random.default_rng(SEED), rl.WORLDS[WORLD][0])
    assert at.t.thick[SLOT] == fresh.thick[SLOT] and at.t.friction == fresh.friction
    assert at.value("block") == OUT_MM


def test_one_way_does_not_touch_the_tower_of_the_next(record: pw.Record) -> None:
    base = pw.restored(record, ex.Traces.load())
    lines = len(base.rows)
    ends = []
    for _ in range(2):
        at = pw.twin_of(base)
        at.bite()
        at._note(ex.GRIP)
        assert not at.done and at.phase == ex.PULLING
        dice = np.random.default_rng(0)
        for _ in range(3):
            pw.WAYS["swing2"](at, dice)
        ends.append((at.value("block"), at.value("over"), [v.tolist() for v in at.reads[-1:]]))
        assert at.value("block") > OUT_MM + 6.0
    # 사본끼리 한 치도 다르지 않고, 처음 것은 그대로다
    assert repr(ends[0]) == repr(ends[1])
    assert base.t.poses[SLOT] == pytest.approx(record.held[SLOT])
    assert len(base.rows) == lines and base.phase == ex.PUSHING
