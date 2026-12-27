"""당기기를 배우는 연습의 시험 (`pull_learn.py`): 손짓이 뜻대로 움직이고, 값 망이 보는 칸이 실물 판이 재는 것뿐이고, 점수가 끝에서 이어진다."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_learn as pl  # noqa: E402
import pull_ways as pw  # noqa: E402
import senses as sn  # noqa: E402
from test_pull_ways import bitten, record  # noqa: E402, F401


def test_the_hand_sees_what_a_real_stop_measures(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    x = hand.look()
    assert x.shape == (len(pl.CELLS),) and np.isfinite(x).all()
    cell = pl.CELLS.index
    assert x[cell("sent")] == 0.0 and x[cell("left")] == pytest.approx(hand.total)
    hand.do(pl.STRAIGHT)
    y = hand.look()
    assert y[cell("sent")] == 3.0 and y[cell("run")] == 3.0
    seen = [y[cell(f"saw {n}")] for n in ex.SEEN]
    assert 0 < sum(seen) <= len(ex.SEEN)
    for n, ok in zip(
        ex.SEEN, seen, strict=True
    ):  # 안 읽힌 면의 간 양은 0이고, 안 읽혔다는 것은 따로 적는다
        assert ok or (y[cell(f"now {n}")] == 0.0 and y[cell(f"sum {n}")] == 0.0)
        assert y[cell(f"sum {n}")] == pytest.approx(y[cell(f"now {n}")])


def test_putting_it_back_starts_over_lower_or_higher(record: pw.Record) -> None:  # noqa: F811
    for act, way in ((pl.BACK_LOW, -1.0), (pl.BACK_HIGH, 1.0)):
        hand = pl.Hand(bitten(record, 0.0))
        assert not hand.mask()[act]  # 아직 당기지 않았다
        hand.do(pl.STRAIGHT)
        assert hand.mask()[act]
        hand.do(act)
        assert hand.at.sent == 0.0 and hand.tries == 1 and hand.at.nudge * way >= 0.5
        assert not any(hand.sum.values()) and not hand.got
        hand.tries = pl.TRIES_MOST
        hand.do(pl.STRAIGHT)
        assert not hand.mask()[act]


def test_the_hand_stays_within_its_limits(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    hand.at.nudge = -ex.DEEPEST_MM
    assert not hand.mask()[pl.LOWER] and hand.mask()[pl.HIGHER]
    hand.at.nudge = ex.NUDGE_MOST_MM
    assert hand.mask()[pl.LOWER] and not hand.mask()[pl.HIGHER]


def test_pulling_the_rest_at_once_ends_the_pull(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    hand.do(pl.REST)
    assert hand.at.done and hand.result == "out"


def test_letting_go_is_an_end_too(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    hand.do(pl.LET_GO)
    assert hand.at.done and hand.result in ("let-go", "fell")


def test_practice_tries_every_move() -> None:
    """버릇을 시도마다 새로 뽑으면 손짓마다 골고루 해 본다: 해 보지 않은 손짓의 값은 배울 수 없다. 놓기는 드물게 한다 (끝나 버린다)."""
    count: Counter[int] = Counter()
    mask = np.ones(len(pl.ACTS), dtype=np.bool_)
    for i in range(400):
        rng = np.random.default_rng(i)
        habit = pl.Habit.draw(rng)
        for _ in range(5):
            count[habit.pick(pl.STRAIGHT, mask, rng)] += 1
    share = {a: count[a] / sum(count.values()) for a in range(len(pl.ACTS))}
    assert share[pl.STRAIGHT] > 0.25 and min(share.values()) > 0.005
    assert share[pl.LET_GO] < 0.05


def played(folder: Path) -> None:
    """손으로 적은 연습 조각: 시도 셋 (빼냄, 무너짐, 놓음), 걸음 셋씩."""
    folder.mkdir(parents=True)
    n = len(pl.CELLS)
    x = np.random.default_rng(0).normal(size=(9, n)).astype(np.float32)
    acts = np.array([0, 1, 0, 0, 2, 0, 0, 0, pl.LET_GO], np.int64)
    masks = np.full(9, (1 << len(pl.ACTS)) - 1, np.int64)
    meta = [
        {"seed": s, "key": f"k{s}", "result": r, "over_mm": o, "most_mm": 1.0}
        for s, r, o in ((1, "out", 0.0), (2, "fell", 9.0), (3, "let-go", 2.0))
    ]
    np.savez_compressed(
        folder / "part-000.npz",
        x=x,
        a=acts,
        mask=masks,
        first=np.array([0, 3, 6, 9]),
        meta=json.dumps(meta),
        cells=json.dumps(pl.CELLS),
    )


def test_scores_run_back_from_the_end(tmp_path: Path) -> None:
    played(tmp_path / "a")
    d = pl.dataset([str(tmp_path / "a")])
    end = sn.Reward()
    assert d["done"].tolist() == [False, False, True] * 3
    assert d["r"][2] == pytest.approx(end.out - pl.STEP_COST)
    assert d["g"][0] == pytest.approx(end.out - 3 * pl.STEP_COST)
    assert d["g"][3] == pytest.approx(end.fell - 3 * pl.STEP_COST)
    assert d["g"][8] == pytest.approx(end.end("let-go", 2.0) - pl.STEP_COST)
    assert (d["nx"][0] == d["x"][1]).all() and d["seed"].tolist() == [1] * 3 + [2] * 3 + [3] * 3


def test_a_part_with_other_cells_is_not_mixed_in(tmp_path: Path) -> None:
    """칸의 뜻이 바뀐 옛 연습은 섞지 않는다."""
    played(tmp_path / "a")
    file = tmp_path / "a" / "part-000.npz"
    with np.load(file) as z:
        kept = dict(z)
    kept["cells"] = json.dumps(["다른 칸"])
    np.savez_compressed(file, **kept)
    with pytest.raises(AssertionError):
        pl.dataset([str(tmp_path / "a")])


def test_a_taught_net_pulls_a_real_bite(tmp_path: Path, record: pw.Record) -> None:  # noqa: F811
    """가르친 망(여기서는 아무 값이나 든 망)이 법 하나로 끝까지 당긴다. 이름은 `pull=<파일>`이다."""
    n, rng = len(pl.CELLS), np.random.default_rng(3)
    nets: dict[str, object] = {
        "nets": 2,
        "layers": 2,
        "mean": np.zeros(n),
        "scale": np.ones(n),
        "clip": 5.0,
    }
    for k in range(2):
        nets |= {f"w{k}_0": rng.normal(size=(8, n)), f"b{k}_0": np.zeros(8)}
        nets |= {f"w{k}_1": rng.normal(size=(len(pl.ACTS), 8)), f"b{k}_1": np.zeros(len(pl.ACTS))}
    folder = tmp_path / "pull-x"
    folder.mkdir()
    np.savez(folder / "q.npz", **nets)  # type: ignore[arg-type]
    name = f"pull={folder / 'q.npz'}"
    at, way, dice = bitten(record, 0.0), pw.way_of(name), np.random.default_rng(0)
    steps = 0
    while not at.done:
        way(at, dice)
        steps += 1
    assert steps <= pl.MOST_STEPS and at.result
    assert pw.label(name) == "pull-x"


def test_the_fit_learns_to_avoid_the_move_that_drops_the_tower(tmp_path: Path) -> None:
    """작은 연습에서 가르치면 무너뜨리는 손짓보다 빼내는 손짓에 높은 값을 매긴다 (끝에서 끝까지 도는지)."""
    folder, n, rng = tmp_path / "a", len(pl.CELLS), np.random.default_rng(1)
    folder.mkdir()
    tries = 300
    x = rng.normal(size=(tries, n)).astype(np.float32)
    acts = rng.integers(0, 2, tries)
    ends = ["out" if a == 0 else "fell" for a in acts]
    np.savez_compressed(
        folder / "part-000.npz",
        x=x,
        a=acts,
        mask=np.full(tries, 0b11, np.int64),
        first=np.arange(tries + 1),
        meta=json.dumps(
            [
                {"seed": i, "key": str(i), "result": r, "over_mm": 0.0, "most_mm": 0.0}
                for i, r in enumerate(ends)
            ]
        ),
        cells=json.dumps(pl.CELLS),
    )
    o = argparse.Namespace(
        data=[str(folder)], out=str(tmp_path / "fit"), name="t", how="iql", tau=0.8, nets=2, width=16, epochs=30,
        patience=30, rounds=2, hold=0.2, decay=1e-4, batch=64, lr=1e-2, threads=1, procs=1, seed=0, cuda=False, track=False,
    )  # fmt: skip
    note = pl.fit(o)
    policy = sn.QPolicy(tmp_path / "fit" / "q.npz")
    q = policy.values(rng.normal(size=(50, n)).astype(np.float32)).mean(axis=0)
    assert (q[:, 0] > q[:, 1] + 1.0).mean() > 0.9
    assert (
        note["tries"] == tries and note["metrics"]["held_mc"] < note["metrics"]["held_floor"] + 0.5
    )
