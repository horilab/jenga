"""당기기를 배우는 연습의 시험 (`pull_learn.py`): 손짓이 뜻대로 움직이고, 값 망이 보는 칸이 실물 판이 재는 것뿐이고, 점수가 끝에서 이어진다."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pull_cells as pc  # noqa: E402
import pull_learn as pl  # noqa: E402
import pull_ways as pw  # noqa: E402
import senses as sn  # noqa: E402
import tower_world as tw  # noqa: E402
from test_bite import held  # noqa: E402
from test_pull_ways import bitten, record  # noqa: E402, F401


def test_the_twin_and_the_cells_speak_of_the_same_numbers() -> None:
    """트윈이 옮겨 적은 실물 판 프로그램의 숫자와, 실물 판과 같이 쓰는 칸의 숫자가 같다."""
    assert tuple(ex.SEEN) == pc.FACES
    assert (pc.FREE_MM, pc.LENGTH_MM) == (ex.FREE_MM, tw.LENGTH * 1e3)
    assert (pc.STOPS_MM, pc.LAST_STOP_MM, pc.HALF_WAY_MM) == (
        ex.STOPS_MM,
        ex.LAST_STOP_MM,
        ex.HALF_WAY_MM,
    )
    assert (pc.DEEPEST_MM, pc.HIGHEST_MM) == (ex.DEEPEST_MM, ex.NUDGE_MOST_MM)
    assert (pc.BACK_FROM_MM, pc.TRIES_MOST) == (ex.BACK_FROM_MM, ex.RETRIES)
    assert (pc.CLEAR_RUN_MM, pc.LOW_MM) == (ex.CLEAR_RUN_MM, ex.LOW_MM)


def test_the_hand_sees_what_a_real_stop_measures(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    x = hand.look()
    assert x.shape == (len(pc.CELLS),) and np.isfinite(x).all()
    cell = pc.CELLS.index
    assert x[cell("sent")] == 0.0 and x[cell("left")] == pytest.approx(hand.pull.total)
    hand.do(pc.STRAIGHT)
    y = hand.look()
    assert y[cell("sent")] == hand.at.sent == 3.0 and y[cell("run")] == 3.0
    seen = [y[cell(f"saw {n}")] for n in pc.FACES]
    assert 0 < sum(seen) <= len(pc.FACES)
    for n, ok in zip(pc.FACES, seen, strict=True):
        # 안 읽힌 면의 간 양은 0이고, 안 읽혔다는 것은 따로 적는다
        assert ok or (y[cell(f"now {n}")] == 0.0 and y[cell(f"sum {n}")] == 0.0)
        assert y[cell(f"sum {n}")] == pytest.approx(y[cell(f"now {n}")])


def test_the_twin_moves_as_it_is_told(record: pw.Record) -> None:  # noqa: F811
    """칸에 적힌 손의 자리와 트윈의 손이 늘 같은 데 있다: 도로 넣고, 낮추고, 높이고, 흔든 뒤에도."""
    hand = pl.Hand(bitten(record, 0.0))
    for act in (pc.STRAIGHT, pc.BACK_LOW, pc.HIGHER, pc.SHAKE):
        hand.do(act)
        assert not hand.at.done
        assert (hand.at.sent, hand.at.nudge) == pytest.approx((hand.pull.sent, hand.pull.nudge))
    assert hand.pull.tries == 1 and hand.pull.sent == 7.0


def test_the_hand_sees_and_undoes_the_turn_of_the_block(record: pw.Record) -> None:  # noqa: F811
    """오므리며 블록이 돈 각이 칸에 읽히고, 되돌리면 당기지 않은 채 각이 준다."""
    hand = pl.Hand(held(record, -1.4))
    cell, was = pc.CELLS.index, hand.at.pitch
    assert hand.look()[cell("tilt")] == pytest.approx(was, abs=0.9) and hand.mask()[pc.SQUARE]
    hand.pull.tilt = was
    hand.do(pc.SQUARE)
    assert hand.at.sent == 0.0 and abs(hand.at.pitch) < 0.5 * abs(was)
    assert hand.look()[cell("rolled")] == pytest.approx(-was, abs=1e-5)


def test_the_nose_goes_up_and_down_while_it_pulls(record: pw.Record) -> None:  # noqa: F811
    for act, way in ((pc.NOSE_UP, 1.0), (pc.NOSE_DOWN, -1.0)):
        hand = pl.Hand(held(record))
        was = hand.at.pitch
        hand.do(act)
        assert hand.at.sent == 3.0 and hand.pull.rolled == way * pc.NOSE_DEG
        # 숙이면 블록이 아래층 모서리를 딛고 위층을 들어야 해 덜 돈다
        assert (hand.at.pitch - was) * way > 0.1


def test_pulling_the_rest_at_once_ends_the_pull(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    hand.do(pc.REST)
    assert hand.at.done and hand.result == "out"


def test_letting_go_is_an_end_too(record: pw.Record) -> None:  # noqa: F811
    hand = pl.Hand(bitten(record, 0.0))
    hand.do(pc.LET_GO)
    assert hand.at.done and hand.result in ("let-go", "fell")


def test_the_rule_is_played_with_the_same_moves(record: pw.Record) -> None:  # noqa: F811
    """되돌리기 규칙(`Pull.ruled`)을 트윈에서 연습의 손짓으로 둔다: 도로 넣은 것과 되돌린 것이 물리와 칸에 같이 남는다."""
    hand = pl.Hand(held(record, -1.4))
    hand.pull.tilt = -1.2
    assert hand.pull.ruled() == pc.SQUARE
    hand.do(pc.SQUARE)
    hand.pull.tilt = -0.6  # 덜 되돌아갔어도 두 번 되돌리지는 않는다
    assert hand.pull.ruled() != pc.SQUARE
    hand.do(pc.STRAIGHT)
    hand.pull.said = "all"
    assert hand.pull.ruled() == pc.BACK_LOW
    hand.do(pc.BACK_LOW)
    hand.pull.tilt = -1.0
    assert hand.pull.said == "" and hand.pull.ruled() == pc.SQUARE


class Told:
    """물리 없는 손: 손짓마다 적어 둔 것을 본다."""

    def __init__(self, tilt: float, seen: list[dict[str, float]]) -> None:
        self.pull = pc.Pull(layer=7, side=0.0, bitten=38.7, above=0.3, flex=0.4)
        self.pull.saw(None, 0.0, tilt)
        self.seen, self.done, self.stops = iter(seen), list[int](), 0

    def mask(self) -> np.ndarray:
        return self.pull.mask()

    def do(self, act: int) -> None:
        self.done.append(act)
        o = self.pull.order(act)
        if not o.let_go:
            self.pull.saw(next(self.seen) if o.run else None, 0.0, 0.0)


@pytest.mark.parametrize(
    ("when", "want"),
    [
        ("let-go", [pc.SQUARE, pc.STRAIGHT, pc.STRAIGHT, pc.BACK_LOW]),
        ("follow", [pc.SQUARE, pc.STRAIGHT, pc.STRAIGHT, pc.SHAKE, pc.SHAKE]),
        ("always", [pc.SQUARE, pc.SHAKE, pc.SHAKE, pc.SHAKE, pc.SHAKE]),
    ],
)
def test_when_a_hand_starts_to_shake(when: str, want: list[int]) -> None:
    """견줄 후보: 규칙이 놓을 자리부터, 무엇이 따라오면 바로, 처음부터 (돈 각은 먼저 되돌린다)."""
    still = dict.fromkeys(pc.FACES, 0.0)
    every = {n: 9.0 if n[0] == "+" else 0.0 for n in pc.FACES}
    way, hand = pl.Ruled(pc.SHAKE, when), Told(-1.2, [still, every, still, still, still])
    way.hand = hand  # type: ignore[assignment]
    for _ in want:
        way(None, np.random.default_rng(0))  # type: ignore[arg-type]
    assert hand.done == want


def test_practice_strays_from_a_good_way_now_and_then() -> None:
    """바탕(규칙이나 배운 망)을 따르다 걸음의 몫(eps)만큼만 다른 손짓을 해 본다. 놓기는 드물게 해 본다."""
    mask = np.ones(len(pc.ACTS), dtype=np.bool_)
    mask[pc.NOSE_UP] = False
    pull = SimpleNamespace(ruled=lambda base: pc.STRAIGHT, mask=lambda: mask)
    rng = np.random.default_rng(0)
    acts = [pl.choose("unroll", 0.12, pull, rng) for _ in range(6000)]  # type: ignore[arg-type]
    count = Counter(acts)
    strayed = 1.0 - count[pc.STRAIGHT] / len(acts)
    assert 0.09 < strayed < 0.13 and count[pc.NOSE_UP] == 0
    others = [
        count[a] for a in range(len(pc.ACTS)) if a not in (pc.STRAIGHT, pc.NOSE_UP, pc.LET_GO)
    ]
    assert min(others) > 30 and count[pc.LET_GO] < 0.5 * min(others)


def test_practice_tries_every_move() -> None:
    """버릇을 시도마다 새로 뽑으면 손짓마다 골고루 해 본다: 해 보지 않은 손짓의 값은 배울 수 없다. 놓기는 드물게 한다 (끝나 버린다)."""
    count: Counter[int] = Counter()
    mask = np.ones(len(pc.ACTS), dtype=np.bool_)
    hand = SimpleNamespace(by_program=lambda: pc.STRAIGHT, by_square=lambda: pc.SQUARE)
    for i in range(400):
        rng = np.random.default_rng(i)
        habit = pl.Habit.draw(rng)
        for _ in range(5):
            count[habit.pick(hand, mask, rng)] += 1  # type: ignore[arg-type]
    share = {a: count[a] / sum(count.values()) for a in range(len(pc.ACTS))}
    assert share[pc.STRAIGHT] > 0.25 and min(share.values()) > 0.005
    assert share[pc.LET_GO] < 0.05


def played(folder: Path) -> None:
    """손으로 적은 연습 조각: 시도 셋 (빼냄, 무너짐, 놓음), 걸음 셋씩."""
    folder.mkdir(parents=True)
    n = len(pc.CELLS)
    x = np.random.default_rng(0).normal(size=(9, n)).astype(np.float32)
    acts = np.array([0, 1, 0, 0, 2, 0, 0, 0, pc.LET_GO], np.int64)
    masks = np.full(9, (1 << len(pc.ACTS)) - 1, np.int64)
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
        cells=json.dumps(pc.CELLS),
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


def test_an_older_part_with_more_cells_is_read_by_name(tmp_path: Path) -> None:
    """12-27의 연습에는 두 층 떨어진 면의 칸도 있다: 이름으로 골라 읽는다."""
    played(tmp_path / "a")
    file, n = tmp_path / "a" / "part-000.npz", len(pc.CELLS)
    with np.load(file) as z:
        kept = dict(z)
    names = [*pc.CELLS[:7], "now +2", *pc.CELLS[7:]]
    kept["x"] = np.insert(kept["x"], 7, 99.0, axis=1)
    kept["cells"] = json.dumps(names)
    np.savez_compressed(file, **kept)
    d = pl.dataset([str(tmp_path / "a")])
    assert d["x"].shape == (9, n) and not (d["x"] == 99.0).any()


def test_some_tries_forget_the_push(tmp_path: Path) -> None:
    """앞 판에서 밀어 둔 블록을 빼는 일도 있다: 시도의 몫만큼은 밀 때 본 것을 비우고 배운다. 시도 하나는 처음부터 끝까지 같다."""
    played(tmp_path / "a")
    d = pl.dataset([str(tmp_path / "a")])
    blind = pl.forget_push(d, 0.5, np.random.default_rng(1))
    cells = [pc.CELLS.index(c) for c in pc.FROM_PUSH]
    assert 0 < blind.sum() < 3
    for t, gone in enumerate(blind):
        mine = d["try"] == t
        assert (d["x"][mine][:, cells] == 0.0).all() == gone
        assert (d["nx"][mine][:, cells] == 0.0).all() == gone or not gone
    kept = [i for i in range(len(pc.CELLS)) if i not in cells]
    assert (d["x"][:, kept] != 0.0).all()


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
    n, rng = len(pc.CELLS), np.random.default_rng(3)
    nets: dict[str, object] = {
        "nets": 2,
        "layers": 2,
        "mean": np.zeros(n),
        "scale": np.ones(n),
        "clip": 5.0,
    }
    for k in range(2):
        nets |= {f"w{k}_0": rng.normal(size=(8, n)), f"b{k}_0": np.zeros(8)}
        nets |= {f"w{k}_1": rng.normal(size=(len(pc.ACTS), 8)), f"b{k}_1": np.zeros(len(pc.ACTS))}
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


def test_a_doubting_net_takes_the_move_its_nets_agree_on(tmp_path: Path) -> None:
    """이름 뒤에 #의심을 붙이면 망들이 갈리는 손짓의 값을 그만큼 낮춰 고른다."""
    n = len(pc.CELLS)
    nets: dict[str, object] = {"nets": 2, "layers": 1, "mean": np.zeros(n), "scale": np.ones(n)}
    for k, risky in enumerate((2.0, -1.0)):
        b = np.full(len(pc.ACTS), -3.0)
        b[pc.STRAIGHT], b[pc.LET_GO] = risky, 0.3
        nets |= {f"w{k}_0": np.zeros((len(pc.ACTS), n)), f"b{k}_0": b}
    folder = tmp_path / "pull-x"
    folder.mkdir()
    np.savez(folder / "q.npz", **nets)  # type: ignore[arg-type]
    file, x, can = folder / "q.npz", np.zeros(n, np.float32), np.ones(len(pc.ACTS), np.bool_)
    rng = np.random.default_rng(0)
    assert pl.policy_of(f"{file}").pick(x, can, rng) == pc.STRAIGHT
    assert pl.policy_of(f"{file}#1").pick(x, can, rng) == pc.LET_GO
    assert pw.label(f"pull={file}#1") == "pull-x#1" and pw.label(f"pull={file}") == "pull-x"


def test_the_fit_learns_to_avoid_the_move_that_drops_the_tower(tmp_path: Path) -> None:
    """작은 연습에서 가르치면 무너뜨리는 손짓보다 빼내는 손짓에 높은 값을 매긴다 (끝에서 끝까지 도는지)."""
    folder, n, rng = tmp_path / "a", len(pc.CELLS), np.random.default_rng(1)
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
                {
                    "seed": i,
                    "key": str(i),
                    "world": "far",
                    "result": r,
                    "over_mm": 0.0,
                    "most_mm": 0.0,
                }
                for i, r in enumerate(ends)
            ]
        ),
        cells=json.dumps(pc.CELLS),
    )
    o = argparse.Namespace(
        data=[str(folder)], out=str(tmp_path / "fit"), name="t", how="iql", tau=0.8, loss="square", nets=2, width=16, epochs=30,
        patience=30, rounds=2, hold=0.2, decay=1e-4, batch=64, lr=1e-2, threads=1, procs=1, seed=0, cuda=False, track=False, blind=0.3, real_times=5,
    )  # fmt: skip
    note = pl.fit(o)
    policy = sn.QPolicy(tmp_path / "fit" / "q.npz")
    q = policy.values(rng.normal(size=(50, n)).astype(np.float32)).mean(axis=0)
    assert (q[:, 0] > q[:, 1] + 1.0).mean() > 0.9
    assert (
        note["tries"] == tries and note["metrics"]["held_mc"] < note["metrics"]["held_floor"] + 0.5
    )
