"""갈라 보기(`pull_fork.py`)의 시험: 베낀 순간은 똑같이 이어지고, 이득은 규칙과 견준 차이고, 배운 망은 규칙이 못하는 자리에서만 벗어난다."""

import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pull_cells as pc  # noqa: E402
import pull_fork as pf  # noqa: E402
import pull_learn as pl  # noqa: E402
import pull_ways as pw  # noqa: E402
import senses as sn  # noqa: E402
from test_pull_ways import bitten, record  # noqa: E402, F401

END = sn.Reward()


def test_a_copied_moment_goes_on_the_same(record: pw.Record) -> None:  # noqa: F811
    """선 자리를 베끼면 물리와 읽기의 틀림까지 같다: 같은 손짓은 같은 데로 가고, 사본에서 한 일은 원래 것을 건드리지 않는다."""
    hand = pl.Hand(bitten(record, 0.0))
    hand.do(pc.STRAIGHT)
    same, other = pf.copied(hand), pf.copied(hand)
    before, was = hand.at.w.data.qpos.copy(), hand.look()
    other.do(pc.BACK_LOW)
    same.do(pc.STRAIGHT)
    assert (hand.at.w.data.qpos == before).all() and (hand.look() == was).all()
    assert hand.pull.tries == 0 and len(hand.at.rows) < len(other.at.rows)
    hand.do(pc.STRAIGHT)
    assert (hand.at.w.data.qpos == same.at.w.data.qpos).all() and (hand.look() == same.look()).all()


class Fake:
    """물리 없는 손: 규칙은 곧게만 당긴다. 셋째 자리에서 낮추면 빼내고, 놓으면 놓은 것이고, 나머지는 여섯 번 뒤 무너진다."""

    def __init__(self) -> None:
        self.at: Any = SimpleNamespace(done=False, value=lambda _: 1.0, over_at_grip=1.0)
        self.pull = pc.Pull(7, 0.0, 38.0, 0.0, 0.0)
        self.pull.ruled = lambda *_: pc.STRAIGHT  # type: ignore[method-assign]
        self.result, self.stops = "", 0

    def look(self) -> np.ndarray:
        return self.pull.cells()

    def mask(self) -> np.ndarray:
        m = np.zeros(len(pc.ACTS), np.bool_)
        m[[pc.STRAIGHT, pc.LOWER, pc.LET_GO]] = True
        return m

    def do(self, act: int) -> None:
        third = self.stops == 2
        self.stops += 1
        self.pull.stops = self.stops
        if act == pc.LET_GO:
            self.result = "let-go"
        elif act == pc.LOWER and third:
            self.result = "out"
        elif self.stops == 6:
            self.result = "fell"
        self.at.done = bool(self.result)


def test_a_gain_is_the_difference_from_the_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    """같은 자리에서 손짓 하나만 달리하고 다시 규칙으로 끝까지 간 점수에서, 규칙으로 간 점수를 뺀다. 서서 보는 값도 든다."""
    monkeypatch.setattr(pf, "copied", copy.deepcopy)
    monkeypatch.setattr(pf, "SPOTS", 6)
    monkeypatch.setattr(Fake, "__deepcopy__", lambda self, _: again(self), raising=False)
    got = pf.explored(Fake(), "unroll", 1, np.random.default_rng(0))  # type: ignore[arg-type]
    assert (
        got is not None
        and got["result"] == "fell"
        and got["score"] == pytest.approx(END.fell - 6 * pl.STEP_COST)
    )
    gain = {(r["at"], r["act"]): r["gain"] for r in got["forks"]}
    # 뽑힌 자리마다 놓기는 늘 해 보고, 나머지에서 하나(여기서는 낮추기뿐)를 더 해 본다
    assert sorted(gain) == [(k, a) for k in range(6) for a in (pc.LOWER, pc.LET_GO)]
    assert gain[2, pc.LOWER] == pytest.approx(END.out - END.fell + 3 * pl.STEP_COST)
    assert gain[0, pc.LOWER] == 0.0  # 거기서는 낮춰도 같은 끝이다
    assert gain[0, pc.LET_GO] == pytest.approx(END.stop - END.fell + 5 * pl.STEP_COST)
    assert [p["rule"] for p in got["path"]] == [pc.STRAIGHT] * 6
    assert {r["weight"] for r in got["forks"]} == {1.0}
    # 갈라진 뒤에 규칙으로 지나간 자리도 남는다: k째 자리에서 낮추면 남은 5 - k곳을 더 지나고(셋째 자리는 거기서 끝난다), 놓으면 없다
    then = {(r["at"], r["act"]): [p["rule"] for p in r["then"]] for r in got["forks"]}
    for k in range(6):
        assert then[k, pc.LET_GO] == []
        assert then[k, pc.LOWER] == ([] if k == 2 else [pc.STRAIGHT] * (5 - k))


def test_the_ways_after_the_fork_are_kept_with_it(tmp_path: Path) -> None:
    """갈라진 뒤에 지나간 자리는 갈래마다 묶여 남는다. 그것이 없는 앞서 모은 조각도 같이 읽는다."""

    def spot(v: float) -> dict[str, Any]:
        return {"x": np.full(len(pc.CELLS), v, np.float32), "mask": 3, "rule": pc.STRAIGHT}

    def fork(at: int, *then: float) -> dict[str, Any]:
        row = {"at": at, "act": pc.LOWER, "gain": 1.0, "weight": 1.0, "end": "out"}
        return row | {"then": [spot(v) for v in then]}

    meta = {"key": "a", "seed": 1, "score": 0.5}
    bites = [
        {"path": [spot(0.0)], "forks": [fork(0), fork(0, 1.0, 2.0)], "meta": meta},
        {"path": [spot(0.5)], "forks": [fork(0, 3.0)], "meta": meta | {"key": "b"}},
    ]
    pf.keep(tmp_path / "part-a-0000.npz", bites)
    with np.load(tmp_path / "part-a-0000.npz") as z:
        assert z["then_x"][:, 0].tolist() == [1.0, 2.0, 3.0] and z["then"].tolist() == [0, 0, 2, 3]
        assert z["then_rule"].tolist() == [pc.STRAIGHT] * 3 and z["at"].tolist() == [0, 0, 1]


def again(self: Fake) -> Fake:
    new = Fake()
    new.at = SimpleNamespace(**vars(self.at))
    new.result, new.stops, new.pull.stops = self.result, self.stops, self.stops
    return new


def test_only_some_stops_are_forked_and_weigh_as_all_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """물기마다 몇 자리만 뽑아 갈라 보고, 뽑힐 확률만큼 무겁게 센다. 규칙이 깨끗이 뺀 물기에서는 벗어나 봐야 잃기만 하니 한 자리만 본다. 지나온 자리의
    칸은 갈라 보지 않아도 모두 적는다."""
    monkeypatch.setattr(pf, "copied", copy.deepcopy)
    monkeypatch.setattr(Fake, "__deepcopy__", lambda self, _: again(self), raising=False)

    class Easy(Fake):
        def do(self, act: int) -> None:
            super().do(act)
            self.result = "out" if self.result == "fell" else self.result

    for kind, spots in ((Fake, pf.SPOTS), (Easy, pf.EASY_SPOTS)):
        monkeypatch.setattr(sys.modules[__name__], "Fake", kind)
        seen: set[int] = set()
        for i in range(30):
            got = pf.explored(kind(), "unroll", 1, np.random.default_rng(i))  # type: ignore[arg-type]
            assert got is not None and len(got["path"]) == 6
            mine = {r["at"] for r in got["forks"]}
            assert len(mine) == spots and {r["weight"] for r in got["forks"]} == {6 / spots}
            seen |= mine
        assert seen == set(range(6))


def written(folder: Path, bites: int = 1200, others: bool = True, **by: str) -> None:
    """손으로 적은 갈라 보기: 물기마다 자리 넷 가운데 셋을 갈라, 놓기와 다른 손짓 하나(others)를 해 봤다. 위 블록이 따라온 자리(now +1 out이
    크다)에서는 놓기가 낫고, 낮추면 대개 조금 낫지만 여덟에 하나는 무너지고, 나머지는 조금 못하다."""
    rng, n = np.random.default_rng(1), len(pc.CELLS)
    x = rng.normal(size=(bites * 4, n)).astype(np.float32)
    left_out = rng.integers(4, size=bites)
    at = np.repeat(np.flatnonzero(np.arange(len(x)) % 4 != np.repeat(left_out, 4)), 2)
    dragged = x[at, pc.CELLS.index("now +1 out")] > 0.5
    rest = [a for a in range(len(pc.ACTS)) if a not in (pc.LET_GO, pc.STRAIGHT)]
    act = np.where(np.arange(len(at)) % 2 == 0, pc.LET_GO, rng.choice(rest, len(at)))
    lower = np.where(rng.random(len(at)) < 1 / 8, -6.0, 0.4)
    gain = np.where(act == pc.LOWER, lower, rng.normal(-0.3, 0.5, len(at)))
    gain = np.where(act == pc.LET_GO, np.where(dragged, 1.0, -1.2), gain)
    if not others:
        at, act, gain = at[::2], act[::2], gain[::2]
    folder.mkdir(parents=True)
    np.savez_compressed(
        folder / "part-t-0000.npz",
        x=x,
        mask=np.full(len(x), (1 << len(pc.ACTS)) - 1),
        rule=np.full(len(x), pc.STRAIGHT),
        first=np.arange(0, len(x) + 1, 4),
        at=at,
        act=act,
        gain=gain.astype(np.float32),
        weight=np.full(len(at), 4 / 3, np.float32),
        end=np.zeros(len(at), np.int64),
        meta=json.dumps(
            [{"seed": i // 3, "key": str(i), "world": "far", "result": "out", "score": 0.5} | by
             for i in range(bites)]
        ),
        cells=json.dumps(pc.CELLS),
    )  # fmt: skip


def test_letting_go_is_learned_wherever_the_rule_went_on(tmp_path: Path) -> None:
    """놓기를 갈라 보지 않은 자리도 규칙대로 간 끝을 안다: 물기의 처음 길과 갈라진 뒤의 길의 자리마다 놓기의 줄이 하나씩 생기고, 남은 점수는 거기까지
    서서 본 값을 뺀 것이다. 규칙이 스스로 놓은 자리에서는 견줄 것이 없다."""

    def spot(stops: int, rule: int = pc.STRAIGHT) -> dict[str, Any]:
        x = np.zeros(len(pc.CELLS), np.float32)
        x[pc.CELLS.index("stops")] = stops
        return {"x": x, "mask": -1, "rule": rule}

    let = {"at": 0, "act": pc.LET_GO, "gain": -0.7, "weight": 1.5, "end": "let-go", "then": []}
    low = {"at": 0, "act": pc.LOWER, "gain": -1.0, "weight": 1.5, "end": "let-go"}
    low["then"] = [spot(1), spot(2, pc.LET_GO)]
    path = [spot(0), spot(1), spot(2)]
    meta = {"key": "a", "seed": 4, "score": 0.5}
    pf.keep(tmp_path / "part-a-0000.npz", [{"path": path, "forks": [low, let], "meta": meta}])
    d = pf.dataset([str(tmp_path)])
    every, only = pf.rows_of(d, "all"), pf.rows_of(d, "path")
    assert every["at"].tolist() == [0, 0, 1, 2, 3] and only["at"].tolist() == [0, 0, 1, 2]
    assert every["paired"].tolist() == [True, True, False, False, False]
    assert every["act"][2:].tolist() == [pc.LET_GO] * 3 and set(every["seed"]) == {4}
    cost = pl.STEP_COST
    assert every["left"].tolist() == pytest.approx(
        [0.5, 0.5, 0.5 + cost, 0.5 + 2 * cost, -0.5 + cost]
    )
    # 놓기는 이제 자리마다 한 번씩 있으니 뽑힐 확률로 부풀리지 않는다
    assert every["weight"].tolist() == [1.5, 1.0, 1.0, 1.0, 1.0]
    none = pf.rows_of(d, "none")
    assert none["paired"].all() and none["weight"].tolist() == [1.5, 1.5]


def test_the_worth_of_leaving_is_counted_from_the_forks(tmp_path: Path) -> None:
    """망이 처음 벗어날 자리의 갈래로, 물기 하나의 이득을 치우치지 않게 센다: 따라온 자리에서만 놓으면, 자리 넷 가운데 하나라도 따라온 물기의 몫이
    곧 이득이다."""
    written(tmp_path / "a")
    d = pf.dataset([str(tmp_path / "a")])
    dragged = d["x"][:, pc.CELLS.index("now +1 out")] > 0.5
    told = np.full((len(d["x"]), len(pc.ACTS)), -1.0)
    told[dragged, pc.LET_GO] = 1.0
    leaves = np.mean(dragged.reshape(-1, 4).any(axis=1))
    got, off, share = pf.worth(d, told, 0.1, 1)
    assert share == pytest.approx(leaves) and abs(got - leaves) < 3 * off < 0.15
    assert pf.worth(d, told, 2.0, 1) == (0.0, 0.0, 0.0)


def test_forks_of_another_rule_or_bite_are_not_mixed(tmp_path: Path) -> None:
    """이득은 바탕과 무는 법에 견준 것이라, 다른 바탕의 갈래와 섞지 않는다. 그것을 적지 않은 앞의 조각은 되돌리기 규칙과 센 물기다."""
    written(tmp_path / "a", 6, base="unroll")
    assert pf.dataset([str(tmp_path / "a")])["by"] == ("unroll", "")
    written(tmp_path / "b", 6, base="unroll", bite="~3")
    with pytest.raises(AssertionError, match="바탕"):
        pf.dataset([str(tmp_path / "a"), str(tmp_path / "b")])


def test_a_fork_is_bitten_as_it_is_told(record: pw.Record) -> None:  # noqa: F811
    hand = pf.bitten(record, 3, "~3")
    assert hand is not None and hand.at.pinch == 3.0


def test_the_net_leaves_the_rule_only_where_it_is_worse(tmp_path: Path) -> None:
    written(tmp_path / "a", base="unroll-on", bite="~3")
    o = argparse.Namespace(
        data=[str(tmp_path / "a")], out=str(tmp_path / "fork-t"), name="t", nets=3, width=32, epochs=40,
        folds=3, batch=256, lr=3e-3, decay=1e-3, threads=2, seed=0, blind=0.0, more="all",
        track=False,
    )  # fmt: skip
    note = pf.fit(o)
    policy = sn.QPolicy(tmp_path / "fork-t" / "q.npz")
    assert (policy.base, policy.bite) == ("unroll-on", "~3") and policy.margin >= 0.0
    rng, left, lowered = np.random.default_rng(5), {True: 0, False: 0}, 0
    for i in range(200):
        pull = pc.Pull(7, 0.0, 38.0, 0.0, 0.0)
        pull.ruled = lambda *_: pc.STRAIGHT  # type: ignore[method-assign]
        cells = rng.normal(size=len(pc.CELLS)).astype(np.float32)
        cells[pc.CELLS.index("now +1 out")] = 1.5 if i % 2 else -1.0
        pull.cells = lambda cells=cells: cells  # type: ignore[method-assign]
        act = pc.chosen(policy, pull, rng)
        lowered += act == pc.LOWER
        left[bool(i % 2)] += act == pc.LET_GO
    assert left[True] > 90 and left[False] < 8
    assert lowered < 8  # 여덟에 하나 무너지는 손짓은 나머지가 +0.4라도 평균이 손해다
    assert note["metrics"]["gain_per_bite"] > 0.4


def test_letting_go_can_be_learned_alone(tmp_path: Path) -> None:
    """놓기만 갈라 본 자료(`--each 0`)로는 언제 놓을지만 배운다: 해 보지 않은 손짓은 고르지 않고, 이득을 셀 때도 넣지 않는다."""
    written(tmp_path / "a", 600, others=False, base="unroll-on", bite="~3")
    o = argparse.Namespace(
        data=[str(tmp_path / "a")], out=str(tmp_path / "fork-t"), name="t", nets=2, width=32, epochs=20,
        folds=2, batch=256, lr=3e-3, decay=1e-3, threads=2, seed=0, blind=0.0, more="none",
        track=False,
    )  # fmt: skip
    note = pf.fit(o)
    json.loads((tmp_path / "fork-t" / "pull.json").read_text(encoding="utf-8"), parse_constant=bad)
    assert "known_other" not in note["metrics"] and note["metrics"]["known_let_go"] > 0.3
    policy = sn.QPolicy(tmp_path / "fork-t" / "q.npz")
    assert np.flatnonzero(policy.tried).tolist() == [pc.LET_GO]
    policy.margin, policy.doubt = 0.0, 0.0
    rng, picked = np.random.default_rng(5), {True: set[int](), False: set[int]()}
    for i in range(100):
        pull = pc.Pull(7, 0.0, 38.0, 0.0, 0.0)
        pull.ruled = lambda *_: pc.HIGHER  # type: ignore[method-assign]
        cells = rng.normal(size=len(pc.CELLS)).astype(np.float32)
        cells[pc.CELLS.index("now +1 out")] = 2.0 if i % 2 else -1.0
        pull.cells = lambda cells=cells: cells  # type: ignore[method-assign]
        picked[bool(i % 2)].add(pc.chosen(policy, pull, rng))
    assert picked[False] == {pc.HIGHER} and pc.LET_GO in picked[True] <= {pc.HIGHER, pc.LET_GO}


def bad(word: str) -> None:
    raise ValueError(f"수가 아닌 값이 적혔다: {word}")


def test_a_stopped_round_goes_on_with_what_is_left(tmp_path: Path) -> None:
    """PC마다 제 몫만 하고, 멈췄다 다시 하면 그 폴더에 있는 물기는 건너뛴다. 앞에서 한 것이 있어도 몫은 그대로다."""
    keys = [str(i) for i in range(30)]
    mine = pf.todo(keys, tmp_path, 11, 3, [0, 1])
    other = pf.todo(keys, tmp_path, 11, 3, [2])
    assert sorted(mine + other) == list(range(30)) and len(other) == 10
    spot = {"x": np.zeros(len(pc.CELLS), np.float32), "mask": 1, "rule": 0}
    fork = {"at": 0, "act": 8, "gain": 0.0, "weight": 1.0, "end": "out", "then": []}
    did = [{"path": [spot], "forks": [fork], "meta": {"key": keys[i], "seed": 1}} for i in mine[:4]]
    pf.keep(tmp_path / "part-pc-0000.npz", did)
    assert pf.todo(keys, tmp_path, 11, 3, [0, 1]) == mine[4:]
    assert pf.todo(keys, tmp_path, 11, 3, [2]) == other


def test_the_real_puller_takes_the_same_net(tmp_path: Path) -> None:
    """실물 판의 연결(`real_pull.puller`)도 이 망을 읽어, 규칙에서 벗어날 때만 벗어난다."""
    import real_pull as rp
    from test_pull_cells import gains

    make = rp.puller(gains(tmp_path, **{str(pc.LOWER): 0.2}))
    p = make(7, 0.0, 38.0, [])
    p.saw(None, 0.0, 0.0)
    assert p.choose() == pc.LOWER and p.values[pc.LOWER] > 0.0 == p.values[pc.STRAIGHT]
    p = rp.puller(gains(tmp_path, **{str(pc.LOWER): 0.1}))(7, 0.0, 38.0, [])
    p.saw(None, 0.0, -1.2)
    assert p.choose() == pc.SQUARE
