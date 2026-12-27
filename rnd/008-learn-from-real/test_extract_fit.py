"""값 망 가르치기(`extract_fit.py`)의 시험.

망끼리는 서로를 보지 않는다 (iql의 과녁은 제 V다). 그래서 프로세스마다 하나씩 나눠 가르쳐도 한 줄로 가르친 것과 같아야 한다:
판 뒤에 다시 배우는 시간을 망 수만큼 줄이려는 것이고, 나눴다고 결과가 달라지면 안 된다.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import extract_fit as ef
import senses as sn


def steps(n: int = 480) -> tuple[dict[str, Any], list[Any]]:
    """손짓 둘 가운데 하나를 고른 걸음들: 0번을 고르면 끝 점수가 -1, 1번이면 +1이다 (칸은 아무 값)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, sn.SIZE)).astype(np.float32)
    a = rng.integers(0, 2, n)
    held = np.arange(n) % 6 == 0
    train = np.flatnonzero(~held)
    data = {
        "x": x,
        "nx": np.roll(x, -1, axis=0),
        "a": a,
        "r": np.where(a == 1, 1.0, -1.0),
        "g": np.where(a == 1, 1.0, -1.0),
        "done": np.ones(n),
        "known": np.ones(n, dtype=np.bool_),
        "test_idx": np.flatnonzero(held),
    }
    picks = [np.repeat(train, rng.poisson(1.0, len(train))) for _ in range(2)]
    return data, picks


def options(**more: Any) -> argparse.Namespace:
    base: dict[str, Any] = {
        "nets": 2,
        "width": 16,
        "epochs": 4,
        "patience": 6,
        "lr": 3e-3,
        "decay": 1e-4,
        "batch": 64,
        "seed": 0,
        "how": "iql",
        "tau": 0.8,
        "doubt": 0.5,
        "rounds": 2,
        "cuda": False,
        "threads": 1,
        "procs": 1,
    }
    return argparse.Namespace(**{**base, **more})


def taught(folder: Path, **more: Any) -> list[dict[str, Any]]:
    data, picks = steps()
    ef.put_steps(folder, data, picks)
    return ef.learn(options(**more), folder, -1.0, 1.0, time.time())


def values(layers: list[tuple[Any, Any]], x: Any) -> Any:
    h = np.asarray(x, dtype=np.float64)
    for i, (w, b) in enumerate(layers):
        h = h @ w.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h


def test_nets_taught_in_separate_processes_come_out_the_same_as_nets_taught_in_a_row(
    tmp_path: Path,
) -> None:
    row = taught(tmp_path / "row", procs=1)
    apart = taught(tmp_path / "apart", procs=2)
    assert [n["k"] for n in row] == [n["k"] for n in apart] == [0, 1]
    for one, other in zip(row, apart, strict=True):
        assert len(one["layers"]) == 3
        for (w, b), (w2, b2) in zip(one["layers"], other["layers"], strict=True):
            np.testing.assert_array_equal(w, w2)
            np.testing.assert_array_equal(b, b2)
        assert one["rounds"] == other["rounds"]
        assert one["log"] == other["log"]
    # 망마다 제 난수로 처음 값과 걸음 차례를 뽑는다: 두 망은 서로 다르다
    assert not np.array_equal(row[0]["layers"][0][0], row[1]["layers"][0][0])


def test_a_net_learns_the_end_score_of_the_move_taken_in_its_steps(tmp_path: Path) -> None:
    first, _ = taught(tmp_path / "mc", how="mc", epochs=40, patience=40)
    data, _ = steps()
    q = values(first["layers"], data["x"])
    assert q.shape == (len(data["x"]), ef.ACTIONS)
    assert q[:, 1].mean() > 0.6
    assert q[:, 0].mean() < -0.6
    assert first["rounds"] == []
    assert {"net", "epoch", "train", "held_mc"} == set(first["log"][0])
    assert [row["epoch"] for row in first["log"]] == list(range(1, len(first["log"]) + 1))


@pytest.mark.parametrize("how", ["mc", "iql"])
def test_a_rare_collapse_weighs_what_it_costs(tmp_path: Path, how: str) -> None:
    """여덟에 하나 무너지는(-5) 손짓의 값은 그 평균(+0.28)이다: 늘 +0.5를 받는 손짓보다 낮다. 12-27까지는 1보다 큰 차를 깎아 재서 +0.9로 배웠고,
    그 값으로 고르면 탑을 무너뜨리는 쪽을 골랐다."""
    n, rng = 6000, np.random.default_rng(4)
    data, _ = steps(n)
    fell = rng.random(n) < 0.12
    data["g"] = np.where(data["a"] == 1, 0.5, np.where(fell, -5.0, 1.0))
    data["r"] = data["g"]
    train = np.setdiff1d(np.arange(n), data["test_idx"])
    ef.put_steps(tmp_path, data, [train])
    o = options(how=how, nets=1, epochs=8, patience=8, rounds=3, lr=1e-3)
    (net,) = ef.learn(o, tmp_path, -5.0, 1.0, time.time())
    q = values(net["layers"], data["x"][data["test_idx"]])
    assert q[:, 0].mean() == pytest.approx(0.28, abs=0.2)
    assert q[:, 1].mean() == pytest.approx(0.5, abs=0.15)


def test_each_round_of_the_next_step_stage_is_reported_for_every_net(tmp_path: Path) -> None:
    nets = taught(tmp_path / "iql", rounds=3)
    for n in nets:
        assert len(n["rounds"]) == 3
        assert all(np.isfinite(loss) and np.isfinite(worth) for loss, worth in n["rounds"])


def test_the_coupled_stage_still_runs_from_nets_taught_apart(tmp_path: Path) -> None:
    """fqi는 과녁에 망들의 평균과 흩어짐을 쓴다: 끝 점수 단계만 나눠 가르치고, 그 뒤는 한 프로세스에서 같이 돈다."""
    folder = tmp_path / "fqi"
    data, picks = steps()
    ef.put_steps(folder, data, picks)
    o = options(how="fqi", rounds=2, procs=2)
    nets = ef.learn(o, folder, -1.0, 1.0, time.time())
    assert all(n["rounds"] == [] for n in nets)
    nmask = np.ones((len(data["x"]), ef.ACTIONS), dtype=np.bool_)
    layers, log = ef.fqi(
        o, folder, [n["layers"] for n in nets], picks, nmask, -1.0, 1.0, time.time()
    )
    assert [row["round"] for row in log] == [1, 2]
    assert {"round", "train", "held_td", "target"} == set(log[0])
    assert len(layers) == 2
    assert not np.array_equal(layers[0][0][0], nets[0]["layers"][0][0])


def tiny() -> float:
    """아주 작은 두 수의 곱 (float32의 비정규 수 범위다): 그런 수를 0으로 내려 두면 0이 나온다."""
    import torch

    return float((torch.tensor([1e-30]) * torch.tensor([1e-10]))[0])


def test_teaching_flushes_numbers_too_small_to_matter(tmp_path: Path) -> None:
    """기록 전체로 가르치면 걸음이 쌓일수록 비정규 수 셈이 늘어 걸음 하나가 7 ms에서 15 ms 넘게 느려졌다 (12-25에 잼: 0으로 내리면
    6 ms 안팎으로 고르다). 가르치는 프로세스는 그런 수를 0으로 내린다."""
    import torch

    torch.set_flush_denormal(False)
    assert tiny() > 0.0
    try:
        taught(tmp_path / "flush", rounds=1)
        assert tiny() == 0.0
    finally:
        torch.set_flush_denormal(False)


COLS = ("phase", "action", "mask")
PUSH, GRIP, LEAVE, PULL = 0, 2, 3, 4


def tried(*actions: int) -> Any:
    """손짓들만 적힌 시도의 줄 (첫 줄은 손대기 전)."""
    return np.array([[0.0, float(a), 511.0] for a in (0, *actions)])


def test_tries_pulled_by_the_run_program_are_taught_up_to_the_grip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """실물 판 프로그램이 당긴 시도는 당긴 손짓의 뜻(간 폭, 낮춘 양)이 손짓 표와 달라 물기에서 자른다. 끝은 이미 그 프로그램의 것이다."""
    kinds = [{"result": "out"}, {"result": "let-go", "program": True}, {"result": "broken"}]
    rows = [tried(PUSH, GRIP, PULL), tried(PUSH, PUSH, GRIP, -1, -1), tried(PUSH)]
    monkeypatch.setattr(ef, "read_parts", lambda _: (rows, kinds, COLS))
    asked: list[Any] = []

    class Pool:
        def __init__(self, *_: Any) -> None: ...
        def __enter__(self) -> "Pool":
            return self

        def __exit__(self, *_: Any) -> None: ...
        def map(self, _: Any, work: list[Any], chunksize: int) -> list[dict[str, Any]]:
            asked.extend(work)
            return [{"a": np.zeros(2)} for _ in work]

    monkeypatch.setattr(ef, "ProcessPoolExecutor", Pool)
    got = ef.dataset(["x"], 1, 1, sn.Reward())
    assert [m["result"] for m in got["meta"]] == ["out", "let-go"]
    assert [work[0][1:, 1].tolist() for work in asked] == [[PUSH, GRIP, PULL], [PUSH, PUSH, GRIP]]


def test_a_try_ends_where_the_run_program_takes_over() -> None:
    """물기부터는 실물 판 프로그램이 한다: 물기를 마지막 손짓으로 자르고, 끝은 그 프로그램이 같은 탑에서 당긴 것으로 바꾼다."""
    ends = {"a/b/part-1.npz#0": {"result": "out", "over_mm": 0.4}}
    meta = {"result": "let-go", "over_mm": 6.0, "layer": 7}

    def cut(rows: Any, m: dict[str, Any], key: str) -> Any:
        return ef.handed_over(rows, m, COLS, ends, key)

    rows, now = cut(tried(PUSH, PUSH, GRIP, PULL, PULL), meta, "a/b/part-1.npz#0")
    assert rows[1:, 1].tolist() == [PUSH, PUSH, GRIP]
    assert now == {"result": "out", "over_mm": 0.4, "layer": 7} and meta["result"] == "let-go"
    # 옆에서 보고 그만둔 것도 물기를 골랐으니 그 프로그램이 당긴 끝을 쓴다. 아직 다시 당겨 보지 않은 것은 배우지 않는다
    assert cut(tried(PUSH, GRIP, LEAVE), meta, "a/b/part-1.npz#1") is None
    # 물기를 고르지 않은 시도와, 손이 들어갈 자리가 없던 물기는 끝이 그대로다
    left = {"result": "left", "over_mm": 1.0, "layer": 7}
    rows, now = cut(tried(PUSH, LEAVE), left, "a/b/part-1.npz#2")
    assert len(rows) == 3 and now == left
    # 그 프로그램이 당긴 시도는 다시 당겨 볼 것이 없다
    own = {"result": "fell", "over_mm": 3.0, "layer": 7, "program": True}
    rows, now = cut(tried(PUSH, GRIP, -1), own, "a/b/part-1.npz#4")
    assert len(rows) == 3 and now == own
    none = {"result": "no-room", "over_mm": 1.0, "layer": 7}
    rows, now = cut(tried(PUSH, GRIP), none, "a/b/part-1.npz#3")
    assert len(rows) == 3 and now == none


def test_real_tries_end_at_the_grip_when_the_run_program_pulls(tmp_path: Path) -> None:
    """실물 시도의 당기기는 바로 그 프로그램이 한 것이라, 끝은 그대로 두고 물기에서 자른다."""
    n = 5
    row = {
        "layer": 7,
        "index": 0,
        "who": "real-q",
        "game": "g",
        "result": "out",
        "over_mm": 1.5,
        "reads": np.zeros((n, len(sn.READ))).tolist(),
        "masks": [511] * n,
        "actions": [PUSH, PUSH, GRIP, PULL, PULL],
    }
    file = tmp_path / "tries.json"
    file.write_text(json.dumps({"tries": [row]}), encoding="utf-8")
    reward = sn.Reward()
    (whole,), _ = ef.real_items(str(file), 1, reward)
    (cut,), _ = ef.real_items(str(file), 1, reward, handed=True)
    assert len(whole["a"]) == 5 and cut["a"].tolist() == [PUSH, PUSH, GRIP]
    assert cut["done"].tolist() == [False, False, True] and cut["known"].all()
    assert cut["r"][-1] == whole["r"][-1]
