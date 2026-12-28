"""배운 당기기를 실물 판 프로그램에 잇는 것 (`real_pull.py`)의 시험."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pull_cells as pc  # noqa: E402
import real_pull as rp  # noqa: E402


def net(folder: Path, liked: int, cells: tuple[str, ...] = pc.CELLS) -> Path:
    """늘 liked에 가장 높은 값을 매기는 망."""
    n, acts = len(cells), len(pc.ACTS)
    bias = np.zeros(acts)
    bias[liked] = 1.0
    file = folder / "q.npz"
    np.savez(
        file, nets=1, layers=1, mean=np.zeros(n), scale=np.ones(n), clip=5.0,
        cells=json.dumps(cells), w0_0=np.zeros((acts, n)), b0_0=bias,
    )  # fmt: skip
    return file


def step(above: float | None, flex: float | None, faces: object = None) -> SimpleNamespace:
    return SimpleNamespace(above_mm=above, flex_mm=flex, faces=faces)


def test_the_net_is_asked_and_its_order_is_given(tmp_path: Path) -> None:
    p = rp.puller(net(tmp_path, pc.NOSE_UP))(7, 0.0, 38.0, [step(0.2, 0.5), step(0.4, 0.7)])
    assert p.total == pytest.approx(33.0)
    p.saw(None, 0.1, -0.9)
    name, order = p.next()
    assert (name, order) == ("끝을 들며", pc.Order(roll=pc.NOSE_DEG, run=3.0))
    x = p.pull.cells()
    assert x[pc.CELLS.index("above")] == pytest.approx(0.3)
    assert x[pc.CELLS.index("flex")] == pytest.approx(0.6)
    p.saw({"+1 out": 0.4, "+1 in": 9.0}, 0.1, -0.4)
    assert p.pull.sum["+1 out"] == 0.4 and p.pull.sent == 3.0


def test_a_block_with_no_push_to_remember(tmp_path: Path) -> None:
    """앞 판에서 밀어 둔 블록이거나 표식이 안 읽힌 밀기다: 연습에서 비워 둔 것과 같은 칸이 된다."""
    make = rp.puller(net(tmp_path, pc.STRAIGHT))
    for steps in ([], [step(None, None)] * 3):
        x = make(10, 0.0, 35.0, steps).pull.cells()
        assert [x[pc.CELLS.index(c)] for c in pc.FROM_PUSH] == [0.0, 0.0, 0.0]


def test_it_lets_go_when_it_has_stood_too_often(tmp_path: Path) -> None:
    p = rp.puller(net(tmp_path, pc.SQUARE))(7, 0.0, 38.0, [])
    names = []
    for _ in range(rp.MOST_STOPS + 1):
        p.saw(None, 0.0, 1.0)
        names.append(p.next()[0])
    assert names[-1] == "놓기" and "놓기" not in names[:-1]


def test_a_net_taught_on_other_cells_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        rp.puller(net(tmp_path, 0, (*pc.CELLS[:-1], "다른 칸")))


def test_a_real_pull_is_replayed_as_it_went(tmp_path: Path) -> None:
    """기록의 자리마다 망에 묻되, 다음 자리는 판이 정말 한 움직임을 따른다."""
    rows = [
        {"what": "grip", "layer": 7, "index": 0, "at": 0.0, "low": 0.0, "rise": 0.2, "tilt": -0.9, "inside_mm": 37.0},
        {"what": "step", "at": 3.0, "low": 0.0, "rise": -0.4, "tilt": -1.1, "faces": {"+1 out": 2.0}, "rolled_all": 0.0},
        {"what": "back", "at": 0.0, "low": 0.0, "rise": 0.0, "tilt": -1.0, "faces": {"+1 out": -2.0}, "rolled_all": 0.0},
        {"what": "lower", "at": 0.0, "low": 0.5, "rise": 0.0, "tilt": None, "faces": {}, "rolled_all": 0.0},
        {"what": "end", "end": "left", "at": 0.0, "low": 0.5, "rise": 0.0, "tilt": None},
    ]  # fmt: skip
    make = rp.puller(net(tmp_path, pc.BACK_LOW))
    told = rp.replay(make, rows)
    assert [at for at, _, _ in told] == [0.0, 3.0, 0.0]  # 도로 넣고 낮춘 것은 손짓 하나다
    # 당기기 전에는 도로 넣을 것이 없다
    assert told[1][1] == "도로 넣고 낮추기" and told[0][1] != "도로 넣고 낮추기"
    assert len(rp.grips(rows + rows)) == 2


def pulled(what: str, at: float, **more: object) -> dict[str, object]:
    row: dict[str, object] = {
        "what": what,
        "layer": 7,
        "index": 0,
        "at": at,
        "low": 0.0,
        "rise": 0.0,
        "tilt": 0.1,
    }
    return row | {"faces": {}, "rolled_all": 0.0, "inside_mm": 37.0} | more  # fmt: skip


def test_a_real_pull_becomes_practice(tmp_path: Path) -> None:
    """실물에서 당긴 것도 다음 바퀴의 연습이 된다: 선 자리의 칸과, 거기서 정말 한 손짓과, 끝."""
    import pull_learn as pl

    by_net = [
        pulled("grip", 0.0),
        pulled("square", 0.0, act="각 되돌리기", rolled_all=0.8),
        pulled("step", 3.0, act="높이며", low=-0.5, faces={"+1 out": 1.5, "-1 out": 1.0}, rolled_all=0.8),
        pulled("step", 42.0, act="끝까지 한 번에", low=-0.5, rolled_all=0.8),
        pulled("end", 42.0, end="held"),
    ]  # fmt: skip
    by_rule = [
        pulled("grip", 0.0),
        pulled("step", 3.0, faces={"+1 out": 2.5}),
        pulled("back", 0.0),
        pulled("lower", 0.0, by=0.5, low=0.5),
        pulled("lower", 0.0, by=0.4, low=0.9),
        pulled("step", 3.0, low=0.9, faces={"+1 out": 2.0}),
        pulled("end", 3.0, end="left", low=0.9),
    ]
    file = tmp_path / "pulls.jsonl"
    file.write_text("\n".join(map(json.dumps, by_net + by_rule)), encoding="utf-8")
    rp.main(["tries", str(file), "--out", str(tmp_path / "real")])
    d = pl.dataset([str(tmp_path / "real")])
    first, last = d["a"][d["try"] == 0].tolist(), d["a"][d["try"] == 1].tolist()
    assert first == [pc.SQUARE, pc.HIGHER, pc.REST]
    assert last == [pc.STRAIGHT, pc.BACK_LOW, pc.STRAIGHT, pc.LET_GO]
    assert [m["result"] for m in d["meta"]] == ["out", "let-go"]
    x = d["x"][d["try"] == 0]
    assert x[2][pc.CELLS.index("sum +1 out")] == 1.5 and x[2][pc.CELLS.index("nudge")] == 0.5
    assert x[1][pc.CELLS.index("rolled")] == pytest.approx(0.8)
    assert (d["mask"] >> d["a"] & 1).all()
    # 당기다 탑이 무너진 판: 끝 줄이 없어도 무너진 시도로 든다
    file.write_text("\n".join(map(json.dumps, by_rule[:2])), encoding="utf-8")
    assert not rp.collect([(file, set())], tmp_path / "none")
    (down,) = rp.collect([(file, {(7, 0)})], tmp_path / "fell")
    assert down["meta"]["result"] == "fell" and down["a"] == [pc.STRAIGHT, pc.STRAIGHT]


def test_a_practice_before_the_pull_is_set_aside(tmp_path: Path) -> None:
    """빼기 전에 해 본 연습(`pull_practice`)은 당기기의 시도에 넣지 않는다: 넘겨받은 자리가 처음이고, 그때의 손과 블록에서 시작한다."""
    import pull_learn as pl

    tried = {"mode": "practice", "trial": 1, "hand": {"high": -0.5}}
    rows = [
        pulled("grip", 0.0, rise=0.3, tilt=-0.9),
        pulled("square", 0.0, act="연습 1 맞춤", part="set", low=0.5, **tried),
        pulled("step", 3.0, act="연습 1 나감", part="out", low=0.5, faces={"+1 out": 2.5}, **tried),
        pulled("step", 0.0, act="연습 1 돌아옴", part="back", low=0.5, faces={"+1 out": -2.5}, **tried),
        pulled("handed", 0.0, act="연습 끝", mode="practice", part="handed", low=0.5, rise=-0.2, tilt=0.4),
        pulled("step", 3.0, low=0.5, faces={"+1 out": 0.2}),
        pulled("step", 42.0, low=0.5),
        pulled("end", 42.0, end="held", low=0.5),
    ]  # fmt: skip
    (grip,) = rp.grips(rows)
    assert [r["what"] for r in grip] == ["grip", "step", "step", "end"]
    assert (grip[0]["low"], grip[0]["rise"], grip[0]["tilt"]) == (0.5, -0.2, 0.4)
    file = tmp_path / "pulls.jsonl"
    file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (one,) = rp.collect([(file, set())], tmp_path / "real")
    assert one["a"] == [pc.STRAIGHT, pc.STRAIGHT] and one["meta"]["result"] == "out"
    x = pl.dataset([str(tmp_path / "real")])["x"]
    assert x[0][pc.CELLS.index("nudge")] == pytest.approx(-0.5)  # 연습이 낮춰 둔 손에서 시작한다
    assert x[0][pc.CELLS.index("tilt")] == pytest.approx(0.4)
    assert x[0][pc.CELLS.index("tries")] == 0.0 and x[1][
        pc.CELLS.index("sum +1 out")
    ] == pytest.approx(0.2)
    # 연습하다 블록을 놓친 물기: 당기기의 시도가 아니다
    lost = [*rows[:3], pulled("end", 3.0, end="missed", **tried)]
    file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in lost), encoding="utf-8")
    assert not rp.collect([(file, set())], tmp_path / "none")


def test_a_bite_that_missed_does_not_end_the_pull_before_it(tmp_path: Path) -> None:
    """물지 못한 물기는 문 줄 없이 끝 줄만 남는다. 그 줄을 앞 물기에 붙이면 다 뺀 블록이 놓친 것으로 적힌다 (12-28 리허설 k2의 5층)."""
    rows = [
        pulled("grip", 0.0, tilt=0.1),
        pulled("step", 3.0, faces={"+1 out": 0.2}),
        pulled("step", 42.0),
        pulled("end", 42.0, end="held"),
        {**pulled("end", 0.0, end="missed", gripped=False), "layer": 9, "index": 1},
        {**pulled("grip", 0.0, tilt=0.0), "layer": 9, "index": 1},
        {**pulled("step", 3.0, faces={"+1 out": 2.9}), "layer": 9, "index": 1},
        {**pulled("end", 3.0, end="left"), "layer": 9, "index": 1},
        {**pulled("end", 0.0, end="missed", gripped=False), "layer": 9, "index": 1},
    ]  # fmt: skip
    first, second = rp.grips(rows)
    assert [r["what"] for r in first] == ["grip", "step", "step", "end"]
    assert [r["what"] for r in second] == ["grip", "step", "end"]
    file = tmp_path / "pulls.jsonl"
    file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    one, two = rp.collect([(file, set())], tmp_path / "real")
    assert (one["meta"]["result"], two["meta"]["result"]) == ("out", "let-go")
