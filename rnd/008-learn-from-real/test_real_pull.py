"""배운 당기기를 실물 판 프로그램에 잇는 것 (`real_pull.py`)의 시험."""

import json
import math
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
    assert [at for at, _, _ in told] == [0.0, 3.0, 0.0, 0.0]
    assert (
        told[1][1] == "도로 넣고 낮추기" and told[0][1] != "도로 넣고 낮추기"
    )  # 당기기 전에는 도로 넣을 것이 없다
    assert len(rp.grips(rows + rows)) == 2
    assert not math.isnan(make(7, 0.0, 38.0, []).total)
