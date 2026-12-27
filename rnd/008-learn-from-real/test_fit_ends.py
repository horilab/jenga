"""끝면 층만 읽는 눈으로 값 망을 가르치고 쓰는 길의 시험 (`extract_fit.py fit --ends`, `real_judge.py`, `extract.py run`).

값 망의 칸 가운데 위층 읽기에서 나오는 것만 달라지고, 트윈의 시도(블록 자세)와 실물의 시도(걸음 기록의 블록마다 읽은 값)가 같은
셈으로 읽히고, 값 망이 배운 눈과 쓰는 쪽의 눈이 어긋나면 멈추는지를 지킨다. 물리를 돌리지 않는다."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import extract_fit as ef  # noqa: E402
import real_judge as rj  # noqa: E402
import senses as sn  # noqa: E402

F = NDArray[np.float64]
ABOVE = sn.READ.index("above")
LAYER = 7
PUSHES = 6
ENDS_CELLS = [11, 12, 13, 14, 33, 34, 35] + [
    sn.EYE[sn.EYE_CELLS.index(name)] for name in ("above_unread", "above_slope")
]
"""값 망의 칸 가운데 위층 읽기에서 나오는 것: 밀기의 넷(지금, 끝 셋, 처음 셋, 기울기)과 당기기의 셋, 휨 없이 낸 칸의 둘"""
REST = [i for i in range(sn.SIZE) if i not in ENDS_CELLS]


def tried(drag: float) -> tuple[F, dict[str, Any], F]:
    """빼기 환경이 적는 꼴의 시도 하나와 블록마다 간 양: 7층을 여섯 걸음 밀고, 물고, 당겼다. 끝면이 보이는 9층의 세 블록이 미는
    동안 drag mm까지 고르게 끌려온다 (참값의 위층 칸은 0으로 둔다: 판의 눈으로 읽은 것과 갈라 보려는 것이다)."""
    c = ex.COLS.index
    sent = [0.0, 3.0, 6.0, 9.0]
    rows = np.zeros((PUSHES + len(sent), len(ex.COLS)))
    rows[:PUSHES, c("phase")] = sn.PUSHING
    rows[:PUSHES, c("sent")] = rows[:PUSHES, c("went")] = 3.0 + 4.0 * np.arange(PUSHES)
    rows[:PUSHES, c("block")] = 4.0 * np.arange(PUSHES)
    rows[PUSHES:, c("phase")] = sn.PULLING
    rows[PUSHES:, c("sent")] = rows[PUSHES:, c("went")] = sent
    rows[PUSHES:, c("block")] = rows[PUSHES - 1, c("block")] + np.asarray(sent)
    rows[PUSHES:, c("width")] = 16.6
    rows[1:PUSHES, c("action")] = ex.PUSH4
    rows[PUSHES, c("action")] = ex.GRIP
    rows[PUSHES + 1 :, c("action")] = ex.PULL
    rows[:, c("mask")] = float(2 ** len(ex.ACTIONS) - 1)
    gone = np.zeros((len(rows), len(sn.ORDER)))
    ninth = [j for j, (k, _) in enumerate(sn.ORDER) if k == LAYER + 2]
    gone[:PUSHES, ninth] = np.linspace(0.0, drag, PUSHES)[:, None]
    gone[PUSHES:, ninth] = drag
    meta: dict[str, Any] = {
        "result": "out",
        "over_mm": 0.0,
        "layer": LAYER,
        "place": 0,
        "seed": 1,
        "straight": True,
        "u": [1.0, 0.0, 0.0],
    }
    return rows, meta, gone


def part(folder: Path, tries: list[tuple[F, dict[str, Any], F]], poses: bool = True) -> None:
    """시도들을 기록 조각 하나로 쓴다. 블록 자세는 미는 쪽(x)으로 간 양만 담고, 13층의 한 블록은 탑에 없다."""
    more: dict[str, Any] = {}
    if poses:
        packed = []
        for _, _, gone in tries:
            p = np.zeros((len(gone), len(sn.ORDER), 7), np.float32)
            p[:, :, 0] = 0.1 + gone * 1e-3
            p[:, :, 3] = 1.0
            p[:, sn.ORDER.index((13, 1))] = 0.0
            packed.append(p)
        more["poses"] = np.concatenate(packed)
    np.savez(
        folder / "part-0000001.npz",
        rows=np.concatenate([r for r, _, _ in tries]).astype(np.float32),
        first=np.cumsum([0] + [len(r) for r, _, _ in tries]),
        cols=json.dumps(ex.COLS),
        meta=json.dumps([m for _, m, _ in tries]),
        **more,
    )


def test_how_far_each_block_went_comes_from_the_recorded_poses(tmp_path: Path) -> None:
    rows, meta, gone = tried(5.0)
    part(tmp_path, [(rows, meta, gone), tried(0.0)])
    seen = ef.read_seen([str(tmp_path)])
    assert [len(s) for s in seen] == [len(rows), len(rows)]
    absent = sn.ORDER.index((13, 1))
    assert np.isnan(seen[0][:, absent]).all()
    there = np.arange(len(sn.ORDER)) != absent
    np.testing.assert_allclose(seen[0][:, there], gone[:, there], atol=1e-3)
    assert np.nanmax(np.abs(seen[1])) < 1e-3


def test_a_record_without_poses_cannot_be_read_through_the_end_eyes(tmp_path: Path) -> None:
    part(tmp_path, [tried(5.0)], poses=False)
    with pytest.raises(ValueError, match="블록 자세"):
        ef.read_seen([str(tmp_path)])


@pytest.mark.parametrize("eyes", ["twin", "real"])
def test_the_end_eyes_change_only_the_cells_of_the_layer_above(eyes: str) -> None:
    rows, meta, gone = tried(5.0)
    meta = {**meta, "read_eyes": eyes}
    old = ef.one((rows, meta, tuple(ex.COLS), 2, 11, sn.Reward()))
    new = ef.one((rows, meta, tuple(ex.COLS), 2, 11, sn.Reward(), gone))
    np.testing.assert_array_equal(old["x"][:, REST], new["x"][:, REST])
    np.testing.assert_array_equal(old["nx"][:, REST], new["nx"][:, REST])
    for key in ("a", "r", "g", "done", "mask", "nmask", "known"):
        np.testing.assert_array_equal(old[key], new[key])
    # 물기를 고르는 자리(밀기의 끝 걸음): 판의 눈은 참값의 위층 칸(0) 둘레를, 끝면 층의 눈은 9층이 끌려온 5 mm 둘레를 읽는다
    steps = len(rows) - 1
    for d in range(2):
        last = d * steps + PUSHES - 1
        assert new["x"][last, 0] == 0.0 and new["a"][last] == ex.GRIP
        assert new["x"][last, 11] * 5.0 == pytest.approx(5.0, abs=1.0)
        assert abs(old["x"][last, 11] * 5.0) < 4.0 or old["x"][last, 11] * 5.0 < 0.0
        # 끝 세 걸음의 가운데 값의 칸: 3, 4, 5 mm의 가운데
        assert new["x"][last, 12] * 5.0 == pytest.approx(4.0, abs=1.0)


def test_the_set_is_read_through_the_end_eyes_when_asked(tmp_path: Path) -> None:
    part(tmp_path, [tried(0.0), tried(5.0)])
    old = ef.dataset([str(tmp_path)], 1, 1, sn.Reward())
    new = ef.dataset([str(tmp_path)], 1, 1, sn.Reward(), ends=True)
    np.testing.assert_array_equal(old["x"][:, REST], new["x"][:, REST])
    ends = new["x"][:, 0] == 0.0
    last = np.flatnonzero(ends & (new["a"] == ex.GRIP))
    assert len(last) == 2
    quiet, dragged = (float(new["x"][i, 11]) * 5.0 for i in last)
    assert abs(quiet) < 1.0 and dragged == pytest.approx(5.0, abs=1.0)


def book(folder: Path, with_ends: bool) -> Path:
    """실물 밀기 하나의 시도 파일: 판의 눈은 위층을 7 mm로 읽었고(긴 옆면 층이 튄 것), 끝면 층만 읽으면 0.2 mm다."""
    r = sn.READ.index
    reads, seen = [], []
    for k in range(4):
        row = [float("nan")] * len(sn.READ)
        row[r("phase")], row[r("sent")], row[r("at")] = float(sn.PUSHING), 3.0 + k, 3.0 + k
        row[r("flex")], row[r("block")], row[r("beside")], row[r("below")] = 0.2, float(k), 0.0, 0.0
        reads.append([*row[:ABOVE], 7.0, *row[ABOVE + 1 :]])
        seen.append([*row[:ABOVE], 0.2, *row[ABOVE + 1 :]])
    one = {
        "game": "g",
        "layer": 9,
        "index": 0,
        "who": "real-rule",
        "result": "left",
        "over_mm": 0.0,
        "reads": reads,
        "actions": [rj.PUSH1, rj.PUSH1, rj.PUSH1, rj.LEAVE],
        "masks": [15, 15, 15, 15],
        **({"reads_ends": seen} if with_ends else {}),
    }
    path = folder / "real_tries.json"
    path.write_text(json.dumps({"tries": [one]}), encoding="utf-8")
    return path


def test_real_tries_are_read_through_the_eyes_the_net_is_taught_with(tmp_path: Path) -> None:
    path = book(tmp_path, with_ends=True)
    (old,), _ = ef.real_items(str(path), 2, sn.Reward())
    (new,), _ = ef.real_items(str(path), 2, sn.Reward(), ends=True)
    assert old["x"][-1, 11] * 5.0 == pytest.approx(7.0)
    assert new["x"][-1, 11] * 5.0 == pytest.approx(0.2)
    np.testing.assert_array_equal(old["x"][:, REST], new["x"][:, REST])
    np.testing.assert_array_equal(old["a"], new["a"])


def test_an_older_file_of_real_tries_stops_the_teaching_with_end_eyes(tmp_path: Path) -> None:
    path = book(tmp_path, with_ends=False)
    ef.real_items(str(path), 1, sn.Reward())
    with pytest.raises(ValueError, match="reads_ends"):
        ef.real_items(str(path), 1, sn.Reward(), ends=True)


STEP = {
    "sent_mm": 5.0,
    "at_mm": 4.8,
    "flex_mm": 0.2,
    "block_mm": 1.0,
    "above_mm": 7.4,
    "beside_mm": 0.0,
    "below_mm": 0.1,
    "layer": 9,
    "index": 0,
    "faces": {
        "10/+0": 7.4,
        "11/-1": 0.1,
        "11/+0": -0.2,
        "11/+1": 0.3,
        "13/-1": 4.0,
        "13/+0": 4.4,
    },
}
"""실물 걸음 한 줄: 긴 옆면만 보이는 10층이 7.4 mm로 튀었고, 끝면이 보이는 13층의 두 블록은 4 mm쯤 끌려왔다"""


def test_a_real_step_is_read_by_the_end_layers_only_when_asked() -> None:
    assert rj.push_read(STEP)[ABOVE] == 7.4
    assert rj.push_read(STEP, ends=True)[ABOVE] == pytest.approx(4.2)
    # 한 블록만 읽힌 층과 둘이 어긋난 층은 믿지 않는다: 믿을 층이 없으면 빈 칸이다
    lone = {**STEP, "faces": {"10/+0": 7.4, "13/+0": 4.4}}
    apart = {**STEP, "faces": {"13/-1": -22.0, "13/+0": 0.3}}
    for row in (
        lone,
        apart,
        {**STEP, "faces": {}},
        {k: v for k, v in STEP.items() if k != "faces"},
    ):
        assert np.isnan(rj.push_read(row, ends=True)[ABOVE])
    # 다른 칸은 그대로다
    old, new = rj.push_read(STEP), rj.push_read(STEP, ends=True)
    assert [v for i, v in enumerate(old) if i != ABOVE] == pytest.approx(
        [v for i, v in enumerate(new) if i != ABOVE], nan_ok=True
    )


def test_the_step_of_the_game_program_is_read_the_same_way() -> None:
    st = SimpleNamespace(
        at_mm=4.8,
        flex_mm=0.2,
        block_mm=1.0,
        above_mm=7.4,
        beside_mm=0.0,
        below_mm=0.1,
        faces={
            (10, 0): 7.4,
            (11, -1): 0.1,
            (11, 0): -0.2,
            (11, 1): 0.3,
            (13, -1): 4.0,
            (13, 0): 4.4,
        },
    )
    assert rj.row_of(5.0, st)[ABOVE] == 7.4
    assert rj.row_of(5.0, st, True, 9) == pytest.approx(rj.push_read(STEP, ends=True), nan_ok=True)
    bare = SimpleNamespace(**{k: v for k, v in vars(st).items() if k != "faces"})
    assert np.isnan(rj.row_of(5.0, bare, True, 9)[ABOVE])


class Net:
    """손짓을 고르지 않고 받은 칸만 적어 두는 가짜 값 망."""

    def __init__(self, ends: bool) -> None:
        self.ends, self.seen = ends, list[Any]()

    def pick(self, x: Any, mask: Any, rng: Any) -> int:
        self.seen.append(np.asarray(x).copy())
        return rj.PUSH1


def test_the_teacher_answers_real_steps_through_the_eyes_it_was_taught_with() -> None:
    steps = [{**STEP, "sent_mm": 5.0 + k} for k in range(3)]
    old, new = Net(False), Net(True)
    rj.told(old, steps)  # type: ignore[arg-type]
    rj.told(new, steps)  # type: ignore[arg-type]
    assert old.seen[-1][11] * 5.0 == pytest.approx(7.4)
    assert new.seen[-1][11] * 5.0 == pytest.approx(4.2)


def test_a_net_taught_with_end_eyes_needs_a_program_that_passes_the_blocks() -> None:
    @dataclass(frozen=True)
    class Old:
        at_mm: float

    @dataclass(frozen=True)
    class New:
        at_mm: float
        faces: Any = None

    rj.eyes_fit(SimpleNamespace(PushStep=Old), Net(False))  # type: ignore[arg-type]
    rj.eyes_fit(SimpleNamespace(PushStep=New), Net(True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="faces"):
        rj.eyes_fit(SimpleNamespace(PushStep=Old), Net(True))  # type: ignore[arg-type]
    assert rj.faces_of(SimpleNamespace(PushStep=Old), STEP) == {}
    assert rj.faces_of(SimpleNamespace(PushStep=New), STEP) == {"faces": STEP["faces"]}


def net_file(folder: Path, ends: bool) -> str:
    size = sn.SIZE
    more = {"ends": True} if ends else {}
    path = folder / f"q-{int(ends)}.npz"
    np.savez(
        path,
        nets=1,
        layers=1,
        w0_0=np.zeros((9, size)),
        b0_0=np.zeros(9),
        mean=np.zeros(size),
        scale=np.ones(size),
        **more,  # type: ignore[arg-type]
    )
    return str(path)


def test_games_played_by_a_net_are_read_through_the_eyes_it_was_taught_with(
    tmp_path: Path,
) -> None:
    old, new = net_file(tmp_path, False), net_file(tmp_path, True)
    # 값 망이 없는 판은 준 대로
    assert not ex.eyes_for("habit", False) and ex.eyes_for("rule", True)
    # 값 망이 고르는 판은 그 망의 눈을 따른다 (실물 판과 같은 조합의 이름도)
    for spec in ("q|{}", "q|{}|0.1|0.5", "parts|{}|push", "tap|{}|6|push", "vla|pipe|{}"):
        assert ex.eyes_for(spec.format(new), False), spec
        assert ex.eyes_for(spec.format(new), True), spec
        assert not ex.eyes_for(spec.format(old), False), spec
        with pytest.raises(ValueError, match="판의 눈"):
            ex.eyes_for(spec.format(old), True)
