"""판 뒤에 기록 장에서 다시 읽은 휨을 실물 밀기의 학습 기록에 넣는 길의 시험 (`real_judge.put_flex`, `tries_of`, `cycle.convert`).

12-27 실물 판은 둘째 도구 차례의 휨을 한 걸음도 못 읽었다. 그대로 배우면 무너뜨린 밀기가 "휨을 모르는 밀기"로만 들어간다: 읽개를
고쳐 되살린 휨(갈래 007 `flex_again.py`)을 넣어, 무엇을 읽으며 무너뜨렸는지를 배우게 한다."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cycle  # noqa: E402
import real_judge as rj  # noqa: E402
import senses as sn  # noqa: E402
from test_real_tries import CAME_OUT, LONG, game, pulled  # noqa: E402

FLEX = sn.READ.index("flex")
NONE: dict[str, Any] = {"extracted": [], "placed": [], "fell": []}
PUSHES = [
    {"layer": 9, "index": -1, "steps": LONG[:3], "verdict": "tapped"},
    {"layer": 11, "index": 0, "steps": LONG[:4], "verdict": "dragged"},
]


def again(*pushes: tuple[str, list[float | None]]) -> dict[str, Any]:
    """다시 읽은 휨의 꼴 (`flex_again.py`가 쓰는 것에서 여기서 읽는 칸만)."""
    return {
        "game": "g",
        "pushes": [
            {"push": name, "steps": [{"k": k, "flex_mm": v} for k, v in enumerate(flex, start=1)]}
            for name, flex in pushes
        ],
    }


def flex_of(t: dict[str, Any], reads: str = "reads") -> list[float]:
    return np.array(t[reads], dtype=np.float64)[:, FLEX].tolist()


def test_the_flex_read_again_takes_the_place_of_the_one_read_in_the_run(tmp_path: Path) -> None:
    folder = game(tmp_path / "g", PUSHES, NONE)
    (tap, push), _ = rj.tries_of(folder)
    assert flex_of(tap) == [0.1] * 3 and flex_of(push) == [0.1] * 4  # 판 중에 읽은 것
    book = again(("01-09-1", [0.0, 0.2, 0.3]), ("02-11+0", [0.0, None, 0.4, 0.5]))
    (tap, push), _ = rj.tries_of(folder, flex=book)
    assert flex_of(tap) == [0.0, 0.2, 0.3]
    for line in ("reads", "reads_ends"):  # 두 눈의 줄에 다 들어간다
        got = flex_of(push, line)
        assert got[0] == 0.0 and np.isnan(got[1]) and got[2:] == [0.4, 0.5]
    # 다른 칸은 그대로다
    before = np.array(rj.tries_of(folder)[0][1]["reads"], dtype=np.float64)
    after = np.array(push["reads"], dtype=np.float64)
    rest = [i for i in range(len(sn.READ)) if i != FLEX]
    assert np.array_equal(before[:, rest], after[:, rest], equal_nan=True)


def test_a_push_without_its_pictures_keeps_what_the_run_read(tmp_path: Path) -> None:
    """장이 남아 있지 않은 밀기는 다시 읽은 것에 없다: 그 밀기만 판 중에 읽은 대로 둔다."""
    folder = game(tmp_path / "g", PUSHES, NONE)
    (tap, push), _ = rj.tries_of(folder, flex=again(("02-11+0", [0.0, 0.2, 0.4, 0.5])))
    assert flex_of(tap) == [0.1] * 3 and flex_of(push) == [0.0, 0.2, 0.4, 0.5]


def test_a_push_whose_zero_could_not_be_read_again_has_no_flex(tmp_path: Path) -> None:
    """영점 장에서 표식이 안 읽히면 그 밀기의 휨은 모르는 것이다: 판 중에 읽은 값(다른 읽개)을 섞어 쓰지 않는다."""
    folder = game(tmp_path / "g", PUSHES, NONE)
    book = again(("01-09-1", [0.0, 0.2, 0.3]), ("02-11+0", []))
    book["pushes"][1]["why"] = "영점 장에서 표식이 안 읽힌다"
    (tap, push), _ = rj.tries_of(folder, flex=book)
    assert flex_of(tap) == [0.0, 0.2, 0.3] and np.isnan(flex_of(push)).all()


@pytest.mark.parametrize(
    "book",
    [
        again(("01-08-1", [0.0, 0.2, 0.3])),  # 판에 없는 밀기
        again(("02-11+0", [0.0] * 4), ("01-09-1", [0.0] * 3)),  # 차례가 다르다
        again(("01-09-1", [0.0, 0.2, 0.3, 0.4, 0.5])),  # 판보다 걸음이 많다
    ],
)
def test_a_record_that_does_not_fit_the_run_is_refused(
    tmp_path: Path, book: dict[str, Any]
) -> None:
    """다른 판이나 다른 차례의 휨을 조용히 섞지 않는다."""
    folder = game(tmp_path / "g", PUSHES, NONE)
    with pytest.raises(ValueError, match="다시 읽은 휨"):
        rj.tries_of(folder, flex=book)


def test_the_cycle_uses_the_flex_read_again_when_it_is_there(tmp_path: Path) -> None:
    out = tmp_path / "008"
    (out / "real-flex").mkdir(parents=True)
    names = ("2026-12-27_10-00-00_real-push-tower", "2026-12-27_11-00-00_real-push-tower")
    for name in names:
        cycle.add(out, game(tmp_path / name, PUSHES, NONE), cut=False, fell=[])
    (out / "real-flex" / f"{names[1]}.json").write_text(
        json.dumps(again(("01-09-1", [0.0, 0.2, 0.3]), ("02-11+0", [0.0, 0.2, 0.4, 0.5]))),
        encoding="utf-8",
    )
    told = cycle.convert(out)
    assert told["flex_again"] == [names[1]]
    tries = json.loads((out / "real_tries.json").read_text(encoding="utf-8"))["tries"]
    assert [flex_of(t)[-1] for t in tries] == [0.1, 0.1, 0.3, 0.5]


def test_a_block_pushed_out_but_never_gripped_has_no_ending(tmp_path: Path) -> None:
    """도구를 쥔 김에 여럿을 밀고 나중에 빼는데, 빼러 가기 전에 탑이 무너지면 그 블록은 물어 보지도 못했다 (12-27 8층 +1). "물었다가
    놓침"이 아니라 끝을 모르는 것이다: 밀기 걸음만 배우고 끝 점수는 매기지 않는다."""
    out = {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []}
    pushes = [
        {"layer": 12, "index": 0, "steps": LONG, "verdict": "out"},
        {"layer": 8, "index": 1, "steps": LONG, "verdict": "out"},
    ]
    folder = pulled(game(tmp_path / "g", pushes, out), CAME_OUT)
    (gripped, never), _ = rj.tries_of(folder)
    assert gripped["result"] == "out"
    assert never["result"] == "cut" and rj.GRIP not in never["actions"]
    assert len(never["reads"]) == len(never["masks"]) == len(never["actions"]) + 1
    # 무너뜨린 것이 그 블록이라고 적어 주면 그 말을 따른다
    assert rj.tries_of(folder, {(8, 1)})[0][1]["result"] == "fell"
    # 당기기를 숫자로 남기지 않던 앞 판에서는 물어 봤는지 모른다: 전과 같이 놓친 것으로 둔다
    old = game(tmp_path / "old", pushes, out)
    assert rj.tries_of(old)[0][1]["result"] == "let-go"
