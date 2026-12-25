"""판의 눈이 블록마다 읽은 간 양에서 위층이 간 양을 층의 꼴마다 다시 내는 셈."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eye_layers import AGREE_MM, above, below, by_layer, main, pushes_of, spans  # noqa: E402


def test_a_layer_moves_by_the_middle_of_its_blocks() -> None:
    faces = {"9/-1": 1.0, "9/+0": 2.0, "9/+1": 9.0, "10/+0": 4.0}
    assert by_layer(faces) == {9: 2.0, 10: 4.0}


def test_blocks_that_were_not_read_are_left_out() -> None:
    assert by_layer({"9/-1": None, "9/+0": 2.0, "9/+1": 6.0, "10/+0": None}) == {9: 4.0}


def test_layers_of_the_pushed_layers_parity_show_their_end_faces() -> None:
    # 7층을 민다: 9·11층은 끝면(줄무늬)이 보이고, 8·10층은 긴 옆면 하나가 층을 가린다. 아래층(5층)은 세지 않는다
    faces = {"5/+0": 9.0, "8/+1": 5.0, "9/+0": 1.0, "10/+1": 0.5, "11/+0": 2.0}
    assert above(faces, 7, "end") == 2.0
    assert above(faces, 7, "side") == 5.0
    assert above(faces, 7, "all") == 5.0


def test_the_pushed_layer_itself_is_not_above() -> None:
    assert math.isnan(above({"7/+1": 3.0, "6/+0": 1.0}, 7, "all"))


def test_without_a_layer_of_that_kind_there_is_no_reading() -> None:
    # 12층을 민다: 위에는 13층(긴 옆면) 하나뿐이라 끝면이 보이는 위층이 없다
    faces = {"13/+1": -6.3}
    assert math.isnan(above(faces, 12, "end"))
    assert above(faces, 12, "side") == -6.3


def test_layers_below_are_read_the_same_way() -> None:
    faces = {"3/+0": 0.4, "4/+1": 2.0, "5/+0": 0.2, "6/+1": 1.5, "9/+0": 7.0}
    assert below(faces, 7, "end") == 0.4
    assert below(faces, 7, "side") == 2.0
    assert below(faces, 7, "all") == 2.0
    assert math.isnan(below({"9/+0": 7.0}, 7, "all"))


def test_a_layer_whose_two_blocks_disagree_is_not_believed() -> None:
    # 12-23의 11층 밀기: 13층에서 블록 둘만 읽혔고 하나가 -22 mm로 읽혔다. 둘의 가운데 값(-11)은 어느 블록의 것도 아니다
    faces = {"13/+0": 0.2, "13/+1": -22.5}
    assert above(faces, 11, "end") == -11.15
    assert math.isnan(above(faces, 11, "end", AGREE_MM))


def test_two_blocks_that_agree_are_believed() -> None:
    assert above({"9/+0": 2.0, "9/+1": 2.75}, 7, "end", AGREE_MM) == 2.375


def test_three_blocks_are_settled_by_the_middle_one() -> None:
    assert above({"9/-1": 0.1, "9/+0": 0.3, "9/+1": -22.0}, 7, "end", AGREE_MM) == 0.1


def test_one_block_alone_cannot_be_checked_and_is_not_believed() -> None:
    assert above({"9/+0": 2.0}, 7, "end") == 2.0
    assert math.isnan(above({"9/+0": 2.0}, 7, "end", AGREE_MM))


def test_a_disagreeing_layer_does_not_hide_a_layer_that_agrees() -> None:
    faces = {"9/+0": 1.0, "9/+1": 1.5, "11/+0": 0.2, "11/+1": -22.5}
    assert above(faces, 7, "end", AGREE_MM) == 1.25


def test_the_spans_of_a_push_are_the_least_the_most_and_the_last_reading() -> None:
    steps = [
        {"above_mm": 3.6, "faces": {"11/+0": 3.6, "12/+0": -0.7}},
        {"above_mm": None, "faces": {}},
        {"above_mm": 7.2, "faces": {"11/+0": 7.0, "12/+0": 7.2, "12/+1": 7.4}},
    ]
    got = spans(steps, 10)
    assert got["eye"] == (3.6, 7.2, 7.2)
    assert got["end"] == (-0.7, 7.3, 7.3)
    assert got["side"] == (3.6, 7.0, 7.0)
    # sure는 서로 맞는 블록이 둘 넘게 읽힌 끝면 층만: 첫 걸음의 12층은 블록 하나뿐이라 빠진다
    assert got["sure"] == (7.3, 7.3, 7.3)


def test_a_push_without_readings_has_no_span() -> None:
    assert spans([{"above_mm": None, "faces": None}], 12)["end"] is None


def game(folder: Path, rows: list[dict[str, object]]) -> Path:
    (folder / "tool").mkdir(parents=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (folder / "tool/steps.jsonl").write_bytes(text.encode("utf-8"))
    return folder


def step(
    layer: int, k: int, verdict: str, above_mm: float, faces: dict[str, float]
) -> dict[str, object]:
    return {
        "layer": layer,
        "index": 0,
        "k": k,
        "verdict": verdict,
        "at_mm": float(k),
        "above_mm": above_mm,
        "faces": faces,
    }


def test_a_game_is_split_into_pushes_where_the_step_count_starts_again(tmp_path: Path) -> None:
    # 걸음 기록에는 시도 번호가 없다: 걸음 번호가 1로 돌아가는 데서 가른다. 끝은 그 밀기의 마지막 걸음에 적힌 것이다
    folder = game(
        tmp_path / "2026-12-26_10-00-00_real-push-tower",
        [
            step(9, 1, "go", 0.2, {"11/+0": 0.1, "11/+1": 0.2}),
            step(9, 2, "go", 0.4, {"11/+0": 0.3, "11/+1": 0.2}),
            step(9, 3, "out", 0.1, {"11/+0": 0.0, "11/+1": 0.1}),
            step(8, 1, "go", 1.0, {"10/+0": 1.0, "10/+1": 1.2}),
            step(8, 2, "dragged", 4.7, {"10/+0": 4.6, "10/+1": 4.8}),
        ],
    )
    got = pushes_of(folder)
    assert [(p["n"], p["layer"], p["index"], p["verdict"], len(p["steps"])) for p in got] == [
        (1, 9, 0, "out", 3),
        (2, 8, 0, "dragged", 2),
    ]
    assert got[1]["steps"][1]["above_mm"] == 4.7


def test_the_table_needs_only_the_step_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 원본 장(camera/)을 NAS로 옮긴 뒤에도 표가 나와야 한다: 걸음 기록만 읽는다
    folder = game(
        tmp_path / "2026-12-26_10-00-00_real-push-tower",
        [
            step(8, 1, "go", 3.6, {"9/+0": 3.6, "10/+0": -0.1, "10/+1": 0.1}),
            step(8, 2, "dragged", 4.7, {"9/+0": 3.4, "10/+0": 4.6, "10/+1": 4.8}),
        ],
    )
    assert main([str(folder)]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("|")]
    assert rows[2] == (
        "| 2026-12-26_10-00-00 | 1 | 8 | dragged | 3.6 ~ 4.7, 끝 4.7 | 0.0 ~ 4.7, 끝 4.7 "
        "| 0.0 ~ 4.7, 끝 4.7 | 3.4 ~ 3.6, 끝 3.4 |"
    )
    assert len(rows) == 3


def test_a_game_that_never_pushed_has_an_empty_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "2026-12-26_11-00-00_real-push-tower"
    folder.mkdir()
    assert pushes_of(folder) == []
    assert main([str(folder)]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("|")]
    assert len(rows) == 2
