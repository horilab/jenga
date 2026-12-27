"""실물 판 뒤의 일을 한 번에 하는 도구의 시험 (`cycle.py`): 장부에 올리기와 학습 기록으로 옮기기.

판이 하나 끝날 때마다 앞 판들과 함께 다시 옮겨져야 하고, 배운 값 망이 민 판은 따로 세어져야 한다 (`asks.py`의 순환 검사가 읽는다)."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cycle  # noqa: E402
from test_real_notes import NOTES, PULLING  # noqa: E402
from test_real_tries import CAME_OUT, LONG, game, pulled  # noqa: E402


def with_notes(folder: Path) -> Path:
    """판의 요약에 글 기록을 붙인다 (당기기 셋의 걸음 여섯, 놓기 셋)."""
    file = folder / "tool/summary.json"
    file.write_text(
        json.dumps({**json.loads(file.read_text(encoding="utf-8")), "notes": NOTES}),
        encoding="utf-8",
    )
    return folder


def test_runs_pile_up_in_the_book_and_are_converted_together(tmp_path: Path) -> None:
    out = tmp_path / "008"
    out.mkdir()
    first = game(
        tmp_path / "2026-12-23_20-48-22_real-push-tower",
        [{"layer": 12, "index": 0, "steps": LONG, "verdict": "out"}],
        {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []},
    )
    cycle.add(out, with_notes(first), cut=True, fell=[])
    done = cycle.convert(out)
    # 물기에서 자른 판: 밀기 걸음만 남고 끝은 모른다
    assert (done["tries"], done["ends"], done["learned_runs"]) == (1, {"cut": 1}, [])
    # 그 판의 당기기는 프로그램이 지금 것과 달라 세지 않고, 놓기는 센다
    assert (done["pull_steps"], done["places"], done["unread"]) == (0, 3, [])

    second = game(
        tmp_path / "2026-12-25_20-00-00_real-push-tower",
        [
            {"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)},
            {"layer": 7, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)},
        ],
        {"extracted": ["9층 +0"], "placed": ["9층 +0"], "fell": []},
    )
    book = cycle.add(out, with_notes(second), cut=False, fell=["7/0"])
    assert [Path(r["game"]).name[:10] for r in book] == ["2026-12-23", "2026-12-25"]
    done = cycle.convert(out)
    assert done["tries"] == 3
    # 글 기록의 당기기 걸음과 놓기가 판 이름과 함께 같이 옮겨진다
    assert (done["pull_steps"], done["places"]) == (6, 6)
    moved = json.loads((out / "real_tries.json").read_text(encoding="utf-8"))
    assert {p["game"][:10] for p in moved["pulls"]} == {"2026-12-25"}
    assert [len(p["steps"]) for p in moved["pulls"]] == [4, 1, 1]
    assert sorted({p["game"][:10] for p in moved["places"]}) == ["2026-12-23", "2026-12-25"]
    assert done["ends"] == {"cut": 1, "out": 1, "fell": 1}
    assert done["learned_runs"] == ["2026-12-25_20-00-00_real-push-tower"]
    learned = json.loads((out / "real-learned-runs.json").read_text(encoding="utf-8"))
    assert learned == [{"game": "2026-12-25_20-00-00_real-push-tower", "tries": 2}]
    tries = json.loads((out / "real_tries.json").read_text(encoding="utf-8"))["tries"]
    assert [t["who"] for t in tries] == ["real-rule", "real-q", "real-q"]

    # 같은 판을 다시 올리면 줄이 늘지 않고 고쳐진다 (무너진 블록을 나중에 적어 줄 때)
    book = cycle.add(out, second, cut=False, fell=[])
    assert len(book) == 2
    assert cycle.convert(out)["ends"] == {"cut": 1, "out": 1, "let-go": 1}


def test_pull_steps_written_as_numbers_enter_the_tries(tmp_path: Path) -> None:
    """12-25부터의 판: 당기는 걸음이 숫자로 남아, 옮긴 시도에 당기기 단계가 붙는다 (세기만 하던 것이 배우는 데 들어간다)."""
    out = tmp_path / "008"
    out.mkdir()
    run = game(
        tmp_path / "2026-12-25_07-30-00_real-push-tower",
        [{"layer": 12, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []},
    )
    cycle.add(out, pulled(run, CAME_OUT), cut=False, fell=[])
    done = cycle.convert(out)
    assert (done["tries"], done["ends"], done["pull_tries"], done["pull_steps"]) == (
        1,
        {"out": 1},
        1,
        5,
    )
    (t,) = json.loads((out / "real_tries.json").read_text(encoding="utf-8"))["tries"]
    assert t["pull"]["steps"] == 5 and len(t["actions"]) == len(LONG) + 5


def test_the_pull_judgement_is_laid_beside_the_real_pulls_after_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """판 뒤 명령은 실물 당기기 걸음이 들어오면, 고른 값 망이 그 자리마다 골랐을 손짓도 같이 낸다 (당기기를 값 망에 맡기기 전의 기록 시험)."""
    out = tmp_path / "008"
    fit = out / "extract-fit" / "v9"
    fit.mkdir(parents=True)
    run = game(
        tmp_path / "2026-12-25_07-30-00_real-push-tower",
        [{"layer": 12, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []},
    )
    cycle.add(out, pulled(run, CAME_OUT), cut=False, fell=[])
    cycle.convert(out)
    # 늘 "당기기"를 가장 높게 보는 작은 값 망
    bias = np.zeros(9)
    bias[4] = 1.0
    np.savez(
        fit / "q.npz",
        nets=1,
        layers=1,
        w0_0=np.zeros((9, 44)),
        b0_0=bias,
        mean=np.zeros(44),
        scale=np.ones(44),
    )
    cycle.pull_judgement(out, "v9")
    (told,) = json.loads((fit / "real_pulls.json").read_text(encoding="utf-8"))
    assert told["result"] == "out" and told["steps"] == 5 and told["release_at_mm"] is None
    assert told["same"] == 3  # 실물의 멀리 당기기 둘은 이 값 망의 손짓과 다르다
    assert "당기기 단계가 붙은 시도 1개" in capsys.readouterr().out
    # 값 망 파일이 없으면 조용히 넘어간다
    cycle.pull_judgement(out, "v10")
    assert capsys.readouterr().out == ""


def test_next_round_follows_the_trained_value_nets(tmp_path: Path) -> None:
    for name in ("v1-iql", "v2", "v4", "v4-f10"):
        (tmp_path / "extract-fit" / name).mkdir(parents=True)
        (tmp_path / "extract-fit" / name / "fit.json").write_text("{}", encoding="utf-8")
    assert cycle.next_round(tmp_path) == 5
    # 견준 판이 있는 값 망만 "가장 새로 견준 것"이 된다
    assert cycle.newest_fit(tmp_path) == ""
    (tmp_path / "extract-eval" / "v2").mkdir(parents=True)
    (tmp_path / "extract-eval" / "v2" / "summary.json").write_text("{}", encoding="utf-8")
    assert cycle.newest_fit(tmp_path) == "v2"


def with_lines(folder: Path, notes: list[str]) -> Path:
    file = folder / "tool/summary.json"
    file.write_text(
        json.dumps({**json.loads(file.read_text(encoding="utf-8")), "notes": notes}),
        encoding="utf-8",
    )
    return folder


def test_a_fall_while_pulling_is_read_from_the_run_itself(tmp_path: Path) -> None:
    """당기다 탑이 무너진 판: 사람이 적어 주지 않아도 그 블록의 물기가 "fell"로 옮겨진다 (12-23 두 판은 이것이 기록에 없어 사람이
    적어야 했다)."""
    out = tmp_path / "008"
    out.mkdir()
    run = game(
        tmp_path / "2026-12-25_07-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": [], "placed": [], "fell": []},
    )
    with_lines(run, [*PULLING, "[ 260.0 s] 탑이 무너졌다: 판을 마친다"])
    book = cycle.add(out, run, cut=False, fell=[])
    assert book[-1]["fell"] == [[9, 0]]
    assert cycle.convert(out)["ends"] == {"fell": 1}

    # 곁에서 표시한 판도 같다 (evening.sh mark fell)
    marked = game(
        tmp_path / "2026-12-25_08-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": [], "placed": [], "fell": []},
    )
    with_lines(marked, PULLING)
    (marked / "fell").write_text("", encoding="utf-8")
    assert cycle.add(out, marked, cut=False, fell=[])[-1]["fell"] == [[9, 0]]


def test_a_pull_without_an_end_is_not_guessed(tmp_path: Path) -> None:
    """당기다 끊겼는데 무너졌는지 기록에 없으면 올리지 않고 묻는다: 조용히 "놓았다"(let-go)로 옮기면 무너진 판을 괜찮았던 판으로 배운다."""
    out = tmp_path / "008"
    out.mkdir()
    run = game(
        tmp_path / "2026-12-25_09-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": [], "placed": [], "fell": []},
    )
    with_lines(run, PULLING)
    with pytest.raises(SystemExit, match="9층 \\+0"):
        cycle.add(out, run, cut=False, fell=[])
    assert cycle.read_book(out) == []
    # 무너지지 않았다고 적어 주면 (그냥 멈춘 판) 올라가고, 그 물기는 "let-go"다
    cycle.add(out, run, cut=False, fell=[], stood=True)
    assert cycle.convert(out)["ends"] == {"let-go": 1}
    # 무너졌다고 적어 줘도 올라간다
    assert cycle.add(out, run, cut=False, fell=["9/0"])[-1]["fell"] == [[9, 0]]


def test_the_chosen_value_net_is_the_one_asked_about(tmp_path: Path) -> None:
    """다음에 얻을 것은 실물 판에 쓰는 값 망으로 셈한다: 가장 새 것이 아니라 고른 것 (chosen-fit.txt)."""
    for name in ("v4", "v4-f20"):
        (tmp_path / "extract-fit" / name).mkdir(parents=True)
        (tmp_path / "extract-fit" / name / "fit.json").write_text("{}", encoding="utf-8")
        (tmp_path / "extract-eval" / name).mkdir(parents=True)
        (tmp_path / "extract-eval" / name / "summary.json").write_text("{}", encoding="utf-8")
    os.utime(tmp_path / "extract-fit" / "v4" / "fit.json", (1, 1))
    assert cycle.newest_fit(tmp_path) == "v4-f20"
    (tmp_path / "chosen-fit.txt").write_text("v4\n", encoding="utf-8")
    assert cycle.newest_fit(tmp_path) == "v4"


@pytest.mark.parametrize("folders", [["tap6-v7-push-sr", "blind-v7"], ["v7"]])
def test_next_wants_are_computed_on_the_games_the_chosen_net_played(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folders: list[str]
) -> None:
    """견줌 폴더의 이름은 값 망의 이름과 다르다 (`tap6-v7-push-sr`): 그 판으로 셈한다. 휨이 안 읽히게 한 판(`blind-`)은 실물의 보통
    걸음과 견줄 것이 아니다. 12-27: 고른 값 망이 v7이 되자 없는 폴더(`extract-eval/v7`)를 읽어 판 뒤 명령이 첫 단계에서 멈췄다.
    그 값 망이 배운 기록도 같이 넘긴다 (이 PC에 있는 것만)."""
    out = tmp_path / "008"
    (out / "extract-fit" / "v7").mkdir(parents=True)
    learned = tmp_path / "extract-a"
    learned.mkdir()
    (out / "extract-fit" / "v7" / "fit.json").write_text(
        json.dumps({"data": [str(learned), str(tmp_path / "gone")]}), encoding="utf-8"
    )
    (out / "chosen-fit.txt").write_text("v7\n", encoding="utf-8")
    for at, name in enumerate(folders):
        (out / "extract-eval" / name).mkdir(parents=True)
        note = out / "extract-eval" / name / "summary.json"
        note.write_text("{}", encoding="utf-8")
        os.utime(note, (100 + at, 100 + at))
    run = game(
        tmp_path / "2026-12-27_08-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": ["9층 +0"], "placed": ["9층 +0"], "fell": []},
    )
    cycle.add(out, run, cut=True, fell=[])
    asked: list[tuple[str, object]] = []

    def compute(fit: str, real: str, twin: str, *_: object, **more: object) -> dict[str, object]:
        asked.append((Path(twin).name, more["taught"]))
        return {}

    monkeypatch.setitem(
        sys.modules, "wants", SimpleNamespace(compute=compute, told=lambda note: "다음")
    )
    cycle.refresh(out, 1)
    assert asked == [(folders[0], [str(learned)])]


def test_a_net_that_played_no_games_does_not_stop_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "008"
    (out / "extract-fit" / "v7").mkdir(parents=True)
    (out / "extract-fit" / "v7" / "fit.json").write_text("{}", encoding="utf-8")
    (out / "chosen-fit.txt").write_text("v7\n", encoding="utf-8")
    run = game(
        tmp_path / "2026-12-27_08-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)}],
        {"extracted": ["9층 +0"], "placed": ["9층 +0"], "fell": []},
    )
    cycle.add(out, run, cut=True, fell=[])
    monkeypatch.setitem(sys.modules, "wants", SimpleNamespace())
    cycle.refresh(out, 1)
    told = capsys.readouterr().out
    assert "v7이 둔 트윈의 판이 없어" in told and "다음: 이 기록을 넣어 값 망 v8" in told


def test_the_book_keeps_what_each_real_run_reached(tmp_path: Path) -> None:
    """판마다 실물에서 목표에 다가간 결과가 남는다 (큰 방향 1): 탑 위에 놓은 블록 수, 시도와 톡의 수, 탑이 선 채 끝났는지, 누가
    밀었는지. `asks.py`의 실물 목표 시험 검사가 이것을 읽는다: 손으로 고쳐 적지 않는다."""
    out = tmp_path / "008"
    out.mkdir()
    won = game(
        tmp_path / "2026-12-25_08-00-00_real-push-tower",
        [
            {"layer": 6, "index": 0, "steps": LONG[:4], "verdict": "tapped"},
            {"layer": 9, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)},
            {"layer": 7, "index": 0, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)},
        ],
        {
            "tries": 2,
            "taps": 1,
            "extracted": ["9층 +0", "7층 +0"],
            "placed": ["9층 +0", "7층 +0", "5층 +1"],
            "given": ["5층 +1"],
            "fell": [],
        },
    )
    row = cycle.add(out, won, cut=False, fell=[])[-1]
    # 사람이 밀어 둔 블록(given)은 로봇이 놓은 수에 세지 않는다
    assert (row["placed"], row["tries"], row["taps"], row["stood"], row["by"]) == (
        2,
        2,
        1,
        True,
        "q",
    )
    lost = game(
        tmp_path / "2026-12-25_09-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out"}],
        {"tries": 1, "extracted": [], "placed": [], "fell": []},
    )
    row = cycle.add(out, lost, cut=False, fell=["9/0"])[-1]
    assert (row["placed"], row["tries"], row["taps"], row["stood"], row["by"]) == (
        0,
        1,
        0,
        False,
        "rule",
    )
    # 놓다가 탑이 무너졌으면 (곁의 표시) 그 블록은 놓은 수에 세지 않는다: 목표 시험은 탑이 선 채 놓은 블록이다
    toppled = game(
        tmp_path / "2026-12-25_10-00-00_real-push-tower",
        [{"layer": 9, "index": 0, "steps": LONG, "verdict": "out"}],
        {"tries": 2, "extracted": ["9층 +0", "7층 +0"], "placed": ["9층 +0", "7층 +0"], "fell": []},
    )
    (toppled / "fell").write_text("place", encoding="utf-8")
    row = cycle.add(out, toppled, cut=False, fell=[])[-1]
    assert (row["placed"], row["stood"], row["fell_during"]) == (1, False, "place")
