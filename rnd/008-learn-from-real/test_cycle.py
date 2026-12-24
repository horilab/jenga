"""실물 판 뒤의 일을 한 번에 하는 도구의 시험 (`cycle.py`): 장부에 올리기와 학습 기록으로 옮기기.

판이 하나 끝날 때마다 앞 판들과 함께 다시 옮겨져야 하고, 배운 값 망이 민 판은 따로 세어져야 한다 (`asks.py`의 순환 검사가 읽는다)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cycle  # noqa: E402
from test_real_notes import NOTES  # noqa: E402
from test_real_tries import LONG, game  # noqa: E402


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
