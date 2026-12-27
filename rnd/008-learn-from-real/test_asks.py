"""요구의 검사(`asks.py`)가 견줌을 찾는 길: 견줌 폴더의 이름에는 값 망의 이름 앞뒤로 판의 꼴이 붙는다 (`tap6-v7-push-sr`, `blind-v7`).
2026-12-27: 배운 정책이 둔 실물 판으로 다시 배운 v7을 다 견주고도 "없음"으로 나왔다."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asks


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(asks, "B", tmp_path)
    return tmp_path


def fit(folder: Path, name: str, **note: int) -> None:
    at = folder / "extract-fit" / name
    at.mkdir(parents=True)
    (at / "fit.json").write_text(json.dumps(note), encoding="utf-8")


def judged(folder: Path, name: str, **got: int) -> None:
    at = folder / "extract-eval" / name
    at.mkdir(parents=True)
    note = {"games": 48, "goal_games": 0, "fell_games": 0} | got
    (at / "summary.json").write_text(json.dumps(note), encoding="utf-8")


def test_fit_is_judged_under_any_kind_of_game(folder: Path) -> None:
    fit(folder, "v4", real_tries=6)
    fit(folder, "v7", real_tries=21, real_learned_tries=6)
    judged(folder, "tap6-v4-push-sr")
    judged(folder, "tap6-v7-push-sr")
    (folder / "real-learned-runs.json").write_text('["2026-12-27"]', encoding="utf-8")
    done, text = asks.cycle()
    assert done
    assert text.endswith("다시 배우고 견준 값 망: v7")


def test_game_belongs_to_the_longest_name(folder: Path) -> None:
    for name in ("v5", "v5-noq4b", "v5-noq4b-ends"):
        fit(folder, name)
    judged(folder, "tap6-v5-noq4b-ends-push-sr")
    assert [n for n in ("v5", "v5-noq4b", "v5-noq4b-ends") if asks.judged(n)] == ["v5-noq4b-ends"]


def test_rule_is_compared_in_the_same_kind_of_game(folder: Path) -> None:
    """눈과 미는 길이 다른 판, 탑 수가 다른 판의 규칙과는 견주지 않는다."""
    (folder / "chosen-fit.txt").write_text("v7\n", encoding="utf-8")
    fit(folder, "v7")
    judged(folder, "rule-t", games=120, goal_games=30)
    judged(folder, "blind-v7", games=120, goal_games=51, turns=1)
    done, text = asks.better()
    assert not done
    assert text == "v7을 견줄 규칙의 판이 같은 환경에 없다"
    judged(folder, "rule-sr", goal_games=7, fell_games=21)
    judged(folder, "tap6-v7-push-sr", goal_games=22, fell_games=19, turns=1)
    done, text = asks.better()
    assert (
        "처음 보는 탑 48개: v7은 선 채 둘 넘게 뺀 판 22, 떨어져 끝난 판 19 / 규칙은 7, 21" in text
    )
    # 실물 판 프로그램의 당기기로 둔 판은, 그 당기기로 규칙이 둔 판이 생긴 뒤에 그것과 견준다
    judged(folder, "tap6-v7-run", goal_games=32, fell_games=16, turns=1)
    assert asks.with_rule("v7") == ("tap6-v7-push-sr", "rule-sr")
    judged(folder, "rule-run", goal_games=12, fell_games=15, turns=1)
    assert asks.with_rule("v7") == ("tap6-v7-run", "rule-run")
