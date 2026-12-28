"""놓은 블록을 한 번 더 무는 것의 시험 (`extract.Attempt.once_more`와 판의 `bites=2`): 위층이 딸려 와 놓은 블록도, 손이 블록에 맞은 정도는 물 때마다
달라 다시 물면 빠지는 것이 있다. 실물 판 프로그램이 나와 있는 블록을 빼 보는 횟수(갈래 007 `push_tower.py`의 `PULLS`)와 같다."""

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import pairs  # noqa: E402
import pull_ways as pw  # noqa: E402
from test_pull_ways import record  # noqa: E402, F401

PHASE = ex.COLS.index("phase")


def test_a_let_go_block_is_bitten_again_from_where_the_tower_stands(
    record: pw.Record,  # noqa: F811
) -> None:
    at = pw.restored(record, ex.Traces.load())
    at.bite()
    at._note(ex.GRIP)
    at.step(ex.PULL)
    at.step(ex.RELEASE)
    assert at.result == "let-go"
    # 되살린 기록에는 밀던 때의 자세가 없다: 판에서 온 시도처럼 줄마다 하나씩 채운다
    at.poses[:0], at.hands[:0] = at.poses[:1] * 4, at.hands[:1] * 4
    lines, stood = len(at.rows), at.t.poses[at.slot].copy()
    assert len(at.poses) == len(at.hands) == len(at.reads) == lines
    new = at.once_more(np.random.default_rng(3))
    assert new.phase == ex.PULLING and not new.done and new.result == ""
    assert new.t is at.t, "탑은 앞 물기가 남긴 그대로다"
    assert new.lay == pytest.approx(stood), "블록이 지금 놓인 자리를 문다"
    # 손이 맞은 정도와 팔이 벗어나는 길은 새로 뽑고, 손과 탑의 성질은 그대로다
    assert new.hidden["high_mm"] != at.hidden["high_mm"]
    assert new.hidden["roll_off"] != at.hidden["roll_off"]
    assert (new.hidden["side"], new.hidden["palm"]) == (at.hidden["side"], at.hidden["palm"])
    assert new.arm is not at.arm
    # 본 것은 밀던 때까지만 이어지고 그 뒤는 새 물기다
    assert [r[PHASE] for r in new.rows] == [ex.PUSHING] * 4 + [ex.PULLING]
    assert len(new.reads) == len(new.poses) == len(new.hands) == len(new.rows)
    assert len(at.rows) == lines and at.result == "let-go", "앞 시도의 기록은 그대로다"


class Script:
    """물리 없는 시도: 정해 준 차례대로 끝난다."""

    by_program = True

    def __init__(self, t: Any, slot: ex.Slot, *_: Any) -> None:
        self.slot, self.done, self.result, self.bites = slot, False, "", 1

    def once_more(self, _rng: np.random.Generator) -> "Script":
        new = copy.copy(self)
        new.done, new.result, new.bites = False, "", self.bites + 1
        return new

    def pack(self) -> dict[str, Any]:
        return {"meta": {"layer": self.slot[0], "place": self.slot[1], "result": self.result}}


def scripted(monkeypatch: pytest.MonkeyPatch, who: str, ends: list[str]) -> list[dict[str, Any]]:
    """ends의 차례대로 끝나는 시도들로 둔 판의 기록."""
    left = list(ends)

    def choose(at: Script, _dice: np.random.Generator) -> int:
        at.done, at.result = True, left.pop(0)
        return ex.DID

    monkeypatch.setattr(ex, "Attempt", Script)
    monkeypatch.setattr(ex, "chooser", lambda *_: choose)
    return [at["meta"] for at in ex.play((900000, 3, who))["attempts"]]


def test_a_second_bite_does_not_use_up_a_try(monkeypatch: pytest.MonkeyPatch) -> None:
    ends = ["let-go", "out", "let-go", "let-go", "out"]
    got = scripted(monkeypatch, "rule|middle|bites=2|way=unroll-hand@~3", ends)
    assert [(m["attempt"], m["bite"], m["result"]) for m in got] == [
        (0, 1, "let-go"),
        (0, 2, "out"),
        (1, 1, "let-go"),
        (1, 2, "let-go"),
        (2, 1, "out"),
    ]
    assert got[0]["layer"] == got[1]["layer"], "같은 블록을 다시 문다"


def test_a_block_is_bitten_once_unless_told(monkeypatch: pytest.MonkeyPatch) -> None:
    got = scripted(monkeypatch, "rule|middle|way=unroll-hand@~3", ["let-go", "out", "let-go"])
    assert [(m["attempt"], m["bite"]) for m in got] == [(0, 1), (1, 1), (2, 1)]


def test_the_last_bite_is_how_the_try_ended() -> None:
    meta = [
        {"seed": 1, "attempt": 0, "result": "let-go", "bite": 1},
        {"seed": 1, "attempt": 0, "result": "out", "bite": 2},
        {"seed": 1, "attempt": 0, "result": "left", "tap": True},
        {"seed": 1, "attempt": 1, "result": "out"},
        {"seed": 2, "attempt": 0, "result": "let-go", "bite": 1},
    ]
    assert [m["result"] for m in ex.tries_of(meta)] == ["out", "out", "let-go"]


def test_a_spec_with_bites_still_names_the_way_to_pull() -> None:
    """`bites=2`는 고르는 쪽이 아니라 판이 읽는 말이다: 규칙의 당기는 법은 그대로 골라진다."""
    player = ex.chooser("rule|middle|bites=2|way=unroll-hand@~3", np.random.default_rng(0))
    assert isinstance(player, ex.Parts) and player.pull is not None
    assert player.squaring == (ex.CLOSE_DEG, 0.0, 3.0)


def test_pairs_count_an_out_of_the_second_bite(tmp_path: Path) -> None:
    import json

    meta = [
        {"seed": 7, "attempt": 0, "result": "let-go", "bite": 1},
        {"seed": 7, "attempt": 0, "result": "out", "bite": 2},
        {"seed": 7, "attempt": 1, "result": "out", "bite": 1},
    ]
    np.savez(tmp_path / "part-0000007.npz", meta=json.dumps(meta))
    assert pairs.games(tmp_path)[7] == {"outs": 2, "reach2": True, "goal": True, "stood": True}
