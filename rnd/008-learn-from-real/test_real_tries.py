"""실물 판의 밀기 기록을 값 망의 학습 기록으로 바꾸는 길의 시험 (`real_judge.tries_of`, `extract_fit.real_items`).

실물 판 하나가 끝나면 그 판의 밀기가 다음 바퀴의 학습에 들어가야 한다 (배우고 → 실물에서 해 보고 → 다시 배우는 순환의 돌아오는 쪽)."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract_fit as ef  # noqa: E402
import real_judge as rj  # noqa: E402
import senses as sn  # noqa: E402


def game(folder: Path, pushes: list[dict[str, Any]], result: dict[str, Any]) -> Path:
    """판 프로그램이 남기는 꼴의 가짜 판 폴더: 걸음 기록(tool/steps.jsonl)과 판의 끝(tool/summary.json)."""
    tool = folder / "tool"
    tool.mkdir(parents=True)
    rows = []
    for p in pushes:
        for k, (sent, block) in enumerate(p["steps"], start=1):
            last = k == len(p["steps"])
            row = {
                "layer": p["layer"],
                "index": p["index"],
                "k": k,
                "sent_mm": sent,
                "at_mm": sent - 0.5,
                "flex_mm": 0.1,
                "block_mm": block,
                "above_mm": p.get("above", 0.0) if last else 0.0,
                "beside_mm": None,
                "base_mm": 0.0,
                "below_mm": 0.0,
                "verdict": p["verdict"] if last else "go",
            }
            if "picks" in p:
                row["pick"] = p["picks"][k - 1]
            rows.append(row)
    (tool / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tool / "summary.json").write_text(json.dumps({"result": result}), encoding="utf-8")
    return folder


LONG = [(-3.0, 0.0), (-2.0, 0.0), (2.0, 3.5), (6.0, 7.5), (10.0, 11.5), (14.0, 15.5), (18.0, 19.5)]
"""끝까지 민 밀기의 앞부분 (보낸 깊이, 블록이 나온 양): 1 mm 걸음 하나 뒤에 4 mm 걸음들"""


def test_pushes_become_tries_with_the_real_ending(tmp_path: Path) -> None:
    folder = game(
        tmp_path / "2026-12-23_20-48-22_real-push-tower",
        [
            {"layer": 12, "index": 0, "steps": LONG, "verdict": "out"},
            {
                "layer": 8,
                "index": 1,
                "steps": [(-3.0, 0.0), (-2.0, 0.0), (-1.0, 0.4)],
                "verdict": "dragged",
                "above": 4.7,
            },
            {"layer": 11, "index": 0, "steps": LONG, "verdict": "out"},
            {"layer": 5, "index": 0, "steps": [(-3.0, 0.0), (-2.0, 0.0)], "verdict": "slid"},
        ],
        {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []},
    )
    # 판 프로그램의 기록에는 "당기다가 탑이 무너짐"이 없다 (result.fell은 위에 놓았다가 떨어진 블록이다): 사람이 적어 준다
    tries, skipped = rj.tries_of(folder, fell={(11, 0)})
    assert [(t["layer"], t["index"], t["result"]) for t in tries] == [
        (12, 0, "out"),
        (8, 1, "left"),
        (11, 0, "fell"),
    ]
    assert len(skipped) == 1 and "slid" in skipped[0]
    out, left = tries[0], tries[1]
    # 걸음 폭이 손짓이 되고, 마지막 손짓은 실물의 판정이다: 끝까지 밀림은 물기, 끌림은 그만두기
    assert out["actions"] == [rj.PUSH1, rj.PUSH4, rj.PUSH4, rj.PUSH4, rj.PUSH4, rj.PUSH4, rj.GRIP]
    assert left["actions"] == [rj.PUSH1, rj.PUSH1, rj.LEAVE]
    assert left["over_mm"] == 4.7 and out["over_mm"] == 0.0
    assert out["who"] == "real-rule" and out["game"] == folder.name
    # 고를 수 있는 손짓: 물기는 블록이 16 mm 넘게 나온 걸음에서만, 한 손짓은 늘 고를 수 있는 것
    for t in tries:
        reads = np.array(t["reads"], dtype=np.float64)
        assert reads.shape == (len(t["actions"]), len(sn.READ))
        for row, a, m in zip(reads, t["actions"], t["masks"], strict=True):
            assert (m >> a) & 1
            assert bool((m >> rj.GRIP) & 1) == bool(row[sn.READ.index("block")] >= rj.GRIP_FROM_MM)


def test_out_that_was_not_extracted_is_let_go_unless_marked_fell(tmp_path: Path) -> None:
    pushes = [{"layer": 11, "index": 0, "steps": LONG, "verdict": "out"}]
    folder = game(tmp_path / "g", pushes, {"extracted": [], "placed": [], "fell": []})
    assert rj.tries_of(folder)[0][0]["result"] == "let-go"
    # 판 프로그램이 무너짐을 적지 못한 판(12-23 20:48의 11층)은 사람이 적어 준다
    assert rj.tries_of(folder, fell={(11, 0)})[0][0]["result"] == "fell"


def test_grip_end_can_be_cut_and_then_only_the_pushes_are_learned(tmp_path: Path) -> None:
    """물기 뒤의 끝은 그때의 당기기 프로그램이 낸 것이다. 그 프로그램이 바뀌었으면 물기에서 자르고 밀기 걸음만 넣는다:
    끝 점수는 모르는 것으로 두고(known이 False), 값은 다음 걸음에서 이어 받는다(done이 False)."""
    pushes = [
        {"layer": 11, "index": 0, "steps": LONG, "verdict": "out"},
        {"layer": 8, "index": 0, "steps": [(-3.0, 0.0), (-2.0, 0.3)], "verdict": "dragged"},
    ]
    folder = game(tmp_path / "g", pushes, {"extracted": ["11층 +0"], "placed": [], "fell": []})
    tries, _ = rj.tries_of(folder, cut=True)
    assert [t["result"] for t in tries] == ["cut", "left"]
    assert tries[0]["actions"] == [rj.PUSH1] + [rj.PUSH4] * 5
    assert len(tries[0]["reads"]) == len(LONG) and len(tries[0]["masks"]) == len(LONG)
    book = tmp_path / "real_tries.json"
    book.write_text(json.dumps({"tries": tries}), encoding="utf-8")
    items, meta = ef.real_items(str(book), 2, sn.Reward())
    cut, left = items
    n = len(LONG) - 1
    assert len(cut["a"]) == n * 2 and not cut["done"].any() and not cut["known"].any()
    assert np.allclose(cut["r"], sn.Reward().look)
    reads = np.array(tries[0]["reads"], dtype=np.float64)
    assert np.allclose(cut["nx"][n - 1], sn.features(reads, 11, 0), equal_nan=True)
    assert left["known"].all() and left["done"].tolist() == [False, True] * 2
    assert meta[0]["result"] == "cut"


def test_steps_picked_by_the_learned_judge_say_so(tmp_path: Path) -> None:
    pushes = [
        {
            "layer": 9,
            "index": 0,
            "steps": [(-3.0, 0.0), (-2.0, 0.0), (-1.0, 0.5)],
            "verdict": "dragged",
            "picks": [rj.PUSH1, rj.PUSH1, rj.LEAVE],
        }
    ]
    folder = game(tmp_path / "g", pushes, {"extracted": [], "placed": [], "fell": []})
    assert rj.tries_of(folder)[0][0]["who"] == "real-q"


def test_real_tries_enter_the_dataset_as_weighted_copies(tmp_path: Path) -> None:
    folder = game(
        tmp_path / "g",
        [
            {"layer": 12, "index": 0, "steps": LONG, "verdict": "out"},
            {
                "layer": 8,
                "index": 1,
                "steps": [(-3.0, 0.0), (-2.0, 0.0), (-1.0, 0.4)],
                "verdict": "dragged",
                "above": 4.7,
            },
        ],
        {"extracted": ["12층 +0"], "placed": [], "fell": []},
    )
    tries, _ = rj.tries_of(folder)
    book = tmp_path / "real_tries.json"
    book.write_text(json.dumps({"tries": tries}), encoding="utf-8")
    reward = sn.Reward()
    items, meta = ef.real_items(str(book), 3, reward)
    assert [len(i["a"]) for i in items] == [len(LONG) * 3, 3 * 3]
    assert all(m["seed"] < 0 and m["real"] for m in meta)
    one = items[1]
    assert one["x"].shape == (9, sn.SIZE) and one["nx"].shape == (9, sn.SIZE)
    assert one["done"].tolist() == [False, False, True] * 3
    # 끝 점수는 실물의 끝에서 온다: 그만두기 −0.2에 위층이 끌린 4.7 mm의 벌
    assert np.isclose(one["r"][2], reward.look + reward.end("left", 4.7))
    assert np.isclose(one["g"][0], 3 * reward.look + reward.end("left", 4.7))
    reads = np.array(tries[1]["reads"], dtype=np.float64)
    assert np.allclose(one["x"][1], sn.features(reads[:2], 8, 1), equal_nan=True)
    assert np.allclose(one["nx"][0], one["x"][1], equal_nan=True)
    assert ef.bits(one["mask"])[np.arange(9), one["a"]].all()


def test_a_push_that_toppled_the_tower_ends_at_the_last_push(tmp_path: Path) -> None:
    """밀다가 탑이 무너진 밀기: 규칙이 눈 때문에 끝낸 밀기(blind)라도 버리지 않고, 마지막 밀기 걸음이 "fell"로 끝나는 시도가 된다."""
    folder = game(
        tmp_path / "2026-12-25_07-00-00_real-push-tower",
        [{"layer": 6, "index": 1, "steps": LONG, "verdict": "blind", "picks": [1] * len(LONG)}],
        {"extracted": [], "placed": [], "fell": []},
    )
    assert rj.tries_of(folder)[0] == []  # 무너졌다는 것을 모르면 앞과 같이 뺀다
    (t,), skipped = rj.tries_of(folder, fell={(6, 1)})
    assert (t["result"], skipped) == ("fell", [])
    # 마지막 줄(무너진 뒤에 읽은 것)은 버리고, 그 앞 걸음의 밀기가 끝이다: 손짓과 읽기의 수가 같다
    assert len(t["reads"]) == len(t["actions"]) == len(LONG) - 1
    assert t["actions"][-1] == rj.PUSH4
    file = tmp_path / "tries.json"
    file.write_text(json.dumps({"tries": [t]}), encoding="utf-8")
    items, meta = ef.real_items(str(file), 2, sn.Reward())
    # 끝 점수(떨어뜨림)가 마지막 밀기 걸음에 붙는다
    assert items[0]["done"][len(LONG) - 2] and items[0]["r"][len(LONG) - 2] <= sn.Reward().fell
    assert meta[0]["result"] == "fell"


def test_a_tap_becomes_a_short_try_that_was_left(tmp_path: Path) -> None:
    """톡 쳐 본 걸음도 실물 밀기다: 닿은 자리의 읽기와 걸음이 학습 기록에 들어간다. 그만둔 것은 정책이 고른 것이 아니라서 따로 적는다."""
    folder = game(
        tmp_path / "2026-12-25_07-00-00_real-push-tower",
        [
            {"layer": 6, "index": 1, "steps": LONG[:4], "verdict": "tapped"},
            {"layer": 6, "index": 1, "steps": LONG, "verdict": "out", "picks": [1] * len(LONG)},
        ],
        {"extracted": ["6층 +1"], "placed": ["6층 +1"], "fell": []},
    )
    (tapped, pushed), skipped = rj.tries_of(folder)
    assert skipped == []
    assert (tapped["who"], tapped["result"], tapped["tap"]) == ("real-tap", "left", True)
    assert tapped["actions"][-1] == rj.LEAVE and len(tapped["actions"]) == len(tapped["reads"]) == 4
    assert (pushed["who"], pushed["result"], pushed.get("tap", False)) == ("real-q", "out", False)
