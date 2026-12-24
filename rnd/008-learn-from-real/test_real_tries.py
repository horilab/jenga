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


# ---- 당기기 걸음 (12-25부터 판 프로그램이 숫자로 남긴다: tool/pulls.jsonl) ----


def moved(what: str, at: float = 0.0, **more: Any) -> dict[str, Any]:
    """판 프로그램이 당기는 동안 쓰는 숫자 기록 한 줄 (갈래 007 `tower_grip.pull_out`의 `tell`)."""
    seen = dict.fromkeys(("run", "upper", "lower", "most", "seen", "raised"))
    base = {"what": what, "layer": 12, "index": 0, "at": at, "tries": 0, "rise": 0.0, "low": 0.0}
    return {**base, **seen, **more}


def pulled(folder: Path, rows: list[dict[str, Any]]) -> Path:
    text = "\n".join(json.dumps({**r, "t": 100.0 + k}) for k, r in enumerate(rows))
    (folder / "tool/pulls.jsonl").write_text(text, encoding="utf-8")
    return folder


CAME_OUT = [
    moved("grip", width_mm=16.2, inside_mm=55.0, rise=-0.2),
    moved("step", 3.0, run=3.0, upper=0.4, lower=0.3, rise=-0.3, said=""),
    moved("step", 7.0, run=4.1, upper=-0.3, lower=-0.3, rise=-0.3, said=""),
    moved("step", 11.0, run=3.9, rise=-0.3, said=""),  # 위아래 층이 안 읽힌 걸음
    moved("step", 31.0, run=15.7, rise=-0.4, said=""),
    moved("step", 46.0, run=15.0, rise=-0.4, said=""),
    moved("end", 46.0, end="held"),
]
"""깨끗이 빠진 당기기 (12-25 리허설 p6a의 7층과 같은 꼴): 3 ~ 4 mm씩 보며 가다, 반쯤 나오면 멀리씩 간다"""
PUSHED = [{"layer": 12, "index": 0, "steps": LONG, "verdict": "out", "above": 1.5}]


def pull_rows(t: dict[str, Any]) -> np.ndarray:
    reads = np.array(t["reads"], dtype=np.float64)
    return reads[reads[:, sn.READ.index("phase")] == sn.PULLING]


def test_pull_steps_follow_the_pushes_in_the_same_try(tmp_path: Path) -> None:
    """실물에서 걸음마다 보며 당긴 것이 그 블록의 시도에 당기기 단계로 붙는다: 다음 바퀴가 실물의 당기기에서도 배운다."""
    result = {"extracted": ["12층 +0"], "placed": ["12층 +0"], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), CAME_OUT)
    (t,), _ = rj.tries_of(folder)
    n = len(LONG)
    assert t["result"] == "out" and t["actions"][n - 1] == rj.GRIP
    # 걸음 폭이 손짓이 된다. 마지막 걸음에 블록이 다 나왔다: 그 걸음이 끝이다 (그 뒤의 읽기는 고를 자리가 아니다)
    assert t["actions"][n:] == [rj.PULL, rj.PULL, rj.PULL, rj.PULL_FAR, rj.PULL_FAR]
    assert len(t["reads"]) == len(t["actions"]) == len(t["masks"]) == n + 5
    r = sn.READ.index
    rows = pull_rows(t)
    assert rows[:, r("sent")].tolist() == [0.0, 3.0, 7.0, 11.0, 31.0]  # 문 자리에서 당긴 양
    assert rows[:, r("width")].tolist() == [16.2] * 5 and rows[:, r("nudge")].tolist() == [0.0] * 5
    assert rows[:, r("end_up")].tolist() == [-0.2, -0.3, -0.3, -0.3, -0.4]
    # 위층·아래층은 밀기 끝의 값(끝 세 걸음의 가운데: 여기서는 0)에서 걸음마다 따라온 양을 더해 간다. 안 읽힌 걸음에서는 그대로 둔다
    assert np.allclose(rows[:, r("above")], [0.0, 0.4, 0.1, 0.1, 0.1])
    assert np.allclose(rows[:, r("below")], [0.0, 0.3, 0.0, 0.0, 0.0])
    assert np.isnan(rows[:, r("block")]).all() and (rows[:, r("flex")] == 0.0).all()
    for a, m in zip(t["actions"], t["masks"], strict=True):
        assert (m >> a) & 1
    assert all((m >> rj.RELEASE) & 1 and not (m >> rj.GRIP) & 1 for m in t["masks"][n:])
    assert t["pull"] == {"steps": 5, "low_mm": 0.0, "back": 0, "grasps": 1, "end": "out"}
    # 값 망의 칸으로: 빈 칸 없이, 당기기 단계라는 표시가 서고, 끝 점수는 마지막 당기기에 붙는다
    book = tmp_path / "real_tries.json"
    book.write_text(json.dumps({"tries": [t]}), encoding="utf-8")
    reward = sn.Reward()
    (item,), _ = ef.real_items(str(book), 1, reward)
    assert item["x"].shape == (n + 5, sn.SIZE) and np.isfinite(item["x"]).all()
    assert item["x"][:, 0].tolist() == [0.0] * n + [1.0] * 5
    assert item["done"].tolist() == [False] * (n + 4) + [True]
    assert np.isclose(item["r"][-1], reward.look + reward.end("out", t["over_mm"]))
    assert ef.bits(item["mask"])[np.arange(n + 5), item["a"]].all()


DRAGGED = [
    moved("grip", width_mm=16.9, inside_mm=55.0, rise=0.1),
    moved("step", 3.0, run=3.0, upper=0.5, lower=1.0, rise=0.3, said=""),
    moved("step", 7.0, run=4.0, upper=2.9, lower=0.1, rise=0.7, said="all"),
    moved("back", 0.0, tries=1, run=-7.0, upper=-2.5, lower=0.0, rise=0.7),
    moved(
        "lower", 0.0, tries=1, run=0.0, upper=0.0, lower=0.0, rise=0.5, low=0.9, by=0.9, why="all"
    ),
    moved("step", 3.0, tries=1, run=3.0, upper=1.8, lower=0.2, rise=0.5, low=0.9, said="all"),
    moved("end", 3.0, tries=1, rise=0.5, low=0.9, end="left"),
]
"""위층이 끌려와 도로 넣고, 손을 낮춰 다시 당겨도 끌려와 풀어 놓은 당기기"""


def test_lowering_and_letting_go_become_the_pull_gestures(tmp_path: Path) -> None:
    result = {"extracted": [], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), DRAGGED)
    (t,), _ = rj.tries_of(folder)
    n = len(LONG)
    # 도로 넣고 낮춰 다시 당긴 것은 "낮추며 당기기" 하나다 (트윈에 도로 넣는 손짓은 없다), 풀어 놓은 것은 놓기
    assert t["actions"][n:] == [rj.PULL, rj.PULL, rj.PULL_DOWN, rj.RELEASE]
    assert t["result"] == "let-go" and len(t["reads"]) == len(t["actions"]) == n + 4
    r = sn.READ.index
    rows = pull_rows(t)
    assert rows[:, r("sent")].tolist() == [0.0, 3.0, 7.0, 3.0]
    assert rows[:, r("nudge")].tolist() == [0.0, 0.0, 0.0, -0.9]
    # 도로 넣으며 위층이 돌아간 만큼도 센다
    assert np.allclose(rows[:, r("above")], [0.0, 0.5, 3.4, 2.7])
    assert t["pull"] == {"steps": 3, "low_mm": 0.9, "back": 1, "grasps": 1, "end": "left"}
    # 끌려간 양의 벌: 밀며 끌린 것에, 당기며 위층이 아래층보다 더 따라온 것을 더한다 (도로 넣으며 돌아간 만큼은 뺀다)
    assert np.isclose(t["over_mm"], 1.5 + (0.5 - 1.0) + (2.9 - 0.1) - 2.5 + (1.8 - 0.2))


def test_a_pull_that_toppled_the_tower_ends_at_its_last_step(tmp_path: Path) -> None:
    """당기다 탑이 무너져 판이 끊기면 끝 줄이 없다: 적힌 마지막 걸음이 무너뜨린 손짓이다."""
    result = {"extracted": [], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), DRAGGED[:3])
    (t,), _ = rj.tries_of(folder, fell={(12, 0)})
    n = len(LONG)
    assert t["result"] == "fell" and t["actions"][n:] == [rj.PULL, rj.PULL]
    assert len(t["reads"]) == len(t["actions"]) == n + 2
    book = tmp_path / "real_tries.json"
    book.write_text(json.dumps({"tries": [t]}), encoding="utf-8")
    (item,), _ = ef.real_items(str(book), 1, sn.Reward())
    assert item["done"][-1] and item["r"][-1] <= sn.Reward().fell


def test_a_pull_cut_short_with_the_tower_standing_has_no_ending(tmp_path: Path) -> None:
    """당기다 멈춘 판(탑은 서 있었다)은 끝을 모른다: 걸음은 넣되 끝 점수는 붙이지 않는다 (손짓이 읽기보다 하나 적다)."""
    result = {"extracted": [], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), DRAGGED[:3])
    (t,), _ = rj.tries_of(folder)
    n = len(LONG)
    assert t["result"] == "cut" and t["actions"][n:] == [rj.PULL, rj.PULL]
    assert len(t["reads"]) == n + 3 and len(t["actions"]) == n + 2


def test_a_pull_stopped_by_the_guard_ends_as_let_go(tmp_path: Path) -> None:
    """당기다 지킴이에 서서 놓은 것: 그 걸음은 고른 손짓이고, 끝은 놓음이다."""
    rows = [*DRAGGED[:2], moved("end", 3.0, end="stuck", tripped=True, to=7.0, reached=4.2)]
    result = {"extracted": [], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), rows)
    (t,), _ = rj.tries_of(folder)
    n = len(LONG)
    assert t["result"] == "let-go" and t["actions"][n:] == [rj.PULL, rj.PULL]
    assert len(t["reads"]) == len(t["actions"]) == n + 2 and t["pull"]["end"] == "missed"


def test_the_step_the_guard_stopped_keeps_its_width_and_its_lowering(tmp_path: Path) -> None:
    """지킴이에 선 걸음도 고른 손짓이다: 멀리 가던 걸음이면 멀리 당기기, 그 앞에 손을 낮췄으면 낮추며 당기기다."""
    result = {"extracted": [], "placed": [], "fell": []}
    n = len(LONG)
    far = [*CAME_OUT[:4], moved("end", 11.0, end="stuck", tripped=True, to=27.0, reached=15.0)]
    (t,), _ = rj.tries_of(pulled(game(tmp_path / "far", PUSHED, result), far))
    assert t["result"] == "let-go" and t["actions"][n:] == [rj.PULL, rj.PULL, rj.PULL, rj.PULL_FAR]
    low = [
        *DRAGGED[:2],
        moved("lower", 3.0, rise=0.2, low=1.4, by=1.4, why="rise"),
        moved("end", 3.0, low=1.4, end="missed", tripped=False, to=7.0, reached=7.0),
    ]
    (t,), _ = rj.tries_of(pulled(game(tmp_path / "low", PUSHED, result), low))
    assert t["actions"][n:] == [rj.PULL, rj.PULL_DOWN]
    # 낮추며 당기기를 고른 자리의 읽기는 낮추기 전이다
    assert pull_rows(t)[:, sn.READ.index("nudge")].tolist() == [0.0, 0.0]
    # 가려던 데가 안 적힌 끝 줄(12-25 01:40 전의 기록)은 보통 당기기로 둔다
    old = [*CAME_OUT[:4], moved("end", 11.0, end="stuck", tripped=True, reached=15.0)]
    (t,), _ = rj.tries_of(pulled(game(tmp_path / "old", PUSHED, result), old))
    assert t["actions"][n:] == [rj.PULL, rj.PULL, rj.PULL, rj.PULL]


def test_only_the_last_grasp_of_a_block_is_the_pull(tmp_path: Path) -> None:
    """끝 가까이를 못 물어 더 안쪽을 다시 문 블록: 마지막으로 문 것이 그 시도의 당기기다."""
    missed = moved("end", 0.0, end="missed", gripped=False)
    result = {"extracted": ["12층 +0"], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), [missed, *CAME_OUT])
    (t,), _ = rj.tries_of(folder)
    assert t["result"] == "out" and t["pull"]["grasps"] == 2 and t["pull"]["steps"] == 5
    assert len(pull_rows(t)) == 5


def test_a_cut_run_keeps_only_its_pushes_even_with_pull_numbers(tmp_path: Path) -> None:
    result = {"extracted": ["12층 +0"], "placed": [], "fell": []}
    folder = pulled(game(tmp_path / "g", PUSHED, result), CAME_OUT)
    (t,), _ = rj.tries_of(folder, cut=True)
    assert t["result"] == "cut" and len(pull_rows(t)) == 0 and "pull" not in t


# ---- 기록 시험: 실물 당기기에 값 망의 당기기 판단을 대 본다 ----


class Wary:
    """위층이 물 때보다 2 mm 넘게 따라와 있으면 놓으라고 하는 가짜 값 망 (나머지는 그냥 당기기가 가장 높다)."""

    ABOVE_NOW = 34
    """`senses.features`의 당기기 칸 가운데 "지금 위층이 밀기 끝보다 더 간 양 / 5"의 자리"""

    def values(self, x: np.ndarray) -> np.ndarray:
        q = np.zeros((1, rj.ACTIONS))
        q[0, rj.PULL_FAR], q[0, rj.PULL_DOWN], q[0, rj.PULL_UP] = -0.1, -0.2, -0.3
        q[0, rj.RELEASE] = float(x[self.ABOVE_NOW]) * 5.0 - 2.0
        return q


def test_the_pull_judgement_is_laid_beside_the_real_pull(tmp_path: Path) -> None:
    """실물이 당긴 자리마다, 값 망이 그 자리까지의 읽기에서 골랐을 손짓을 나란히 낸다 (실물에서 당기기를 값 망에 맡기기 전에 본다)."""
    out = {"extracted": ["12층 +0"], "placed": [], "fell": []}
    none = {"extracted": [], "placed": [], "fell": []}
    (clean,), _ = rj.tries_of(pulled(game(tmp_path / "a", PUSHED, out), CAME_OUT))
    (drag,), _ = rj.tries_of(pulled(game(tmp_path / "b", PUSHED, none), DRAGGED))
    seen = rj.pull_views(Wary(), clean)
    assert [v["at_mm"] for v in seen] == [0.0, 3.0, 7.0, 11.0, 31.0]
    assert [v["did"] for v in seen] == [rj.PULL] * 3 + [rj.PULL_FAR] * 2
    assert all(v["best"] == rj.PULL for v in seen)
    # 고를 수 있는 손짓(트윈의 것)마다 값이 있다
    every = {rj.PULL, rj.PULL_DOWN, rj.PULL_UP, rj.PULL_FAR, rj.RELEASE}
    assert set(seen[0]["values"]) == every
    told = rj.pull_told(clean, seen)
    assert told["release_at_mm"] is None and told["same"] == 3 and told["steps"] == 5
    seen = rj.pull_views(Wary(), drag)
    assert [v["best"] for v in seen] == [rj.PULL, rj.PULL, rj.RELEASE, rj.RELEASE]
    assert [v["did"] for v in seen] == [rj.PULL, rj.PULL, rj.PULL_DOWN, rj.RELEASE]
    told = rj.pull_told(drag, seen)
    # 값 망은 7 mm 당긴 자리에서 놓으라고 했다: 실물은 거기서 손짓 하나(도로 넣고 낮춰 다시 당기기)를 더 하고 놓았다
    assert told["release_at_mm"] == 7.0 and told["real_after"] == 1 and told["same"] == 3
    assert told["result"] == "let-go" and told["end"] == "left"


def test_a_cut_pull_has_one_more_place_than_gestures(tmp_path: Path) -> None:
    """끝을 모르는 당기기(판이 끊김)의 마지막 자리에는 실물이 한 손짓이 없다."""
    none = {"extracted": [], "placed": [], "fell": []}
    (t,), _ = rj.tries_of(pulled(game(tmp_path / "g", PUSHED, none), DRAGGED[:3]))
    seen = rj.pull_views(Wary(), t)
    assert [v["did"] for v in seen] == [rj.PULL, rj.PULL, None]
    assert rj.pull_told(t, seen)["steps"] == 2
