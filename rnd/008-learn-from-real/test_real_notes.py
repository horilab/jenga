"""실물 판의 글 기록에서 당기기 걸음과 놓기를 되읽는 것의 시험 (`real_notes.py`).

글은 갈래 007의 판 프로그램이 쓰는 그대로다 (12-24 리허설 기록에서 옮긴 줄들). 그 글의 꼴이 바뀌면 이 시험이 깨져야 한다:
못 읽는 줄이 조용히 늘면 실물 판의 당기기 기록이 학습에서 빠진다."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import real_notes as rn  # noqa: E402

NOTES = [
    '[ 183.1 s] 물기-09+0: 가까이서 잰 벗어남 {"side": 4.9, "up": -0.1, "ahead": -6.7, "layers": 3, "ends": 3, "seams": 7}'
    " (노출 20 ms) → [-4.9, -6.7, -0.1] mm 옮긴다",
    "[ 190.4 s] 9층 +0: 오므리며 블록이 -0.1 mm 떴다",
    "[ 192.0 s] 9층 +0: 3 mm 당김 (이번 3.1): 위층 +0.6, 아래층 +0.8, 가장 많이 +1.2 mm, 뜬 양 -0.1",
    "[ 193.8 s] 9층 +0: 7 mm 당김 (이번 4.1): 위층 +2.3, 아래층 -0.4, 가장 많이 +2.4 mm, 뜬 양 +0.6 → 끌려온다",
    "[ 194.9 s] 9층 +0: 손을 0.8 mm 낮춘 데서 다시 당긴다 (1번째, 뜬 양 +0.6)",
    "[ 196.9 s] 9층 +0: 3 mm 당김 (이번 3.0): 위층 +0.3, 아래층 -0.4, 가장 많이 +2.1 mm, 뜬 양 -0.1 → 한 블록만",
    "[ 198.7 s] 9층 +0: 31 mm 당김 (이번 16.0): 위층 안 읽힘, 아래층 안 읽힘, 가장 많이 +0.0 mm, 뜬 양 -0.1",
    "[ 201.7 s] 9층 +0: 뺐다",
    '[ 209.1 s] 놓기-1: 가까이서 잰 벗어남 {"side": 2.6, "up": null, "ahead": -3.7, "layers": 1, "ends": 1, "seams": 2,'
    ' "grade": 3} (노출 20 ms) → [3.7, -2.6, 0.0] mm 옮긴다',
    "[ 209.1 s] [참] 놓기-1: 가까이서 잰 것이 참값과 [0.1, 0.6, -1.0] mm 다르다",
    "[ 217.1 s] 놓기 14층 +0 (탑에서 길이로 +29.2, 옆으로 -0.0 mm, 여유 8.3 mm): 닿음 셈한 높이에서 +1.2 mm",
    "[ 217.1 s] 9층 +0: 탑 위 (14, 0, 1)에 놓았다",
    "[ 233.3 s] 7층 +0: 3 mm 당김 (이번 3.1): 위층 +2.9, 아래층 +0.1, 가장 많이 +3.0 mm, 뜬 양 +0.0 → 끌려온다",
    "[ 240.0 s] 7층 +0: 끝에서 10 mm를 물어 못 뺐다 (['위층이 끌려온다'])",
    "[ 240.1 s] 7층 +0: 위층이 끌려와 그 자리에 두었다: 다시 빼지 않는다",
    "[ 300.0 s] 8층 -1: 3 mm 당김 (이번 2.9): 위층 +0.1, 아래층 +0.0, 가장 많이 +0.1 mm, 뜬 양 +0.0",
    "[ 310.0 s] 8층 -1: 뺐다",
    '[ 320.0 s] 놓기-2: 가까이서 잰 벗어남 {"side": null, "up": null, "ahead": null, "layers": 0, "ends": 0, "seams": 0,'
    ' "grade": 0} (노출 20 ms) → 못 잼: 셈한 자리로 간다',
    "[ 330.0 s] 8층 -1: 탑 위 (14, 1, -1)에 놓았다",
    "[ 331.0 s] 6층 +1: 탑 위 (15, 0, 1)에 놓았다",
    "[ 335.0 s] 8층 -1: 위에 놓았지만 떨어졌다",
    "[ 340.0 s] 탑이 무너졌다: 판을 마친다",
]


def test_pull_steps_and_placing_are_read_back_from_the_notes() -> None:
    got = rn.read_notes(NOTES)
    assert got["unread"] == []
    assert got["fell"]
    first, second, third = got["pulls"]
    assert (first["layer"], first["index"], first["end"], first["rise0"]) == (9, 0, "out", -0.1)
    assert first["aim"]["move_mm"] == [-4.9, -6.7, -0.1]
    assert [s["at"] for s in first["steps"]] == [3.0, 7.0, 3.0, 31.0]
    assert [s["said"] for s in first["steps"]] == ["", "all", "one", ""]
    assert (first["steps"][1]["upper"], first["steps"][1]["lower"], first["steps"][1]["rise"]) == (
        2.3,
        -0.4,
        0.6,
    )
    # 안 읽힌 값은 없는 것으로 둔다 (0이 아니다)
    assert first["steps"][3]["upper"] is None and first["steps"][3]["lower"] is None
    # 손을 낮춰 다시 당긴 것은 몇째 걸음 뒤였는지와 같이 남는다
    assert first["lowered"] == [{"t": 194.9, "low": 0.8, "after": 2, "rise": 0.6}]
    # 위층이 끌려와 두고 온 것이 끝이다 (그 앞의 "못 뺐다"가 아니다)
    assert (second["layer"], second["end"], len(second["steps"])) == (7, "left", 1)
    assert (third["layer"], third["index"], third["end"]) == (8, -1, "out")

    one, two, three = got["places"]
    assert (one["end"], one["to"], one["touch"]["room_mm"], one["seen"]["move_mm"]) == (
        "placed",
        [14, 0, 1],
        8.3,
        [3.7, -2.6, 0.0],
    )
    # 못 재고 놓은 것도 놓기다: 잰 것이 없다는 것이 남는다
    assert (two["to"], two["seen"]["move_mm"]) == ([14, 1, -1], None)
    # 놓은 뒤에 떨어진 것을 봤다는 글은, 그 사이에 다른 블록을 놓았어도 그 블록의 놓기에 붙는다
    assert (two["end"], three["end"], three["to"]) == ("dropped", "placed", [15, 0, 1])


def test_the_grip_line_is_read_with_the_tilt_it_tells_since_1228() -> None:
    """12-28 새벽부터 물 때의 글은 뜬 양 뒤에 나온 끝이 들린 각을 같이 말한다 (갈래 007 `tower_grip.pull_out`). 그 줄을 못 읽으면
    뜬 양이 빠지고, 못 읽은 줄 목록이 이 줄로 차서 정말 못 읽은 줄이 묻힌다 (12-28 리허설 k1·k2: 못 읽은 줄 일곱이 모두 이것이었다)."""
    got = rn.read_notes(
        [
            "[  75.2 s] 10층 +0: 오므리며 블록이 -0.3 mm 떴고 나온 끝이 -0.4° 들렸다",
            "[  80.0 s] 10층 +0: 뺐다",
            "[ 225.8 s] 7층 +0: 오므리며 블록이 +0.7 mm 떴고 기운 것은 안 읽혔다",
            "[ 230.0 s] 7층 +0: 뺐다",
        ]
    )
    assert got["unread"] == []
    first, second = got["pulls"]
    assert (first["rise0"], first["tilt0"]) == (-0.3, -0.4)
    assert (second["rise0"], second["tilt0"]) == (0.7, None)


def test_a_line_about_pulling_that_no_pattern_reads_is_reported() -> None:
    got = rn.read_notes(["[ 10.0 s] 9층 +0: 3 mm 당김 (위층이 이번에는 다른 꼴로 적혔다)"])
    assert got["pulls"] == [] and len(got["unread"]) == 1


PULLING = [
    "[ 190.4 s] 9층 +0: 오므리며 블록이 -0.1 mm 떴다",
    "[ 192.0 s] 9층 +0: 3 mm 당김 (이번 3.1): 위층 +0.6, 아래층 +0.8, 가장 많이 +1.2 mm, 뜬 양 -0.1",
    "[ 193.8 s] 9층 +0: 7 mm 당김 (이번 4.1): 위층 +2.3, 아래층 -0.4, 가장 많이 +2.4 mm, 뜬 양 +0.6 → 끌려온다",
]
"""당기다가 끊긴 판: 끝("뺐다", "두었다")이 글에 없다"""


def test_the_block_being_pulled_when_the_tower_fell_is_named() -> None:
    # 프로그램이 다시 보고 탑이 없는 것을 알았다: 그때 당기던 블록이 무너뜨린 블록이다
    got = rn.read_notes([*PULLING, "[ 260.0 s] 탑이 무너졌다: 판을 마친다"])
    assert (got["fell"], got["fell_block"], got["fell_during"]) == (True, [9, 0], "pull")
    assert got["pulls"][-1]["end"] == "fell"
    assert got["open"] == []

    # 다 빼낸 뒤 탑 위에 놓다가 무너졌다: 빼기의 끝은 "뺐다" 그대로이고, 무너뜨린 것은 놓기다
    got = rn.read_notes([*NOTES[:11], "[ 219.0 s] 탑이 무너졌다: 판을 마친다"])
    assert (got["fell"], got["fell_block"], got["fell_during"]) == (True, [9, 0], "place")
    assert got["pulls"][0]["end"] == "out"

    # 무너졌다는 글이 없이 당기다 끊겼다: 끝을 모르는 당기기로 남는다 (빼냈다고도 무너졌다고도 치지 않는다)
    got = rn.read_notes(PULLING)
    assert (got["fell"], got["fell_block"], got["open"]) == (False, None, [[9, 0]])

    # 곁에서 무너졌다고 표시한 판(판 폴더의 fell 파일): 글에 없어도 그때 당기던 블록이 무너뜨린 블록이다
    got = rn.read_notes(PULLING, marked=True)
    assert (got["fell"], got["fell_block"], got["fell_during"]) == (True, [9, 0], "pull")


def test_pulls_come_from_the_numbers_when_the_run_wrote_them(tmp_path: Path) -> None:
    """12-25부터의 판: 당기기는 판 프로그램이 쓴 숫자 기록에서 읽는다 (글에 없는 손을 낮춘 양과 문 폭이 있다). 탑이 무너졌는지는
    글과 표시에서 안 것을 그대로 옮긴다."""
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "summary.json").write_text(json.dumps({"notes": PULLING}), encoding="utf-8")
    where = {"layer": 9, "index": 0, "tries": 0}
    seen = {"run": 3.0, "upper": 0.4, "lower": 0.3, "most": 0.5, "seen": 4, "raised": 0.1}
    rows = [
        {"what": "grip", **where, "at": 0.0, "rise": 0.5, "low": 0.0, "width_mm": 16.4},
        {"what": "step", **where, "at": 3.0, **seen, "rise": 0.6, "low": 0.0, "said": ""},
        {"what": "lower", **where, "at": 3.0, "rise": 0.6, "low": 0.7, "by": 0.7, "why": "rise"},
        {"what": "step", **where, "at": 7.0, **seen, "rise": 0.6, "low": 0.7, "said": "all"},
    ]
    lines = [json.dumps({**r, "t": 190.0 + k}) for k, r in enumerate(rows)]
    (tool / "pulls.jsonl").write_text("\n".join(lines), encoding="utf-8")
    assert rn.read_pulls(tmp_path / "없는 판") is None

    got = rn.read_game(tmp_path)
    (pull,) = got["pulls"]
    assert (pull["layer"], pull["index"], pull["gripped"], pull["width_mm"]) == (9, 0, True, 16.4)
    assert [s["low"] for s in pull["steps"]] == [0.0, 0.7]  # 글에는 없는 것: 뜬 것을 보고 낮춘 양
    assert [m["what"] for m in pull["moves"]] == ["step", "lower", "step"]
    assert pull["rise0"] == 0.5 and pull["steps"][1]["said"] == "all"
    # 끝 줄이 없다: 끝을 모르는 당기기다
    assert (pull["end"], got["open"]) == ("", [[9, 0]])

    # 곁에서 당기다 무너졌다고 표시했으면 그 당기기의 끝이 무너짐이다
    (tmp_path / "fell").write_text("pull", encoding="utf-8")
    got = rn.read_game(tmp_path)
    assert (got["pulls"][0]["end"], got["open"], got["fell_block"]) == ("fell", [], [9, 0])

    # 끝 줄이 있으면 글에서 읽던 것과 같은 이름으로 옮긴다
    (tmp_path / "fell").unlink()
    end = {"what": "end", **where, "at": 7.0, "rise": 0.6, "low": 0.7, "end": "left", "t": 199.0}
    with (tool / "pulls.jsonl").open("a", encoding="utf-8") as f:
        f.write("\n" + json.dumps(end))
    got = rn.read_game(tmp_path)
    assert (got["pulls"][0]["end"], got["pulls"][0]["how"], got["open"]) == ("left", "left", [])


def test_a_practice_before_the_pull_is_not_counted_as_pulling(tmp_path: Path) -> None:
    """빼기 전에 해 본 연습(`pull_practice`: 줄에 `mode`가 practice)은 당긴 걸음도 도로 넣은 것도 아니다: 몇 번 해 봤는지만 남기고 뺀다.
    연습하다 놓친 물기는 끝이 연습 중이었다고 적는다 (밀기나 당기기가 잘못해서 놓친 것으로 배우지 않게)."""
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "summary.json").write_text(json.dumps({"notes": []}), encoding="utf-8")
    where = {"layer": 7, "index": 0, "tries": 0}
    seen = {"run": 3.0, "upper": 0.4, "lower": 0.3, "most": 0.5, "seen": 4, "raised": 0.1}
    tried = {"mode": "practice", "trial": 1}
    rows = [
        {"what": "grip", **where, "at": 0.0, "rise": 0.5, "low": 0.0, "width_mm": 18.1},
        {
            "what": "step",
            **where,
            "at": 3.0,
            **seen,
            "rise": 0.6,
            "low": 0.0,
            **tried,
            "part": "out",
        },
        {
            "what": "step",
            **where,
            "at": 0.0,
            **seen,
            "rise": 0.5,
            "low": 0.0,
            **tried,
            "part": "back",
        },
        {
            "what": "square",
            **where,
            "at": 0.0,
            "rise": 0.5,
            "low": 0.5,
            "mode": "practice",
            "trial": 2,
        }
        | {"part": "set"},
        {"what": "tripped", **where, "at": 1.2, "rise": 0.5, "low": 0.5, "mode": "practice"}
        | {"trial": 2, "part": "out", "reached": 1.2},
        {
            "what": "back",
            **where,
            "at": 0.0,
            "rise": 0.5,
            "low": 0.0,
            "mode": "practice",
            "trial": 2,
        }
        | {"part": "undo"},
        {"what": "handed", **where, "at": 0.0, "rise": 0.5, "low": 0.0, "mode": "practice"}
        | {"part": "handed"},
        {"what": "step", **where, "at": 3.0, **seen, "rise": 0.6, "low": 0.0, "said": ""},
        {"what": "end", **where, "at": 30.0, "rise": 0.6, "low": 0.0, "end": "held"},
        {"what": "grip", "layer": 10, "index": 0, "tries": 0, "at": 0.0, "rise": 0.2, "low": 0.0},
        {
            "what": "step",
            "layer": 10,
            "index": 0,
            "at": 3.0,
            **seen,
            "rise": 0.2,
            "low": 0.0,
            **tried,
        }
        | {"part": "out"},
        {"what": "end", "layer": 10, "index": 0, "at": 3.0, "end": "missed", "tripped": False}
        | {"reached": 1.0, **tried, "part": "back"},
    ]
    lines = [json.dumps({**r, "t": 190.0 + k}) for k, r in enumerate(rows)]
    (tool / "pulls.jsonl").write_text("\n".join(lines), encoding="utf-8")
    first, second = rn.read_game(tmp_path)["pulls"]
    assert [m["what"] for m in first["moves"]] == ["step"] and len(first["steps"]) == 1
    assert (first["end"], first["practised"], first["practice_end"]) == ("out", 2, False)
    assert second["steps"] == [] and second["moves"] == []
    assert (second["end"], second["practised"], second["practice_end"]) == ("missed", 1, True)
