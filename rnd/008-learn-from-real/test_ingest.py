"""실물 판 폴더를 한 꼴의 시도 기록으로 옮기는 것(`ingest.py`, `episode.py`)의 시험.

판 폴더는 여기서 지어 쓴다: 파일의 꼴은 12-27 밤 실물 판의 것 그대로다 (걸음 줄, 당기기 줄, 요약, 장 목록의 꼬리표)."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import episode as ep  # noqa: E402
import ingest as ig  # noqa: E402
import real_notes as rn  # noqa: E402

GAP = 1000.0
"""지어 쓰는 판에서 벽시계 − 판 프로그램의 시계"""
NAME = "2026-12-27_22-48-10_real-push-tower"


def step(
    layer: int, k: int, sent: float, verdict: str, pick: int | None, t: float, **more: Any
) -> dict[str, Any]:
    row = {
        "layer": layer,
        "index": 0,
        "sign": 1,
        "k": k,
        "sent_mm": sent,
        "at_mm": sent + 0.4,
        "flex_mm": 0.01 * k,
        "block_mm": 0.5 * k,
        "above_mm": 0.1,
        "beside_mm": 0.0,
        "base_mm": 0.0,
        "below_mm": -0.1,
        "verdict": verdict,
        "why": "",
        "tripped": False,
        "load": None,
        "faces": {"8/+0": 0.1, "9/+1": -0.2},
        "t": t,
        **more,
    }
    if pick is not None:
        row["pick"] = pick
    return row


def pull(what: str, t: float, at: float = 0.0, **more: Any) -> dict[str, Any]:
    return {
        "what": what,
        "layer": 7,
        "index": 0,
        "at": at,
        "tries": 0,
        "rise": 0.5,
        "low": 0.0,
        "t": t,
        **more,
    }


STEPS = [
    step(9, 1, -3.0, "go", 0, 10.0),
    step(9, 2, -2.0, "go", 0, 12.0),
    step(9, 3, -1.0, "tapped", 3, 14.0),
    step(7, 1, -3.0, "go", 0, 30.0),
    step(7, 2, -2.0, "go", 1, 32.0),
    step(7, 3, 2.0, "go", 0, 34.0),
    step(7, 4, 3.0, "out", 2, 36.0, block_mm=20.0),
]
PULLS = [
    pull("grip", 40.0, width_mm=16.5, inside_mm=34.0, total_mm=44.0, turned_deg=0.0),
    pull(
        "step", 42.0, at=3.0, run=3.1, upper=0.2, lower=0.1, most=0.3, seen=5, raised=0.0, said=""
    ),
    pull(
        "step",
        44.0,
        at=7.0,
        run=3.8,
        upper=4.8,
        lower=1.0,
        most=4.9,
        seen=3,
        raised=0.0,
        said="all",
    ),
    pull("back", 46.0, at=0.0, tries=1, run=-7.1),
    pull("lower", 48.0, at=0.0, tries=1, low=0.5, by=0.5, why="all"),
    pull(
        "step",
        50.0,
        at=3.0,
        tries=1,
        low=0.5,
        run=3.0,
        upper=0.1,
        lower=0.0,
        most=0.2,
        seen=5,
        said="",
    ),
    pull("end", 60.0, at=44.0, tries=1, low=0.5, end="held"),
]
ATTEMPTS = [
    {
        "layer": 9,
        "index": 0,
        "sign": 1,
        "verdict": "tapped",
        "why": "",
        "steps": 3,
        "tap": True,
        "value": 0.5,
        "stop_value": -0.2,
    },
    {
        "layer": 5,
        "index": 0,
        "sign": 1,
        "verdict": "blocked",
        "why": "길이 막혔다",
        "steps": 0,
        "tap": True,
    },
    {"layer": 7, "index": 0, "sign": 1, "verdict": "out", "why": "", "steps": 4, "twist_deg": 1.0},
]
NOTES = [
    r"[   0.1 s] 밀기의 판단: 배운 값 망 D:\models\v7\q.npz (위층 읽기: 끝면이 보이는 층만)",
    "[  72.0 s] 놓기 14층 +0 (탑에서 길이로 1.0, 옆으로 -0.5 mm, 여유 3.0 mm): 닿음 지킴이",
    "[  74.0 s] 7층 +0: 탑 위 (14, 0, 1)에 놓았다",
]
SHOTS = [
    (6.0, "jenga/보기/둘레/03/whole"),
    (8.0, "tool/01-09+0/zero"),
    (9.5, "tool/01-09+0/01"),
    (11.5, "tool/01-09+0/02"),
    (13.4, "tool/01-09+0/03"),
    (13.6, "tool/01-09+0/03"),
    (15.0, "tool/01-09+0/03-end"),
    (28.0, "tool/03-07+0-1/zero"),
    (29.5, "tool/03-07+0/01"),
    (31.5, "tool/03-07+0/02"),
    (33.5, "tool/03-07+0/03"),
    (35.5, "tool/03-07+0/04"),
    (38.5, "tool/aim/물기-07+0-20ms"),
    (39.0, "tool/grip/07+0-앞1"),
    (40.5, "tool/grip/07+0-뒤"),
    (41.5, "tool/grip/07+0-당김03"),
    (43.5, "tool/grip/07+0-당김07"),
    (45.5, "tool/grip/07+0-도로1"),
    (47.5, "tool/grip/07+0-낮춤1"),
    (49.5, "tool/grip/07+0-당김03"),
    (70.0, "tool/see/001-놓기-앞"),
    (75.0, "tool/see/002-놓기-뒤"),
]


def box(x: float) -> dict[str, Any]:
    return {
        "pose": {"xyz_mm": [x, 0.0, 9.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
        "size_mm": [75.0, 25.0, 18.0],
    }


def scene(t: float, x: float, group: str = "jenga/탑") -> dict[str, Any]:
    boxes = {"jenga/탑/07/0": box(x), "jenga/탑/09/-1": box(x + 1.0), "jenga/대기": box(0.0)}
    return {
        "n": 1,
        "phase": "ask",
        "type": "SceneSet",
        "body": {"group": group, "boxes": boxes},
        "t": round((t + GAP) * 1000),
    }


def jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def game(
    root: Path,
    name: str = NAME,
    steps: list[dict[str, Any]] | None = None,
    pulls: list[dict[str, Any]] | None = None,
    attempts: list[dict[str, Any]] | None = None,
    notes: list[str] | None = None,
    shots: list[tuple[float, str]] | None = None,
    summary: bool = True,
    mark: str = "fresh",
) -> Path:
    """판 폴더 하나를 짓는다. pulls가 빈 목록이면 당기기의 숫자 기록 파일을 두지 않는다 (12-25 전의 판)."""
    g = root / name
    (g / "tool").mkdir(parents=True)
    (g / "camera" / "wrist").mkdir(parents=True)
    (g / "game.json").write_text(
        json.dumps(
            {
                "name": name,
                "started": "2026-12-27T22:48:33+09:00",
                "ended": "shutdown",
                "commits": {"jenga": "a" * 40},
            }
        ),
        encoding="utf-8",
    )
    (g / "tool" / "steps.jsonl").write_text(
        jsonl(STEPS if steps is None else steps), encoding="utf-8"
    )
    if pulls is None or pulls:
        (g / "tool" / "pulls.jsonl").write_text(
            jsonl(PULLS if pulls is None else pulls), encoding="utf-8"
        )
    if summary:
        told = {
            "result": {"tries": 1, "taps": 1},
            "notes": NOTES if notes is None else notes,
            "attempts": ATTEMPTS if attempts is None else attempts,
            "asked": [{"n": 1, "what": "9층 +0: 처음 잰 자리다", "answer": "go", "given": False}],
        }
        (g / "tool" / "summary.json").write_text(
            json.dumps(told, ensure_ascii=False), encoding="utf-8"
        )
    moves = [scene(5.0, 100.0), scene(20.0, 0.0, group="jenga/대기"), scene(38.0, 130.0)]
    (g / "moves.jsonl").write_text(jsonl(moves), encoding="utf-8")
    lines = ["captured,color,depth,infrared,exposure_us,tag"]
    for t, tag in SHOTS if shots is None else shots:
        file = f"{round((t + GAP) * 1000)}_color.png"
        (g / "camera" / "wrist" / file).write_bytes(b"0" * 1000)
        lines.append(f"{t + GAP},{file},,,45848,{tag}")
    (g / "camera" / "wrist" / "frames.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mark:
        (g / mark).write_text("", encoding="utf-8")
    return g


def by_id(episodes: list[ep.Episode]) -> dict[str, ep.Episode]:
    return {e.id.split("#")[1]: e for e in episodes}


def test_run_is_split_into_taps_pushes_pulls_and_places_in_the_order_they_happened(
    tmp_path: Path,
) -> None:
    card, episodes = ig.ingest(game(tmp_path), values=False)
    assert [e.id.split("#")[1] for e in episodes] == [
        "01-tap",
        "02-tap",
        "03-push",
        "pull-07+0-1",
        "place-07+0-1",
    ]
    assert [e.end for e in episodes] == ["tapped", "blocked", "out", "out", "placed"]
    assert [len(e.steps) for e in episodes] == [3, 0, 4, 6, 1]
    got = by_id(episodes)
    assert got["02-tap"].how == "길이 막혔다"  # 손을 못 댄 블록도 그 판에서 일어난 일이다
    assert got["03-push"].measured == {"steps": 4, "twist_deg": 1.0}
    assert got["pull-07+0-1"].follows == got["03-push"].id  # 그 블록을 민 시도
    assert got["place-07+0-1"].follows == got["pull-07+0-1"].id
    assert (card.episodes, card.steps, card.fresh, card.tower) == (5, 14, True, NAME)
    assert card.asked[0]["answer"] == "go"
    assert {k: r.count for k, r in card.records.items()} == {
        "push_steps": 7,
        "pull_steps": 6,
        "places": 1,
        "step_frames": 11,
        "grip_frames": 8,
        "far_frames": 1,
    }
    assert card.records["step_frames"].mb == pytest.approx(0.0, abs=0.1)
    assert card.problems == ["관절 기록(bus/bus.mcap)이 없거나 요약이 없다"]


def test_steps_carry_what_was_sent_what_was_read_and_who_chose(tmp_path: Path) -> None:
    _, episodes = ig.ingest(game(tmp_path), values=False)
    got = by_id(episodes)
    tap, push, grip = got["01-tap"], got["03-push"], got["pull-07+0-1"]
    s = push.steps[2]
    assert (s.did.action, s.did.sent_mm, s.did.step_mm, s.did.went_mm) == ("push", 2.0, 4.0, 2.4)
    assert s.read["flex_mm"] == 0.03 and s.read["load_percent"] is None
    assert s.faces == {"8/+0": 0.1, "9/+1": -0.2}
    assert [(x.chose.by, x.chose.pick) for x in push.steps if x.chose] == [
        ("q", 0),
        ("q", 1),
        ("q", 0),
        ("q", 2),
    ]
    assert {x.chose.model for x in push.steps if x.chose} == {"v7"}
    # 톡의 걸음 수는 정해진 차례다: 값 망이 고른 것으로 세지 않는다
    assert [x.chose.by for x in tap.steps if x.chose] == ["program"] * 3
    assert [x.did.action for x in grip.steps] == ["grip", "pull", "pull", "back", "lower", "pull"]
    assert grip.steps[0].did.width_mm == 16.5 and grip.steps[0].read["inside_mm"] == 34.0
    assert grip.steps[2].chose is not None and grip.steps[2].chose.verdict == "all"
    assert grip.steps[2].read["upper_mm"] == 4.8 and grip.steps[2].did.step_mm == 4.0
    assert grip.steps[4].did.low_mm == 0.5 and grip.steps[4].read["low_step_mm"] == 0.5
    assert grip.measured["end"] == {"at": 44.0, "tries": 1, "rise": 0.5, "low": 0.5, "t": 60.0}
    place = got["place-07+0-1"].steps[0]
    assert place.read == {"along_mm": 1.0, "side_mm": -0.5, "room_mm": 3.0}
    assert place.extra["to"] == [14, 0, 1]


def test_frames_are_tied_to_the_steps_by_their_tags(tmp_path: Path) -> None:
    card, episodes = ig.ingest(game(tmp_path), values=False)
    got = by_id(episodes)
    tap = got["01-tap"]
    assert [len(s.frames) for s in tap.steps] == [1, 1, 2]
    assert tap.steps[2].at_ms == round((13.6 + GAP) * 1000)  # 마지막 장을 찍은 때
    assert [f.tag.split("/")[-1] for f in tap.frames] == ["zero", "03-end"]
    assert [f.tag for f in got["03-push"].frames] == ["tool/03-07+0-1/zero"]
    grip = got["pull-07+0-1"]
    # 같은 꼬리표(당김03)가 도로 넣은 뒤에 또 나온다: 앞 걸음의 장 뒤에 찍은 것을 가져간다
    assert [[round(f.captured_s - GAP, 1) for f in s.frames] for s in grip.steps] == [
        [],
        [41.5],
        [43.5],
        [45.5],
        [47.5],
        [49.5],
    ]
    assert sorted(f.tag.split("-")[-1] for f in grip.frames) == ["20ms", "뒤", "앞1"]
    assert [f.tag[-1] for f in got["place-07+0-1"].frames] == ["앞", "뒤"]
    assert got["02-tap"].frames == []
    assert card.clock_gap_s == pytest.approx(GAP - 0.5)


def test_belief_is_the_tower_put_in_the_scene_last_before_the_attempt(tmp_path: Path) -> None:
    _, episodes = ig.ingest(game(tmp_path), values=False)
    got = by_id(episodes)
    first, later = got["03-push"].belief, got["pull-07+0-1"].belief
    assert first is not None and later is not None
    assert first.boxes == {
        "7/+0": [100.0, 0.0, 9.0, 0.0, 0.0, 0.0, 1.0],
        "9/-1": [101.0, 0.0, 9.0, 0.0, 0.0, 0.0, 1.0],
    }
    assert first.age_s == pytest.approx(24.5)
    assert later.boxes["7/+0"][0] == 130.0  # 밀고 나서 다시 넣은 탑
    blocked = got["02-tap"].belief  # 걸음이 없는 시도는 앞 시도의 바로 뒤로 본다
    assert blocked is not None and blocked.at_ms == first.at_ms


class Net:
    """정해 둔 값을 차례로 내는 가짜 값 망."""

    doubt = 0.0
    ends = False

    def __init__(self, best: list[int]) -> None:
        self.best = list(best)

    def values(self, x: Any) -> Any:
        q = np.full((2, 9), -1.0)
        q[:, 3] = -0.2
        q[:, self.best.pop(0)] = 0.5
        return q


def test_values_of_every_gesture_are_computed_again_and_checked_against_the_run(
    tmp_path: Path,
) -> None:
    g = game(tmp_path)
    card, episodes = ig.ingest(g, policy=Net([0, 0, 0, 0, 1, 0, 2]))
    push = by_id(episodes)["03-push"]
    assert push.steps[1].chose is not None
    assert push.steps[1].chose.values == [-1.0, 0.5, -1.0, -0.2, -1.0, -1.0, -1.0, -1.0, -1.0]
    assert push.steps[3].chose is not None and push.steps[3].chose.mask is not None
    assert push.steps[3].chose.mask >> 2 & 1  # 블록이 20 mm 나온 걸음에서는 물기를 고를 수 있었다
    assert card.checks == {"picks": 4, "picks_same": 4, "taps": 1, "taps_same": 1}
    assert not [p for p in card.problems if "다시 셈한 값" in p]
    # 다른 모델로 셈하면 판의 기록과 달라진다: 알린다
    card, _ = ig.ingest(g, policy=Net([0, 0, 4, 0, 0, 0, 2]))
    assert card.checks == {"picks": 4, "picks_same": 3, "taps": 1, "taps_same": 0}
    assert [p for p in card.problems if "다시 셈한 값" in p]


def test_run_that_names_a_net_without_its_copy_says_the_values_are_missing(tmp_path: Path) -> None:
    card, episodes = ig.ingest(game(tmp_path))
    assert card.models == [ep.Model(role="push", name="v7", path=r"D:\models\v7\q.npz")]
    assert [p for p in card.problems if "사본이 판 폴더에 없어" in p]
    assert all(s.chose is None or s.chose.values is None for e in episodes for s in e.steps)


def test_columns_the_document_does_not_know_are_kept_and_reported(tmp_path: Path) -> None:
    steps = [{**STEPS[0], "wobble_mm": 0.3, "note": "새 글"}, *STEPS[1:]]
    pulls = [
        PULLS[0],
        {
            **PULLS[1],
            "mode": "practice",
            "trial": 2,
            "part": "out",
            "hand": {"high": 0.5},
            "tag": "연습02-out",
        },
        PULLS[-1],
    ]
    shots = [*SHOTS[:15], (41.5, "tool/grip/07+0-연습02-out")]
    card, episodes = ig.ingest(game(tmp_path, steps=steps, pulls=pulls, shots=shots), values=False)
    got = by_id(episodes)
    assert got["01-tap"].steps[0].read["wobble_mm"] == 0.3
    assert got["01-tap"].steps[0].extra == {"note": "새 글"}
    assert "문서에 없는 칸: wobble_mm (1줄)" in card.problems
    practice = got["pull-07+0-1"]
    assert practice.steps[1].extra == {
        "mode": "practice",
        "trial": 2,
        "part": "out",
        "hand": {"high": 0.5},
        "tag": "연습02-out",
    }
    assert [f.tag for f in practice.steps[1].frames] == [
        "tool/grip/07+0-연습02-out"
    ]  # 줄이 말한 꼬리표의 장
    assert practice.measured["practised"] == 2


def test_pulls_of_a_run_without_numbers_are_read_from_its_notes(tmp_path: Path) -> None:
    notes = [
        "[  40.0 s] 7층 +0: 오므리며 블록이 0.5 mm 떴다",
        "[  42.0 s] 7층 +0: 3 mm 당김 (이번 3.1): 위층 0.2, 아래층 안 읽힘, 가장 많이 0.3 mm, 뜬 양 0.6",
        "[  44.0 s] 7층 +0: 뺐다",
    ]
    card, episodes = ig.ingest(game(tmp_path, pulls=[], notes=notes), values=False)
    grip = by_id(episodes)["pull-07+0-1"]
    assert [s.did.action for s in grip.steps] == ["grip", "pull"]
    assert grip.steps[1].read["upper_mm"] == 0.2 and grip.steps[1].read["lower_mm"] is None
    assert (grip.end, grip.measured["from"]) == ("out", "notes")
    assert card.records["pull_steps"].where == "tool/summary.json"


def test_run_that_ended_before_its_summary_keeps_its_steps(tmp_path: Path) -> None:
    card, episodes = ig.ingest(game(tmp_path, summary=False), values=False)
    assert [(e.kind, e.n, len(e.steps)) for e in episodes if e.kind != "pull"] == [
        ("tap", 1, 3),
        ("push", 3, 4),
    ]
    assert [p for p in card.problems if "요약 파일" in p]


def test_attempt_whose_steps_tell_another_block_is_reported(tmp_path: Path) -> None:
    attempts = [{**ATTEMPTS[0], "layer": 8}, *ATTEMPTS[1:]]
    card, _ = ig.ingest(game(tmp_path, attempts=attempts), values=False)
    assert [p for p in card.problems if p.startswith("시도 1 (08+0)")]


def test_tower_of_a_run_carried_on_is_the_run_that_built_it(tmp_path: Path) -> None:
    built = game(tmp_path, "2026-12-27_22-00-00_real-push-tower")
    game(tmp_path, "2026-12-27_23-00-00_real-push-tower", mark="go")
    last = game(tmp_path, "2026-12-28_20-00-00_real-push-tower", mark="go")
    assert ig.tower_of(last) == built.name
    alone = game(tmp_path / "other", "2026-12-23_20-48-22_real-push-tower", mark="go")
    assert ig.tower_of(alone) == alone.name  # 앞이 없다: 제 이름
    unmarked = game(tmp_path / "old", "2026-12-22_22-20-56_real-push-tower", mark="")
    card, _ = ig.ingest(unmarked, values=False)
    assert (card.fresh, card.tower) == (None, unmarked.name)


def test_written_runs_read_back_and_a_later_run_follows_the_push_of_an_earlier_one(
    tmp_path: Path,
) -> None:
    first = game(
        tmp_path / "games", "2026-12-27_22-00-00_real-push-tower", pulls=[], notes=NOTES[:1]
    )
    later = game(
        tmp_path / "games", "2026-12-28_20-00-00_real-push-tower", steps=[], attempts=[], mark="go"
    )
    out = tmp_path / "data"
    cards = ig.run([later, first], out, values=False)  # 날짜 차례로 옮긴다
    assert [c.run for c in cards] == [first.name, later.name]
    folders = ep.runs_in(out)
    assert [f.name for f in folders] == [first.name, later.name]
    marks = [ep.fingerprint(f) for f in folders]
    ig.run([first, later], out, values=False)
    assert [ep.fingerprint(f) for f in folders] == marks  # 같은 판 폴더를 같은 코드로 옮기면 같다
    card = ep.read_card(folders[1])
    assert card.tower == first.name
    pulled = next(e for e in ep.read_episodes(folders[1]) if e.kind == "pull")
    assert pulled.follows == f"{first.name}#03-push"  # 앞 판에서 밀어 둔 블록을 이어 뺐다
    assert sum(len(e.steps) for e in ep.read_episodes(folders[0])) == ep.read_card(folders[0]).steps


def test_joint_and_video_records_are_counted_from_the_bus_files(tmp_path: Path) -> None:
    from mcap.writer import Writer

    g = game(tmp_path)
    (g / "bus").mkdir()
    for name, topic, n in (
        ("bus.mcap", "robot/horibot/state", 5),
        ("video.mcap", "camera/wrist/video", 3),
    ):
        with (g / "bus" / name).open("wb") as f:
            w = Writer(f)
            w.start()
            sid = w.register_schema(name="x", encoding="jsonschema", data=b"{}")
            cid = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
            for i in range(n):
                # 관절 기록의 앞 두 줄은 팔이 목표를 받기 전이다 (읽은 각만 있다)
                arm = {"q_deg": [0.0] * 6, "target_deg": [1.0] * 6 if i >= 2 else None}
                data = json.dumps({"t": i * 1000, "body": {"controller": arm}}).encode()
                w.add_message(channel_id=cid, log_time=i * 10**9, data=data, publish_time=i * 10**9)
            w.finish()
    card, _ = ig.ingest(g, values=False)
    assert (card.records["joints"].count, card.records["joints"].seconds) == (5, 4.0)
    # 팔 모형이 배울 수 있는 것은 목표 각과 읽은 각이 함께 있는 줄뿐이다
    assert card.records["joints"].usable == 3
    assert (card.records["video"].count, card.records["video"].usable) == (3, None)
    assert card.problems == []


def test_empty_step_file_and_words_inside_other_words_do_not_trip_the_note_reader(
    tmp_path: Path,
) -> None:
    g = game(
        tmp_path,
        steps=[],
        pulls=[],
        attempts=[],
        shots=SHOTS[:1],
        notes=["[  11.9 s] 팔이 섰다: 서보 목표는 앞당김으로 11.7° 앞이다"],
    )
    assert rn.pushes_of(g) == []
    assert rn.read_game(g)["unread"] == []
    card, episodes = ig.ingest(g, values=False)
    assert episodes == [] and card.problems == []


def found(tilt: float, yaw: float, rms: float, slot: float) -> dict[str, Any]:
    """통 위에서 찾은 도구 (갈래 007 `tool_stand.Seen.told`의 꼴)."""
    return {
        "head_mm": [159.6, -180.4, 164.6],
        "tilt_deg": tilt,
        "yaw_deg": yaw,
        "top": 716,
        "size_mm": [28.7, 25.8],
        "fill": 0.5,
        "ledges": [390, 481],
        "rms_mm": rms,
        "slot": slot,
    }


STAND: list[dict[str, Any]] = [
    {
        "what": "look",
        "tag": "001-far0-10ms",
        "points": 13974,
        "seen": found(6.4, 111.5, 1.23, 0.85),
    },
    {"what": "stood", "at": "near0", "sag_mm": [0.34, -0.1, 1.13]},
    {"what": "look", "tag": "002-near0-10ms", "points": 17441, "seen": None},
    {
        "what": "look",
        "tag": "003-near0-20ms",
        "points": 16118,
        "seen": found(4.3, 116.8, 0.69, 1.0),
    },
    {"what": "insert", "deep_mm": 6.3, "tripped": True, "load": 20.0},
    {"what": "grip", "holding": True, "width_mm": 16.1},
    {"what": "pick", "ok": True, "held_at": [[1.0, 0.0, 0.0, 0.1]], "joints": [-71.4, 34.5, 76.5]},
    {"what": "stood", "at": "put", "sag_mm": [-0.05, 0.17, 0.72]},
    {"what": "put", "short_mm": 0.2, "tripped": False, "load": None, "moved": [0.0, 0.0]},
    {"what": "put", "ok": True},
    {"what": "look", "tag": "004-put-10ms", "points": 15000, "seen": found(5.1, 116.4, 0.84, 1.0)},
    {"what": "walk", "mm": [0.4, -0.2], "drag": [0.4, -0.2], "shift": [-0.4, 0.2]},
    {"what": "look", "tag": "005-far0-10ms", "points": 9000, "seen": None},
    {"what": "pick", "ok": False, "why": "RuntimeError 도구가 안 보인다"},
]
"""통 위의 도구를 집고 둔 줄 (갈래 007 `tool/stand.jsonl`): 한 번 집고, 도로 두고, 다시 집으려다 못 찾았다. 줄에는 때가 없다"""
STAND_SHOTS = [
    (1.0, "tool/stand/001-far0-10ms"),
    (1.2, "tool/stand/001-far0-10ms"),
    (2.0, "tool/stand/002-near0-10ms"),
    (2.5, "tool/stand/003-near0-20ms"),
    (6.0, "tool/stand/004-put-10ms"),
    (8.0, "tool/stand/005-far0-10ms"),
]


def test_tool_taken_from_the_stand_and_put_back_become_attempts_of_their_own(
    tmp_path: Path,
) -> None:
    g = game(tmp_path, shots=[*SHOTS, *STAND_SHOTS])
    (g / "tool" / "stand.jsonl").write_text(jsonl(STAND), encoding="utf-8")

    card, episodes = ig.ingest(g, values=False)
    got = by_id(episodes)

    take, stow, lost = got["take-1"], got["stow-1"], got["take-2"]
    assert (take.kind, take.end, stow.kind, stow.end) == ("take", "picked", "stow", "stowed")
    assert (lost.kind, lost.end, lost.how) == ("take", "failed", "RuntimeError 도구가 안 보인다")
    # 줄마다 걸음 하나: 본 것, 선 자리의 처짐, 홈에 넣기, 물기
    assert [s.did.action for s in take.steps] == ["look", "other", "look", "look", "insert", "grip"]
    assert [len(s.frames) for s in take.steps] == [2, 0, 1, 1, 0, 0]
    first, blind, pushed_in, gripped = (take.steps[k] for k in (0, 2, 4, 5))
    assert (first.read["found"], first.read["tool_tilt_deg"], first.read["slot"]) == (
        1.0,
        6.4,
        0.85,
    )
    assert (blind.read["found"], blind.read["points"]) == (0.0, 17441.0)
    assert (pushed_in.read["deep_mm"], pushed_in.tripped, pushed_in.read["load_percent"]) == (
        6.3,
        True,
        20.0,
    )
    assert (gripped.did.width_mm, gripped.extra["holding"]) == (16.1, True)
    assert take.steps[1].extra == {"what": "stood", "at": "near0", "sag_mm": [0.34, -0.1, 1.13]}
    assert take.measured["joints"] == [-71.4, 34.5, 76.5]
    # 두기: 둔 뒤에 다시 본 장과 옮겨 앉은 양까지가 그 시도다
    assert [s.did.action for s in stow.steps] == ["other", "release", "look"]
    assert stow.steps[1].read["short_mm"] == 0.2 and stow.steps[1].tripped is False
    assert (stow.measured["walk_mm"], stow.measured["shift_mm"]) == ([0.4, -0.2], [-0.4, 0.2])
    # 줄에 때가 없어, 장을 찍은 때로 판의 차례에 끼운다 (첫 톡보다 앞이다)
    assert [e.id.split("#")[1] for e in episodes][:4] == ["take-1", "stow-1", "take-2", "01-tap"]
    assert take.steps[0].at_ms == round((1.2 + GAP) * 1000)
    # 탑과는 상관없는 시도다: 블록도 믿던 탑도 붙이지 않는다
    assert (take.layer, take.index, take.belief) == (0, 0, None)
    assert card.records["tool_steps"].count == 10 and card.records["tool_steps"].unit == "걸음"
    assert card.records["tool_frames"].count == 6
    # 통 기록의 줄은 문제를 더하지 않는다 (남는 것은 이 가짜 판에 관절 기록 파일이 없다는 줄뿐이다)
    assert card.problems == ["관절 기록(bus/bus.mcap)이 없거나 요약이 없다"]


def test_stand_lines_the_document_does_not_know_are_kept_and_reported(tmp_path: Path) -> None:
    g = game(tmp_path)
    rows = [*STAND[:6], {"what": "nudge", "mm": 1.5}, STAND[6]]
    (g / "tool" / "stand.jsonl").write_text(jsonl(rows), encoding="utf-8")

    card, episodes = ig.ingest(g, values=False)

    take = by_id(episodes)["take-1"]
    assert take.steps[-1].did.action == "other" and take.steps[-1].extra == {
        "what": "nudge",
        "mm": 1.5,
    }
    assert any("nudge" in p for p in card.problems)
