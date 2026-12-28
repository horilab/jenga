"""실물 판 폴더의 밀기를 SmolVLA 학습 데이터로 옮기는 길의 시험 (`vla_data.game_pushes`, `game_episodes`, `teach`,
`real_judge.told`).

실물 판 하나가 끝나면 그 판의 걸음 그림이 값 망의 답과 함께 SmolVLA의 다음 학습에 들어가야 한다: 값 망만 다시 배우고 그림을 보는
쪽을 그대로 두면 배우고 → 실물에서 해 보고 → 다시 배우는 순환이 반쪽이다. 판의 밀기는 한 번만 모으고(판 폴더는 PC에서 지운다),
답은 값 망이 다시 배울 때마다 모은 밀기 모두에 새로 붙인다."""

import csv
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import real_judge as rj  # noqa: E402
import vla_data as vd  # noqa: E402

NAME = "2026-12-25_10-30-00_real-a"


DEEPER = ((100, 200), (500, 700), 6.0)
"""`game(depth=True)`의 깊이 장에서, 둘째 걸음부터 뒤로 물러나 있는 곳: 화소의 줄 구간과 칸 구간, 물러난 양 [mm]"""


def game(
    folder: Path, pushes: list[dict[str, Any]], clock: bool = True, depth: bool = False
) -> Path:
    """판 프로그램이 남기는 꼴의 가짜 판 폴더: 걸음 기록(tool/steps.jsonl)과 손목 카메라 장(camera/wrist/frames.csv와 그림).

    밀기마다 n(판 프로그램이 센 시도 번호: 장 꼬리표에만 있다), layer, index, verdict, sent(걸음마다 보낸 깊이)를 준다.
    faces를 주면 걸음마다 눈이 블록마다 읽은 간 양("층/칸" → mm)을 걸음 줄에 적는다.
    걸음마다 장을 둘 찍는다: 그림의 밝기는 앞 장이 100 + 걸음 번호, 뒤 장(움직임을 정하기 바로 앞)이 시도 번호 × 10 + 걸음 번호다.
    걸음 줄의 시각(t)은 판 프로그램의 시계라 장의 찍은 시각과 늘 같은 만큼(여기서는 990초) 다르다. 시도 사이는 30초다.
    shots=False인 밀기는 장이 없고, rows=False인 밀기는 걸음 줄이 없다 (장만 남은 시도). clock=False면 걸음 줄에 시각이 없다.
    depth=True면 장마다 깊이와 왼쪽 눈의 그림(1280 x 720, 세로 줄 무늬)도 남긴다: 카메라 앞 200 mm의 면이고, 둘째 걸음부터
    `DEEPER`의 자리가 뒤로 물러나 있다."""
    (folder / "tool").mkdir(parents=True)
    wrist = folder / "camera/wrist"
    wrist.mkdir(parents=True)
    if depth:
        lens = {"fx": 643.0, "fy": 643.0, "cx": 635.8, "cy": 358.8}
        (wrist / "meta.json").write_text(
            json.dumps({"intrinsics": {"depth": lens}, "depth_scale": 1e-4}), encoding="utf-8"
        )
    rows, frames, t = [], [], 1000.0
    for p in pushes:
        t += 30.0
        for k, sent in enumerate(p["sent"], start=1):
            last = k == len(p["sent"])
            row = {
                "t": round(t + 0.4 - 990.0, 3),
                "layer": p["layer"],
                "index": p["index"],
                "k": k,
                "sent_mm": sent,
                "at_mm": sent - 0.5,
                "flex_mm": 0.1,
                "block_mm": max(sent, 0.0),
                "above_mm": 0.0,
                "beside_mm": None,
                "base_mm": 0.02,
                "below_mm": 0.0,
                "verdict": p["verdict"] if last else "go",
            }
            if "picks" in p:
                row["pick"] = p["picks"][k - 1]
            if "faces" in p:
                row["faces"] = p["faces"][k - 1]
            if not clock:
                del row["t"]
            if p.get("rows", True):
                rows.append(row)
            for shade in (100 + k, p["n"] * 10 + k):
                t += 0.2
                if not p.get("shots", True):
                    continue
                name = f"{int(t * 1000)}_color.png"
                Image.fromarray(np.full((36, 64, 3), shade, np.uint8)).save(wrist / name)
                frame = {
                    "captured": t,
                    "color": name,
                    "exposure_us": 45848,
                    "tag": f"tool/{p['n']:02d}-{p['layer']:02d}{p['index']:+d}/{k:02d}",
                }
                if depth:
                    (r0, r1), (c0, c1), back = DEEPER
                    mm = np.full((720, 1280), 200.0)
                    if k > 1:
                        mm[r0:r1, c0:c1] += back
                    frame["depth"] = name.replace("color", "depth")
                    frame["infrared"] = name.replace("color", "infrared")
                    Image.fromarray((mm * 10).astype(np.uint16)).save(wrist / frame["depth"])
                    eye = np.full((720, 1280, 3), 150, np.uint8)
                    eye[:, ::6] = 130  # 세로 줄: 가로 무늬가 있어야 깊이를 믿는다 (`vla_data.sure`)
                    Image.fromarray(eye).save(wrist / frame["infrared"])
                frames.append(frame)
    (folder / "tool/steps.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    with (wrist / "frames.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["captured", "color", "exposure_us", "tag", "depth", "infrared"])
        w.writeheader()
        w.writerows(frames)
    return folder


def shade(e: vd.Episode, t: int) -> int:
    return int(e.image(t)[0, 0, 0])


def test_steps_join_their_frames_by_tag(tmp_path: Path) -> None:
    """걸음 없이 끝난 시도(2번)도 번호를 쓴다: 걸음 기록의 둘째 밀기는 시도 3번의 장과 이어진다."""
    folder = game(
        tmp_path / NAME,
        [
            {"n": 1, "layer": 12, "index": 0, "verdict": "out", "sent": [-3.0, -2.0, 2.0]},
            {"n": 3, "layer": 8, "index": 1, "verdict": "dragged", "sent": [-3.0, -2.0]},
        ],
    )
    pushes, lost = vd.game_pushes(folder)
    assert lost == []
    assert [(p["n"], p["layer"], p["index"], p["verdict"]) for p in pushes] == [
        (1, 12, 0, "out"),
        (3, 8, 1, "dragged"),
    ]
    assert [len(p["shots"]) for p in pushes] == [3, 2]
    assert all(len(shots) == 2 for p in pushes for shots in p["shots"])


@pytest.mark.parametrize("clock", [True, False])
def test_a_tap_and_a_push_of_the_same_block(tmp_path: Path, clock: bool) -> None:
    """같은 블록을 톡으로 쳐 본 뒤에 민다: 톡은 앞 번호의 장, 밀기는 뒤 번호의 장과 이어진다. 밀기가 톡보다 걸음이 적어도
    (둘째 걸음에서 그만둠) 톡의 장으로 이어지면 안 된다. 걸음 줄에 시각이 없던 때의 기록(clock=False)은 번호의 차례로만 잇는다."""
    folder = game(
        tmp_path / NAME,
        [
            {"n": 1, "layer": 9, "index": 0, "verdict": "tapped", "sent": [-3.0, -2.0, -1.0]},
            {"n": 2, "layer": 7, "index": 0, "verdict": "tapped", "sent": [-3.0, -2.0, -1.0]},
            {"n": 4, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]},
        ],
        clock,
    )
    pushes, _ = vd.game_pushes(folder)
    assert [p["n"] for p in pushes] == [1, 2, 4]
    done = vd.game_episodes(tmp_path / "set", [folder])
    assert (done["pushes"], done["steps"], done["chosen"], done["left"]) == (3, 6, 1, [])
    tap, _, e = vd.read_dataset(tmp_path / "set")
    assert e.folder.name == "1225-1030-04-09+0"
    # 걸음마다 뒤 장(움직임을 정하기 바로 앞)을 쓴다: 밝기는 시도 번호 × 10 + 걸음 번호
    assert [shade(e, t) for t in range(2)] == [41, 42]
    # 톡은 정해진 차례에 그친 것이라 마지막 걸음에 움직임이 없다: 앞의 두 걸음만, 그만 없이 적는다
    assert tap.folder.name == "1225-1030-01-09+0" and tap.meta["end"] == "tapped"
    np.testing.assert_allclose(tap.action, [(1, 0), (1, 0)])
    assert [shade(tap, t) for t in range(2)] == [11, 12] and tap.meta["sent_mm"] == [-3.0, -2.0]


def test_frames_are_matched_to_steps_by_their_clock_too(tmp_path: Path) -> None:
    """장만 남고 걸음 줄이 없는 시도(2번)가 있어도, 같은 블록의 뒤 밀기(3번)는 제 장과 이어진다: 찍은 시각이 걸음 줄의 시각과 맞는
    번호를 고른다 (번호의 차례로만 이으면 2번의 장과 이어진다)."""
    push = {"layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]}
    other = {"n": 1, "layer": 12, "index": 0, "verdict": "out", "sent": [-3.0, -2.0, -1.0]}
    folder = game(tmp_path / NAME, [other, {"n": 2, **push, "rows": False}, {"n": 3, **push}])
    pushes, lost = vd.game_pushes(folder)
    assert [p["n"] for p in pushes] == [1, 3] and lost == []
    vd.game_episodes(tmp_path / "set", [folder])
    e = vd.read_dataset(tmp_path / "set")[1]
    assert e.folder.name == "1225-1030-03-09+0" and [shade(e, t) for t in range(2)] == [31, 32]
    # 제 장이 없으면(3번의 장을 지움) 다른 시도의 장으로 잇지 않고 뺀다
    table = folder / "camera/wrist/frames.csv"
    kept = [s for s in table.read_text(encoding="utf-8").splitlines() if "tool/03-" not in s]
    table.write_text("\n".join(kept) + "\n", encoding="utf-8")
    pushes, lost = vd.game_pushes(folder)
    assert [p["n"] for p in pushes] == [1] and len(lost) == 1 and "장을 못 찾았다" in lost[0]


def test_a_step_whose_clock_slips_a_little_still_finds_its_frames(tmp_path: Path) -> None:
    """장을 늦게 받은 걸음 하나 때문에 밀기를 통째로 버리지 않는다 (12-27 밤 판의 10층 밀기 39걸음이 한 걸음의 2.13초로 빠졌다).
    시도 사이는 30초가 넘으므로, 그보다 한참 작은 차는 같은 시도의 것이다. 시도만큼 벌어지면 제 장이 아니다."""
    push = {"n": 1, "layer": 10, "index": 0, "verdict": "out", "sent": [-3.0, -2.0, -1.0, 0.0]}
    for slip, found in ((3.0, 1), (40.0, 0)):
        folder = game(tmp_path / f"slip{slip:.0f}" / NAME, [push])
        file = folder / "tool/steps.jsonl"
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        rows[2]["t"] += slip
        file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        pushes, lost = vd.game_pushes(folder)
        assert (len(pushes), len(lost)) == (found, 1 - found)


def test_what_was_done_is_the_answer(tmp_path: Path) -> None:
    folder = game(
        tmp_path / NAME,
        [
            {
                "n": 1,
                "layer": 12,
                "index": -1,
                "verdict": "out",
                "sent": [-3.0, -2.0, 2.0, 6.0],
                "picks": [0, 1, 1, 2],
            }
        ],
    )
    done = vd.game_episodes(tmp_path / "set", [folder])
    assert (done["pushes"], done["left"]) == (1, [])
    (e,) = vd.read_dataset(tmp_path / "set")
    np.testing.assert_allclose(e.action, [(1, 0), (4, 0), (4, 0), (0, 1)])
    assert e.state.shape == (4, len(vd.STATE))
    np.testing.assert_allclose(e.state[2, :3], [1.5, 0.1, 2.0])  # at, flex, block
    assert np.isnan(e.state[0, vd.STATE.index("beside_mm")])
    np.testing.assert_allclose(e.state[:, -2:], [[12, -1]] * 4)
    assert e.meta["source"] == "real" and e.meta["end"] == "out" and e.meta["who"] == "q"
    assert e.meta["game"] == NAME and e.meta["tag"] == "tool/01-12-1" and "labels" not in e.meta
    assert e.task == vd.task_of(12, -1)


def test_a_real_push_carries_the_reading_of_the_layers_that_can_be_believed(tmp_path: Path) -> None:
    """실물 밀기에는 끝면이 보이는 층에서 믿을 만하게 읽힌 위층·아래층이 간 양을 같이 적는다 (`eye_layers`): 눈의 값은 긴 옆면만
    보이는 층에서 튄다. 본 것의 답(`seen_truly`)은 그 값이고 못 낸 걸음은 모르는 칸이다. 모델이 받는 상태는 눈의 값 그대로다."""
    faces = [
        # 9층(끝면)의 두 블록은 0.1과 0.3, 8층(긴 옆면)은 5.0으로 튄다. 아래의 끝면 층은 5층이다
        {"9/+0": 0.1, "9/+1": 0.3, "8/+1": 5.0, "5/+0": 0.0, "5/+1": 0.2},
        {"9/+0": 2.0, "9/+1": 2.4, "8/+1": 0.1, "5/+0": 0.1, "5/+1": 0.1},
        # 두 블록이 어긋났다: 어느 쪽이 맞는지 모른다. 아래층은 읽히지 않았다
        {"9/+0": 0.2, "9/+1": -22.5},
    ]
    push = {"n": 1, "layer": 7, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0, 2.0]}
    folder = game(tmp_path / NAME, [{**push, "faces": faces}])
    vd.game_episodes(tmp_path / "set", [folder])
    (e,) = vd.read_dataset(tmp_path / "set")
    assert e.meta["sure"] == {"above_mm": [0.2, 2.2, None], "below_mm": [0.1, 0.1, None]}
    col = vd.STATE.index
    seen = vd.seen_truly(e)
    np.testing.assert_allclose(seen[:, col("above_mm")], [0.2, 2.2, np.nan])
    np.testing.assert_allclose(seen[:, col("below_mm")], [0.1, 0.1, np.nan])
    np.testing.assert_allclose(seen[:, col("block_mm")], e.state[:, col("block_mm")])
    np.testing.assert_allclose(e.state[:, col("above_mm")], [0.0, 0.0, 0.0])
    # 교사의 답을 붙인 데이터셋에도 그대로 남는다
    vd.teach(tmp_path / "taught", [tmp_path / "set"], Teacher([rj.PUSH1] * 3), "v9")
    (taught,) = vd.read_dataset(tmp_path / "taught")
    assert taught.meta["sure"] == e.meta["sure"]


def test_a_real_push_whose_blocks_were_not_written_down_has_no_such_reading(tmp_path: Path) -> None:
    """걸음 줄에 블록마다의 읽기가 없던 때의 판: 위층·아래층의 답은 모르는 칸이다 (튀는 눈의 값을 답으로 쓰지 않는다)."""
    push = {"n": 1, "layer": 7, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]}
    vd.game_episodes(tmp_path / "set", [game(tmp_path / NAME, [push])])
    (e,) = vd.read_dataset(tmp_path / "set")
    assert e.meta["sure"] == {"above_mm": [None, None], "below_mm": [None, None]}
    assert np.isnan(vd.seen_truly(e)[:, vd.STATE.index("above_mm")]).all()


def test_a_real_push_gathered_before_this_keeps_the_eyes_reading(tmp_path: Path) -> None:
    """믿을 읽기를 적기 전에 모은 데이터셋(meta에 sure가 없다)은 본 것이 눈의 값 그대로다."""
    vd.write_episode(
        tmp_path / "set/old",
        {"wrist": [np.zeros((36, 64, 3), np.uint8)] * 2},
        [[0.0, 0.1, 0.0, 3.5, None, 0.0, 0.0, 7, 0]] * 2,
        [(1, 0), (0, 1)],
        vd.task_of(7, 0),
        {"source": "real", "end": "dragged"},
    )
    (e,) = vd.read_dataset(tmp_path / "set")
    np.testing.assert_allclose(vd.seen_truly(e)[:, vd.STATE.index("above_mm")], [3.5, 3.5])


def test_pushes_however_they_ended_are_gathered(tmp_path: Path) -> None:
    """위험이나 눈의 판정으로 끝난 밀기도 모은다 (마지막 걸음은 빼고, 그만 없이). 쓸 걸음이 하나뿐인 밀기와 장이 없는 밀기는 뺀다."""
    folder = game(
        tmp_path / NAME,
        [
            {"n": 1, "layer": 12, "index": 0, "verdict": "slid", "sent": [-3.0, -2.0, -1.0]},
            {"n": 2, "layer": 11, "index": 0, "verdict": "dragged", "sent": [-3.0]},
            {
                "n": 3,
                "layer": 10,
                "index": 0,
                "verdict": "out",
                "sent": [-3.0, -2.0],
                "shots": False,
            },
            {"n": 4, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]},
        ],
    )
    done = vd.game_episodes(tmp_path / "set", [folder])
    assert (done["pushes"], done["steps"], done["chosen"]) == (2, 4, 1)
    assert len(done["left"]) == 2
    slid, dragged = vd.read_dataset(tmp_path / "set")
    assert (slid.folder.name, dragged.folder.name) == ("1225-1030-01-12+0", "1225-1030-04-09+0")
    np.testing.assert_allclose(slid.action, [(1, 0), (1, 0)])
    np.testing.assert_allclose(dragged.action, [(1, 0), (0, 1)])
    assert slid.meta["end"] == "slid" and len(slid.meta["frames"]) == 2
    # 그만 없이 끝난 밀기에도 교사의 답이 걸음마다 붙는다 (그만일 수도 있다)
    done = vd.teach(
        tmp_path / "taught", [tmp_path / "set"], Teacher([rj.PUSH4, rj.LEAVE] * 2), "v9"
    )
    assert (done["pushes"], done["steps"], done["changed"]) == (2, 4, 3)
    np.testing.assert_allclose(vd.read_dataset(tmp_path / "taught")[0].action, [(4, 0), (0, 1)])
    # 걸음 기록이나 손목 카메라 장이 없는 판(리허설)과 이미 다른 데이터셋에 든 판은 건너뛴다
    bare = tmp_path / "2026-12-25_11-00-00_sim-b"
    (bare / "tool").mkdir(parents=True)
    (bare / "tool/steps.jsonl").write_text("", encoding="utf-8")
    more = vd.game_episodes(tmp_path / "set2", [bare, folder], skip={NAME})
    assert more["pushes"] == 0 and len(more["left"]) == 1


def test_a_new_game_is_added_to_what_was_gathered(tmp_path: Path) -> None:
    """판의 밀기는 한 번만 모은다: 이미 든 판은 건너뛰고 새 판만 같은 데이터셋에 더한다 (앞 판의 폴더가 지워져도 그 밀기는 남는다)."""
    push = {"layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]}
    first = game(tmp_path / NAME, [{"n": 1, **push}])
    second = game(tmp_path / "2026-12-25_11-40-00_real-b", [{"n": 2, **push}])
    raw = tmp_path / "raw"
    assert vd.games_in([raw]) == set()
    assert vd.game_episodes(raw, [first], vd.games_in([raw]))["pushes"] == 1
    again = vd.game_episodes(raw, [first, second], vd.games_in([raw]))
    assert (again["pushes"], again["left"]) == (1, [])
    assert [e.folder.name for e in vd.read_dataset(raw)] == [
        "1225-1030-01-09+0",
        "1225-1140-02-09+0",
    ]
    assert vd.games_in([raw, tmp_path / "none"]) == {first.name, second.name}


class Teacher:
    """정해 둔 손짓을 차례로 내는 가짜 교사. 받은 것(걸음마다의 읽기 수, 고를 수 있는 손짓)을 적어 둔다."""

    def __init__(self, picks: list[int]) -> None:
        self.picks, self.seen = list(picks), list[tuple[int, list[bool]]]()

    def pick(self, x: Any, mask: Any, rng: Any) -> int:
        self.seen.append((len(self.seen) + 1, [bool(m) for m in mask]))
        return self.picks[len(self.seen) - 1]


def test_teacher_answers_replace_what_was_done(tmp_path: Path) -> None:
    """모은 밀기에 교사의 답을 붙이면 걸음마다 교사가 그 자리에서 골랐을 손짓이 답이다: 실물은 계속 밀었어도 교사가 그만이라고
    하면 그만을 가르친다. 그림과 상태, 모은 쪽의 한 대로는 그대로다."""
    sent = [-3.0, -2.0, 2.0, 6.0, 10.0, 14.0, 18.0]
    folder = game(
        tmp_path / NAME,
        [
            {"n": 1, "layer": 8, "index": 0, "verdict": "dragged", "sent": sent},
            {"n": 2, "layer": 12, "index": 0, "verdict": "out", "sent": sent[:4]},
        ],
    )
    # 8층: 넷째 걸음부터 그만두기 (실물은 일곱째까지 밀었다). 12층: 끝까지 1 mm 밀기 (실물은 넷째에서 끝까지 밀렸다)
    teacher = Teacher(
        [rj.PUSH1, rj.PUSH4, rj.PUSH4, rj.LEAVE, rj.LEAVE, rj.GRIP, rj.LEAVE] + [0] * 4
    )
    raw = tmp_path / "raw"
    vd.game_episodes(raw, [folder])
    done = vd.teach(tmp_path / "set", [raw], teacher, "v9")
    assert (done["pushes"], done["steps"]) == (2, 11)
    low, high = vd.read_dataset(tmp_path / "set")
    np.testing.assert_allclose(low.action, [(1, 0), (4, 0), (4, 0), (0, 1), (0, 1), (0, 1), (0, 1)])
    # 끝까지 밀려 끝난 밀기의 마지막 걸음은 규칙이 끝낸 것이라 그만으로 둔다
    np.testing.assert_allclose(high.action, [(1, 0), (1, 0), (1, 0), (0, 1)])
    assert low.meta["labels"] == high.meta["labels"] == "v9"
    # 한 대로(1, 4, 4, 4, 4, 4, 그만 / 1, 4, 4, 그만)와 다른 걸음: 8층의 넷째 ~ 여섯째, 12층의 둘째와 셋째
    assert done["changed"] == 5
    # 물기는 블록이 16 mm 넘게 나온 걸음에서만 고를 수 있다 (`real_judge.mask_of`): 8층의 일곱째 걸음(18 mm)뿐이다
    assert [mask[rj.GRIP] for _, mask in teacher.seen[:7]] == [False] * 6 + [True]
    # 그림, 상태, 판의 꼬리표는 모은 것 그대로이고, 모은 쪽의 움직임은 한 대로 남는다
    was_low, was_high = vd.read_dataset(raw)
    np.testing.assert_array_equal(low.state, was_low.state)
    assert [shade(low, t) for t in range(7)] == [shade(was_low, t) for t in range(7)]
    assert (low.meta["game"], low.meta["end"], low.meta["who"]) == (NAME, "dragged", "rule")
    assert high.meta["tag"] == was_high.meta["tag"] and low.task == was_low.task
    np.testing.assert_allclose(was_low.action[:, 0], [1, 4, 4, 4, 4, 4, 0])
    assert "labels" not in was_low.meta
    # 값 망이 다시 배우면 모은 것에서 새로 붙인다. 이미 답이 붙은 데이터셋에서는 붙이지 않는다 (한 대로를 알 수 없다)
    other = vd.teach(tmp_path / "set2", [raw], Teacher([rj.LEAVE] * 11), "v10")
    assert other["changed"] == 6 + 3  # 마지막 걸음들만 한 대로(그만)와 같다
    with pytest.raises(ValueError, match="이미 답이 붙은"):
        vd.teach(tmp_path / "set3", [tmp_path / "set"], Teacher([rj.PUSH1] * 11), "v11")


class EndTeacher(Teacher):
    """위층을 끝면이 보이는 층만으로 읽게 배운 가짜 교사 (`senses.QPolicy.ends`): 걸음마다 받은 위층 칸(지금 값 [mm])도 적어 둔다."""

    ends = True

    def __init__(self, picks: list[int]) -> None:
        super().__init__(picks)
        self.above = list[float]()

    def pick(self, x: Any, mask: Any, rng: Any) -> int:
        self.above.append(float(np.asarray(x)[11]) * 5.0)
        return super().pick(x, mask, rng)


def test_a_teacher_with_end_eyes_reads_the_end_layers_from_the_dataset(tmp_path: Path) -> None:
    """끝면 층만 읽는 눈으로 배운 교사는, 데이터셋으로 옮긴 실물 밀기에서도 판 폴더의 걸음 기록에서와 같은 위층 읽기를 받는다
    (데이터셋에는 블록마다의 읽기 대신 거기서 낸 믿을 읽기가 적혀 있다: meta의 sure). 긴 옆면만 보이는 층이 튀어도 끝면이 보이는
    층의 서로 맞는 블록만 읽고, 읽을 것이 없는 걸음은 빈 칸(값 망에는 0)이다. 판의 눈으로 배운 교사는 전과 같이 걸음 줄의 위층
    값을 받는다."""
    sent = [-3.0, -2.0, 2.0, 6.0]
    faces = [
        {"10/+0": 7.4, "11/-1": 0.1, "11/+0": 0.3},
        {"10/+0": -5.0, "11/-1": 1.9, "11/+0": 2.1},
        {"10/+0": 6.0, "11/-1": 4.0, "11/+0": 9.0},  # 서로 안 맞는다: 못 읽은 걸음
        {"10/+0": 3.0, "11/-1": 4.0, "11/+0": 4.4},
    ]
    push = {"n": 1, "layer": 9, "index": 0, "verdict": "dragged", "sent": sent, "faces": faces}
    folder = game(tmp_path / NAME, [push])
    raw = tmp_path / "raw"
    vd.game_episodes(raw, [folder])
    (e,) = vd.read_dataset(raw)
    pushes, _ = vd.game_pushes(folder)
    from_game, from_set = EndTeacher([rj.PUSH1] * 4), EndTeacher([rj.PUSH1] * 4)
    rj.told(cast(Any, from_game), pushes[0]["steps"])
    rj.told(cast(Any, from_set), vd.rows_of(e))
    np.testing.assert_allclose(from_game.above, [0.2, 2.0, 0.0, 4.2], atol=1e-6)
    np.testing.assert_allclose(from_set.above, from_game.above, atol=1e-3)
    teacher = EndTeacher([rj.PUSH1] * 4)
    vd.teach(tmp_path / "set", [raw], teacher, "v9-ends")
    np.testing.assert_allclose(teacher.above, from_game.above, atol=1e-3)
    # 판의 눈으로 배운 교사가 받는 것은 그대로다 (가짜 판의 걸음 줄은 위층 0)
    plain = EndTeacher([rj.PUSH1] * 4)
    plain.ends = False  # type: ignore[misc]
    rj.told(cast(Any, plain), vd.rows_of(e))
    np.testing.assert_allclose(plain.above, [0.0] * 4)


def test_a_teacher_with_end_eyes_is_not_given_a_dataset_without_the_end_readings(
    tmp_path: Path,
) -> None:
    """믿을 읽기(meta의 sure)가 적히지 않은 옛 데이터셋에는 끝면 층 눈의 교사가 답을 붙이지 않는다: 위층을 못 본 채로 고른 답을
    조용히 가르치지 않는다."""
    push = {"n": 1, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0]}
    raw = tmp_path / "raw"
    vd.game_episodes(raw, [game(tmp_path / NAME, [push])])
    (e,) = vd.read_dataset(raw)
    path = e.folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["sure"]
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="믿을 읽기"):
        vd.teach(tmp_path / "set", [raw], EndTeacher([rj.PUSH1] * 2), "v9-ends")
    assert vd.teach(tmp_path / "set", [raw], Teacher([rj.PUSH1] * 2), "v9")["pushes"] == 1


def test_told_reads_the_steps_the_way_the_game_does() -> None:
    """`real_judge.told`가 값 망에 넣는 읽기는 판 중의 것(`learned_judge`: 걸음이 쌓일수록 한 줄씩 는다)과 같은 꼴이다."""

    class Seen:
        def __init__(self) -> None:
            self.shapes = list[tuple[int, ...]]()

        def pick(self, x: Any, mask: Any, rng: Any) -> int:
            self.shapes.append(np.asarray(x).shape)
            return rj.PUSH1

    rows = [
        {"layer": 9, "index": 0, "k": k, "sent_mm": s, "at_mm": s, "flex_mm": 0.0, "block_mm": None}
        for k, s in enumerate([-3.0, -2.0, -1.0], start=1)
    ]
    seen = Seen()
    assert rj.told(cast(Any, seen), rows) == [rj.PUSH1] * 3
    assert len(set(seen.shapes)) == 1 and len(seen.shapes) == 3


OLD = vd.JENGA / "build/008/vla-a/dataset"
REAL = [
    vd.GAMES / g
    for g in ("2026-12-23_20-48-22_real-push-tower", "2026-12-23_21-13-38_real-push-tower")
]


@pytest.mark.skipif(
    not (OLD / "dataset.json").exists() or not all((g / "camera/wrist").is_dir() for g in REAL),
    reason="12-23 실물 판의 기록과 그것으로 만든 첫 데이터셋이 이 PC에 있을 때만 돈다",
)
def test_real_games_give_the_first_dataset_again(tmp_path: Path) -> None:
    """12-23 실물 판 둘을 판 폴더에서 바로 쓰면, 손으로 뽑은 목록(real_drive.json)으로 만든 첫 데이터셋과 걸음·움직임·그림이 같다.
    (깊이를 입힌 그림은 여기서 만들지 않는다: 117걸음에 30초 넘게 걸리고, 만드는 길은 아래 가짜 판의 시험이 본다.)"""
    done = vd.game_episodes(tmp_path / "set", REAL, tint=False)
    assert (done["pushes"], done["steps"], done["left"]) == (6, 117, [])
    old = {(e.meta["game"], e.meta["tag"]): e for e in vd.read_dataset(OLD)}
    for e in vd.read_dataset(tmp_path / "set"):
        o = old[e.meta["game"], e.meta["tag"]]
        np.testing.assert_array_equal(e.state, o.state)
        np.testing.assert_array_equal(e.action, o.action)
        assert e.meta["frames"] == o.meta["frames"] and e.task == o.task
        for t in (0, len(e) - 1):
            np.testing.assert_array_equal(e.image(t), o.image(t))


def test_the_depth_picture_is_gathered_with_the_pushes_of_a_game(tmp_path: Path) -> None:
    """판 폴더는 PC에서 지우므로, 깊이를 입힌 그림(tint)은 판의 밀기를 모을 때 같이 만든다. 장에 깊이와 왼쪽 눈의 그림이 있으면
    걸음마다 한 장씩 쓰고, 없는 판(옛 기록)은 컬러 그림만 쓴다. 밀기의 첫 걸음과 견줘 뒤로 물러난 곳이 빨갛다."""
    push = {"n": 1, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0, -1.0]}
    seen = game(tmp_path / NAME, [push], depth=True)
    blind = game(tmp_path / "2026-12-25_11-00-00_real-b", [push])
    done = vd.game_episodes(tmp_path / "set", [seen, blind])
    assert (done["pushes"], done["steps"], done["left"]) == (2, 6, [])
    with_depth, without = vd.read_dataset(tmp_path / "set")
    assert with_depth.meta["views"] == ["wrist", vd.TINT] and without.meta["views"] == ["wrist"]

    def red(t: int) -> float:
        # `DEEPER`의 자리가 그림(가로 280 ~ 1000을 512 x 512로)에서 차지하는 곳의 안쪽
        spot = with_depth.image(t, vd.TINT)[85:130, 170:285].reshape(-1, 3).mean(axis=0)
        return float(spot[0]) - float(spot[2])

    assert with_depth.image(0, vd.TINT).shape == (vd.TINT_SIZE[1], vd.TINT_SIZE[0], 3)
    assert abs(red(0)) < 3 and red(1) > 50 and red(2) > 50

    plain = vd.game_episodes(tmp_path / "plain", [seen], tint=False)
    assert plain["pushes"] == 1
    assert vd.read_dataset(tmp_path / "plain")[0].meta["views"] == ["wrist"]


def test_the_depth_picture_starts_from_the_second_step_when_the_first_shows_no_face(
    tmp_path: Path,
) -> None:
    """첫 걸음의 장에서 탑의 옆면을 못 찾으면 둘째 걸음의 장을 기준으로 그린다: 그 밀기의 그림을 통째로 버리지 않는다 (12-27 낮
    판의 8층 밀기 30걸음). 둘째에서도 못 찾으면 그리지 않는다: 그 뒤는 이미 많이 밀린 자리라 기준이 못 된다."""
    push = {"n": 1, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0, -1.0]}
    for blind, views in ((1, ["wrist", vd.TINT]), (2, ["wrist"])):
        folder = game(tmp_path / f"blind{blind}" / NAME, [push], depth=True)
        depths = sorted((folder / "camera/wrist").glob("*_depth.png"))
        for file in depths[: 2 * blind]:  # 걸음마다 장이 둘이다
            Image.fromarray(np.zeros((720, 1280), np.uint16)).save(file)
        vd.game_episodes(tmp_path / f"set{blind}", [folder])
        (e,) = vd.read_dataset(tmp_path / f"set{blind}")
        assert e.meta["views"] == views


def test_one_push_without_the_picture_does_not_stop_the_learning(tmp_path: Path) -> None:
    """보는 그림이 없는 밀기는 빼고 배운다 (무엇을 뺐는지 낸다). 빼 두고 재는 밀기에 그림이 없으면 멈춘다: 잴 것이 없다."""
    push = {"n": 1, "layer": 9, "index": 0, "verdict": "dragged", "sent": [-3.0, -2.0, -1.0]}
    seen = game(tmp_path / NAME, [push], depth=True)
    blind = game(tmp_path / "2026-12-25_11-00-00_real-b", [push])
    vd.game_episodes(tmp_path / "set", [seen, blind])
    episodes = vd.read_dataset(tmp_path / "set")
    names = [e.folder.name for e in episodes]
    kept, lacking = vd.with_view(episodes, vd.TINT, hold=names[:1])
    assert [e.folder.name for e in kept] == names[:1] and lacking == names[1:]
    with pytest.raises(SystemExit, match="빼 둔 밀기"):
        vd.with_view(episodes, vd.TINT, hold=names[1:])


def test_one_loop_needs_real_pictures_taught_with_the_value_net(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """요구 목록의 "강화학습과 VLA가 한 고리"는 트윈 안의 넷만으로는 됨이 아니다: 실물 판의 걸음 그림에 값 망의 답을 붙여 가르친
    SmolVLA 학습이 있어야 한다. 실물에서 한 대로만 가르친 학습은 세지 않는다."""
    import asks

    monkeypatch.setattr(asks, "B", tmp_path)

    def put(file: str, words: Any, mark: bool = False) -> None:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(words), encoding="utf-8")
        if mark:
            (path.parent / asks.MARK).write_text("0" * 32, encoding="utf-8")

    put("vla-twin/v1/p0/meta.json", {"who": "q"})
    put("vla-twin/d1/p0/meta.json", {"who": "vla", "labels": "v4"})
    twin = {"learn_sim_steps": 10, "learn_real_steps": 96, "data": [str(tmp_path / "vla-twin/d1")]}
    put("vla-twin/hold-a/result.json", {**twin, "real_labels": [""], "real_games": ["g1"]}, True)
    (tmp_path / "extract-a").mkdir()
    np.savez(tmp_path / "extract-a/part-0000000.npz", meta=json.dumps([{"who": "vla"}]))
    put("extract-fit/v9/fit.json", {"vla_tries": 3}, True)
    done, text = asks.one_loop()
    assert (
        not done and "(5) 실물 판의 걸음 그림에 값 망의 답을 붙여 가르친 SmolVLA 학습: 없음" in text
    )
    put("vla-real/raw/1225-1030-01-09+0/meta.json", {"who": "q"})
    put(
        "vla-twin/hold-b/result.json",
        {**twin, "real_labels": ["v9"], "real_games": ["g1", "g2"]},
        True,
    )
    done, text = asks.one_loop()
    assert done and "hold-b(답은 v9, 실물 판 2개 걸음 96)" in text and "값 망이 민 것 1개" in text


V4 = vd.JENGA / "build/008/extract-fit/v4/q.npz"


@pytest.mark.skipif(
    not (OLD / "dataset.json").exists()
    or not V4.exists()
    or not all((g / "tool/steps.jsonl").exists() for g in REAL),
    reason="12-23 실물 판의 걸음 기록, 그것으로 만든 첫 데이터셋, 값 망 v4가 이 PC에 있을 때만 돈다",
)
def test_answers_from_the_dataset_are_those_from_the_game_folder() -> None:
    """데이터셋에 든 상태(32비트)로 붙인 답이 판 폴더의 걸음 기록으로 바로 붙인 답과 같다: 판 폴더를 지운 뒤에도 같은 답이 붙는다."""
    import senses as sn

    teacher = sn.QPolicy(str(V4))
    old = {(e.meta["game"], e.meta["tag"]): e for e in vd.read_dataset(OLD)}
    seen = 0
    for g in REAL:
        pushes, _ = vd.game_pushes(g)
        for p in pushes:
            if p["verdict"] not in vd.CHOSEN:
                continue
            e = old[g.name, f"tool/{p['n']:02d}-{p['layer']:02d}{p['index']:+d}"]
            assert rj.told(teacher, vd.rows_of(e)) == rj.told(teacher, p["steps"])
            seen += len(e)
    assert seen == 117
