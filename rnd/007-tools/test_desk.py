"""막힌 자리에서 곁에 묻기의 시험 (갈래 007): 답이 오면 그대로, 안 오면 로봇이 정한 대로 가고, 무엇이 틀어져도 판은 서지 않는다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_desk.py
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import desk  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import overlay  # pyright: ignore[reportMissingImports]
from desk import Desk, Skip  # pyright: ignore[reportMissingImports]
from test_tower_near import GEOM, HALF, K, tower  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_robot import Grip, Line, Named, PathTo, ReadState

WORDS = {"go": "이어 간다", "nudge": "옮긴다", "skip": "접는다"}
MOVE = PathTo(to=Named(name="x"))


@pytest.fixture(autouse=True)
def quick_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(desk, "POLL_S", 0.01)


class Side:
    """곁: 물음마다 정해 둔 글을 답 파일에 쓴다 (물음 번호 → 차례대로 쓸 글들)."""

    def __init__(self, tmp_path: Path, says: dict[int, list[str]], wait_s: float = 5.0) -> None:
        self.folder = tmp_path / "ask"
        self.said: list[str] = []
        self.drawn: list[tuple[str, float | None]] = []
        self.says = says
        self.desk = Desk(self.folder, self.hear, wait_s)
        self.desk.draw = self.draw

    def draw(self, file: Path, us: float | None) -> None:
        self.drawn.append((file.name, us))
        file.write_bytes(b"jpg")

    def hear(self, text: str) -> None:
        self.said.append(text)
        if not text.startswith("정해 주세요") and "모르는 답" not in text:
            return
        n = len(self.desk.asked)
        if self.says.get(n):
            word = self.says[n].pop(0)
            threading.Timer(0.03, self.write, args=(n, word)).start()

    def write(self, n: int, word: str) -> None:
        file = self.folder / f"{n:02d}.txt"
        file.touch()  # 빈 파일이 먼저 보인다
        time.sleep(0.02)
        file.write_text(word + "\n", encoding="utf-8-sig")  # 윈도 셸은 BOM을 붙인다


def test_answer_from_the_side_is_taken(tmp_path: Path) -> None:
    side = Side(tmp_path, {1: ["nudge 3 -1.5 0"], 2: ["go"]})
    first = side.desk.ask("어긋남이 크다", WORDS, "skip")
    assert (first.word, first.values, first.given) == ("nudge", (3.0, -1.5, 0.0), True)
    assert side.desk.ask("또 묻는다", WORDS, "skip").word == "go"
    assert side.said[0].startswith("정해 주세요 01: 어긋남이 크다")
    assert "skip" in side.said[0] and "01.jpg" in side.said[0]
    row = json.loads((side.folder / "01.json").read_text("utf-8"))
    assert row["words"] == WORDS and row["answer"] == "nudge 3 -1.5 0"


def test_without_an_answer_the_robot_decides(tmp_path: Path) -> None:
    """곁이 답하지 못해도 (압축 중이거나 못 봤다) 판은 서지 않는다."""
    side = Side(tmp_path, {}, wait_s=0.05)
    t0 = time.monotonic()
    answer = side.desk.ask("막혔다", WORDS, "skip")
    assert answer.word == "skip" and not answer.given
    assert 0.05 <= time.monotonic() - t0 < 1.0
    assert "로봇이 정한" in side.said[-1]


def test_word_that_is_not_known_is_told_and_waited_for_again(tmp_path: Path) -> None:
    side = Side(tmp_path, {1: ["gogo", "nudge 셋", "go"]})
    assert side.desk.ask("막혔다", WORDS, "skip").word == "go"
    assert sum("모르는 답" in text for text in side.said) == 2


def test_side_may_wait_look_again_and_run_a_file(tmp_path: Path) -> None:
    side = Side(tmp_path, {1: ["wait 5", "look 5000", "do fix.py", "go"]}, wait_s=0.5)
    side.folder.mkdir()
    (side.folder / "fix.py").write_text("seen.append(level)\n", encoding="utf-8")
    seen: list[int] = []
    side.desk.names = lambda: {"seen": seen, "level": 7}
    # "wait"는 다시 말하지 않으므로 곁이 이어서 쓴다
    threading.Timer(0.3, side.write, args=(1, side.says[1].pop(1))).start()
    assert side.desk.ask("막혔다", WORDS, "skip").word == "go"
    assert seen == [7]
    assert side.drawn == [("01.jpg", None), ("01-2.jpg", 5000.0), ("01-3.jpg", None)]


def test_file_that_breaks_does_not_end_the_run(tmp_path: Path) -> None:
    class Danger(Exception):
        pass

    side = Side(tmp_path, {1: ["do none.py", "do bad.py", "go"], 2: ["do stop.py"]})
    side.folder.mkdir()
    (side.folder / "bad.py").write_text("1 / 0\n", encoding="utf-8")
    assert side.desk.ask("막혔다", WORDS, "skip").word == "go"
    assert sum("틀어졌다" in text for text in side.said) == 2
    # 팔이 섰다는 것은 삼키지 않는다
    (side.folder / "stop.py").write_text("raise Danger\n", encoding="utf-8")
    side.desk.names, side.desk.through = lambda: {"Danger": Danger}, (Danger,)
    with pytest.raises(Danger):
        side.desk.ask("막혔다", WORDS, "skip")


def test_switching_off_does_not_wait_for_an_answer(tmp_path: Path) -> None:
    side = Side(tmp_path, {}, wait_s=60.0)
    side.desk.quit = lambda: True
    assert side.desk.ask("막혔다", WORDS, "skip").word == "skip"


def test_camera_that_fails_does_not_stop_the_question(tmp_path: Path) -> None:
    side = Side(tmp_path, {1: ["go"]})

    def broken(file: Path, us: float | None) -> None:
        raise RuntimeError("장이 오지 않았다")

    side.desk.draw = broken
    assert side.desk.ask("막혔다", WORDS, "skip").word == "go"
    assert any("그림을 못 남겼다" in text for text in side.said)


def test_rehearsal_answers_come_in_order() -> None:
    d = Desk(script=["go", "-", "nudge 1 2 3"])
    got = [d.ask("막혔다", WORDS, "skip") for _ in range(4)]
    assert [(a.word, a.values) for a in got] == [
        ("go", ()),
        ("skip", ()),
        ("nudge", (1.0, 2.0, 3.0)),
        ("skip", ()),
    ]


# ---- 끼어들기 ----


class Paused:
    def __init__(self, tmp_path: Path, *script: str) -> None:
        self.desk = Desk(script=script)
        self.desk.pause = self.pause = tmp_path / "pause"
        self.sent: list[Any] = []
        self.respond = self.desk.before(self.sent.append)


@pytest.mark.parametrize("q", [MOVE, Grip(action="close", width_mm=0.0)])
def test_run_stands_before_the_next_move_when_the_side_steps_in(tmp_path: Path, q: Any) -> None:
    p = Paused(tmp_path, "go")
    p.respond(q)
    assert not p.desk.asked
    p.pause.touch()
    p.respond(ReadState())  # 읽기는 움직임이 아니다
    assert not p.desk.asked
    p.respond(q)
    assert len(p.desk.asked) == 1 and p.sent[-1] is q and not p.pause.exists()


def test_job_is_folded_when_the_side_says_so(tmp_path: Path) -> None:
    p = Paused(tmp_path, "skip")
    p.pause.touch()
    p.desk.jobs = 1
    with pytest.raises(Skip):
        p.respond(MOVE)
    assert not p.sent


def test_there_is_nothing_to_fold_outside_a_job(tmp_path: Path) -> None:
    """물러나는 중이나 일어나는 중에 접으면 팔이 탑 앞에 남는다: 그때는 이어 가는 것밖에 없다."""
    p = Paused(tmp_path, "skip", "go")
    p.pause.touch()
    p.respond(Line.model_construct(to=None))
    assert len(p.sent) == 1 and "skip" not in p.desk.asked[0]["words"]


# ---- 그림 ----


def test_outline_lies_on_the_real_block_when_the_offset_is_right() -> None:
    """팔이 off만큼 벗어나 서면 사진 속 블록은 믿는 자리의 테두리에서 비껴 있고, 잰 만큼 옮긴 테두리에는 겹친다."""
    import push_tower as pt  # pyright: ignore[reportMissingImports]

    from jenga_tower import push_frame

    blocks = tower()
    key, off = (11, 0), np.array([0.004, -0.007, 0.002])
    frame = push_frame(GEOM, key[0], 1, blocks[key])
    T_cam = pt.tool_pose(frame, -30.0, 1, 0.075) @ hand_eye()
    eye = T_cam.copy()
    eye[:3, 3] += off
    real = overlay.front(blocks[key], HALF, K, eye)
    believed = overlay.front(blocks[key], HALF, K, T_cam)
    moved = blocks[key].copy()
    moved[:3, 3] -= off
    assert real is not None and believed is not None
    assert np.abs(believed - real).max() > 10.0
    assert overlay.front(moved, HALF, K, T_cam) == pytest.approx(real, abs=0.1)

    plain = np.full((720, 1280, 3), 100, np.uint8)
    drawn = overlay.draw(plain, K, T_cam, blocks, HALF, key, -off, None, "11/0")
    assert (plain == 100).all()
    # 잰 자리의 테두리(초록)가 진짜 블록의 모서리에 있다. 오른쪽에 키운 그림에서도 그렇다
    assert green_at(drawn, real[0])
    near = overlay.spot(K, T_cam, blocks, HALF, key, -off, None)
    assert near is not None
    close, at = overlay.closer(plain, K, *near)
    assert drawn.shape == (720, 1280 + close.shape[1], 3)
    big = overlay.front(moved, HALF, at, T_cam)
    assert big is not None and green_at(drawn[:, 1280:], big[0])
    assert np.ptp(big, axis=0) == pytest.approx(np.ptp(real, axis=0) * near[1])


@pytest.mark.parametrize("gap_mm", [85.0, 130.0, 230.0])
def test_whole_face_is_in_the_closer_picture_from_any_distance(gap_mm: float) -> None:
    """12-13 실물 장(탑 면 85 mm 앞)을 세 배로 키우면 블록의 가장자리가 하나도 안 보였다: 키운 그림에는 늘 SPAN_MM 넓이가 든다."""
    blocks = tower()
    key = (11, 0)
    d = blocks[key][:3, 0]
    T_cam = np.eye(4)
    T_cam[:3, :3] = np.stack([np.cross(-overlay.UP, d), -overlay.UP, d], axis=1)
    T_cam[:3, 3] = blocks[key][:3, 3] - d * (0.0375 + gap_mm * 1e-3)
    near = overlay.spot(K, T_cam, blocks, HALF, key, np.zeros(3), None)
    assert near is not None
    _, at = overlay.closer(np.zeros((720, 1280, 3), np.uint8), K, *near)
    face = overlay.front(blocks[key], HALF, at, T_cam)
    assert face is not None and face.min() > 20.0
    assert face[:, 0].max() < overlay.PANEL_W - 20.0 and np.ptp(face[:, 0]) > overlay.PANEL_W / 4


def color_at(drawn: Any, at: Any, color: tuple[int, int, int], near_px: int = 3) -> bool:
    """그 화소 둘레에 그 색의 선이 있다."""
    u, v = np.rint(at).astype(int)
    around = drawn[v - near_px : v + near_px + 1, u - near_px : u + near_px + 1].reshape(-1, 3)
    return bool((around == color).all(axis=1).any())


def green_at(drawn: Any, at: Any) -> bool:
    return color_at(drawn, at, overlay.GREEN)


@pytest.mark.parametrize("off_mm", [(0.0, 0.0, 0.0), (5.0, -3.0, 2.0)])
def test_block_to_grip_is_drawn_even_behind_another(off_mm: tuple[float, float, float]) -> None:
    """나온 블록은 옆에서 문다: 같은 층의 앞 블록에 가린 것도 다 그려야 나온 끝이 어디라고 믿는지 보인다 (12-23 리허설의 그림에 없었다). 묻는
    때는 손가락이 아직 84 mm 앞이라, 그 둘레를 키우면 빈 데만 보인다 (리허설 L1): 그대로 나아가 오므릴 데에 표시를 하고 거기를 키운다."""
    blocks = tower()
    key = (12, 0)
    along = blocks[key][:3, 0]
    blocks[key][:3, 3] += along * 0.038
    z = np.cross(along, overlay.UP)
    T_cam = np.eye(4)
    T_cam[:3, :3] = np.stack([-along, -overlay.UP, z], axis=1)
    T_cam[:3, 3] = blocks[key][:3, 3] + along * 0.03 - z * 0.09
    assert key not in overlay.shown(blocks, HALF, T_cam, key)
    plain = np.full((720, 1280, 3), 100, np.uint8)
    off, grip = np.array(off_mm) * 1e-3, blocks[key][:3, 3] + along * 0.03
    tip = np.eye(4)
    tip[:3, :3] = np.stack([overlay.UP, np.cross(z, overlay.UP), z], axis=1)
    tip[:3, 3] = grip - z * 0.084
    drawn = overlay.draw(plain, K, T_cam, blocks, HALF, key, off, tip)
    corner = off + blocks[key][:3, 3] + blocks[key][:3, :3] @ (HALF * (1.0, 1.0, -1.0))
    at = overlay.pixels(corner[None], K, T_cam)
    assert at is not None and green_at(drawn, at[0])
    # 키운 그림의 한가운데가 초록 자리를 물 때 손가락이 오므려질 데이고, 셈한 자리(노랑)를 물 때의 표시도 보인다
    spot = overlay.spot(K, T_cam, blocks, HALF, key, off, tip)
    assert spot is not None
    _, near = overlay.closer(plain, K, *spot)
    big = overlay.pixels(np.array([grip + off, grip]), near, T_cam)
    assert big is not None and big[0] == pytest.approx((overlay.PANEL_W / 2, 360.0), abs=2.0)
    assert color_at(drawn[:, 1280:], big[0], overlay.GREEN, 1)
    if off.any():
        assert color_at(drawn[:, 1280:], big[1], overlay.YELLOW, 1)


def test_move_of_the_person_is_marked_on_the_views() -> None:
    """사람이 둔 수를 읽은 것을 본 장에 그린다: 뺐다고 읽은 자리는 빨강, 위의 새 블록은 초록, 나머지 끝면에는 층과 자리를 적는다."""
    blocks = tower()
    top = max(k for k, _ in blocks)
    at = GEOM.center + np.array([0.0, 0.0, (top - 0.5) * 2 * HALF[2]])
    new = blocks[(top, 0)].copy()
    new[:3, 3] += (0.0, 0.0, 2 * HALF[2])
    eye = at + 0.30 * np.array([-math.sqrt(0.5), -math.sqrt(0.5), 0.35])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, overlay.UP) / np.linalg.norm(np.cross(z, overlay.UP))
    T_cam = np.eye(4)
    T_cam[:3, :3], T_cam[:3, 3] = np.stack([x, np.cross(z, x), z], axis=1), eye
    plain = np.full((720, 1280, 3), 100, np.uint8)
    gone = (top - 1, 0)
    drawn, box = overlay.turned(plain, K, T_cam, blocks, HALF, [gone], [new], [new])
    assert (plain == 100).all() and drawn.shape == plain.shape

    def end(T: Any) -> Any:
        s = 1.0 if (eye - T[:3, 3]) @ T[:3, 0] > 0 else -1.0
        found = overlay.pixels(overlay.side(T, HALF, 0, s)[1], K, T_cam)
        assert found is not None
        return found

    assert all(color_at(drawn, p, overlay.RED) for p in end(blocks[gone]))
    assert all(color_at(drawn, p, overlay.GREEN) for p in end(new))
    for u, v in np.rint(end(blocks[(top - 1, 1)])).astype(int):  # 가는 선이라 색이 조금 섞인다
        near = drawn[v - 3 : v + 4, u - 3 : u + 4].reshape(-1, 3).astype(int)
        assert np.abs(near - overlay.YELLOW).max(axis=1).min() < 30
    left, upper, right, lower = box
    for p in (*end(blocks[gone]), *end(new)):
        assert left <= p[0] <= right and upper <= p[1] <= lower
    both = overlay.beside([(drawn, box), (drawn, box)])
    assert both.shape[0] == overlay.TURN_H and both.shape[1] > overlay.TURN_H / 2


def test_picture_of_a_dark_or_empty_scene_is_drawn_too() -> None:
    T_cam = np.eye(4)
    for level in (0, 255):
        plain = np.full((720, 1280), level, np.uint8)
        assert overlay.draw(plain, K, T_cam, {}, HALF, None, np.zeros(3), None).shape == (
            720,
            1280,
            3,
        )
