"""블록을 보며 물고, 보며 빼기의 시험 (갈래 007): 12-23 실물 두 판의 장과 영상, 그리고 그 실패를 똑같이 내는 가짜 탑.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_grip.py
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tool_sight as ts  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_grip as tg  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from arm_error import ArmError, Truth, rotation  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, run
from horilab_robot import Guarded, GuardedLine, Line
from horilab_robot.fake import FakeRobot
from jenga_skills import grab_start, slot_name
from jenga_skills import pull_out as pull_blind
from jenga_skills.fake import FakeWorld
from jenga_tower import TowerGeometry, load_params

ROOT = Path(__file__).resolve().parents[2]
RECORDS = next((p / "records/games" for p in ROOT.parents if (p / "records/games").is_dir()), ROOT)
SHOTS: dict[str, Any] = json.loads(
    (Path(__file__).parent / "grip_shots.json").read_text(encoding="utf-8")
)
P = tp.real_params(tp.grip_at(load_params(ROOT / "params" / "jenga.toml"), 9.0))
HALF = np.array([P.block.length, P.block.width, tp.REAL_THICKNESS_MM * 1e-3]) / 2
K = np.array([[643.0, 0.0, 635.8], [0.0, 643.0, 358.8], [0.0, 0.0, 1.0]])


# ---- 실물 장 ----


@pytest.mark.parametrize("shot", SHOTS["shots"], ids=lambda s: s["name"])
def test_side_of_the_block_is_read_in_the_real_pictures(shot) -> None:
    """물기 앞, 오므린 뒤, 든 채의 장 11장: 블록 두께의 가운데를 0.3 mm 안으로 읽는다. 손가락과 위 블록에 가린 한 장은 못 읽었다고 해야 한다."""
    file = RECORDS / shot["file"]
    if not file.exists():
        pytest.skip("실물 장이 이 PC에 없다")
    image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    k, eye, block = (np.array(shot[name]) for name in ("K", "eye", "block"))
    side = tg.read_side(image.astype(np.uint8), k, eye, block, shot["until_px"], shot["opened"])
    good = side is not None and tg.sure(side, block)
    if shot["want"] is None:
        assert not good
        return
    assert good and side is not None
    x, roll, turn = shot["want"]
    assert side.x_mm == pytest.approx(x, abs=0.3)
    assert side.roll_deg == pytest.approx(roll, abs=0.7)
    assert side.turn_deg == pytest.approx(turn, abs=2.0)


HELD = [
    ("run1-12 든 채", "run1-12 놓기 앞", 13.0),
    ("run1-11 든 채(거꾸로)", "run1-11 든 채(기울여)", 10.7),
]
"""같은 블록을 문 채 다른 데서 찍은 짝과, 그 돈 각"""


@pytest.mark.parametrize("names", HELD, ids=lambda n: n[0])
def test_whole_side_of_a_held_block_is_read_to_its_far_end(names) -> None:
    """다 빼낸 블록은 먼 끝까지 보인다: 문 자리에서 끝까지의 거리는 1 mm, 돈 각은 2° 안으로 읽힌다. 손가락 앞의 한 토막으로만 읽으면 돈 각이
    같은 블록에서 19°와 5°로 엇갈리고, 길이 쪽 자리는 셈한 것을 그대로 믿는다."""
    for name in names[:2]:
        shot = next(s for s in SHOTS["shots"] if s["name"] == name)
        file = RECORDS / shot["file"]
        if not file.exists():
            pytest.skip("실물 장이 이 PC에 없다")
        image = np.asarray(
            cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE), np.uint8
        )
        k, eye, block = (np.array(shot[n]) for n in ("K", "eye", "block"))
        for until in (460, 500, 560):
            side = tg.read_side(image, k, eye, block, until, False)
            assert side is not None
            whole = tg.Frame(image, k, eye, np.eye(4)).whole(block, side)
            assert whole.end_mm is not None
            assert 75.0 - whole.end_mm == pytest.approx(9.2, abs=1.0)  # 끝에서 9 mm를 물었다
            assert whole.turn_deg == pytest.approx(names[2], abs=2.0)
            assert whole.x_mm == pytest.approx(shot["want"][0], abs=0.4)
            B = tg.in_hand(whole, block, HALF)
            corners = [B @ (a * HALF[0], b * HALF[1], 0.0, 1.0) for a in (-1, 1) for b in (-1, 1)]
            x, y, z, _ = min(corners, key=lambda c: c[2] - 9.0 * c[1])  # 카메라 쪽 먼 끝의 모서리
            face = np.array([x, y, z]) * 1e3 - (whole.x_mm, 0.0, whole.z_mm)
            assert float(np.linalg.norm(face)) == pytest.approx(whole.end_mm, abs=0.1)


def frames_at(run_name: str, times: list[int]) -> list[np.ndarray]:
    """판의 손목 영상에서 그 때의 장들."""
    reader = pytest.importorskip("mcap.reader")
    file = RECORDS / run_name / "bus/video.mcap"
    if not file.exists():
        pytest.skip("실물 영상이 이 PC에 없다")
    out = {}
    with file.open("rb") as stream:
        span = {"start_time": (times[0] - 2000) * 10**6, "end_time": (times[-1] + 2000) * 10**6}
        messages = reader.make_reader(stream).iter_messages(topics=["camera/wrist/video"], **span)
        for _, _, m in messages:
            n = struct.unpack(">I", m.data[:4])[0]
            t = json.loads(m.data[4 : 4 + n])["t"]
            if t in times:
                jpeg = np.frombuffer(m.data[4 + n :], np.uint8)
                out[t] = cv2.imdecode(jpeg, cv2.IMREAD_GRAYSCALE)
    return [out[t].astype(np.uint8) for t in times]


@pytest.mark.parametrize("pull", SHOTS["pulls"], ids=lambda s: s["name"])
def test_upper_layer_that_follows_is_seen_in_the_first_step_of_the_real_pulls(pull) -> None:
    """12-23 실물 영상: 무너진 두 번은 처음 당긴 걸음에서 위층이 따라온 것이 보이고, 성공한 한 번은 안 보인다."""
    images = frames_at(pull["run"], [f["t"] for f in pull["frames"]])
    k = np.array(pull["K"])
    seen = [
        tg.Frame(image, k, np.array(f["eye"]), np.array(f["tcp"]))
        for image, f in zip(images, pull["frames"], strict=True)
    ]
    ring = {tuple(b["slot"]): np.array(b["pose"]) for b in pull["blocks"]}
    half = np.array([75.0, 25.0, 18.0]) / 2e3
    around = tg.Around(pull["layer"], ring, half, np.array(pull["out"]))
    following = tg.Following()
    told = [following.add(around.step(a, b)) for a, b in itertools.pairwise(seen)]
    assert told[0] == pull["first"]
    assert ("all" in told) == (pull["first"] == "all")


def step_of(run: float, upper: float | None, lower: float | None) -> tg.Step:
    most = 0.0 if upper is None else upper
    return tg.Step(run, upper, lower, most, 0 if upper is None else 4, 0.0)


@pytest.mark.parametrize(
    "run, upper, lower",
    [(2.8, 3.0, 2.3), (4.1, 3.9, 2.5), (3.9, 3.8, 2.4), (3.0, 3.0, None)],
)
def test_upper_layer_that_goes_as_far_as_the_arm_is_following(run, upper, lower) -> None:
    """12-24 리허설 l3: 손에 가린 아래층도 같이 간 것처럼 읽혀, 위층과의 차가 34 %라 그냥 당기다 탑이 무너졌다. 위층이 팔만큼 갔으면 아래층이
    어떻게 읽히든 끌려오는 것이다 (실물에서 무너진 둘은 95 ~ 115 %, 성공한 하나는 66 %)."""
    assert tg.Following().add(step_of(run, upper, lower)) == "all"


@pytest.mark.parametrize("run, upper, lower", [(2.3, 1.52, 1.17), (4.0, 0.6, 0.2), (1.2, 1.2, 1.1)])
def test_play_of_the_gears_is_not_following(run, upper, lower) -> None:
    """팔이 셈보다 덜 간 만큼은 위아래 층이 똑같이 따라온 것처럼 보인다 (12-23 실물 12층의 첫 걸음). 걸음이 짧으면 그것뿐일 수 있다."""
    assert tg.Following().add(step_of(run, upper, lower)) == ""


def test_one_rider_of_two_is_not_the_whole_layer() -> None:
    """위층에서 두 블록만 읽히는데 하나만 얹혀 왔다: 젠가에서 흔한 일이고, 위층이 끌려온 것이 아니다 (사용자, 12-23)."""
    assert tg.middle([4.0, 0.1]) == 0.1 and tg.middle([3.0, 4.0, 0.0]) == 3.0
    assert tg.middle([2.0]) == 2.0 and tg.middle([]) is None
    rider = tg.Step(4.0, tg.middle([4.0, 0.1]), 0.0, 4.0, 2, 0.0)
    assert tg.Following().add(rider) == "one"


# ---- 가짜 탑: 그 실패를 똑같이 낸다 ----


class Bench:
    """13층 탑에서 블록 하나가 나와 있고, 팔은 셈한 자리에서 off_mm 벗어나 선다. 위아래는 손이 오므리기에 딱 좋은 높이(손가락 사이의 가운데가
    `NEUTRAL_MM` 벗어나 있다)보다 높은 양이다. turned_deg는 그 블록이 제자리에서 돌아 있는 각이다."""

    def __init__(
        self,
        key: tuple[int, int] = (9, 0),
        sign: int = 1,
        eta: int = 1,
        out_mm: float = 34.0,
        off_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        turned_deg: float = 0.0,
        gone: tuple[tuple[int, int], ...] = (),
        blind: bool = False,
        outside: bool = False,
        light: bool = False,
    ) -> None:
        self.key, self.sign, self.eta, self.blind = key, sign, eta, blind
        self.outside, self.light = outside, light
        self.world = FakeWorld(P)
        self.geom = TowerGeometry(P)
        self.ids: dict[tuple[int, int], int] = {}
        for layer, index in self.geom.slots():
            if (layer, index) in gone:
                continue
            out = sign * out_mm * 1e-3 if (layer, index) == key else 0.0
            T = tp.level(self.geom.T_cell_slot(layer, index, out), layer)
            self.ids[(layer, index)] = self.world.add(T)
        self.believed = {k: self.world.blocks[i].copy() for k, i in self.ids.items()}
        T = self.world.blocks[self.ids[key]]
        T[:3, :3] = rotation(tg.UP, math.radians(turned_deg)) @ T[:3, :3]
        error = ArmError(np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(3), np.eye(3))
        start = self.table_start()
        level = tg.NEUTRAL_MM * math.copysign(1.0, float(start[2, 0]))
        off = (np.array(off_mm) - (0.0, 0.0, level)) * 1e-3
        object.__setattr__(error, "at", lambda T: off)
        name = grab_start(*key, sign, eta)
        self.robot = FakeRobot(world=self.world, poses={name: Pose.from_matrix(start)})
        self.said: list[str] = []
        self.truth = Truth(self.world, error, lambda: self.robot.width_mm, self.said.append)
        self.sight = ts.ToolWorld(
            self.world.blocks, HALF, lambda i: None, error=error, hand=self.truth.hand
        )
        self.sight.bend = self.truth.bend
        self.asked: list[str] = []
        self.rows: list[dict[str, Any]] = []
        self.answers: dict[str, tuple[str, float]] = {}
        self.pictures: dict[str, np.ndarray] = {}
        self.n = 0

    def table_start(self) -> np.ndarray:
        """표의 물기 출발 자세: 카메라가 탑 쪽에 온다 (도구 y가 탑 쪽). outside면 바깥쪽이다."""
        T = self.believed[self.key]
        out = self.geom.axis(self.key[0]) * self.sign
        z, y = np.cross(tg.UP, out) * self.eta, out if self.outside else -out
        G = np.eye(4)
        G[:3, :3] = np.stack([np.cross(y, z), y, z], axis=1)
        G[:3, 3] = T[:3, 3] + out * (HALF[0] - 20e-3) - z * 46e-3
        return G

    # ---- 보는 길 (`tower_grip.Eyes`) ----

    def frame(self, tag: str, us: float | None = None, rest: bool = False) -> tg.Frame | None:
        if self.blind:
            return None
        tcp = self.robot.tcp
        assert tcp is not None
        T_cam = tcp @ hand_eye()
        eye = self.sight.eye(T_cam, tcp)
        clean, shown = ts.tool_view(self.sight, K, eye, tcp=tcp)
        held, hand = self.truth.hand(tcp)
        self.n += 1
        noise = np.random.default_rng(self.n).normal(45.0, 1.5, clean.shape)
        image = np.clip(noise, 0, 255).astype(np.uint8)
        boxes = [(T, HALF) for i, T in self.world.blocks.items() if i != held]
        image = ts.paint_tower(image, boxes, K, eye, shown)
        image = ts.paint_hand(image, held is not None, hand, K, eye, (clean > 0.0) & ~shown)
        return tg.Frame(image, K, T_cam, tcp.copy())

    def show(self, tag: str, picture: np.ndarray) -> None:
        self.pictures[tag] = picture

    def note(self, text: str) -> None:
        self.said.append(text)

    def pulled(self, row: dict[str, Any]) -> None:
        self.rows.append(row)

    def choose(self, what: str, words: dict[str, str], default: str) -> tuple[str, float]:
        self.asked.append(what)
        return next((a for k, a in self.answers.items() if k in what), (default, 0.0))

    # ---- 빼기 ----

    def answer(self, q: Any) -> Any:
        return self.robot.answer(q)

    def pull(self, old: bool = False) -> str:
        layer, index = self.key
        T = self.believed[self.key]
        out = float((T[:3, 3] - self.geom.slot_center(layer, index)) @ self.geom.axis(layer))
        inside = 75.0 - out * self.sign * 1e3
        params = tp.pull_at(P, 75.0 - inside)
        others = {k: B for k, B in self.believed.items() if k != self.key}
        beside = [slot_name(*k) for k in others if abs(k[0] - layer) <= 1]
        name = slot_name(layer, index)
        if old:
            steps = pull_blind(
                params, self.geom, layer, index, self.sign, self.eta, T, name, beside
            )
        else:
            steps = tg.pull_out(
                params,
                self.geom,
                self.key,
                self.sign,
                self.eta,
                T,
                name,
                beside,
                others,
                inside,
                self,
                light=self.light,
            )
        done = run(steps, self.answer)
        self.relation = done.held
        return done.outcome

    def held_wrong(self) -> tuple[float, float]:
        """문 블록이 답한 관계보다 얼마나 벗어나 있나: (거리 mm, 각 °)."""
        true = self.world._tool_block
        assert true is not None
        told = np.linalg.inv(self.relation)
        far = float(np.linalg.norm(true[:3, 3] - told[:3, 3])) * 1e3
        return far, math.degrees(math.acos(min(1.0, abs(float(true[:3, 0] @ told[:3, 0])))))

    def moved(self) -> float:
        """탑에 남은 블록이 제자리에서 옮겨진 가장 큰 양 [mm]."""
        i = self.ids[self.key]
        off = [self.world.blocks[j] - self.believed[k] for k, j in self.ids.items() if j != i]
        return max(float(np.linalg.norm(d[:3, 3])) for d in off) * 1e3


WAYS = [((9, 0), 1, 1), ((10, 0), 1, -1), ((8, 0), -1, -1), ((11, -1), 1, 1), ((9, -1), -1, 1)]
HIGH = [(way, high) for way in WAYS for high in (2.6, 0.0, -2.0)] + [
    (WAYS[0], 3.6),
    (WAYS[2], -3.4),
]


@pytest.mark.parametrize("key, sign, eta", WAYS)
def test_blind_pull_with_the_hand_too_high_brings_the_tower_down(key, sign, eta) -> None:
    """12-23 실물 9층: 손이 2.6 mm 높은 채 보지 않고 빼면 위층이 따라와 무너진다. 가짜 탑도 그래야 고침을 시험할 수 있다."""
    b = Bench(key, sign, eta, off_mm=(0.5, -0.5, 2.6))
    b.pull(old=True)
    assert b.truth.carried_mm > 9.0, b.said
    assert b.truth.falls or eta < 0  # 손가락이 위를 볼 때는 덜 들려, 무너지기 직전에 그치기도 한다


@pytest.mark.parametrize("way, high", HIGH)
def test_pull_that_looks_first_leaves_the_tower_standing(way, high) -> None:
    """손이 어느 쪽으로 어긋나 있어도, 옆면을 읽어 맞춘 뒤 오므리면 블록이 들리지 않고 위층이 따라오지 않는다."""
    b = Bench(*way, off_mm=(0.8, -0.6, high))
    assert b.pull() == "held"
    assert not b.truth.falls and b.moved() < 1.0, b.said
    far, turn = b.held_wrong()
    assert far < 1.5 and turn < 1.5
    assert not b.asked


def rising_bench() -> Bench:
    """팔이 당기는 만큼 떠오르는 가짜 탑 (12-23 실물 12층: 처음 5 mm에 1.4 mm)."""
    b = Bench()
    error = b.truth.error
    start = b.table_start()

    level = tg.NEUTRAL_MM * math.copysign(1.0, float(start[2, 0])) * 1e-3

    def rising(T: np.ndarray) -> np.ndarray:
        gone = float((T[:3, 3] - start[:3, 3]) @ b.geom.axis(9)) - 11e-3
        return np.array([0.0, 0.0, min(max(gone, 0.0) * 0.25, 2.5e-3) - level])

    object.__setattr__(error, "at", rising)
    return b


def test_height_that_changes_after_the_grip_is_caught_while_pulling() -> None:
    """맞춘 뒤에도 팔이 당기며 떠오르면(12-23 실물 12층: 처음 5 mm에 1.4 mm) 장마다 잰 뜬 양으로 낮춘다. 위층은 5.7 mm 밀린다. 첫 장에서 벗어난 양을
    읽기 전(12-28)에는 1.7 mm였는데, 도로 넣은 뒤에도 0.5 mm 떠 있다고 틀리게 읽어 걸음마다 더 누른 덕이었다. 앞질러 낮추는 것은 실물 팔의
    움직임이 든 트윈에서 나은 것이 없었다 (같은 물기 100개에서 67 : 72)."""
    b = rising_bench()
    assert b.pull() == "held"
    assert not b.truth.falls and b.moved() < 7.0, b.said


STEP_KEYS = {
    "at",
    "run",
    "upper",
    "lower",
    "most",
    "seen",
    "raised",
    "rise",
    "low",
    "said",
    "tries",
}


def test_a_pull_leaves_its_steps_as_numbers() -> None:
    """당기는 걸음을 글로만 남기면 손을 낮춘 양과 문 폭이 기록에 없다. 문 때, 걸음마다, 끝에 숫자 한 줄씩을 남긴다 (갈래 008이 학습
    기록으로 옮긴다)."""
    b = Bench()
    assert b.pull() == "held"
    kinds = [r["what"] for r in b.rows]
    assert (
        kinds[0] == "grip" and kinds[-1] == "end" and kinds.count("grip") == kinds.count("end") == 1
    )
    assert all((r["layer"], r["index"]) == (9, 0) for r in b.rows)
    grip = b.rows[0]
    assert grip["width_mm"] == pytest.approx(b.robot.width_mm) and grip["width_mm"] > 10.0
    assert grip["inside_mm"] == pytest.approx(41.0) and grip["at"] == 0.0
    steps = [r for r in b.rows if r["what"] == "step"]
    told = [s for s in b.said if "mm 당김" in s]
    assert len(steps) == len(told) >= 4  # 글로 남긴 걸음마다 숫자 한 줄
    assert all(STEP_KEYS <= set(r) for r in steps)
    assert [r["at"] for r in steps] == sorted(r["at"] for r in steps)
    assert steps[0]["run"] == pytest.approx(3.0, abs=0.5) and steps[0]["upper"] is not None
    assert b.rows[-1]["end"] == "held" and b.rows[-1]["at"] == pytest.approx(steps[-1]["at"])


def test_lowering_the_hand_is_in_the_numbers() -> None:
    """손을 낮춘 양은 글에는 다시 당길 때만 적힌다 (뜬 것을 보고 낮춘 것은 글에 없다). 숫자 기록에는 낮출 때마다, 그리고 그 뒤 걸음마다
    남는다."""
    b = rising_bench()
    assert b.pull() == "held"
    lowers = [r for r in b.rows if r["what"] == "lower"]
    assert lowers and all(r["by"] >= 0.0 and r["why"] for r in lowers)
    last = [r for r in b.rows if r["what"] == "step"][-1]
    assert last["low"] > 0.0 and last["low"] == pytest.approx(sum(r["by"] for r in lowers))
    noted = [float(s.split("손을 ")[1].split(" mm")[0]) for s in b.said if "낮춘 데서" in s]
    assert (
        last["low"] > max(noted, default=0.0) + 0.5
    )  # 글에 적힌 것보다 더 낮췄다: 글만으로는 모른다


def test_a_block_that_is_put_back_ends_in_the_numbers_as_left() -> None:
    """위층이 끌려와 도로 넣고 낮춰 다시 당긴 것과 풀어 놓고 물러난 것이 숫자 기록에 남는다."""
    b = Bench()
    drag = b.truth.risen
    b.truth.risen = lambda tcp: 1.5 if b.truth.rest is not None else drag(tcp)  # type: ignore[method-assign]
    assert b.pull() == "stuck"
    kinds = [r["what"] for r in b.rows]
    assert kinds[0] == "grip" and kinds[-1] == "end" and b.rows[-1]["end"] == "left"
    assert "back" in kinds and "lower" in kinds
    said = [r["said"] for r in b.rows if r["what"] == "step"]
    assert "all" in said
    back = next(r for r in b.rows if r["what"] == "back")
    assert back["at"] == 0.0 and back["run"] < 0.0  # 도로 넣었다


def test_a_pull_without_pictures_still_leaves_its_steps() -> None:
    """장이 안 와도 팔이 간 걸음과 끝은 남는다 (읽은 것은 빈 채로)."""
    b = Bench(blind=True)
    assert b.pull() == "held"
    steps = [r for r in b.rows if r["what"] == "step"]
    assert len(steps) >= 2 and all(r["run"] is None and r["upper"] is None for r in steps)
    assert b.rows[0]["what"] == "grip" and b.rows[-1]["end"] == "held"


def test_a_pull_stopped_by_the_guard_says_how_far_that_step_was_going(monkeypatch) -> None:
    """당기다 지킴이에 서면 끝 줄에 그 걸음이 가려던 데(to)와 선 데(reached)가 남는다: 그 걸음이 시도의 마지막 손짓이라, 학습 기록이
    그 폭을 알아야 한다."""
    b = Bench()
    answer, lines = b.robot.answer, list[GuardedLine]()

    def trip(q: Any) -> Any:
        got = answer(q)
        if isinstance(q, GuardedLine) and isinstance(got, Guarded):
            lines.append(q)
            if len(lines) == 3:  # 셋째 당기는 걸음에서 선다
                return got.model_copy(update={"tripped": True})
        return got

    monkeypatch.setattr(b.robot, "answer", trip)
    assert b.pull() == "stuck"
    steps = [r for r in b.rows if r["what"] == "step"]
    end = b.rows[-1]
    assert len(steps) == 2 and end["what"] == "end" and end["end"] == "stuck" and end["tripped"]
    assert end["at"] == pytest.approx(steps[-1]["at"]) and end["to"] > end["at"] + 2.0
    assert end["reached"] == pytest.approx(
        end["to"], abs=0.5
    )  # 가짜 팔은 끝까지 간 뒤에 섰다고 답한다


@pytest.mark.parametrize("key, sign, eta", WAYS[:3])
def test_hand_does_not_press_ever_lower_on_a_block_that_rests(monkeypatch, key, sign, eta) -> None:
    """오므린 뒤의 높이를 0.6 mm 높게 읽으면, 놓여 있는 블록을 뜬 줄 알고 낮춘다. 낮추라고 해도 손이 안 내려가면 블록은 아래층에 놓여 있는 것이다:
    걸음마다 더 낮추다 3 mm를 눌렀다 (12-24 리허설 o3). 누르면 아래층을 끈다."""
    read = tg.Frame.side

    def high(self: tg.Frame, block, others, half, opened) -> tg.Side | None:
        s = read(self, block, others, half, opened)
        up = math.copysign(1.0, float(self.tcp[2, 0]))
        return s if s is None or opened else dataclasses.replace(s, x_mm=s.x_mm + 0.6 * up)

    monkeypatch.setattr(tg.Frame, "side", high)
    b = Bench(key, sign, eta)
    assert b.pull() == "held"
    heights = [q.to.xyz_mm[2] for q in b.robot.log if isinstance(q, GuardedLine)]
    grip = next(q.to.xyz_mm[2] for q in reversed(b.robot.log) if isinstance(q, Line))
    assert max(grip - z for z in heights) < 1.3, b.said


def test_block_that_drags_the_layer_above_is_put_back() -> None:
    """낮춰도 위층이 따라오면 그 자리에 풀어 놓고 물러난다: 무너뜨리느니 다른 블록을 뺀다."""
    b = Bench()
    drag = b.truth.risen
    b.truth.risen = lambda tcp: 1.5 if b.truth.rest is not None else drag(tcp)  # type: ignore[method-assign]
    assert b.pull() == "stuck"
    assert not b.truth.falls and b.world.held is None and not b.robot.holding
    assert any("끌려온다" in what for what in b.asked)
    assert b.moved() < 8.0


def test_block_is_left_when_the_camera_is_outside_the_tower() -> None:
    """옆면도 위층도 안 보이는 채로 빼면 위층이 끌려와도 모른다 (12-24 리허설 e2의 7층 −1: 탑이 무너졌다). 사람이 있으면 정해 줄 수 있다."""
    b = Bench(off_mm=(0.5, -0.5, 2.6), outside=True)
    assert b.pull() == "stuck"
    assert b.moved() < 0.5 and b.world.held is None and not b.robot.holding
    assert any("바깥쪽" in what for what in b.asked)
    b = Bench(outside=True)
    b.answers["바깥쪽"] = ("go", 0.0)
    assert b.pull() == "held"


def test_pull_without_pictures_is_the_old_pull() -> None:
    """카메라가 안 되면 전처럼 셈한 자리로 물어 뺀다."""
    b = Bench(blind=True)
    assert b.pull() == "held"
    ends = [q.to.xyz_mm for q in b.robot.log if isinstance(q, GuardedLine)]
    assert len(ends) >= 2


def test_relation_is_measured_when_the_block_is_turned() -> None:
    """12-23 실물 9층: 문 블록은 믿는 것보다 21° 돌아 있었다. 그 관계로 놓으면 14 mm 비낀다."""
    b = Bench(turned_deg=-9.0)
    assert b.pull() == "held"
    far, turn = b.held_wrong()
    assert far < 2.0 and turn < 2.0


@pytest.mark.parametrize("deep", (-5.0, 3.0, 6.5))
@pytest.mark.parametrize("key, sign, eta", WAYS[:3])
def test_relation_is_measured_along_the_block_too(key, sign, eta, deep) -> None:
    """손이 길이 쪽으로 어긋나 물었으면 다 빼낸 뒤 먼 끝을 보고 안다. 안 보면 그만큼 탑의 가장자리에 걸치게 놓는다 (12-24 리허설 g1: 6.5 mm
    깊이 문 것을 몰라, 떨어질 때까지 남은 여유가 2.3 mm였다)."""
    b = Bench(key, sign, eta)
    out = b.geom.axis(key[0]) * sign
    b = Bench(key, sign, eta, off_mm=tuple(-out * deep), turned_deg=-4.0)
    assert b.pull() == "held"
    true, told = b.world._tool_block, np.linalg.inv(b.relation)
    assert true is not None
    along = float((told[:3, 3] - true[:3, 3]) @ true[:3, 0]) * 1e3
    far, turn = b.held_wrong()
    assert abs(along) < 0.5 and far < 1.5 and turn < 1.0


@pytest.mark.parametrize("shot", SHOTS["shots"], ids=lambda s: s["name"])
def test_height_is_still_read_when_little_of_the_side_shows(shot) -> None:
    """옆 블록이 가까워 40줄 남짓만 보여도 높이는 0.35 mm 안이다. 기울기와 돈 각은 그만큼 흔들려 쓰지 않는다."""
    file = RECORDS / shot["file"]
    if not file.exists() or shot["want"] is None:
        pytest.skip("실물 장이 이 PC에 없거나, 넓게 보여도 못 읽는 장이다")
    image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    k, eye, block = (np.array(shot[name]) for name in ("K", "eye", "block"))
    side = tg.read_side(image.astype(np.uint8), k, eye, block, 412, shot["opened"])
    assert side is not None and abs(side.x_mm - shot["want"][0]) < 0.35
    told = tg.trusted(side, block, 412, opened=False)
    assert told is not None and told.roll_deg == pytest.approx(tg.settled_roll(told.turn_deg))


def test_narrow_strips_read_the_height_in_the_real_pictures_or_say_nothing() -> None:
    """넓게 안 읽힐 때 보는 왼쪽의 좁은 띠들: 실물 장에서 높이가 0.35 mm 안이거나 못 읽었다고 한다. 가린 장은 못 읽었다고 해야 한다."""
    read = 0
    for shot in SHOTS["shots"]:
        file = RECORDS / shot["file"]
        if not file.exists():
            pytest.skip("실물 장이 이 PC에 없다")
        image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        k, eye, block = (np.array(shot[name]) for name in ("K", "eye", "block"))
        frame = tg.Frame(image.astype(np.uint8), k, eye, np.eye(4))
        side = frame.narrow(eye, block, shot["opened"])
        if shot["want"] is None:
            assert side is None
        elif side is not None:
            assert abs(side.x_mm - shot["want"][0]) < 0.35, shot["name"]
            read += 1
    assert read >= 7


DEEP = [(0.0, 6.0), (2.0, 5.0), (4.0, 0.0), (4.0, 3.0), (6.0, 0.0), (6.0, -3.0)]
"""손이 믿는 것보다 벗어나 선 양 [mm]: 탑 쪽으로, 카메라에서 먼 쪽 옆으로"""


@pytest.mark.parametrize("deep, side", DEEP)
@pytest.mark.parametrize("key, sign, eta", WAYS[:3])
def test_side_is_read_when_the_hand_stands_too_deep(key, sign, eta, deep, side) -> None:
    """손이 탑 쪽으로 깊이 서면 물 블록의 옆면이 늘 보던 줄의 왼쪽에만 보인다. 못 읽고 셈한 자리에서 그대로 물던 것이 셋에 하나였다 (12-24 리허설
    k, l). 높이가 틀린 채였으면 위층이 끌려온다."""
    b = Bench(key, sign, eta)
    out, across = b.geom.axis(key[0]) * sign, b.geom.across(key[0]) * sign * eta
    off = -out * deep + across * side + np.array([0.0, 0.0, 2.6])
    b = Bench(key, sign, eta, off_mm=tuple(off))
    assert b.pull() == "held", b.said
    assert not b.asked and not b.truth.falls and b.moved() < 1.0, b.said


@pytest.mark.parametrize("deep, side", [(4.0, 6.0), (6.0, 3.0), (7.0, 0.0)])
@pytest.mark.parametrize("key, sign, eta", WAYS[:3])
def test_hand_steps_out_and_looks_again_when_the_side_is_hidden(key, sign, eta, deep, side) -> None:
    """좁은 띠로도 안 읽힐 만큼 깊이 섰으면, 안 보고 물지 않고 바깥으로 조금 물러나 다시 본다."""
    b = Bench(key, sign, eta)
    out, across = b.geom.axis(key[0]) * sign, b.geom.across(key[0]) * sign * eta
    off = -out * deep + across * side + np.array([0.0, 0.0, 2.6])
    b = Bench(key, sign, eta, off_mm=tuple(off))
    assert b.pull() == "held", b.said
    assert not b.asked and not b.truth.falls and b.moved() < 1.0, b.said


def test_hand_that_sees_nothing_from_further_out_grips_where_it_was_told(monkeypatch) -> None:
    """물러나서도 안 읽히면 셈한 자리로 돌아가 곁에 묻는다."""
    monkeypatch.setattr(tg.Frame, "side", lambda self, *a, **k: None)
    b = Bench()
    b.answers["안 읽힌다"] = ("leave", 0.0)
    assert b.pull() == "stuck" and len(b.asked) == 1
    into, stepped, back = [q.to.to_matrix() for q in b.robot.log if isinstance(q, Line)][1:4]
    assert np.allclose(into, back, atol=1e-6)
    away = (stepped - into)[:3, 3] * 1e3
    assert away @ b.geom.axis(9) == pytest.approx(tg.STEP_OUT_MM) and abs(away[2]) < 1e-6


@pytest.mark.parametrize("name, i", [("run1-12 뒤", 0), ("run1-11 뒤", 1), ("run2-9 뒤", 2)])
def test_side_is_read_as_far_as_the_believed_tower_lets_it_show(name, i) -> None:
    """옆 블록이 가리기 시작하는 줄을 믿는 탑에서 셈해 읽어도 높이가 맞다 (옆 블록은 믿는 자리에서 몇 mm 끌려 나와 있다)."""
    shot = next(s for s in SHOTS["shots"] if s["name"] == name)
    pull, file = SHOTS["pulls"][i], RECORDS / shot["file"]
    if not file.exists():
        pytest.skip("실물 장이 이 PC에 없다")
    image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image is not None
    tcp = np.array(pull["frames"][0]["tcp"])
    frame = tg.Frame(image.astype(np.uint8), np.array(shot["K"]), tcp @ np.array(shot["eye"]), tcp)
    others = {tuple(b["slot"]): np.array(b["pose"]) for b in pull["blocks"] + pull["beside"]}
    side = frame.side(tcp @ np.array(shot["block"]), others, HALF, opened=False)
    assert side is not None and abs(side.x_mm - shot["want"][0]) < 0.3


def test_side_without_a_reading_is_the_closed_fingers() -> None:
    """못 읽으면 높이와 기울기만 오므린 손가락의 것이다."""
    believed = np.linalg.inv(Bench().table_start()) @ Bench().believed[(9, 0)]
    B = tg.in_hand(None, believed, HALF)
    at0 = B[:3, 3] - B[:3, 0] * B[1, 3] / B[1, 0]
    assert at0[0] * 1e3 == pytest.approx(tg.NEUTRAL_MM, abs=1e-6)
    assert np.allclose(B[1:3, 3], believed[1:3, 3])
