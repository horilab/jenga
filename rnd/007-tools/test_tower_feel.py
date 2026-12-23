"""탑을 보며 밀기의 판단 시험 (갈래 007): 렌즈 값으로 그린 깊이에서 블록마다 간 양을 읽는지, 걸음들을 맞게 가르는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_feel.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_feel as tf  # pyright: ignore[reportMissingImports]
from tool_sight import (  # pyright: ignore[reportMissingImports]
    ToolWorld,
    render_depth,
)

from jenga_tower import TowerGeometry, load_params, push_frame

ROOT = Path(__file__).resolve().parents[2]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
HALF = np.array([P.block.length, P.block.width, P.block.thickness]) / 2
SHAPE = (360, 640)
"""실제 장(720 × 1280)의 반: 시험을 빠르게"""
K = np.array([[325.0, 0.0, 320.0], [0.0, 325.0, 180.0], [0.0, 0.0, 1.0]])
KEY = (10, 0)


def tower() -> dict[tuple[int, int], np.ndarray]:
    """13층 탑: 자리 → 블록 자세 [m]."""
    out = {}
    for layer in range(1, P.tower.layers + 1):
        for index in (-1, 0, 1):
            T = np.eye(4)
            axis = GEOM.axis(layer)
            T[:3, 0] = axis
            T[:3, 1] = np.cross((0.0, 0.0, 1.0), axis)
            T[:3, 3] = GEOM.slot_center(layer, index)
            out[(layer, index)] = T
    return out


def camera(d: np.ndarray, face: np.ndarray, back_mm: float = 218.0, up_mm: float = 60.0):
    """미는 쪽을 20° 가까이 비스듬히 내려다보는 카메라 (선 자리의 설계 값)."""
    eye = face - d * back_mm * 1e-3 + np.array([0.0, 0.0, up_mm * 1e-3])
    z = face - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def seen(blocks: dict, T_cam: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    depth = render_depth([(T, HALF) for T in blocks.values()], K, T_cam, SHAPE)
    if rng is not None:
        noise = rng.normal(0.0, 0.5e-3, depth.shape)
        keep = rng.random(depth.shape) > 0.3
        depth = np.where((depth > 0) & keep, depth + noise, 0.0).astype(np.float32)
    return depth


def moved(blocks: dict, by: dict[tuple[int, int], float], d: np.ndarray) -> dict:
    out = {}
    for key, T in blocks.items():
        T = T.copy()
        T[:3, 3] += d * by.get(key, 0.0) * 1e-3
        out[key] = T
    return out


def test_advances_read_each_block_and_cancel_the_arm_error() -> None:
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    face = frame[:3, 3] - d * HALF[0]
    T_cam = camera(d, face)
    rng = np.random.default_rng(0)
    before = tf.face_offsets(seen(blocks, T_cam, rng), K, T_cam, blocks, HALF, d)
    by = {KEY: 6.0, (KEY[0], 1): 2.0, (11, -1): 3.0, (11, 0): 3.0, (11, 1): 3.0}
    now_depth = seen(moved(blocks, by, d), T_cam, rng)
    wrong = T_cam.copy()
    wrong[:3, 3] += d * 1.7e-3  # 팔 셈이 1.7 mm 틀린 장
    now = tf.face_offsets(now_depth, K, wrong, blocks, HALF, d)
    adv = tf.advances(before, now, *KEY)
    assert adv.base_mm == pytest.approx(1.7, abs=0.3)
    assert adv.pushed_mm == pytest.approx(6.0, abs=0.6)
    assert adv.mm[(KEY[0], 1)] == pytest.approx(2.0, abs=0.4)
    assert adv.mm[(KEY[0], -1)] == pytest.approx(0.0, abs=0.4)
    assert adv.layer(11) == pytest.approx(3.0, abs=0.4)


def test_deep_block_is_read_through_its_tunnel() -> None:
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    T_cam = camera(d, frame[:3, 3] - d * HALF[0])
    before = tf.face_offsets(seen(blocks, T_cam), K, T_cam, blocks, HALF, d)
    now_depth = seen(moved(blocks, {KEY: 25.0}, d), T_cam)
    now = tf.face_offsets(now_depth, K, T_cam, blocks, HALF, d)
    assert tf.advances(before, now, *KEY).pushed_mm == pytest.approx(25.0, abs=1.5)


def push_through(world: ToolWorld, marks: bool = True) -> tuple[tf.Judge, str]:
    """가짜 탑을 실제 걸음 폭으로 밀며 읽고 판단한다 (로봇 없이, 실제 판단 코드)."""
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    T_cam = camera(d, frame[:3, 3] - d * HALF[0])
    rng = np.random.default_rng(1)
    before = tf.face_offsets(seen(blocks, T_cam, rng), K, T_cam, blocks, HALF, d)
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    keys = list(blocks)
    verdict = "go"
    at = -pt.STAND_MM
    while verdict == "go":
        at += judge.next_mm(at)
        tip = pt.tool_pose(frame, at, 1, P.block.length)
        tip[:3, 3] += tip[:3, 2] * pt.TIP_BELOW_TCP_MM * 1e-3
        world.move(tip)
        shown = dict(zip(keys, (world.blocks[i] for i in range(len(keys))), strict=True))
        cam = T_cam.copy()
        cam[:3, 3] += d * at * 1e-3  # 카메라는 손과 같이 나아간다
        now = tf.face_offsets(seen(shown, cam, rng), K, cam, blocks, HALF, d)
        adv = tf.advances(before, now, *KEY)
        flex = world.flex_mm + float(rng.normal(0.0, 0.03)) if marks else None
        verdict = judge.add(tf.step_of(at, flex, *KEY, adv))
    return judge, verdict


def test_steps_are_wide_where_nothing_can_happen() -> None:
    """블록 하나를 미는 110초 가운데 25초는 닿기 전, 55초는 이미 미끄러지는 블록이었다 (12-22 실물 빠르기 리허설)."""
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    assert judge.next_mm(-10.0) == pytest.approx(10.0 - tf.CLOSE_MM)  # 재어 둔 끝면 앞까지 한 번에
    at = -tf.CLOSE_MM
    widths = []
    while True:
        gone = max(at - 1.0, 0.0)
        verdict = judge.add(tf.PushStep(at, min(max(at, 0.0), 1.0), gone, 0.0, 0.0, 0.0, 0.0))
        if verdict != "go":
            break
        widths.append(judge.next_mm(at))
        at += widths[-1]
    assert verdict == "out"
    where = judge.block_at(judge.steps[-1])
    assert where == pytest.approx(38.0, abs=0.01)  # 더 밀지 않는다
    assert set(widths[:9]) == {tf.STEP_MM}  # 닿고 떨어지는 동안은 1 mm씩
    assert max(widths) == tf.SLIDE_STEP_MM and len(widths) < 20


@pytest.mark.parametrize(
    ("mm", "layer", "want"),
    [
        # 11층을 미는 동안 13층은 끝면이, 12층과 10층은 긴 옆면이 보인다. 리허설 w2의 마지막 걸음: 아무것도 끌려가지 않았다
        ({(13, 0): 0.1, (13, 1): -0.2, (12, 1): -3.1}, 12, 0.0),
        ({(13, 0): 0.1, (12, 1): 2.5}, 12, 0.0),
        ({(13, 0): 0.1, (10, 1): -9.6}, 10, 0.0),
        ({(13, 0): 0.6, (13, 1): -1.5}, 13, 0.0),
        # 위층이 끌려가면 옆면만 보이는 층도 같이 갔다: 옆면이 달리 읽혀도, 안 읽혀도
        ({(13, 0): 4.0, (13, 1): 4.4, (12, 1): 2.5}, 12, 4.2),
        ({(13, 0): 4.0, (13, 1): 4.4}, 12, 4.2),
        ({(13, 0): 4.0, (13, 1): 4.4, (10, 1): 2.0}, 10, 0.0),
        # 옆면이라도 흔들림보다 크게 갔으면 잰 대로다
        ({(13, 0): 0.3, (12, 1): 5.0}, 12, 5.0),
        ({(10, 1): 4.0}, 10, 4.0),
    ],
)
def test_layer_is_moved_only_by_what_the_depth_can_tell(mm, layer: int, want: float) -> None:
    """무늬 없는 긴 옆면의 깊이는 가만한 층도 셋에 하나꼴로 1 mm 넘게(-9.6 ~ +2.5 mm) 간 것으로 읽힌다 (리허설의 밀기 130번). 그 값으로
    믿는 층을 옮겨, 블록을 받칠 층이 8 mm 틀리게 믿어지고 놓은 블록 둘이 떨어졌다 (12-23 w2)."""
    assert tf.rode_mm(tf.Advances(0.0, mm), 11, layer) == pytest.approx(want)


def test_top_layer_goes_with_the_nearest_layer_that_can_be_read() -> None:
    """10층을 밀면 13층은 긴 옆면만 보인다: 그 밑의 12층이 간 만큼 간다."""
    adv = tf.Advances(0.0, {(12, 1): 3.6, (13, 0): 0.4})
    assert tf.rode_mm(adv, 10, 13) == pytest.approx(3.6)
    assert tf.rode_mm(None, 10, 13) == 0.0


def test_blocks_of_a_layer_are_moved_one_by_one() -> None:
    """끝면은 블록마다 읽힌다. 미는 층의 이웃은 제 끝면이 보인 만큼만 옮긴다."""
    adv = tf.Advances(0.0, {(13, -1): 1.4, (13, 0): 3.0, (11, 1): 2.0})
    assert [tf.rode_mm(adv, 11, 13, i) for i in (-1, 0, 1)] == pytest.approx([1.4, 3.0, 2.2])
    assert [tf.rode_mm(adv, 11, 11, i) for i in (-1, 1)] == pytest.approx([0.0, 2.0])


def test_steps_are_narrow_again_when_the_layers_above_move() -> None:
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    for at in range(-3, 12):
        judge.add(tf.PushStep(float(at), 0.5, max(at - 0.5, 0.0), 0.0, 0.0, 0.0, 0.0))
    assert judge.next_mm(11.0) == tf.SLIDE_STEP_MM
    judge.add(tf.PushStep(15.0, 0.5, 14.5, 1.2, 0.0, 0.0, 0.0))
    assert judge.next_mm(15.0) == tf.STEP_MM


def world_of(slips: dict, drags: set | None = None) -> ToolWorld:
    blocks = tower()
    keys = list(blocks)
    return ToolWorld(
        dict(enumerate(blocks.values())),
        HALF,
        lambda i: keys[i],
        slips=slips,
        drags=drags or set(),
    )


@pytest.mark.parametrize("marks", [True, False])
def test_loose_block_goes_all_the_way_out(marks: bool) -> None:
    judge, verdict = push_through(world_of({KEY: 1.0}), marks)
    assert verdict == "out"
    where = judge.block_at(judge.steps[-1])
    assert where is not None and 37.0 <= where <= 39.5


def test_tight_block_that_takes_the_tower_along_is_left() -> None:
    judge, verdict = push_through(world_of({KEY: 4.0}, {KEY}))
    assert verdict == "tight"
    assert judge.steps[-1].at_mm < 9.0


def test_stiff_block_that_slides_alone_is_pushed_out() -> None:
    _, verdict = push_through(world_of({KEY: 4.0}))
    assert verdict == "out"


@pytest.mark.parametrize(("slip", "marks"), [(1.0, True), (1.0, False), (4.0, False)])
def test_block_that_carries_the_layers_above_is_left_early(slip: float, marks: bool) -> None:
    """표식 없는 리허설(12-22 16:06)에서 빡빡한 12층이 위층을 10.8 mm 끌고 간 뒤에야 그쳤다."""
    judge, verdict = push_through(world_of({KEY: slip}, {KEY}), marks)
    assert verdict == "dragged"
    above = judge.steps[-1].above_mm
    assert above is not None and above < 4.5


def steps_of(block: list[float], above: list[float], below: list[float] | None = None):
    """블록과 이웃 층이 걸음마다 간 양 → 걸음들 (표식 없음, 끝은 블록보다 1 mm 앞서 간다)."""
    under = below or [0.0] * len(block)
    return [
        tf.PushStep(k - 3.0, None, b, a, 0.0, 0.0, u)
        for k, (b, a, u) in enumerate(zip(block, above, under, strict=True))
    ]


def judged(steps: list[tf.PushStep]) -> tuple[tf.Judge, str]:
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    for st in steps:
        verdict = judge.add(st)
        if verdict != "go":
            return judge, verdict
    return judge, "go"


BLOCK = [0.0] * 4 + [float(k) for k in range(1, 41)]


def test_block_that_sticks_first_and_then_slides_is_pushed_out() -> None:
    above = [min(b, 1.5) for b in BLOCK]  # 처음 1.5 mm만 같이 가다 떨어진다
    assert judged(steps_of(BLOCK, above))[1] == "out"


def test_block_that_takes_the_layer_below_along_is_left() -> None:
    judge, verdict = judged(steps_of(BLOCK, [0.0] * len(BLOCK), BLOCK))
    assert verdict == "dragged"
    assert judge.steps[-1].block_mm is not None and judge.steps[-1].block_mm < 4.5


def test_one_wrong_reading_before_contact_does_not_move_the_contact() -> None:
    block = [0.1, 0.9, 0.1, 0.0, *BLOCK]  # 닿기 한참 앞 한 장이 0.9 mm로 읽혔다
    judge, verdict = judged(steps_of(block, [0.0] * len(block)))
    assert verdict == "out"
    assert judge.touch_mm == pytest.approx(4.0)  # 블록이 처음 1 mm 간 걸음: 끝 5, 블록 1


def test_reading_noise_does_not_stop_a_sliding_block() -> None:
    """미는 블록은 홈 있는 끝면이라 0.25 mm쯤, 위층과 아래층은 무늬 없는 옆면이라 1 mm쯤 흔들린다 (12-05 실물 장)."""
    rng = np.random.default_rng(3)
    n = len(BLOCK)
    stopped, late = 0, 0
    for _ in range(300):
        noise = rng.normal(0.0, 1.0, (3, n)) * np.array([[0.25], [0.9], [0.9]])
        block = [b + e for b, e in zip(BLOCK, noise[0], strict=True)]
        stopped += judged(steps_of(block, *noise[1:].tolist()))[1] != "out"
        above = [b + e for b, e in zip(BLOCK, noise[1], strict=True)]  # 업고 가는 블록
        judge, verdict = judged(steps_of(block, above, noise[2].tolist()))
        assert verdict == "dragged"
        late += judge.steps[-1].at_mm - 1.0 > 7.0
    assert stopped <= 9 and late <= 15


def test_missed_and_blind() -> None:
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    verdict = "go"
    at = -10.0
    while verdict == "go":
        at += 1.0
        verdict = judge.add(tf.PushStep(at, 0.01, 0.1, 0.0, 0.0, 0.0))
    assert verdict == "missed" and at == 12.0
    judge = tf.Judge(tf.PushLimits(goal_mm=38.0))
    assert [judge.add(tf.PushStep(a)) for a in (-9.0, -8.0, -7.0)] == ["go", "go", "blind"]


def test_tool_pose_puts_the_tip_on_the_end_face() -> None:
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    for up in (1, -1):
        T = pt.tool_pose(frame, 5.0, up, P.block.length)
        tip = T[:3, 3] + T[:3, 2] * pt.TIP_BELOW_TCP_MM * 1e-3
        assert float((tip - (frame[:3, 3] - d * HALF[0])) @ d) * 1e3 == pytest.approx(5.0)
        assert float(T[2, 0]) == up
        assert float(np.linalg.det(T[:3, :3])) == pytest.approx(1.0)


def test_foot_room_shrinks_only_for_blocks_in_the_way_of_the_body() -> None:
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    others = [T for k, T in blocks.items() if k != KEY]
    flat = pt.foot_room_mm(frame, others, HALF)
    assert flat == pytest.approx(pt.FOOT_MM - pt.FOOT_GAP_MM, abs=0.6)
    out = moved(blocks, {(KEY[0] + 2, 0): -12.0}, d)  # 두 층 위 가운데 블록이 앞으로 12 mm
    others = [T for k, T in out.items() if k != KEY]
    assert pt.foot_room_mm(frame, others, HALF) == pytest.approx(flat - 12.0, abs=0.6)
    side = moved(blocks, {(KEY[0], 1): -12.0}, d)  # 옆 블록은 몸의 두께 밖이다
    others = [T for k, T in side.items() if k != KEY]
    assert pt.foot_room_mm(frame, others, HALF) == pytest.approx(flat, abs=0.6)
    assert math.isfinite(flat)


@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("twist", pt.TWIST_DEG)
def test_twisted_tool_still_pushes_the_middle_of_the_end_face(twist: float, sign: int) -> None:
    """도구를 블록 방향에서 비틀어도 끝은 끝면 가운데를 블록 방향으로 곧게 밀고, 블록 자리로 들어간 목은 옆 블록에서 떨어져 있다."""
    frame = push_frame(GEOM, KEY[0], sign, tower()[KEY])
    d = frame[:3, 0]
    side = np.cross((0.0, 0.0, 1.0), d)
    face = frame[:3, 3] - d * HALF[0]
    for at in (-pt.STAND_MM, 0.0, 38.0 + pt.SPARE_MM):
        T = pt.tool_pose(frame, at, 1, P.block.length, twist)
        axis = T[:3, 2]
        tip = T[:3, 3] + axis * pt.TIP_BELOW_TCP_MM * 1e-3
        assert float((tip - face) @ d) * 1e3 == pytest.approx(at)
        assert abs(float((tip - face) @ side)) * 1e3 <= 3.0
        assert float(np.cross(d, axis)[2]) == pytest.approx(math.sin(math.radians(twist)))
        assert float(T[2, 0]) == pytest.approx(1.0) and float(tip[2]) == pytest.approx(face[2])
        assert float(np.linalg.det(T[:3, :3])) == pytest.approx(1.0)
        for back in np.linspace(0.0, max(at, 0.0), 10):  # 블록 자리 안에 든 목 (폭 8 mm)
            middle = float((tip - axis * back * 1e-3 - face) @ side) * 1e3
            assert abs(middle) + 4.0 <= HALF[1] * 1e3 - 4.5


def test_foot_room_follows_the_twist() -> None:
    blocks = tower()
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    d = frame[:3, 0]
    side = np.cross((0.0, 0.0, 1.0), d)
    others = [T for k, T in blocks.items() if k != KEY]
    flat = pt.foot_room_mm(frame, others, HALF)
    for twist in (8.0, -8.0):  # 몸의 앞 모서리가 조금 먼저 닿는다
        assert flat - 2.0 < pt.foot_room_mm(frame, others, HALF, twist) < flat
    # 몸의 뒤가 옆으로 나간 쪽에 이웃 블록이 길게 나와 있으면 거기에 먼저 닿는다
    beside = next(
        i for i in (-1, 1) if (blocks[(KEY[0], i)][:3, 3] - blocks[KEY][:3, 3]) @ side > 0
    )
    out = moved(blocks, {(KEY[0], beside): -30.0}, d)
    others = [T for k, T in out.items() if k != KEY]
    assert pt.foot_room_mm(frame, others, HALF, -8.0) < flat - 6.0
    assert pt.foot_room_mm(frame, others, HALF, 8.0) > flat - 2.0


def test_world_moves_the_block_along_itself_when_the_tool_is_twisted() -> None:
    blocks = tower()
    keys = list(blocks)
    world = ToolWorld(dict(enumerate(blocks.values())), HALF, lambda i: keys[i])
    frame = push_frame(GEOM, KEY[0], 1, blocks[KEY])
    for at in (-5.0, 10.0, 21.0):
        tip = pt.tool_pose(frame, at, 1, P.block.length, 8.0)
        tip[:3, 3] += tip[:3, 2] * pt.TIP_BELOW_TCP_MM * 1e-3
        world.move(tip)
    gone = (world.blocks[keys.index(KEY)][:3, 3] - blocks[KEY][:3, 3]) * 1e3
    assert float(gone @ frame[:3, 0]) == pytest.approx(20.0, abs=0.1)  # 미끄러지는 휨 1 mm
    assert np.linalg.norm(gone) == pytest.approx(20.0, abs=0.1)


class Walled:
    """풀이는 늘 있고, 도구를 off_deg 넘게 비틀지 않으면 팔이 벽에 닿는 로봇."""

    def __init__(self, d: np.ndarray, off_deg: float) -> None:
        self.d = d
        self.off_deg = off_deg
        self.asked: list[object] = []

    def fk(self, q):
        from types import SimpleNamespace as Space

        return Space(xyz_mm=[0.0, 0.0, 0.0], quat_xyzw=[0.0, -(0.5**0.5), 0.0, 0.5**0.5])

    def ik(self, pose, *, near_deg=None, every=False):
        return [list(near_deg or [0.0] * 6)]

    def answer(self, q):
        from horilab_robot import Chain, Checked, StepChecked

        assert isinstance(q, Chain)
        self.asked.append(q)
        axis = q.steps[0].to.to_matrix()[:3, 2]  # type: ignore[union-attr]
        turned = math.degrees(math.acos(min(1.0, float(axis @ self.d))))
        if turned >= self.off_deg - 1e-6:
            return Checked(passed=True, steps=[StepChecked(ok=True)] * len(q.steps))
        return Checked(passed=False, steps=[StepChecked(ok=False, why="아래팔 ↔ 벽")])


@pytest.mark.parametrize(("off_deg", "twist"), [(0.0, 0.0), (3.0, 4.0), (6.0, 8.0), (20.0, None)])
def test_tool_is_twisted_only_as_much_as_the_arm_needs(
    tmp_path: Path, off_deg: float, twist: float | None
) -> None:
    """12-13 실물 자리 하나(-3.74°)에서는 도구를 블록 방향으로 곧게 두면 아래팔이 뒤쪽 벽의 안전 거리 안으로 들어간다."""
    frame = push_frame(GEOM, KEY[0], 1, tower()[KEY])
    robot = Walled(frame[:3, 0], off_deg)
    table = {"10/0/+": [{"q_deg": [0.0] * 6}]}
    arm = pt.ToolArm(robot, robot, None, P, table, tmp_path, lambda: False)  # type: ignore[arg-type]
    first = next(iter(arm.stands(frame, *KEY, 1, 38.0, lambda t: 44.0)), None)
    assert (None if first is None else abs(first.twist)) == twist
    assert all(q.start is not None and len(q.steps) >= 2 for q in robot.asked)  # type: ignore[attr-defined]


class Arm:
    """IK만 흉내 내는 로봇: 도구 끝점이 민 쪽으로 limit_mm 넘게 가면 관절 한계 밖이다."""

    def __init__(self, frame: np.ndarray, limit_mm: float) -> None:
        self.frame = frame
        self.limit_mm = limit_mm

    def ik(self, pose, *, near_deg=None, every=False):
        d = self.frame[:3, 0]
        face = self.frame[:3, 3] - d * HALF[0]
        tip = np.asarray(pose.xyz_mm) * 1e-3 + d * pt.TIP_BELOW_TCP_MM * 1e-3
        at = float((tip - face) @ d) * 1e3
        return [[at, 0.0, 0.0, 0.0, 0.0, 0.0]] if at <= self.limit_mm else []


def tool_arm(robot: object, tmp_path: Path) -> pt.ToolArm:
    return pt.ToolArm(None, robot, None, P, {}, tmp_path, lambda: False)  # type: ignore[arg-type]


@pytest.mark.parametrize(("limit_mm", "ok"), [(60.0, True), (30.0, False)])
def test_stand_is_used_only_when_the_whole_stroke_is_in_reach(
    tmp_path: Path, limit_mm: float, ok: bool
) -> None:
    """12-22 리허설: 7층을 28 mm 밀다 J4 한계에 걸려, 반쯤 나온 블록을 남겼다."""
    frame = push_frame(GEOM, KEY[0], 1, tower()[KEY])
    arm = tool_arm(Arm(frame, limit_mm), tmp_path)
    start = [-pt.STAND_FAR_MM, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert arm.stroke(start, frame, 1, 41.0) is ok


def test_grip_nearer_to_the_end_keeps_the_gripper_farther_from_the_tower() -> None:
    from jenga_skills.pull import grab_tool

    T = tower()[KEY].copy()
    d = push_frame(GEOM, KEY[0], 1, T)[:3, 0]
    T[:3, 3] += d * P.push.depth
    reach = [
        float(grab_tool(pt.grip_at(P, mm), GEOM, KEY[0], 1, 1, T, None)[:3, 3] @ d) * 1e3
        for mm in pt.GRIP_FROM_END_MM
    ]
    assert reach[0] - reach[1] == pytest.approx(5.0)
    assert min(pt.GRIP_FROM_END_MM) - P.grip.tip_half_width * 1e3 >= 4.0  # 손가락 끝이 블록 안


class Posed:
    """잰 끝점을 정해 준 로봇. 관절 각 q는 5 ms마다 다음 것이 된다 (읽은 수로 세면 PC가 바쁠 때 덜 움직인 것처럼 보인다)."""

    def __init__(self, T: np.ndarray, q: list[list[float]] | None = None) -> None:
        self.T = T
        self.q = q or [[0.0] * 6]
        self.start = time.monotonic()
        self.at = 0

    @property
    def state(self):
        from types import SimpleNamespace as Space

        from horilab_msgs import Pose

        pose = Pose.from_matrix(self.T)
        self.at = min(int((time.monotonic() - self.start) / 5e-3), len(self.q) - 1)
        q = self.q[self.at]
        tcp = Space(xyz_mm=pose.xyz_mm, quat_xyzw=pose.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=q))


def test_tip_depth_is_measured_from_the_joints_not_the_command(tmp_path: Path) -> None:
    """12-13 실물 기록: 걸음이 끝났다고 한 때 손끝은 명령보다 0.7 ~ 2.9 mm 뒤에 있다."""
    frame = push_frame(GEOM, KEY[0], 1, tower()[KEY])
    behind = pt.tool_pose(frame, 5.0, 1, P.block.length)  # 명령 7.4, 팔은 5.0에 있고 0.9 mm 낮다
    behind[:3, 3] += [0.0, 0.0, -0.9e-3]
    ahead, side, up = tool_arm(Posed(behind), tmp_path).tip_at(frame)
    assert ahead == pytest.approx(5.0, abs=0.01)
    assert side == pytest.approx(0.0, abs=0.01)
    assert up == pytest.approx(-0.9, abs=0.01)


def test_settle_waits_until_the_joints_stop(tmp_path: Path) -> None:
    creep = [[0.0, 1.0 - 0.05 * k, 0.0, 0.0, 0.0, 0.0] for k in range(20)]
    robot = Posed(np.eye(4), creep)
    arm = tool_arm(robot, tmp_path)
    assert arm.settle(window_s=0.05, limit_s=2.0, poll_s=0.005)
    assert robot.at == len(creep) - 1
    moving = Posed(np.eye(4), [[0.0, 0.2 * k, 0.0, 0.0, 0.0, 0.0] for k in range(10_000)])
    assert not tool_arm(moving, tmp_path).settle(window_s=0.05, limit_s=0.2, poll_s=0.005)
