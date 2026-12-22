"""탑을 보며 밀기의 판단 시험 (갈래 007): 렌즈 값으로 그린 깊이에서 블록마다 간 양을 읽는지, 걸음들을 맞게 가르는지.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_feel.py
"""

from __future__ import annotations

import math
import sys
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
    """가짜 탑을 1 mm씩 밀며 읽고 판단한다 (로봇 없이, 실제 판단 코드)."""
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
        at += pt.STEP_MM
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


def test_loose_block_that_drags_the_layers_above_is_left() -> None:
    judge, verdict = push_through(world_of({KEY: 1.0}, {KEY}))
    assert verdict == "dragged"
    assert judge.steps[-1].at_mm < 13.0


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
