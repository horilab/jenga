"""바뀜 보고의 Look before·change 답하기: 가짜 탑 장에서 과녁만 민 것이 그 블록의 움직임으로 나온다 (셈 자체의 시험은
`test_side.py`)."""

from collections.abc import Iterator

import cv2
import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Look, SceneBlock, SceneState
from jenga_perception.change import ChangeLooks, Shot
from jenga_perception.synth import look_at, stripes_for, tower, tower_image

FX = 650.0
K = np.array([[FX, 0.0, 320.0], [0.0, FX, 180.0], [0.0, 0.0, 1.0]])
HALF = np.array([0.0375, 0.0125, 0.009])
# 블록 길이(x)를 카메라 광축으로, 폭(y)을 장 가로로: 끝면이 카메라를 본다
ROT = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
Z = 0.1  # 끝면까지 [m]
PX = 3.0  # 옮긴 양 [화소] = 0.46 mm


def texture(shape: tuple[int, int] = (360, 640)) -> np.ndarray:
    noise = np.random.default_rng(3).uniform(0, 255, shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 1.5) * 1.8 - 100, 0, 255).astype(np.uint8)


def pose(x: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = ROT
    T[:3, 3] = (x, 0.0, Z + HALF[0])
    return T


BLOCKS = [(7, pose(-0.0125)), (9, pose(0.0125))]


def shot(*grays: np.ndarray, t_ms: int = 1000) -> Shot:
    depth = np.full(grays[0].shape, Z, np.float32)
    return Shot(
        grays=tuple(grays),
        depths=tuple(depth for _ in grays),
        K=K,
        T_cam=np.eye(4),
        t_ms=t_ms,
        frames=tuple(str(t_ms + k) for k in range(len(grays))),
    )


class FakeShots:
    """정해 둔 장을 차례로 낸다."""

    def __init__(self, shots: list[Shot]) -> None:
        self._shots: Iterator[Shot] = iter(shots)
        self.tags: list[str] = []

    def __call__(self, count: int, tag: str) -> Shot:
        self.tags.append(tag)
        return next(self._shots)


def scene() -> SceneState:
    return SceneState(
        t_ms=0,
        blocks=[
            SceneBlock(
                id=i,
                pose=Pose.from_matrix(T),
                sigma_mm=1.0,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
            )
            for i, T in BLOCKS
        ],
    )


TOWER = tower(8)
TK = np.array([[650.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]])
CAM = look_at((0, -160, 4.5 * 18.17), (0, 0, 4.5 * 18.17))
TARGET = 12  # 5층 −1


def tower_shot(pushed_mm: float, t_ms: int, count: int) -> Shot:
    blocks = [(i, T.copy()) for i, T in TOWER]
    for i, T in blocks:
        if i == TARGET:
            T[0, 3] += pushed_mm / 1000.0
    stripes = stripes_for([i for i, _ in TOWER], HALF)
    grays = tuple(
        tower_image(
            blocks, HALF, TK, CAM, (720, 1280), stripes, gripper=(0, 0, 360, 720), seed=t_ms + k
        )
        for k in range(count)
    )
    depth = np.zeros(grays[0].shape, np.float32)
    return Shot(
        grays,
        tuple(depth for _ in grays),
        TK,
        CAM,
        t_ms,
        tuple(str(t_ms + k) for k in range(count)),
    )


def tower_scene() -> SceneState:
    return SceneState(
        t_ms=0,
        blocks=[
            SceneBlock(
                id=i,
                pose=Pose.from_matrix(T),
                sigma_mm=1.0,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
            )
            for i, T in TOWER
        ],
    )


def test_change_answers_against_the_held_before_shot() -> None:
    """앞 장을 잡아 둘 때 옆 보기로 읽고, 과녁을 2.5 mm 민 뒤 장에서 그 블록만 2.5 mm로 나온다."""
    shots = FakeShots([tower_shot(0.0, 1000, 3), tower_shot(2.5, 2000, 2)])
    looks = ChangeLooks(shots, HALF, match=0.03, match_min=0.5)
    before = looks.answer(Look(view="v", what="before", scene=tower_scene()))
    assert before.still and before.t_ms == 1000 and "moving" not in before.warnings
    assert looks.sides["v"] is not None
    seen = looks.answer(Look(view="v", what="change", scene=tower_scene()))
    assert seen.t_ms == 2000 and seen.still and "unaligned" not in seen.warnings
    by = {m.block: m for m in seen.moves}
    assert abs(np.hypot(by[TARGET].u_mm, by[TARGET].v_mm) - 2.5) < 0.1
    others = [np.hypot(m.u_mm, m.v_mm) for m in seen.moves if m.block != TARGET]
    assert others and max(others) < 0.1
    assert shots.tags == ["v/before", "v/change"]


def test_before_waits_until_the_shots_stop_moving() -> None:
    a = texture()
    shifted = np.roll(a, 40, axis=1)  # 카메라가 아직 흔들린다
    shots = FakeShots([shot(a, shifted, a), shot(a, a, a)])
    seen = ChangeLooks(shots, HALF, match=0.03, match_min=0.5).answer(Look(view="v", what="before"))
    assert seen.still and len(shots.tags) == 2


def test_a_flat_change_is_unaligned_and_a_change_needs_a_before() -> None:
    flat = np.full((360, 640), 128, np.uint8)
    looks = ChangeLooks(
        FakeShots([shot(flat, flat, flat), shot(flat, flat)]), HALF, match=0.03, match_min=0.5
    )
    with pytest.raises(ValueError):
        looks.answer(Look(view="v", what="change", scene=scene()))
    looks.answer(Look(view="v", what="before"))
    seen = looks.answer(Look(view="v", what="change", scene=scene()))
    assert "unaligned" in seen.warnings and seen.moves == []


def depth_shot(depth: float, t_ms: int = 1000) -> Shot:
    """끝면까지 깊이가 depth [m]인 (0이면 깊이가 없는) 장 셋."""
    a = texture()
    d = np.full(a.shape, depth, np.float32)
    return Shot(
        grays=(a, a, a),
        depths=(d, d, d),
        K=K,
        T_cam=np.eye(4),
        t_ms=t_ms,
        frames=("1", "2", "3"),
    )


def test_before_with_a_scene_says_how_well_the_twin_was_seen() -> None:
    """장면이 있으면 앞 장도 잘 보였나를 잰다: 깊이가 트윈 끝면과 맞으면 맞는 몫 1이고, 실제가 4 mm 멀면 그 차가
    나온다. 깊이가 없으면(12-10 그리퍼 톡 자세처럼) depth_sparse다."""
    looks = ChangeLooks(
        FakeShots([depth_shot(Z), depth_shot(Z + 0.004), depth_shot(0.0)]),
        HALF,
        match=0.03,
        match_min=0.5,
    )
    good = looks.answer(Look(view="v", what="before", scene=scene()))
    q = good.quality
    assert q is not None and q.pixels > 1000 and q.depth_read == 1.0 and q.depth_match == 1.0
    assert q.depth_offset_mm is not None and abs(q.depth_offset_mm) < 0.01
    assert q.distance_mm is not None and abs(q.distance_mm - Z * 1000) < 0.01
    assert "depth_sparse" not in good.warnings
    assert good.fix is not None and np.allclose(good.fix.shift_mm, 0.0, atol=0.01)
    far = looks.answer(Look(view="v", what="twin", scene=scene()))
    assert far.quality is not None and far.quality.depth_offset_mm is not None
    assert abs(far.quality.depth_offset_mm - 4.0) < 0.01
    # 끝면이 카메라를 본다 (블록 x = 카메라 z): 트윈을 카메라에서 4 mm 멀리 옮기면 맞는다
    assert far.fix is not None and abs(far.fix.shift_mm[2] - 4.0) < 0.05
    assert far.fix.held([0.0, 0.0, 1.0]) > 0.99
    blind = looks.answer(Look(view="v", what="before", scene=scene()))
    assert blind.quality is not None and blind.quality.depth_read == 0.0
    assert blind.quality.depth_match == 0.0 and "depth_sparse" in blind.warnings
    assert blind.fix is None
    assert "v" in looks.before


def test_without_a_scene_there_is_no_quality() -> None:
    looks = ChangeLooks(FakeShots([depth_shot(0.0)]), HALF, match=0.03, match_min=0.5)
    seen = looks.answer(Look(view="v", what="before"))
    assert seen.quality is None and not seen.warnings
