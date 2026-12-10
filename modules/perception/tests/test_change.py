"""바뀜 보고: 나란히 선 두 블록의 끝면 가운데 하나만 옮기면 그 블록만 그 양으로 나온다. Look before·change 답하기."""

from collections.abc import Iterator

import cv2
import numpy as np
import pytest

from horilab_msgs import Pose
from horilab_vision.render import Block, Camera, render
from jenga_msgs import Look, SceneBlock, SceneState
from jenga_perception.change import ChangeLooks, Shot, moves_between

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


def moved_right(before: np.ndarray) -> np.ndarray:
    """오른쪽 블록(장면 번호 9)의 면만 PX 옮긴 장 (움직인 곳이 장의 작은 몫이어야 카메라 맞춤이 가만있는 곳을 따른다)."""
    moved = cv2.warpAffine(
        before,
        np.array([[1, 0, PX], [0, 1, 0]], np.float32),
        (640, 360),
        borderMode=cv2.BORDER_REFLECT,
    )
    drawn = render(
        [Block(T[:3, 3], T[:3, :3]) for _, T in BLOCKS], HALF, Camera(np.eye(4), K), (360, 640)
    )
    right = np.isin(drawn.ids, [k for k, f in enumerate(drawn.faces, start=1) if f["block"] == 1])
    return np.where(right, moved, before).astype(np.uint8)


def test_only_the_moved_block_comes_out() -> None:
    before = texture()
    depth = np.zeros(before.shape, np.float32)  # 깊이가 없어도 그린 면까지의 거리로 mm를 낸다
    got = moves_between(before, moved_right(before), depth, K, np.eye(4), BLOCKS, HALF)
    assert got is not None
    by = {m.block: m for m in got}
    assert set(by) == {7, 9}
    assert abs(by[9].u_mm - PX * Z / FX * 1000) < 0.03
    assert abs(by[7].u_mm) < 0.02 and abs(by[7].v_mm) < 0.02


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


def test_change_answers_against_the_held_before_shot() -> None:
    a = texture()
    b = moved_right(a)
    shots = FakeShots([shot(a, a, a), shot(b, b, t_ms=2000)])
    looks = ChangeLooks(shots, HALF, match=0.03, match_min=0.5)
    before = looks.answer(Look(view="v", what="before"))
    assert before.still and before.t_ms == 1000 and not before.warnings
    seen = looks.answer(Look(view="v", what="change", scene=scene()))
    assert seen.t_ms == 2000 and seen.still and not seen.warnings
    by = {m.block: m for m in seen.moves}
    assert abs(by[9].u_mm - PX * Z / FX * 1000) < 0.03 and abs(by[7].u_mm) < 0.02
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
