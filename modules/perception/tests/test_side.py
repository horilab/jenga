"""옆 보기 읽기: 가짜 탑 장에서 팔 셈 카메라가 틀려도 층 띠를 바르게 짝짓고, 과녁만 민 것, 층 안의 한 블록만 민 것, 탑이
통째로 밀린 것을 가른다 (12-11 실물 장으로 한 확인은 `build/step0-2026-12-11/`의 C1·C2)."""

import numpy as np
import pytest

from jenga_perception.side import block_moves, read_side, side_fix, side_moves
from jenga_perception.synth import look_at, stripes_for, tower, tower_image

HALF = np.array([0.0375, 0.0125, 0.009])
K = np.array([[650.0, 0.0, 640.0], [0.0, 650.0, 360.0], [0.0, 0.0, 1.0]])
SHAPE = (720, 1280)
BLOCKS = tower(8)
STRIPES = stripes_for([i for i, _ in BLOCKS], HALF)
ZC = 4.5 * 18.17
GRIPPER = (0, 0, 360, 720)
TARGET = 3 * 4 + 0  # 5층 −1: 카메라 쪽 바깥 블록, 긴 옆면이 보인다
SIDE_NEIGHBOR = 3 * 5 + 1  # 6층 가운데: 끝면이 보인다


def moved(changes: dict[int, tuple[float, float, float]]) -> list[tuple[int, np.ndarray]]:
    out = []
    for i, T in BLOCKS:
        T = T.copy()
        if i in changes:
            T[:3, 3] += np.asarray(changes[i]) / 1000.0
        out.append((i, T))
    return out


def image(blocks: list[tuple[int, np.ndarray]], cam: np.ndarray, seed: int) -> np.ndarray:
    return tower_image(blocks, HALF, K, cam, SHAPE, STRIPES, gripper=GRIPPER, seed=seed)


@pytest.mark.parametrize("up", [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
def test_layers_are_found_and_matched_even_with_a_wrong_arm_camera(
    up: tuple[float, float, float],
) -> None:
    """팔 셈 카메라가 4 mm 위·3 mm 옆으로 틀려도 층 띠는 장에서 찾고 층 차례가 맞는다. 장이 뒤집혀 있어도(12-11 뒤 80 mm
    보기) 같다."""
    cam = look_at((0, -160, ZC), (0, 0, ZC), up)
    approx = cam.copy()
    approx[:3, 3] += [0.003, 0.0, 0.004]
    side = read_side(image(BLOCKS, cam, 1), K, approx, BLOCKS, HALF)
    assert side is not None
    assert abs(side.px_per_mm - 650.0 / 122.5) < 0.1  # 탑 옆면까지 122.5 mm
    assert abs(side.shift_v_px / side.px_per_mm) == pytest.approx(4.0, abs=0.8)
    kinds = {b.layer: b.ends for b in side.bands}
    assert {3, 4, 5, 6, 7} <= set(kinds)
    assert all(kinds[L] == (L % 2 == 0) for L in kinds)  # 짝수 층은 끝면, 홀수 층은 긴 옆면
    band = side.band(5)
    assert band is not None and band.blocks == (TARGET,)
    # 팔 셈 카메라가 4 mm 높으면 장에서 탑이 4 mm 높게 보인다: 트윈을 4 mm 올리면 손가락(같은 팔)이 과녁 층 가운데로 간다
    assert side.scale_ratio == pytest.approx(1.0, abs=0.05)
    fix = side_fix(side)
    assert fix is not None
    assert fix.source == "bands" and fix.shift_mm[2] == pytest.approx(4.0, abs=0.8)
    assert fix.held([0.0, 0.0, 1.0]) == pytest.approx(1.0) and fix.held([1.0, 0.0, 0.0]) == 0.0


def test_only_the_pushed_block_and_a_dragged_neighbor_come_out() -> None:
    """과녁(5층 −1)을 길이 쪽으로 3 mm, 6층 가운데 블록만 1 mm 밀면 5층 띠는 3 mm, 6층은 그 블록만 1 mm, 나머지는 0이다."""
    cam = look_at((0, -160, ZC), (0, 0, ZC))
    side = read_side(image(BLOCKS, cam, 1), K, cam, BLOCKS, HALF)
    assert side is not None
    after = image(moved({TARGET: (3.0, 0.0, 0.0), SIDE_NEIGHBOR: (1.0, 0.0, 0.0)}), cam, 2)
    m = side_moves(side, after)
    by = {b.layer: b for b in m.bands}
    assert abs(abs(m.mm(by[5].du_px)) - 3.0) < 0.1
    assert by[6].spread_px / m.px_per_mm == pytest.approx(1.0, abs=0.15)
    for L in (3, 4, 7, 8):
        if L in by:
            assert abs(m.mm(by[L].du_px)) < 0.1
    blocks = {b.block: b for b in block_moves(side, m)}
    assert abs(np.hypot(blocks[TARGET].u_mm, blocks[TARGET].v_mm) - 3.0) < 0.1
    assert abs(np.hypot(blocks[SIDE_NEIGHBOR].u_mm, blocks[SIDE_NEIGHBOR].v_mm) - 1.0) < 0.15
    assert abs(np.hypot(blocks[SIDE_NEIGHBOR - 1].u_mm, blocks[SIDE_NEIGHBOR - 1].v_mm)) < 0.1


def test_a_tower_moved_as_a_whole_moves_every_layer_alike() -> None:
    """탑이 통째로 2 mm 밀리면 모든 층이 같이 2 mm다 (카메라가 밀린 것과 한 장으로는 못 가른다: 판단이 먼 보기로 가른다)."""
    cam = look_at((0, -160, ZC), (0, 0, ZC))
    side = read_side(image(BLOCKS, cam, 1), K, cam, BLOCKS, HALF)
    assert side is not None
    m = side_moves(side, image(moved({i: (2.0, 0.0, 0.0) for i, _ in BLOCKS}), cam, 3))
    values = [m.mm(b.du_px) for b in m.bands if np.isfinite(b.du_px)]
    assert len(values) >= 5
    assert max(values) - min(values) < 0.15 and abs(abs(np.median(values)) - 2.0) < 0.1
