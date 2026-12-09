"""가까운 보기 v1과 놓은 블록 재기를 그린 장면으로 본다: 책상에 누운 블록(하나, 붙은 셋, 홈 없는 밑면, 1 mm 띄워 놓은
둘)을 위에서 비스듬히 본 영상과 깊이를 광선으로 그린다."""

import math
from pathlib import Path

import numpy as np
import pytest

from jenga_perception.near import (
    BLOCK_L,
    BLOCK_W,
    EDGE,
    SLOT_C,
    SLOT_HL,
    SLOT_HW,
    TOP,
    Shot,
    accepted,
    depth_box,
    edge_fit,
    reject_reason,
    see_near,
    seg_blocks,
    yaw_gap_deg,
)
from jenga_perception.placed import Slot, measure_placed
from jenga_tower.params import load_params

K = np.array([[643.0, 0.0, 640.0], [0.0, 643.0, 360.0], [0.0, 0.0, 1.0]])
W, H = 1280, 720
CENTER = np.array([0.200, -0.180])
YAW = math.radians(30.0)
ACROSS = np.array([-math.sin(YAW), math.cos(YAW)])
PARAMS = Path(__file__).resolve().parents[3] / "params" / "jenga.toml"


def camera_pose() -> np.ndarray:
    """블록 위 140 mm에서 아래를 보되 10° 기운 카메라 (카메라 → 셀)."""
    tilt = math.radians(10.0)
    z = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    x = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = [CENTER[0] - 0.025, CENTER[1], TOP + 0.140]
    return T


def render(
    T: np.ndarray, centers: list[np.ndarray], yaw: float, grooved: bool = True
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """영상(회색), 깊이 [m], 블록마다 윗면 조각(bool). 블록 옆(깎은 모서리와 옆면)은 윗면보다 어둡고, 홈은 깊고 어둡다."""
    us, vs = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
    d = rays @ T[:3, :3].T

    def hit(z: float) -> tuple[np.ndarray, np.ndarray]:
        s = (z - T[2, 3]) / d[..., 2]
        return T[:3, 3] + s[..., None] * d, s  # 광선의 카메라 z가 1이라 s가 깊이다

    c, sn = math.cos(yaw), math.sin(yaw)

    def local(p: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = p[..., :2] - center
        return c * q[..., 0] + sn * q[..., 1], -sn * q[..., 0] + c * q[..., 1]

    top_p, top_z = hit(TOP)
    table_p, table_z = hit(0.0)
    _, groove_z = hit(TOP - 0.012)
    image = np.full((H, W), 110.0)
    depth = table_z.copy()
    faces, grooves, masks = [], [], []
    for center in centers:
        a, b = local(top_p, center)
        on_top = (np.abs(a) <= BLOCK_L / 2 - EDGE) & (np.abs(b) <= BLOCK_W / 2 - EDGE)
        da = np.maximum(np.abs(a) - SLOT_C, 0.0)
        in_groove = on_top & (da * da + b * b <= SLOT_HW * SLOT_HW) if grooved else on_top & False
        at, bt = local(table_p, center)
        under = (np.abs(at) <= BLOCK_L / 2) & (np.abs(bt) <= BLOCK_W / 2) & ~on_top
        image[under] = 150.0
        depth[under] = top_z[under]
        faces.append(on_top & ~in_groove)
        grooves.append(in_groove)
        masks.append(on_top)
    for face in faces:
        image[face] = 205.0
        depth[face] = top_z[face]
    for in_groove in grooves:
        image[in_groove] = 60.0
        depth[in_groove] = groove_z[in_groove]
    image += np.random.default_rng(0).normal(0.0, 2.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8), depth.astype(np.float32), masks


@pytest.fixture(scope="module")
def one() -> tuple[Shot, list[np.ndarray]]:
    T = camera_pose()
    image, depth, masks = render(T, [CENTER], YAW)
    return Shot(image, depth, T, K, TOP), masks


@pytest.fixture(scope="module")
def three() -> tuple[Shot, list[np.ndarray]]:
    """붙은 셋: 가운데가 과녁 (2026-12-08 막힌 장면)."""
    T = camera_pose()
    image, depth, masks = render(T, [CENTER + k * BLOCK_W * ACROSS for k in (-1, 0, 1)], YAW)
    return Shot(image, depth, T, K, TOP), masks


def tops(masks: list[np.ndarray]) -> list[tuple[np.ndarray, float]]:
    return [(m, 0.9) for m in masks]


def test_block_sizes_are_the_params_values() -> None:
    p = load_params(PARAMS)
    assert BLOCK_L == pytest.approx(p.block.length)
    assert BLOCK_W == pytest.approx(p.block.width)
    assert SLOT_HL == pytest.approx(p.groove.half_length)
    assert SLOT_HW == pytest.approx(p.groove.half_width)
    assert EDGE == pytest.approx(p.groove.chamfer)


def test_the_edge_fit_finds_the_groove_from_a_rough_guess(
    one: tuple[Shot, list[np.ndarray]],
) -> None:
    shot, _ = one
    e = edge_fit(shot, CENTER + np.array([0.0015, -0.0010]), YAW + math.radians(1.5))
    assert e["ok"], e
    assert np.linalg.norm(e["groove_xy"] - CENTER) < 0.0002
    assert yaw_gap_deg(e["yaw"], YAW) < 0.3
    assert not e["touch_side"] and not e["touch_end"]
    assert accepted(e)


def test_the_depth_box_finds_the_block_near_the_far_view_target(
    one: tuple[Shot, list[np.ndarray]],
) -> None:
    shot, _ = one
    g = depth_box(shot, CENTER + np.array([0.008, 0.004]), YAW + math.radians(6.0))
    assert g is not None
    assert np.linalg.norm(g.xy - CENTER) < 0.001
    assert yaw_gap_deg(g.yaw, YAW) < 1.0


def test_a_top_face_piece_gives_the_block_and_its_direction(
    one: tuple[Shot, list[np.ndarray]],
) -> None:
    shot, masks = one
    (g,) = seg_blocks(shot, tops(masks))
    assert np.linalg.norm(g.xy - CENTER) < 0.001
    assert yaw_gap_deg(g.yaw, YAW) < 1.0
    assert abs(g.size[0] - (BLOCK_L - 2 * EDGE)) < 0.002


def test_see_near_starts_from_the_top_face_piece(one: tuple[Shot, list[np.ndarray]]) -> None:
    shot, masks = one
    seen = see_near(shot, CENTER + np.array([0.006, -0.004]), YAW + math.radians(3.0), tops(masks))
    assert seen.found, seen.why
    assert seen.first == "seg"
    assert seen.groove_xy is not None and np.linalg.norm(seen.groove_xy - CENTER) < 0.0002


def test_see_near_falls_back_to_the_depth_box_without_pieces(
    one: tuple[Shot, list[np.ndarray]],
) -> None:
    shot, _ = one
    seen = see_near(shot, CENTER + np.array([0.006, -0.004]), YAW + math.radians(3.0), [])
    assert seen.found, seen.why
    assert seen.first == "depth"


def test_three_touching_blocks_keep_their_direction_from_the_pieces(
    three: tuple[Shot, list[np.ndarray]],
) -> None:
    """붙은 셋(75 × 75 mm 정사각형)도 조각마다 사각형을 맞추면 방향이 블록의 길이 쪽이다."""
    shot, masks = three
    found = seg_blocks(shot, tops(masks))
    assert len(found) == 3
    for g in found:
        assert yaw_gap_deg(g.yaw, YAW) < 1.0


def test_the_middle_of_three_touching_blocks_is_taken_by_its_groove(
    three: tuple[Shot, list[np.ndarray]],
) -> None:
    """이웃 윗면이 두 긴 변에 붙어 있으면 폭 쪽은 홈으로 낸다: 붙은 변으로 알고, 블록 가운데가 홈이다."""
    shot, masks = three
    seen = see_near(shot, CENTER + np.array([0.004, 0.003]), YAW + math.radians(2.0), tops(masks))
    assert seen.found, seen.why
    assert seen.fit["touch_side"] and not seen.fit["touch_end"]
    assert seen.fit["touch"]["+b"] > 0.9 and seen.fit["touch"]["-b"] > 0.9
    assert seen.groove_xy is not None and np.linalg.norm(seen.groove_xy - CENTER) < 0.0003
    assert seen.block_xy is not None and np.linalg.norm(seen.block_xy - CENTER) < 0.0003


def test_a_touching_side_lets_the_outline_slip_only_across(
    three: tuple[Shot, list[np.ndarray]],
) -> None:
    """받는 조건: 붙은 축의 차는 2.5 mm까지, 붙지 않은 축은 12-07 그대로 1.0 mm."""
    base = {"ok": True, "info_groove": [80.0, 110.0], "outer_n": 360, "touch_side": True}
    assert reject_reason({**base, "groove_off_block_mm": [0.0, 1.9]}) is None
    assert reject_reason({**base, "groove_off_block_mm": [0.0, 2.7]}) == "off_center"
    assert reject_reason({**base, "groove_off_block_mm": [1.2, 0.0]}) == "off_center"
    assert (
        reject_reason({**base, "touch_side": False, "groove_off_block_mm": [0.0, 1.9]})
        == "off_center"
    )


def test_a_block_without_a_groove_is_not_taken() -> None:
    """뒤집힌 블록(점 없는 밑면, 홈 없음): 둘레는 맞지만 홈 가장자리가 없어 받지 않는다 (2026-12-08 판의 3장)."""
    T = camera_pose()
    image, depth, masks = render(T, [CENTER], YAW, grooved=False)
    seen = see_near(Shot(image, depth, T, K, TOP), CENTER, YAW, tops(masks))
    assert not seen.found
    assert seen.why in ("groove_edges", "groove_weak")


def test_a_block_far_from_the_target_is_another_block(one: tuple[Shot, list[np.ndarray]]) -> None:
    shot, masks = one
    seen = see_near(shot, CENTER + 0.020 * ACROSS, YAW, tops(masks))
    assert not seen.found
    assert seen.why == "far_from_target"


def test_a_placed_block_is_measured_against_its_neighbour_in_the_same_photo() -> None:
    """이웃 옆에 1 mm 띄워 놓으려다 길이 쪽 +0.6 mm, 가로 쪽 -0.8 mm(이웃 쪽)로 놓인 블록: 같은 사진에서 겨눈 차를 빼면
    그 어긋남이 나온다. 틈이 0.2 mm라 맞댄 변은 붙은 변으로 보고 그 축은 홈으로 잰다."""
    along = np.array([math.cos(YAW), math.sin(YAW)])
    aim_n = CENTER - 0.013 * ACROSS
    aim_p = CENTER + 0.013 * ACROSS  # 가운데 사이 26 mm = 폭 25 + 틈 1
    real_p = aim_p + 0.0006 * along - 0.0008 * ACROSS
    T = camera_pose()
    image, depth, _ = render(T, [aim_n, real_p], YAW)
    seen = measure_placed(
        Shot(image, depth, T, K, TOP), Slot(aim_p, YAW, "놓은 것"), [Slot(aim_n, YAW, "이웃")]
    )
    assert seen.found, seen.why
    assert seen.in_photo_mm is not None
    assert seen.in_photo_mm[0] == pytest.approx(0.6, abs=0.25)
    assert seen.in_photo_mm[1] == pytest.approx(-0.8, abs=0.25)
    assert seen.in_photo_deg is not None and abs(seen.in_photo_deg) < 0.3
    assert seen.fit["touch_side"]
