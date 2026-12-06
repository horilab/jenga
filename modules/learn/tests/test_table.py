import numpy as np

from jenga_learn.render import Block, Camera, render
from jenga_learn.table import View, fit_view, label_view

BLOCK = (0.075, 0.025, 0.018)
HALF = np.array(BLOCK) / 2
K = np.array([[320.0, 0, 320], [0, 320, 180], [0, 0, 1]])
SHAPE = (360, 640)
# 카메라가 집는 자리 가운데 30 cm 위에서 5° 기울어 내려다본다 (카메라 x ≈ 셀 x, y ≈ -셀 y, z ≈ 아래)
TILT = np.radians(5)
R_DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]]) @ np.array(
    [[1, 0, 0], [0, np.cos(TILT), -np.sin(TILT)], [0, np.sin(TILT), np.cos(TILT)]]
)
POSE = np.eye(4)
POSE[:3, :3] = R_DOWN
POSE[:3, 3] = [0.17, -0.17, 0.30]


def flat(x: float, y: float, yaw_deg: float) -> Block:
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return Block(np.array([x, y, BLOCK[2] / 2]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))


def side_up(x: float, y: float, yaw_deg: float) -> Block:
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    x_axis = np.array([c, s, 0.0])
    y_axis = np.array([0.0, 0.0, 1.0])
    return Block(
        np.array([x, y, BLOCK[1] / 2]), np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)], 1)
    )


BLOCKS = [flat(0.15, -0.14, 20), flat(0.21, -0.19, 100), side_up(0.13, -0.21, -35)]


def scene(blocks: list[Block], lump: Block | None = None) -> View:
    """책상(셀 z = 0) 위 블록의 깊이와 왼쪽 눈 영상 (책상 60, 블록 220). lump는 30 × 30 mm 덩어리."""
    drawn = render(blocks, HALF, Camera(POSE, K), SHAPE, (0.0, 0.0))
    assert drawn.depth is not None
    if lump is not None:
        other = render([lump], np.array([0.015, 0.015, 0.009]), Camera(POSE, K), SHAPE, (0, 0))
        assert other.depth is not None
        drawn = type(drawn)(
            np.maximum(drawn.ids, other.ids), drawn.faces, np.minimum(drawn.depth, other.depth)
        )
        assert drawn.depth is not None
    h, w = SHAPE
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
    world = rays @ R_DOWN.T  # 셀 쪽 방향, z가 1인 광선마다
    t = -POSE[2, 3] / world[..., 2]  # 책상까지의 카메라 z
    depth = np.minimum(t, drawn.depth).astype(np.float32)
    ir = np.where(drawn.ids > 0, 220, 60).astype(np.uint8)
    arm = POSE.copy()
    arm[:3, 3] += [0.008, -0.006, 0.004]  # 팔이 아는 자세는 몇 mm 틀린다
    return View(ir, depth, K, arm)


def in_camera(block: Block) -> tuple[np.ndarray, float]:
    inv = np.linalg.inv(POSE)
    center = inv[:3, :3] @ block.center + inv[:3, 3]
    x = inv[:3, :3] @ block.rotation[:, 0]
    return center, float(np.degrees(np.arctan2(x[1], x[0])) % 180)


def test_blocks_on_the_table_are_found_in_camera_coordinates() -> None:
    view = scene(BLOCKS)
    vf = fit_view(view, np.zeros(SHAPE, bool), BLOCK)
    assert abs(vf.plane.d - 0.30 * np.cos(TILT)) < 0.002
    assert sorted(f.band for f in vf.fits) == ["flat", "flat", "side-up"]
    for block in BLOCKS:
        center, yaw = in_camera(block)
        best = min(vf.fits, key=lambda f: np.linalg.norm(f.center - center))
        assert np.linalg.norm(best.center - center) < 0.002
        found = float(np.degrees(np.arctan2(best.R[1, 0], best.R[0, 0])) % 180)
        assert min(abs(found - yaw), 180 - abs(found - yaw)) < 2.0


def test_a_raised_thing_that_is_not_a_block_is_covered_and_left_out() -> None:
    clean = label_view(scene(BLOCKS), np.zeros(SHAPE, bool), BLOCK)
    assert clean.masked == 0 and clean.fit > 0.85 and len(clean.lines) >= 3
    # 블록 윗면 높이의 30 × 30 mm 덩어리 (블록이 아니다): 사진에서 덮고 정답에 넣지 않는다
    lump = Block(np.array([0.22, -0.11, 0.009]), np.eye(3))
    odd = label_view(scene(BLOCKS, lump), np.zeros(SHAPE, bool), BLOCK)
    assert odd.masked > 0 and len(odd.lines) == len(clean.lines)
