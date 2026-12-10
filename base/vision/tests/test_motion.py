"""같은 자세 두 장의 움직임: 카메라가 조금 옮겨진 것은 빼고, 옮긴 영역만 그 양으로 나온다."""

import cv2
import numpy as np

from horilab_vision.motion import same_pose_motion, still

FX = 650.0
Z = 0.1  # m: 1 화소 = 0.1538 mm
MM_PX = Z / FX * 1000.0


def texture(seed: int = 0, shape: tuple[int, int] = (360, 640)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0, 255, shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 1.5) * 1.8 - 100, 0, 255).astype(np.uint8)


def shifted(img: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(
        img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


def test_a_moved_region_comes_out_in_mm_and_the_camera_shift_does_not() -> None:
    before = texture()
    camera = shifted(before, 0.4, -0.3)  # 카메라가 조금 다르게 섰다
    box = (slice(120, 220), slice(260, 400))
    depth = np.full(before.shape, Z, np.float32)
    for px in (0.65, 2.0, 6.5):  # 0.1, 0.31, 1.0 mm
        after = camera.copy()
        after[box] = shifted(camera, px)[box]
        m = same_pose_motion(before, after, depth, FX)
        assert m is not None and m.residual_px[0] < 0.2
        inner = np.zeros(before.shape, bool)
        inner[130:210, 275:385] = True
        got = float(np.median(m.mm[..., 0][inner & m.valid]))
        assert abs(got - px * MM_PX) < 0.03 + 0.05 * px * MM_PX
        outside = m.valid.copy()
        outside[90:250, 220:440] = False
        assert float(np.median(np.abs(m.mm[outside]))) < 0.02


def test_still_tells_a_moved_camera() -> None:
    img = texture(1)
    assert still(img, img.copy())
    assert not still(img, shifted(img, 6.0, 4.0))


def test_too_few_points_is_unknown() -> None:
    flat = np.full((360, 640), 128, np.uint8)
    assert same_pose_motion(flat, flat, np.full(flat.shape, Z, np.float32), FX) is None
