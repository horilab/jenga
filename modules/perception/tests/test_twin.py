"""장 하나로 트윈 맞추기: 실제 탑이 트윈에서 옮겨 있으면 장이 잡아 주는 쪽의 옮김을 찾는다."""

import numpy as np

from horilab_vision.render import Block, Camera, render
from jenga_perception.twin import twin_fix

HALF = np.array([0.075, 0.025, 0.015]) / 2
K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])


def tower(layers: int = 4) -> list[np.ndarray]:
    """세 블록씩, 층마다 90° 돌린 탑 (가운데 원점, 책상 z 0)."""
    out = []
    for k in range(layers):
        yaw = 0.0 if k % 2 == 0 else np.pi / 2
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        for i in (-1, 0, 1):
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = R @ np.array([0.0, i * 0.025, 0.0]) + np.array(
                [0.0, 0.0, 0.0075 + 0.015 * k]
            )
            out.append(T)
    return out


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """카메라 → 셀: z가 target을 본다, 장의 아래(y)가 셀 아래쪽."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def seen_depth(blocks: list[np.ndarray], T_cam: np.ndarray) -> np.ndarray:
    drawn = render(
        [Block(T[:3, 3], T[:3, :3]) for T in blocks], HALF, Camera(T_cam, K), (720, 1280)
    )
    assert drawn.depth is not None
    return np.where(np.isfinite(drawn.depth), drawn.depth, 0.0).astype(np.float32)


def moved(blocks: list[np.ndarray], mm: list[float]) -> list[np.ndarray]:
    out = []
    for T in blocks:
        U = T.copy()
        U[:3, 3] += np.asarray(mm) / 1000.0
        out.append(U)
    return out


def test_a_corner_view_finds_the_whole_shift() -> None:
    """모서리에서 비스듬히 위로 보면 두 옆면과 윗면이 보여 세 쪽이 다 잡힌다."""
    twin = tower()
    real = moved(twin, [6.0, -4.0, 2.0])
    T_cam = look_at(np.array([0.16, 0.13, 0.16]), np.array([0.0, 0.0, 0.03]))
    fix = twin_fix(seen_depth(real, T_cam), K, T_cam, twin, HALF, match=0.03)
    assert fix is not None and fix.points > 1000 and fix.rms_mm < 0.1
    assert np.allclose(fix.shift_mm, [6.0, -4.0, 2.0], atol=0.2)
    for axis in np.eye(3):
        assert fix.held(list(axis)) > 0.1


def test_a_side_on_view_only_holds_the_face_normal() -> None:
    """옆면 하나를 바로 보면 그 법선 쪽(x)만 잡히고, 다른 쪽 옮김은 모른다 (0에 둔다)."""
    twin = tower()
    real = moved(twin, [-8.0, 3.0, 0.0])
    T_cam = look_at(np.array([0.15, 0.0, 0.03]), np.array([0.0, 0.0, 0.03]))
    fix = twin_fix(seen_depth(real, T_cam), K, T_cam, twin, HALF, match=0.03)
    assert fix is not None
    assert abs(fix.shift_mm[0] + 8.0) < 0.2
    assert fix.held([1.0, 0.0, 0.0]) > 0.95 and fix.held([0.0, 1.0, 0.0]) < 0.05
    assert abs(fix.shift_mm[1]) < 1.0


def test_no_depth_no_fix() -> None:
    twin = tower()
    T_cam = look_at(np.array([0.15, 0.0, 0.03]), np.array([0.0, 0.0, 0.03]))
    assert twin_fix(np.zeros((720, 1280), np.float32), K, T_cam, twin, HALF, match=0.03) is None
