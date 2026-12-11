"""층 띠 셈: 돌려 세우기는 90°의 배수에서 화소를 그대로 옮기고, 띠 옮김은 알려 준 옮김을 버금 화소로 되찾고, 빗은 층
간격을 찾는다."""

import cv2
import numpy as np
import pytest

from horilab_vision.bands import comb, patch_shift, shift_1d, strip_windows, upright


def texture(shape: tuple[int, int] = (240, 400), seed: int = 3) -> np.ndarray:
    noise = np.random.default_rng(seed).uniform(0, 255, shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(noise, (0, 0), 2.0) * 2.0 - 128, 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("up", "corner"), [((0, -1), (0, 0)), ((0, 1), (399, 239)), ((1, 0), (0, 399))]
)
def test_upright_moves_pixels_exactly_for_quarter_turns(
    up: tuple[int, int], corner: tuple[int, int]
) -> None:
    """위가 장의 위(그대로), 아래(뒤집힘), 오른쪽(90°)일 때 원래 (0, 0) 화소가 돌린 장의 어디로 가는지와 값이 그대로인지."""
    img = texture()
    u = upright(img.shape, up)
    out = u.warp(img)
    x, y = (round(v) for v in u.points([0, 0])[0])
    assert (x, y) == corner
    assert out[y, x] == img[0, 0]
    assert np.allclose(u.back(u.points([[10.0, 20.0]])), [[10.0, 20.0]])
    assert out.shape[0] * out.shape[1] == img.shape[0] * img.shape[1]


def test_shift_1d_finds_a_subpixel_shift() -> None:
    x = np.arange(400, dtype=float)
    a = np.sin(x / 7.0) + 0.5 * np.sin(x / 3.1)
    b = np.interp(x - 4.3, x, a)
    du, score = shift_1d(a, b, 20)
    assert du == pytest.approx(4.3, abs=0.1) and score > 0.95


def test_windows_and_patches_follow_a_shift() -> None:
    a = texture()
    b = cv2.warpAffine(
        a,
        np.array([[1, 0, 3.5], [0, 1, -1.0]], np.float32),
        (400, 240),
        borderMode=cv2.BORDER_REFLECT,
    )
    wins = strip_windows(a, b, 80, 160, 40, 360, 60, 10, 4)
    assert len(wins) >= 5
    assert all(
        w.du == pytest.approx(3.5, abs=0.2) and w.dv == pytest.approx(-1.0, abs=0.2) for w in wins
    )
    du, dv, score = patch_shift(a, b, (150, 90, 230, 150), 10)
    assert (du, dv) == (pytest.approx(3.5, abs=0.2), pytest.approx(-1.0, abs=0.2)) and score > 0.9


def test_comb_finds_the_layer_pitch() -> None:
    edges = np.zeros(700)
    for y in np.arange(31.0, 700, 97.3):
        edges[int(y)] = 10.0
    fit = comb(edges, 92.0)
    assert fit.pitch == pytest.approx(97.3, abs=0.6)
    assert fit.lines[0] == pytest.approx(31.0, abs=1.0)
