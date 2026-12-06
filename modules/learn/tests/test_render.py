import numpy as np

from jenga_learn.render import Block, Camera, crop_box, fit, label_lines, render

HALF = np.array([0.075, 0.025, 0.018]) / 2
# 블록 하나가 책상(셀 원점)에 누웠고, 카메라가 30 cm 위에서 똑바로 내려다본다 (카메라 x = 셀 x, y = -셀 y, z = 아래)
BLOCK = Block(np.array([0.0, 0.0, 0.009]), np.eye(3))
DOWN = np.array([[1.0, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.3], [0, 0, 0, 1]])
CAMERA = Camera(DOWN, np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]))
SHAPE = (480, 640)


def test_a_block_seen_from_above_shows_only_its_top() -> None:
    drawn = render([BLOCK], HALF, CAMERA, SHAPE, (0.0, 0.0))
    assert [face["cls"] for face in drawn.faces] == [2]  # 옆면은 거의 옆으로 보여 그리지 않는다
    # 75 × 25 mm를 29.1 cm에서: 약 155 × 52화소
    assert 7000 < int((drawn.ids == 1).sum()) < 9000
    crop = crop_box(drawn)
    assert crop is not None
    [line] = label_lines(drawn, crop)
    assert line.startswith("2 ")


def test_the_tower_shift_is_found_from_the_depth_outline() -> None:
    # 깊이 윤곽은 탑을 (4, -3) mm 옮긴 자리에 있다
    outline = render([BLOCK], HALF, CAMERA, SHAPE, (0.004, -0.003)).ids > 0
    shift, iou = fit([BLOCK], HALF, CAMERA, outline)
    assert np.allclose(shift, (0.004, -0.003), atol=1e-6)
    assert iou > 0.99
