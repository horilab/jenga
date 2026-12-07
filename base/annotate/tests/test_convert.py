"""정답 꼴 바꾸기: 왕복이 글자 그대로 같고, 마스크와 사각형이 다각형이 되고, 화소 차이가 알려진 값과 맞는다."""

from types import SimpleNamespace

import numpy as np
from cvat_sdk.masks import encode_mask

from horilab_annotate.convert import (
    Polygon,
    class_masks,
    difference,
    polygons_to_yolo,
    shape_to_polygons,
    shapes_to_polygons,
    yolo_to_polygons,
)

CLASSES = ("end", "side", "top")


def label_text(rng: np.random.Generator, lines: int) -> str:
    """정답 그리기 단계와 같은 꼴의 글 (소수 다섯 자리, 줄 사이 \\n, 끝에 줄바꿈 없음)."""
    out = []
    for _ in range(lines):
        values = rng.integers(0, 100_001, size=2 * int(rng.integers(3, 12))) / 100_000
        out.append(f"{rng.integers(0, 3)} " + " ".join(f"{v:.5f}" for v in values))
    return "\n".join(out)


def test_yolo_to_pixels_and_back_is_the_same_text() -> None:
    rng = np.random.default_rng(0)
    for width, height in [(431, 377), (1280, 720), (97, 613), (1, 1)]:
        for _ in range(200):
            text = label_text(rng, int(rng.integers(1, 6)))
            assert polygons_to_yolo(yolo_to_polygons(text, width, height), width, height) == text


def test_lines_with_too_few_points_are_skipped() -> None:
    assert yolo_to_polygons("0 0.1 0.1 0.2 0.2\n1 0.1 0.1 0.2 0.2 0.3 0.1", 100, 100) == [
        Polygon(1, [10.0, 10.0, 20.0, 20.0, 30.0, 10.0])
    ]


def test_a_mask_becomes_its_outline() -> None:
    bitmap = np.zeros((60, 80), bool)
    bitmap[10:30, 20:50] = True
    encoded = encode_mask(bitmap)
    polygons = shape_to_polygons("mask", encoded, 80, 60)
    assert polygons is not None and len(polygons) == 1
    text = polygons_to_yolo([Polygon(0, polygons[0])], 80, 60)
    back = class_masks(text, 80, 60, 1)[0]
    assert (back & bitmap).sum() / (back | bitmap).sum() > 0.9


def test_two_pieces_of_a_mask_give_two_polygons_and_specks_are_dropped() -> None:
    bitmap = np.zeros((60, 80), bool)
    bitmap[5:20, 5:20] = True
    bitmap[30:50, 40:70] = True
    bitmap[55, 2] = True  # 한 화소짜리 티끌
    polygons = shape_to_polygons("mask", encode_mask(bitmap), 80, 60)
    assert polygons is not None and len(polygons) == 2


def test_rectangles_become_four_corners_and_other_shapes_are_skipped() -> None:
    assert shape_to_polygons("rectangle", [1, 2, 11, 22], 100, 100) == [
        [1, 2, 11, 2, 11, 22, 1, 22]
    ]
    assert shape_to_polygons("points", [1, 2], 100, 100) is None
    shapes = [
        SimpleNamespace(id=2, type="points", points=[1.0, 2.0], label_id=7),
        SimpleNamespace(id=1, type="polygon", points=[0.0, 0.0, 9.0, 0.0, 9.0, 9.0], label_id=7),
        SimpleNamespace(id=3, type="polygon", points=[0.0, 0.0, 9.0, 0.0, 9.0, 9.0], label_id=99),
    ]
    polygons, skipped = shapes_to_polygons(shapes, {7: 2}, 100, 100)
    assert (polygons, skipped) == ([Polygon(2, [0.0, 0.0, 9.0, 0.0, 9.0, 9.0])], 2)


def square(cls: int, x: float, y: float, size: float, width: int, height: int) -> str:
    points = [x, y, x + size, y, x + size, y + size, x, y + size]
    return polygons_to_yolo([Polygon(cls, points)], width, height)


def test_the_same_label_has_no_difference() -> None:
    text = square(0, 20, 20, 40, 200, 100) + "\n" + square(2, 100, 30, 30, 200, 100)
    found = difference(text, text, 200, 100, CLASSES)
    assert (found["same"], found["px"]) == (True, 0.0)
    assert found["classes"]["end"] == {"iou": 1.0, "px": 0.0}


def test_a_shifted_face_differs_by_the_shift() -> None:
    auto = square(1, 20, 20, 40, 200, 100)
    fixed = square(1, 23, 20, 40, 200, 100)
    found = difference(auto, fixed, 200, 100, CLASSES)
    assert not found["same"]
    # 왼쪽과 오른쪽 변은 3화소, 위아래 변은 끝에서만 다르다
    assert 0.5 < found["px"] < 3.0
    assert 0.8 < found["classes"]["side"]["iou"] < 0.95


def test_a_face_drawn_only_by_the_person_is_named() -> None:
    auto = square(1, 20, 20, 40, 200, 100)
    fixed = auto + "\n" + square(2, 100, 30, 30, 200, 100)
    found = difference(auto, fixed, 200, 100, CLASSES)
    assert found["only_one_side"] == ["top"]
    assert found["classes"]["top"] == {"iou": 0.0, "px": None}
