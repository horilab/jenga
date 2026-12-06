import pytest

from horilab_vision.models import SegSpec


def test_model_names_parse_both_ways() -> None:
    assert SegSpec.parse("rfdetr-seg-medium") == SegSpec("rfdetr", "medium")
    assert SegSpec.parse("yolo26s-seg") == SegSpec("yolo", "s")
    assert SegSpec.parse("rfdetr-seg-2xlarge").name == "rfdetr-seg-2xlarge"
    assert SegSpec.parse("yolo26x-seg").name == "yolo26x-seg"
    for wrong in ("rfdetr-medium", "yolo26q-seg", "yolo11s-seg"):
        with pytest.raises(ValueError):
            SegSpec.parse(wrong)


def test_input_size_must_fit_both_models() -> None:
    # 576은 RF-DETR(24의 배수)과 YOLO(32의 배수)가 같이 받는다: 두 모델을 같은 입력 크기로 견준다
    SegSpec("rfdetr", "medium").check_resolution(576)
    SegSpec("yolo", "s").check_resolution(576)
    with pytest.raises(ValueError):
        SegSpec("rfdetr", "medium").check_resolution(640)
    with pytest.raises(ValueError):
        SegSpec("yolo", "s").check_resolution(600)
