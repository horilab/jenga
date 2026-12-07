from pathlib import Path

import pytest

from horilab_vision.models import SegSpec, resume_point


def test_an_interrupted_training_resumes_from_the_trainers_last_checkpoint(tmp_path: Path) -> None:
    assert resume_point(tmp_path) is None
    (tmp_path / "last.ckpt").write_bytes(b"x")
    assert resume_point(tmp_path) == tmp_path / "last.ckpt"


def test_only_rfdetr_segmentation_models_parse() -> None:
    # 0006의 6: RF-DETR 분할만 가르친다
    assert SegSpec.parse("rfdetr-seg-medium") == SegSpec("medium")
    assert SegSpec.parse("rfdetr-seg-2xlarge").name == "rfdetr-seg-2xlarge"
    for wrong in ("rfdetr-medium", "rfdetr-seg-huge", "yolo26s-seg"):
        with pytest.raises(ValueError):
            SegSpec.parse(wrong)


def test_input_size_must_be_a_multiple_of_24() -> None:
    SegSpec("medium").check_resolution(576)
    with pytest.raises(ValueError):
        SegSpec("medium").check_resolution(640)
