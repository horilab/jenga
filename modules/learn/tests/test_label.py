from typing import Any

from horilab_pipeline.flow import all_rules
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import resolve
from jenga_learn.label import after_label, blocks_of, far_holds, frame_files, label_step

LAYOUT = {
    "tower": {"center_mm": [170, 180]},
    "steps": [
        {
            "n": 3,
            "blocks": [
                {"center_mm": [170.0, 155.0, 8.8], "R": [1, 0, 0, 0, 1, 0, 0, 0, 1]},
                {"center_mm": [170.0, -160.0, 9.0], "R": [1, 0, 0, 0, 1, 0, 0, 0, 1]},  # 집는 자리
            ],
        }
    ],
}


def test_only_blocks_in_the_tower_are_drawn() -> None:
    [block] = blocks_of(LAYOUT, 3)
    assert block.center[1] == 0.155


def test_far_views_with_frames_are_used_and_close_views_are_not() -> None:
    poses = {
        "holds": [
            {"note": "1단계 F1", "frames": ["a"]},
            {"note": "1단계 C1", "frames": ["b"]},
            {"note": "2단계 T2", "frames": []},
            {"note": "준비", "frames": ["c"]},
        ]
    }
    assert [(stage, view) for stage, view, _ in far_holds(poses)] == [(1, "F1")]
    assert frame_files("horibot/records/camera/X/123_color.png") == (
        "horibot/records/camera/X",
        "123_infrared.png",
        "123_depth.png",
    )


def job(args: dict[str, Any]) -> Job:
    return Job(
        id=1, kind="label-tower", args=args, needs={}, approval=None, attempts=1, max_attempts=3
    )


def test_a_label_set_becomes_one_dataset_with_the_given_settings() -> None:
    settings = {
        "name": "jenga/datasets/far-view",
        "hold_out": ["s02"],
        "train": ["rfdetr-seg-medium"],
    }
    [nxt] = after_label(None, job({"dataset": settings}), {"labels": "jenga/datasets/labels/x"})  # type: ignore[arg-type]
    assert nxt.kind == "dataset" and nxt.args == {"labels": "jenga/datasets/labels/x", **settings}
    assert nxt.needs == {"nas_files": 1}
    assert after_label(None, job({}), {"labels": "x"}) == []  # type: ignore[arg-type]


def test_the_pipeline_finds_the_jenga_steps_by_name() -> None:
    # 바탕(horilab_pipeline)은 젠가를 import하지 않고 entry points의 이름으로 찾는다
    assert resolve("label-tower") is label_step
    assert all_rules()["label-tower"] is after_label
