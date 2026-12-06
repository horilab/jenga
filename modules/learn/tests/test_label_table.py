from typing import Any

from horilab_pipeline.flow import all_rules
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import resolve
from jenga_learn.label_table import after_label_table, frame_files, label_table_step, table_holds


def test_only_views_of_the_pick_and_tower_places_with_frames_are_labeled() -> None:
    poses = {
        "holds": [
            {"note": "s3-ready", "frames": ["a"]},
            {"note": "s3-pick-4", "frames": ["b"]},
            {"note": "s3-tower-1-back", "frames": ["c"]},
            {"note": "s3-pick-5", "frames": []},
        ]
    }
    assert [h["note"] for h in table_holds(poses)] == ["s3-pick-4", "s3-tower-1-back"]
    assert frame_files("horibot/records/camera/X/123_color.png") == (
        "horibot/records/camera/X",
        "123_infrared.png",
        "123_depth.png",
    )


def job(args: dict[str, Any]) -> Job:
    return Job(
        id=1, kind="label-table", args=args, needs={}, approval=None, attempts=1, max_attempts=3
    )


def test_the_dataset_joins_the_tower_labels_given_in_with() -> None:
    settings = {"name": "jenga/datasets/far-view", "hold_out": ["s02", "r1-1206-s3"]}
    [nxt] = after_label_table(
        None,  # type: ignore[arg-type]
        job({"dataset": {"with": ["jenga/datasets/labels/photo"], **settings}}),
        {"labels": "jenga/datasets/labels/r1"},
    )
    assert nxt.kind == "dataset"
    assert nxt.args == {
        "labels": ["jenga/datasets/labels/photo", "jenga/datasets/labels/r1"],
        **settings,
    }
    assert after_label_table(None, job({}), {"labels": "x"}) == []  # type: ignore[arg-type]


def test_the_step_is_found_by_name() -> None:
    assert resolve("label-table") is label_table_step
    assert all_rules()["label-table"] is after_label_table
