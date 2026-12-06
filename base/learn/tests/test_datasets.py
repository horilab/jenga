from pathlib import Path

import pytest

from horilab_learn.datasets import DatasetVersion, build, sha256_file, write_yolo

CLASSES = ["end", "side", "top"]


def entry(name: str, group: str, fit: float, digest: str = "a") -> dict[str, object]:
    return {
        "name": name,
        "group": group,
        "fit": fit,
        "image_sha256": digest,
        "label_sha256": digest,
    }


def test_held_out_groups_go_to_validation_and_bad_fits_are_dropped() -> None:
    index = [entry("s01_a", "s01", 0.8), entry("s02_a", "s02", 0.9), entry("s01_b", "s01", 0.5)]
    version = build("jenga/datasets/labels/x", index, CLASSES, min_fit=0.72, hold_out=["s02"])
    assert [e.name for e in version.train] == ["s01_a"]
    assert [e.name for e in version.val] == ["s02_a"]
    again = DatasetVersion.from_json(version.to_json())
    assert again == version and again.fingerprint == version.fingerprint
    # 장이 하나라도 바뀌면 지문이 바뀐다
    changed = build(
        "jenga/datasets/labels/x",
        [*index[:1], entry("s02_a", "s02", 0.9, "b")],
        CLASSES,
        min_fit=0.72,
        hold_out=["s02"],
    )
    assert changed.fingerprint != version.fingerprint


def test_a_version_can_take_images_from_several_label_folders() -> None:
    tower = [entry("s01_a", "s01", 0.8), entry("s02_a", "s02", 0.9)]
    table = [entry("r1_s3_pick-4", "r1-s3", 0.85) | {"labels": "y"}]
    version = build("x", tower + table, CLASSES, min_fit=0.72, hold_out=["s02", "r1-s3"])
    assert version.sources() == {"x": ["s01_a", "s02_a"], "y": ["r1_s3_pick-4"]}
    assert DatasetVersion.from_json(version.to_json()) == version
    # 예전 판(장마다 labels가 없는 JSON)도 읽는다
    old = version.to_json()
    for part in ("train", "val"):
        old[part] = [{k: v for k, v in e.items() if k != "labels"} for e in old[part]]
    [(only, names)] = DatasetVersion.from_json(old).sources().items()
    assert only == "x" and sorted(names) == ["r1_s3_pick-4", "s01_a", "s02_a"]
    with pytest.raises(ValueError):
        build(
            "x",
            [*tower, entry("s01_a", "s01", 0.8) | {"labels": "y"}],
            CLASSES,
            min_fit=0.72,
            hold_out=[],
        )


def test_yolo_folder_holds_both_splits_and_refuses_changed_files(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    index = []
    for name, group in (("s01_a", "s01"), ("s02_a", "s02")):
        (source / "images" / f"{name}.png").write_bytes(name.encode())
        (source / "labels" / f"{name}.txt").write_text(
            "0 0.1 0.1 0.2 0.1 0.2 0.2", encoding="utf-8"
        )
        index.append(
            {
                "name": name,
                "group": group,
                "fit": 0.9,
                "image_sha256": sha256_file(source / "images" / f"{name}.png"),
                "label_sha256": sha256_file(source / "labels" / f"{name}.txt"),
            }
        )
    version = build("x", index, CLASSES, min_fit=0.72, hold_out=["s02"])
    out = write_yolo(version, source, tmp_path / "data")
    assert (out / "train" / "images" / "s01_a.png").exists()
    assert (out / "valid" / "labels" / "s02_a.txt").exists()
    assert "names: [end, side, top]" in (out / "data.yaml").read_text(encoding="utf-8")
    (source / "images" / "s01_a.png").write_bytes(b"changed")
    with pytest.raises(ValueError):
        write_yolo(version, source, tmp_path / "again")
