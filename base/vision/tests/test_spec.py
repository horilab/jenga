from pathlib import Path

import pytest

from horilab_vision.spec import ModelSpec, checked_weights, sha256_file


def test_weights_are_read_only_when_the_fingerprint_matches(tmp_path: Path) -> None:
    weights = tmp_path / "best.pth"
    weights.write_bytes(b"weights")
    spec = ModelSpec(
        name="rfdetr-seg-medium",
        file="best.pth",
        sha256=sha256_file(weights),
        classes=("end", "side", "top"),
        resolution=576,
        source={"mlflow_run": "abc"},
    )
    spec.write(tmp_path)
    found, path = checked_weights(tmp_path)
    assert found == spec and path == weights
    assert spec.version == f"rfdetr-seg-medium@{spec.sha256[:12]}"
    weights.write_bytes(b"other weights")  # 받아 둔 뒤 바뀐 파일
    with pytest.raises(ValueError, match="지문"):
        checked_weights(tmp_path)
    weights.unlink()
    with pytest.raises(ValueError, match="없다"):
        checked_weights(tmp_path)
