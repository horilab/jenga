"""값 파일 읽기: 레포의 파일이 SI로 읽히고, 어긋난 파일은 읽을 때 실패한다."""

import tomllib
from pathlib import Path
from typing import Any

import pytest

from jenga_tower.params import load_params, parse

ROOT = Path(__file__).resolve().parents[3]
PARAMS = ROOT / "params" / "jenga.toml"


def _data() -> dict[str, Any]:
    return tomllib.loads(PARAMS.read_text(encoding="utf-8"))


def test_repo_params_load_in_si() -> None:
    p = load_params(PARAMS)
    assert (p.block.length, p.block.width, p.block.thickness) == pytest.approx(
        (0.075, 0.025, 0.018)
    )
    assert p.block.mass == pytest.approx(0.0126)
    assert p.tower.center == pytest.approx((0.170, 0.180))
    assert p.tower.layers == 15
    assert p.build.side_approach == {(15, 1)}
    assert p.diff.shift == pytest.approx(0.003)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["block"].update(colour="white"), "모르는 키"),
        (lambda d: d["diff"].pop("match_mm"), "빠진 키"),
        (lambda d: d.update(extra={}), "모르는 표"),
        (lambda d: d.pop("tower"), r"\[tower\]이 없다"),
    ],
)
def test_unknown_or_missing_keys_fail(change: Any, message: str) -> None:
    data = _data()
    change(data)
    with pytest.raises(ValueError, match=message):
        parse(data)


@pytest.mark.parametrize(
    ("table", "key", "value"),
    [
        ("build", "layer_order", [0, 0, 1]),
        ("build", "side_approach", [[15, 0]]),
        ("build", "side_approach", [[16, 1]]),
        ("tower", "layers", 0),
        ("block", "thickness_mm", 0.0),
        ("diff", "shift_mm", -1.0),
    ],
)
def test_bad_values_fail(table: str, key: str, value: Any) -> None:
    data = _data()
    data[table][key] = value
    with pytest.raises(ValueError):
        parse(data)
