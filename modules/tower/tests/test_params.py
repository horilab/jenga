"""값 파일 읽기: 레포의 파일이 SI로 읽히고, 어긋난 파일은 읽을 때 실패한다."""

import math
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
    assert p.block.mass == pytest.approx(0.01193)
    assert (p.groove.half_length, p.groove.lip, p.groove.undercut) == pytest.approx(
        (0.009, 0.003, 0.0032)
    )
    assert p.sim.friction == pytest.approx(0.2)
    assert p.sim.timestep == pytest.approx(0.001)
    assert p.tower.center == pytest.approx((0.170, 0.180))
    assert p.tower.layers == 13
    assert not p.build.side_approach  # 13층은 39개 모두 위에서 놓는다
    assert p.diff.shift == pytest.approx(0.003)
    assert p.grip.tcp_below_top == pytest.approx(0.0045)
    assert p.pick.x == pytest.approx((0.100, 0.240))
    assert p.pick.y == pytest.approx((-0.235, -0.095))
    assert p.stack.gap == pytest.approx(0.001)
    assert p.stack.tolerance_yaw == pytest.approx(math.radians(5.0))
    assert p.scene.stale_above == pytest.approx(0.035)
    assert p.heat.check_s == pytest.approx(60.0)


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
        ("build", "side_approach", [[13, 0]]),
        ("build", "side_approach", [[14, 1]]),
        ("tower", "layers", 0),
        ("block", "thickness_mm", 0.0),
        ("groove", "half_width_mm", 10.0),
        ("groove", "depth_mm", 18.0),
        ("groove", "undercut_mm", 30.0),
        ("sim", "friction", 0.0),
        ("sim", "contact_time_ms", 1.0),
        ("diff", "shift_mm", -1.0),
        ("grip", "expand_to_mm", 9.0),
        ("pick", "x_mm", [240.0, 100.0]),
        ("stack", "gap_mm", -1.0),
        ("stack", "retreat_mm", 4.0),
        ("stack", "retries", -1),
        ("scene", "stale_margin_mm", 0.0),
        ("heat", "check_s", 0.0),
    ],
)
def test_bad_values_fail(table: str, key: str, value: Any) -> None:
    data = _data()
    data[table][key] = value
    with pytest.raises(ValueError):
        parse(data)
