"""젠가 값 파일(`params/jenga.toml`) 읽기. 파일은 mm, °, g이고, 여기서 SI(m, rad, kg)로 바꾼다.

모르는 키나 빠진 키가 있으면 읽을 때 실패한다: 값 파일과 코드가 어긋난 채 돌지 않게 하려는 것이다. 파일은 레포의
`params/`에 있고, 모듈은 띄우개가 주는 경로로 읽는다 (0003의 7).
"""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MM = 1e-3
G = 1e-3


@dataclass(frozen=True)
class BlockSize:
    """블록의 크기 [m]와 무게 [kg]."""

    length: float
    width: float
    thickness: float
    mass: float


@dataclass(frozen=True)
class TowerPlace:
    """처음 쌓는 탑의 자리."""

    center: tuple[float, float]
    """탑 가운데 (셀 x, y) [m]"""
    yaw: float
    """홀수 층 블록의 길이 방향이 셀 x에서 z 둘레로 돈 각 [rad]"""
    layers: int


@dataclass(frozen=True)
class BuildPlan:
    """처음 쌓기의 차례."""

    layer_order: tuple[int, ...]
    """층 안에서 놓는 자리의 차례"""
    side_approach: frozenset[tuple[int, int]]
    """옆으로 들어와 놓는 자리 (층, 자리): 그 층 가운데 블록보다 먼저 놓는다"""


@dataclass(frozen=True)
class DiffLimits:
    """두 탑 상태의 차이를 볼 때의 기준 [m]."""

    shift: float
    """자리의 블록이 길이 방향으로 이만큼 넘게 움직였으면 밀린 것으로 본다"""
    match: float
    """탑 위나 탑 밖의 블록이 앞 상태의 블록과 이만큼 안에 있으면 같은 블록으로 본다"""


@dataclass(frozen=True)
class JengaParams:
    block: BlockSize
    tower: TowerPlace
    build: BuildPlan
    diff: DiffLimits


def _table(data: dict[str, Any], name: str, keys: set[str]) -> dict[str, Any]:
    if name not in data or not isinstance(data[name], dict):
        raise ValueError(f"[{name}]이 없다")
    table: dict[str, Any] = data[name]
    if extra := set(table) - keys:
        raise ValueError(f"[{name}]에 모르는 키가 있다: {sorted(extra)}")
    if missing := keys - set(table):
        raise ValueError(f"[{name}]에 빠진 키가 있다: {sorted(missing)}")
    return table


def parse(data: dict[str, Any]) -> JengaParams:
    """TOML을 읽은 dict에서."""
    if extra := set(data) - {"block", "tower", "build", "diff"}:
        raise ValueError(f"모르는 표가 있다: {sorted(extra)}")
    b = _table(data, "block", {"length_mm", "width_mm", "thickness_mm", "mass_g"})
    t = _table(data, "tower", {"center_mm", "yaw_deg", "layers"})
    u = _table(data, "build", {"layer_order", "side_approach"})
    d = _table(data, "diff", {"shift_mm", "match_mm"})

    block = BlockSize(
        length=float(b["length_mm"]) * MM,
        width=float(b["width_mm"]) * MM,
        thickness=float(b["thickness_mm"]) * MM,
        mass=float(b["mass_g"]) * G,
    )
    if min(block.length, block.width, block.thickness, block.mass) <= 0.0:
        raise ValueError("블록의 크기와 무게는 0보다 커야 한다")

    cx, cy = (float(v) * MM for v in t["center_mm"])
    layers = int(t["layers"])
    if layers < 1:
        raise ValueError("층 수는 1 이상이다")
    tower = TowerPlace(center=(cx, cy), yaw=math.radians(float(t["yaw_deg"])), layers=layers)

    order = tuple(int(i) for i in u["layer_order"])
    if sorted(order) != [-1, 0, 1]:
        raise ValueError(f"layer_order는 -1, 0, 1을 한 번씩 담아야 한다: {list(order)}")
    side: set[tuple[int, int]] = set()
    for entry in u["side_approach"]:
        layer, index = (int(v) for v in entry)
        if not 1 <= layer <= layers or index not in (-1, 1):
            raise ValueError(
                f"side_approach의 자리가 틀렸다: {entry} (층 1~{layers}, 자리 -1이나 1)"
            )
        side.add((layer, index))
    build = BuildPlan(layer_order=order, side_approach=frozenset(side))

    diff = DiffLimits(shift=float(d["shift_mm"]) * MM, match=float(d["match_mm"]) * MM)
    if diff.shift <= 0.0 or diff.match <= 0.0:
        raise ValueError("diff의 기준은 0보다 커야 한다")
    return JengaParams(block=block, tower=tower, build=build, diff=diff)


def load_params(path: Path) -> JengaParams:
    """값 파일에서."""
    return parse(tomllib.loads(path.read_text(encoding="utf-8")))
