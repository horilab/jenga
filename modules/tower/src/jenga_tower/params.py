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
class GripValues:
    """홈 잡기 [m] (0001의 블록)."""

    tcp_below_top: float
    """블록 윗면에서 도구 끝점까지"""
    grasp_width: float
    """홈을 잡은 열림 폭"""
    grasp_tolerance: float
    """잡은 폭이 이만큼 넘게 다르면 잘못 잡은 것이다"""
    expand_to: float
    """벌려 잡을 때 향하는 폭"""
    insert_width: float
    """홈에 넣고 뺄 때의 열림 폭"""


@dataclass(frozen=True)
class PickValues:
    """집는 자리와 집기."""

    x: tuple[float, float]
    """집는 자리의 셀 x 범위 [m]"""
    y: tuple[float, float]
    """집는 자리의 셀 y 범위 [m]"""
    approach: float
    """홈에 넣기 전에 블록 위로 띄워 서는 거리 [m]"""
    lift: float
    """잡은 뒤 들어 올리는 높이 [m]"""
    speed: float
    """홈에 넣고 들어 올리는 직선의 빠르기 [m/s]"""
    retries: int
    """잡기에 잇따라 이만큼 더 실패하면 사람에게 맡긴다"""


@dataclass(frozen=True)
class StackValues:
    """쌓기 (0003의 3). 길이는 m, 빠르기는 m/s, 각은 rad다."""

    lift: float
    side: float
    side_lift: float
    gap: float
    overshoot: float
    high: float
    descend_speed: float
    guard_load_change_percent: float
    retreat: float
    tolerance: float
    tolerance_yaw: float
    retries: int


@dataclass(frozen=True)
class SceneValues:
    """장면 [m] (0003의 3)."""

    stale_margin: float
    """사람이 손댄 뒤 다시 보기 전까지 탑을 덮는 덩어리의 둘레 여유"""
    stale_above: float
    """덩어리를 탑 맨 위보다 더 높이는 길이"""


@dataclass(frozen=True)
class HeatValues:
    """열 거르기 [°C, s] (0002의 3)."""

    delta_c: float
    cool_margin_c: float
    check_s: float


@dataclass(frozen=True)
class JengaParams:
    block: BlockSize
    tower: TowerPlace
    build: BuildPlan
    diff: DiffLimits
    grip: GripValues
    pick: PickValues
    stack: StackValues
    scene: SceneValues
    heat: HeatValues


def _table(data: dict[str, Any], name: str, keys: set[str]) -> dict[str, Any]:
    if name not in data or not isinstance(data[name], dict):
        raise ValueError(f"[{name}]이 없다")
    table: dict[str, Any] = data[name]
    if extra := set(table) - keys:
        raise ValueError(f"[{name}]에 모르는 키가 있다: {sorted(extra)}")
    if missing := keys - set(table):
        raise ValueError(f"[{name}]에 빠진 키가 있다: {sorted(missing)}")
    return table


def _positive(table: str, values: dict[str, float]) -> None:
    for key, value in values.items():
        if value <= 0.0:
            raise ValueError(f"[{table}]의 {key}는 0보다 커야 한다: {value}")


def _range(table: str, key: str, value: Any) -> tuple[float, float]:
    lo, hi = (float(v) * MM for v in value)
    if lo >= hi:
        raise ValueError(f"[{table}]의 {key}는 [작은 값, 큰 값]이다: {value}")
    return (lo, hi)


TABLES = {"block", "tower", "build", "diff", "grip", "pick", "stack", "scene", "heat"}


def parse(data: dict[str, Any]) -> JengaParams:
    """TOML을 읽은 dict에서."""
    if extra := set(data) - TABLES:
        raise ValueError(f"모르는 표가 있다: {sorted(extra)}")
    b = _table(data, "block", {"length_mm", "width_mm", "thickness_mm", "mass_g"})
    t = _table(data, "tower", {"center_mm", "yaw_deg", "layers"})
    u = _table(data, "build", {"layer_order", "side_approach"})
    d = _table(data, "diff", {"shift_mm", "match_mm"})
    g = _table(
        data,
        "grip",
        {
            "tcp_below_top_mm",
            "grasp_width_mm",
            "grasp_tolerance_mm",
            "expand_to_mm",
            "insert_width_mm",
        },
    )
    k = _table(data, "pick", {"x_mm", "y_mm", "approach_mm", "lift_mm", "speed_mm_s", "retries"})
    s = _table(
        data,
        "stack",
        {
            "lift_mm",
            "side_mm",
            "side_lift_mm",
            "gap_mm",
            "overshoot_mm",
            "high_mm",
            "descend_mm_s",
            "guard_load_change_percent",
            "retreat_mm",
            "tolerance_mm",
            "tolerance_deg",
            "retries",
        },
    )
    c = _table(data, "scene", {"stale_margin_mm", "stale_above_mm"})
    h = _table(data, "heat", {"delta_c", "cool_margin_c", "check_s"})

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

    grip = GripValues(
        tcp_below_top=float(g["tcp_below_top_mm"]) * MM,
        grasp_width=float(g["grasp_width_mm"]) * MM,
        grasp_tolerance=float(g["grasp_tolerance_mm"]) * MM,
        expand_to=float(g["expand_to_mm"]) * MM,
        insert_width=float(g["insert_width_mm"]) * MM,
    )
    if not 0.0 <= grip.insert_width < grip.grasp_width < grip.expand_to:
        raise ValueError("[grip]은 0 ≤ insert_width_mm < grasp_width_mm < expand_to_mm이어야 한다")
    if grip.tcp_below_top <= 0.0 or grip.grasp_tolerance <= 0.0:
        raise ValueError("[grip]의 tcp_below_top_mm와 grasp_tolerance_mm는 0보다 커야 한다")

    pick = PickValues(
        x=_range("pick", "x_mm", k["x_mm"]),
        y=_range("pick", "y_mm", k["y_mm"]),
        approach=float(k["approach_mm"]) * MM,
        lift=float(k["lift_mm"]) * MM,
        speed=float(k["speed_mm_s"]) * MM,
        retries=int(k["retries"]),
    )
    _positive(
        "pick", {"approach_mm": pick.approach, "lift_mm": pick.lift, "speed_mm_s": pick.speed}
    )

    stack = StackValues(
        lift=float(s["lift_mm"]) * MM,
        side=float(s["side_mm"]) * MM,
        side_lift=float(s["side_lift_mm"]) * MM,
        gap=float(s["gap_mm"]) * MM,
        overshoot=float(s["overshoot_mm"]) * MM,
        high=float(s["high_mm"]) * MM,
        descend_speed=float(s["descend_mm_s"]) * MM,
        guard_load_change_percent=float(s["guard_load_change_percent"]),
        retreat=float(s["retreat_mm"]) * MM,
        tolerance=float(s["tolerance_mm"]) * MM,
        tolerance_yaw=math.radians(float(s["tolerance_deg"])),
        retries=int(s["retries"]),
    )
    _positive(
        "stack",
        {
            "lift_mm": stack.lift,
            "side_mm": stack.side,
            "side_lift_mm": stack.side_lift,
            "overshoot_mm": stack.overshoot,
            "high_mm": stack.high,
            "descend_mm_s": stack.descend_speed,
            "guard_load_change_percent": stack.guard_load_change_percent,
            "retreat_mm": stack.retreat,
            "tolerance_mm": stack.tolerance,
            "tolerance_deg": stack.tolerance_yaw,
        },
    )
    if stack.gap < 0.0:
        raise ValueError("[stack]의 gap_mm는 0 이상이다")
    if stack.retreat <= grip.tcp_below_top:
        raise ValueError("[stack]의 retreat_mm는 손가락이 홈에서 나올 만큼 커야 한다")

    scene = SceneValues(
        stale_margin=float(c["stale_margin_mm"]) * MM, stale_above=float(c["stale_above_mm"]) * MM
    )
    _positive("scene", {"stale_margin_mm": scene.stale_margin, "stale_above_mm": scene.stale_above})

    heat = HeatValues(
        delta_c=float(h["delta_c"]),
        cool_margin_c=float(h["cool_margin_c"]),
        check_s=float(h["check_s"]),
    )
    _positive("heat", {"delta_c": heat.delta_c, "check_s": heat.check_s})
    if heat.cool_margin_c < 0.0:
        raise ValueError("[heat]의 cool_margin_c는 0 이상이다")
    if min(pick.retries, stack.retries) < 0:
        raise ValueError("retries는 0 이상이다")

    return JengaParams(
        block=block,
        tower=tower,
        build=build,
        diff=diff,
        grip=grip,
        pick=pick,
        stack=stack,
        scene=scene,
        heat=heat,
    )


def load_params(path: Path) -> JengaParams:
    """값 파일에서."""
    return parse(tomllib.loads(path.read_text(encoding="utf-8")))
