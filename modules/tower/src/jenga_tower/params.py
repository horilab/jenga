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
class GrooveShape:
    """윗면 가운데의 홈 [m] (0001의 블록). 블록 길이 쪽으로 긴 둥근 홈이고, 입구 밑에서 양 끝벽이 45°로 넓어진다:
    벌려 잡는 손가락 끝의 턱이 거기에 걸린다."""

    half_length: float
    """입구의 반길이 (블록 길이 쪽)"""
    half_width: float
    """입구의 반폭. 양 끝은 반지름이 이것인 반원이다"""
    lip: float
    """입구의 곧은 깊이"""
    undercut: float
    """입구 밑에서 끝벽이 넓어지는 양 (45°라 깊이도 같다)"""
    depth: float
    chamfer: float
    """블록의 열두 모서리를 깎은 길이"""


@dataclass(frozen=True)
class SimValues:
    """시뮬레이션의 과제 값 (0003의 9의 단계 4). 블록 날 기록으로 맞춘다."""

    friction: float
    """블록끼리 미끄럼 마찰 계수"""
    desk_friction: float
    """블록과 책상의 미끄럼 마찰 계수"""
    timestep: float
    """탑만 환경의 한 걸음 [s]"""
    contact_time: float
    """탑만 환경에서 블록 닿음의 시간 상수 [s]: 작을수록 덜 파고든다"""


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
    tip_half_width: float
    """손가락 끝의 반폭: 턱의 양 모서리가 홈 끝의 원뿔에 닿는다"""
    barb: float
    """손가락 끝 턱의 가장 두꺼운 곳"""
    barb_below_top: float
    """블록 윗면에서 턱의 가장 두꺼운 곳까지"""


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
    groove: GrooveShape
    sim: SimValues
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


TABLES = {
    "block",
    "groove",
    "sim",
    "tower",
    "build",
    "diff",
    "grip",
    "pick",
    "stack",
    "scene",
    "heat",
}


def _groove(table: dict[str, Any], block: BlockSize) -> GrooveShape:
    groove = GrooveShape(
        half_length=float(table["half_length_mm"]) * MM,
        half_width=float(table["half_width_mm"]) * MM,
        lip=float(table["lip_mm"]) * MM,
        undercut=float(table["undercut_mm"]) * MM,
        depth=float(table["depth_mm"]) * MM,
        chamfer=float(table["chamfer_mm"]) * MM,
    )
    if not 0.0 < groove.half_width <= groove.half_length:
        raise ValueError(
            "[groove]은 0 < half_width_mm ≤ half_length_mm이어야 한다 (끝이 반원인 홈)"
        )
    if not (0.0 < groove.lip and groove.lip + groove.undercut <= groove.depth < block.thickness):
        raise ValueError(
            "[groove]은 0 < lip_mm, lip_mm + undercut_mm ≤ depth_mm < 블록 두께여야 한다"
        )
    if groove.undercut < 0.0 or groove.chamfer < 0.0:
        raise ValueError("[groove]의 undercut_mm와 chamfer_mm는 0 이상이다")
    if groove.half_width >= block.width / 2:
        raise ValueError("[groove]의 half_width_mm는 블록 반폭보다 작아야 한다")
    if groove.half_length + groove.undercut >= block.length / 2:
        raise ValueError("[groove]의 넓어진 끝이 블록 끝을 넘는다")
    return groove


def parse(data: dict[str, Any]) -> JengaParams:
    """TOML을 읽은 dict에서."""
    if extra := set(data) - TABLES:
        raise ValueError(f"모르는 표가 있다: {sorted(extra)}")
    b = _table(data, "block", {"length_mm", "width_mm", "thickness_mm", "mass_g"})
    v = _table(
        data,
        "groove",
        {"half_length_mm", "half_width_mm", "lip_mm", "undercut_mm", "depth_mm", "chamfer_mm"},
    )
    m = _table(data, "sim", {"friction", "desk_friction", "timestep_ms", "contact_time_ms"})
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
            "tip_half_width_mm",
            "barb_mm",
            "barb_below_top_mm",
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
    groove = _groove(v, block)
    sim = SimValues(
        friction=float(m["friction"]),
        desk_friction=float(m["desk_friction"]),
        timestep=float(m["timestep_ms"]) * 1e-3,
        contact_time=float(m["contact_time_ms"]) * 1e-3,
    )
    _positive(
        "sim",
        {
            "friction": sim.friction,
            "desk_friction": sim.desk_friction,
            "timestep_ms": sim.timestep,
            "contact_time_ms": sim.contact_time,
        },
    )
    if sim.contact_time < 2 * sim.timestep:
        raise ValueError("[sim]의 contact_time_ms는 timestep_ms의 두 배 이상이어야 한다 (MuJoCo)")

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
        tip_half_width=float(g["tip_half_width_mm"]) * MM,
        barb=float(g["barb_mm"]) * MM,
        barb_below_top=float(g["barb_below_top_mm"]) * MM,
    )
    _positive(
        "grip",
        {
            "tip_half_width_mm": grip.tip_half_width,
            "barb_mm": grip.barb,
            "barb_below_top_mm": grip.barb_below_top,
        },
    )
    if grip.tip_half_width >= groove.half_width:
        raise ValueError("[grip]의 tip_half_width_mm는 홈의 반폭보다 작아야 한다")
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
        groove=groove,
        sim=sim,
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
