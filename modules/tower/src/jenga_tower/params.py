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
class EndMarks:
    """끝면의 칠한 홈 [m] (0006의 2의 4, 9). 줄은 두께 방향으로 길다."""

    lateral: tuple[float, ...]
    """홈마다의 블록 y 자리 (끝면 가운데에서)"""
    width: float
    length: float
    """칠한 줄의 길이"""
    length_tolerance: float
    """읽은 줄 길이가 length ± 이것 밖이면 그 읽기를 버린다"""


@dataclass(frozen=True)
class LookValues:
    """인식 (0006의 2, 5)."""

    frames: int
    """버티기 하나에서 쓰는 장 수"""
    crop_margin_px: int
    """깊이로 찾은 탑 윤곽에 더해 자르는 여유 [화소]"""
    min_score: float
    """모델 조각의 점수 문턱"""
    table_warn: float
    """탑 둘레 책상 높이가 이만큼 넘게 벗어나면 경고 [m]"""
    differ: float
    """가까운 보기: 한 끝면을 두 읽기가 이만큼 넘게 다르게 내면 경고 [m]"""
    same_end: float
    """먼 보기: 두 읽기가 이 안이면 같은 끝면을 낸 것이다 [m]"""
    far_exposure_us: float
    """먼 보기 노출 [µs]"""
    near_exposure_us: float
    """가까운 보기·놓은 뒤 위 보기 노출 [µs]"""
    gain: float
    near_frames: int
    """가까운 보기와 놓은 블록 재기의 장 수"""
    settle: float
    """가라앉은 창 [s]: 이 동안 관절마다 `settle_deg` 안이면 팔이 선 것이다"""
    settle_deg: float
    """가라앉은 창의 관절마다 움직임 한계 [°]"""
    settle_timeout: float
    """가라앉기를 기다리는 상한 [s]"""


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
    far_bias: float
    """시뮬레이션 길의 참값 인식: 먼 보기의 치우침 [m] (방향은 판마다 씨앗으로)"""
    far_sigma: float
    """먼 보기의 장마다 흩어짐, 한 축 [m]"""
    far_yaw_sigma: float
    """먼 보기의 방향 흩어짐 [rad]"""
    near_sigma: float
    """가까운 보기·놓은 블록 재기의 흩어짐, 한 축 [m]"""
    near_yaw_sigma: float
    """가까운 보기·놓은 블록 재기의 방향 흩어짐 [rad]"""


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
    shank: float
    """손가락 줄기의 두께 (손가락이 벌어지는 쪽)"""
    tip_beyond_tcp: float
    """손가락 끝이 도구 끝점보다 도구 축으로 더 나간 길이"""


@dataclass(frozen=True)
class PushValues:
    """밀기 (0003의 3). 길이는 m, 빠르기는 m/s다."""

    open: float
    """밀 때 다 벌린 열림 폭: 미는 손가락만 블록 자리로 들어가고 다른 손가락은 탑 옆 밖에 있다"""
    depth: float
    """끝면에서 미는 깊이"""
    standoff: float
    """밀기 전에 끝면에서 띄워 서는 거리"""
    max_speed: float
    """정책이 낸 빠르기의 상한"""
    guard_cap_percent: float
    """정책이 낸 지킴이 기준의 상한 [%]: 로봇 안전 기준 (0003의 2)"""
    max_retries: int
    """꼭 빼야 하는 블록을 더 천천히 다시 미는 횟수의 상한 (0003의 2)"""
    back_off: float
    """지킴이에 선 뒤 다시 밀기 전에 물러나는 길이"""
    tower_margin: float
    """끝면에 닿아 밀고 물러나는 동안 장면의 탑 묶음 여유: 그리퍼가 위아래 층에 장면의 여유보다 가까이 온다"""


@dataclass(frozen=True)
class ExtractValues:
    """빼기: 반대편으로 나온 끝을 옆에서 물어 뺀다 (0001, 0003의 3). 길이는 m, 빠르기는 m/s다."""

    open: float
    """물러 갈 때의 열림 폭"""
    grip_from_end: float
    """블록 끝에서 무는 가운데까지"""
    reach_past: float
    """손가락 끝이 블록 가운데 선을 지나가는 길이"""
    approach: float
    """물기 전에 도구 축으로 띄워 서는 거리"""
    pull: float
    """문 뒤 빼는 거리"""
    speed: float
    guard_load_change_percent: float
    """뺄 때의 지킴이 기준 [%]"""
    retries: int
    """나온 끝을 못 물면 다시 보고 무는 횟수"""


@dataclass(frozen=True)
class TopValues:
    """탑 위에 놓기 (0001, 0004의 4): 옆에서 문 그대로 눕혀, 문 끝이 탑 밖으로 나오게 놓는다. 길이는 m다."""

    overhang: float
    """문 끝이 받치는 블록 밖으로 나오는 길이"""
    lift: float
    """놓기 전에 띄워 서는 높이"""
    margin: float
    """무게 중심이 받치는 곳의 가장자리에서 이만큼 안이어야 놓는다"""
    support: float
    """받치는 면의 높이가 놓을 높이와 이만큼 안이면 받친다고 본다"""
    max_layer: int
    """탑 위에 놓는 자세가 있는 가장 높은 층"""
    retreat: float
    """쥔 것을 푼 뒤 도구 축 뒤로 물러나는 거리"""
    tower_margin: float
    """탑 위에 놓는 동안 장면의 탑 묶음 여유: 든 블록과 그리퍼가 탑에 장면의 여유보다 가까이 온다"""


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
    """홈 위로 고쳐 서고 들어 올리는 직선의 빠르기 [m/s]"""
    retries: int
    """잡기에 잇따라 이만큼 더 실패하면 사람에게 맡긴다"""
    near: float
    """가까운 보기: 손끝이 블록 윗면 위 이만큼 [m]"""
    near_high: float
    """판단이 고른 다시 보기는 이만큼 더 위 [m]"""
    slow_from: float
    """손끝이 윗면 위 이 높이부터 느리게 [m]"""
    fast_speed: float
    """그 위로 내려가는 빠르기 [m/s]"""
    slow_speed: float
    """홈에 넣는 빠르기 [m/s]"""
    guard_load_change_percent: float
    """홈에 넣는 두 단의 지킴이 [%]"""
    extra: float
    """손가락 어깨가 윗면에 얹히는 깊이보다 더 겨누는 길이 [m]"""
    groove_min: float
    """선 손끝이 윗면 아래 이만큼에 못 미치면 홈을 놓친 것이다 [m]"""
    blend: float
    """블록 위로 가는 길의 경유 자세 사이를 서지 않고 잇는 겹침 상한 [m]"""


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
    clear: float
    """놓을 자리 위로 가는 높이: 든 블록 밑이 놓을 면보다 이만큼 위"""
    fast_speed: float
    """빈 공중 빠른 단의 빠르기"""
    slow_from: float
    """든 블록 밑이 놓을 면 위 이 높이부터 닿는 단"""
    mid_above: float
    """옆 자리: 빠른 단을 이웃 윗면보다 이만큼 위에서 끝낸다"""
    mid_speed: float
    """옆 자리의 가운데 단 빠르기"""
    mid_guard_percent: float
    """그 지킴이 [%]"""
    hop: float
    """옆 자리에서 이웃 모서리에 얹히면 탑 바깥으로 비키는 길이"""
    keep: float
    """든 블록 윗면 법선이 위에서 넘지 않을 각"""
    blend: float
    """놓을 자리 위로 가는 길의 경유 자세 사이를 서지 않고 잇는 겹침 상한"""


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
    """처음 쌓기의 블록 하나"""
    turn_delta_c: float
    """로봇 차례 하나"""
    cool_margin_c: float
    check_s: float


@dataclass(frozen=True)
class JengaParams:
    block: BlockSize
    groove: GrooveShape
    marks: EndMarks
    look: LookValues
    sim: SimValues
    tower: TowerPlace
    build: BuildPlan
    diff: DiffLimits
    grip: GripValues
    pick: PickValues
    stack: StackValues
    push: PushValues
    extract: ExtractValues
    top: TopValues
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
    "marks",
    "look",
    "sim",
    "tower",
    "build",
    "diff",
    "grip",
    "pick",
    "stack",
    "push",
    "extract",
    "top",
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


MARK_KEYS = {"lateral_mm", "width_mm", "length_mm", "length_tolerance_mm"}
LOOK_KEYS = {
    "frames",
    "crop_margin_px",
    "min_score",
    "table_warn_mm",
    "differ_mm",
    "same_end_mm",
    "far_exposure_us",
    "near_exposure_us",
    "gain",
    "near_frames",
    "settle_ms",
    "settle_deg",
    "settle_timeout_s",
}


def _marks(table: dict[str, Any], block: BlockSize) -> EndMarks:
    marks = EndMarks(
        lateral=tuple(float(v) * MM for v in table["lateral_mm"]),
        width=float(table["width_mm"]) * MM,
        length=float(table["length_mm"]) * MM,
        length_tolerance=float(table["length_tolerance_mm"]) * MM,
    )
    _positive(
        "marks",
        {
            "width_mm": marks.width,
            "length_mm": marks.length,
            "length_tolerance_mm": marks.length_tolerance,
        },
    )
    if len(marks.lateral) < 2 or any(
        abs(y) + marks.width / 2 > block.width / 2 for y in marks.lateral
    ):
        raise ValueError("[marks]의 lateral_mm는 둘 넘게, 끝면 안(블록 반폭 안)에 있어야 한다")
    if marks.length > block.thickness:
        raise ValueError("[marks]의 length_mm는 블록 두께보다 길 수 없다")
    return marks


def _look(table: dict[str, Any]) -> LookValues:
    look = LookValues(
        frames=int(table["frames"]),
        crop_margin_px=int(table["crop_margin_px"]),
        min_score=float(table["min_score"]),
        table_warn=float(table["table_warn_mm"]) * MM,
        differ=float(table["differ_mm"]) * MM,
        same_end=float(table["same_end_mm"]) * MM,
        far_exposure_us=float(table["far_exposure_us"]),
        near_exposure_us=float(table["near_exposure_us"]),
        gain=float(table["gain"]),
        near_frames=int(table["near_frames"]),
        settle=float(table["settle_ms"]) * 1e-3,
        settle_deg=float(table["settle_deg"]),
        settle_timeout=float(table["settle_timeout_s"]),
    )
    if look.frames < 1 or look.crop_margin_px < 0 or not 0.0 < look.min_score < 1.0:
        raise ValueError("[look]은 frames ≥ 1, crop_margin_px ≥ 0, 0 < min_score < 1이어야 한다")
    if look.near_frames < 1:
        raise ValueError("[look]의 near_frames는 1 이상이어야 한다")
    _positive(
        "look",
        {
            "table_warn_mm": look.table_warn,
            "differ_mm": look.differ,
            "same_end_mm": look.same_end,
            "far_exposure_us": look.far_exposure_us,
            "near_exposure_us": look.near_exposure_us,
            "gain": look.gain,
            "settle_ms": look.settle,
            "settle_deg": look.settle_deg,
            "settle_timeout_s": look.settle_timeout,
        },
    )
    return look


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
    m = _table(
        data,
        "sim",
        {
            "friction",
            "desk_friction",
            "timestep_ms",
            "contact_time_ms",
            "far_bias_mm",
            "far_sigma_mm",
            "far_yaw_sigma_deg",
            "near_sigma_mm",
            "near_yaw_sigma_deg",
        },
    )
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
            "shank_mm",
            "tip_beyond_tcp_mm",
        },
    )
    k = _table(
        data,
        "pick",
        {
            "x_mm",
            "y_mm",
            "approach_mm",
            "lift_mm",
            "speed_mm_s",
            "retries",
            "near_mm",
            "near_high_mm",
            "slow_from_mm",
            "fast_mm_s",
            "slow_mm_s",
            "guard_load_change_percent",
            "extra_mm",
            "groove_min_mm",
            "blend_mm",
        },
    )
    pu = _table(
        data,
        "push",
        {
            "open_mm",
            "depth_mm",
            "standoff_mm",
            "max_speed_mm_s",
            "guard_cap_percent",
            "max_retries",
            "back_off_mm",
            "tower_margin_mm",
        },
    )
    ex = _table(
        data,
        "extract",
        {
            "open_mm",
            "grip_from_end_mm",
            "reach_past_mm",
            "approach_mm",
            "pull_mm",
            "speed_mm_s",
            "guard_load_change_percent",
            "retries",
        },
    )
    tp = _table(
        data,
        "top",
        {
            "overhang_mm",
            "lift_mm",
            "margin_mm",
            "support_mm",
            "max_layer",
            "retreat_mm",
            "tower_margin_mm",
        },
    )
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
            "clear_mm",
            "fast_mm_s",
            "slow_from_mm",
            "mid_above_mm",
            "mid_mm_s",
            "mid_guard_percent",
            "hop_mm",
            "keep_deg",
            "blend_mm",
        },
    )
    c = _table(data, "scene", {"stale_margin_mm", "stale_above_mm"})
    h = _table(data, "heat", {"delta_c", "turn_delta_c", "cool_margin_c", "check_s"})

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
        far_bias=float(m["far_bias_mm"]) * MM,
        far_sigma=float(m["far_sigma_mm"]) * MM,
        far_yaw_sigma=math.radians(float(m["far_yaw_sigma_deg"])),
        near_sigma=float(m["near_sigma_mm"]) * MM,
        near_yaw_sigma=math.radians(float(m["near_yaw_sigma_deg"])),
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
    if min(sim.far_bias, sim.far_sigma, sim.far_yaw_sigma, sim.near_sigma, sim.near_yaw_sigma) < 0:
        raise ValueError("[sim]의 인식 치우침과 흩어짐은 0 이상이어야 한다")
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
        shank=float(g["shank_mm"]) * MM,
        tip_beyond_tcp=float(g["tip_beyond_tcp_mm"]) * MM,
    )
    _positive(
        "grip",
        {
            "tip_half_width_mm": grip.tip_half_width,
            "barb_mm": grip.barb,
            "barb_below_top_mm": grip.barb_below_top,
            "shank_mm": grip.shank,
        },
    )
    if grip.tip_beyond_tcp < 0.0:
        raise ValueError("[grip]의 tip_beyond_tcp_mm는 0 이상이다")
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
        near=float(k["near_mm"]) * MM,
        near_high=float(k["near_high_mm"]) * MM,
        slow_from=float(k["slow_from_mm"]) * MM,
        fast_speed=float(k["fast_mm_s"]) * MM,
        slow_speed=float(k["slow_mm_s"]) * MM,
        guard_load_change_percent=float(k["guard_load_change_percent"]),
        extra=float(k["extra_mm"]) * MM,
        groove_min=float(k["groove_min_mm"]) * MM,
        blend=float(k["blend_mm"]) * MM,
    )
    _positive(
        "pick",
        {
            "approach_mm": pick.approach,
            "lift_mm": pick.lift,
            "speed_mm_s": pick.speed,
            "near_mm": pick.near,
            "near_high_mm": pick.near_high,
            "slow_from_mm": pick.slow_from,
            "fast_mm_s": pick.fast_speed,
            "slow_mm_s": pick.slow_speed,
            "guard_load_change_percent": pick.guard_load_change_percent,
            "extra_mm": pick.extra,
            "groove_min_mm": pick.groove_min,
        },
    )
    if not 0.0 <= pick.blend <= 0.1:
        raise ValueError("[pick]의 blend_mm는 0 ~ 100이어야 한다 (horibot 0033)")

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
        clear=float(s["clear_mm"]) * MM,
        fast_speed=float(s["fast_mm_s"]) * MM,
        slow_from=float(s["slow_from_mm"]) * MM,
        mid_above=float(s["mid_above_mm"]) * MM,
        mid_speed=float(s["mid_mm_s"]) * MM,
        mid_guard_percent=float(s["mid_guard_percent"]),
        hop=float(s["hop_mm"]) * MM,
        keep=math.radians(float(s["keep_deg"])),
        blend=float(s["blend_mm"]) * MM,
    )
    _positive(
        "stack",
        {
            "clear_mm": stack.clear,
            "fast_mm_s": stack.fast_speed,
            "slow_from_mm": stack.slow_from,
            "mid_above_mm": stack.mid_above,
            "mid_mm_s": stack.mid_speed,
            "mid_guard_percent": stack.mid_guard_percent,
            "hop_mm": stack.hop,
            "keep_deg": stack.keep,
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
    if not 0.0 <= stack.blend <= 0.1:
        raise ValueError("[stack]의 blend_mm는 0 ~ 100이어야 한다 (horibot 0033)")
    if stack.retreat <= grip.tcp_below_top:
        raise ValueError("[stack]의 retreat_mm는 손가락이 홈에서 나올 만큼 커야 한다")

    push = PushValues(
        open=float(pu["open_mm"]) * MM,
        depth=float(pu["depth_mm"]) * MM,
        standoff=float(pu["standoff_mm"]) * MM,
        max_speed=float(pu["max_speed_mm_s"]) * MM,
        guard_cap_percent=float(pu["guard_cap_percent"]),
        max_retries=int(pu["max_retries"]),
        back_off=float(pu["back_off_mm"]) * MM,
        tower_margin=float(pu["tower_margin_mm"]) * MM,
    )
    _positive(
        "push",
        {
            "open_mm": push.open,
            "depth_mm": push.depth,
            "standoff_mm": push.standoff,
            "max_speed_mm_s": push.max_speed,
            "guard_cap_percent": push.guard_cap_percent,
            "back_off_mm": push.back_off,
            "tower_margin_mm": push.tower_margin,
        },
    )
    if push.depth >= block.length:
        raise ValueError("[push]의 depth_mm는 블록 길이보다 짧아야 한다")
    if push.back_off >= push.standoff:
        raise ValueError("[push]의 back_off_mm는 standoff_mm보다 짧아야 한다")

    extract = ExtractValues(
        open=float(ex["open_mm"]) * MM,
        grip_from_end=float(ex["grip_from_end_mm"]) * MM,
        reach_past=float(ex["reach_past_mm"]) * MM,
        approach=float(ex["approach_mm"]) * MM,
        pull=float(ex["pull_mm"]) * MM,
        speed=float(ex["speed_mm_s"]) * MM,
        guard_load_change_percent=float(ex["guard_load_change_percent"]),
        retries=int(ex["retries"]),
    )
    _positive(
        "extract",
        {
            "open_mm": extract.open,
            "grip_from_end_mm": extract.grip_from_end,
            "approach_mm": extract.approach,
            "pull_mm": extract.pull,
            "speed_mm_s": extract.speed,
            "guard_load_change_percent": extract.guard_load_change_percent,
        },
    )
    if extract.open <= block.thickness:
        raise ValueError("[extract]의 open_mm는 블록 두께보다 커야 한다")
    if extract.grip_from_end >= push.depth:
        raise ValueError("[extract]의 grip_from_end_mm는 민 깊이보다 짧아야 한다 (탑 밖에서 문다)")
    if extract.pull < block.length - push.depth:
        raise ValueError("[extract]의 pull_mm는 탑 안에 남은 길이보다 길어야 한다")

    top = TopValues(
        overhang=float(tp["overhang_mm"]) * MM,
        lift=float(tp["lift_mm"]) * MM,
        margin=float(tp["margin_mm"]) * MM,
        support=float(tp["support_mm"]) * MM,
        max_layer=int(tp["max_layer"]),
        retreat=float(tp["retreat_mm"]) * MM,
        tower_margin=float(tp["tower_margin_mm"]) * MM,
    )
    _positive(
        "top",
        {
            "lift_mm": top.lift,
            "support_mm": top.support,
            "retreat_mm": top.retreat,
            "tower_margin_mm": top.tower_margin,
        },
    )
    if not 0.0 <= top.overhang < block.length / 2:
        raise ValueError("[top]의 overhang_mm는 0 이상, 블록 반길이보다 짧아야 한다")
    if top.overhang <= extract.grip_from_end:
        raise ValueError("[top]의 overhang_mm는 grip_from_end_mm보다 길어야 한다 (손가락이 탑 밖)")
    if top.max_layer <= layers:
        raise ValueError("[top]의 max_layer는 처음 탑의 층 수보다 커야 한다")

    scene = SceneValues(
        stale_margin=float(c["stale_margin_mm"]) * MM, stale_above=float(c["stale_above_mm"]) * MM
    )
    _positive("scene", {"stale_margin_mm": scene.stale_margin, "stale_above_mm": scene.stale_above})

    heat = HeatValues(
        delta_c=float(h["delta_c"]),
        turn_delta_c=float(h["turn_delta_c"]),
        cool_margin_c=float(h["cool_margin_c"]),
        check_s=float(h["check_s"]),
    )
    _positive(
        "heat",
        {"delta_c": heat.delta_c, "turn_delta_c": heat.turn_delta_c, "check_s": heat.check_s},
    )
    if heat.cool_margin_c < 0.0:
        raise ValueError("[heat]의 cool_margin_c는 0 이상이다")
    if min(pick.retries, stack.retries, push.max_retries, extract.retries) < 0:
        raise ValueError("retries는 0 이상이다")

    return JengaParams(
        block=block,
        groove=groove,
        marks=_marks(_table(data, "marks", MARK_KEYS), block),
        look=_look(_table(data, "look", LOOK_KEYS)),
        sim=sim,
        tower=tower,
        build=build,
        diff=diff,
        grip=grip,
        pick=pick,
        stack=stack,
        push=push,
        extract=extract,
        top=top,
        scene=scene,
        heat=heat,
    )


def load_params(path: Path) -> JengaParams:
    """값 파일에서."""
    return parse(tomllib.loads(path.read_text(encoding="utf-8")))
