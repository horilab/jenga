"""다시 보기의 탑 상태 (0003의 2, 4): 보는 자세 여럿에서 본 블록을 모아 탑 상태를 낸다.

- 처음 쌓은 층(1 ~ 층 수)에 눕혀 놓인 블록은 높이로 층에, 가로 자리로 -1·0·1에 맞춘다. 길이 방향으로 움직인 길이가 나온
  길이다 (민 블록, 사람이 밀다 그만둔 블록). 블록 자세는 x가 층의 길이 방향 + 쪽으로 오게 고쳐 낸다: 블록은 z 둘레 180°에
  같은 모양이라, 그래야 나온 길이의 부호가 보기마다 같다.
- 자리에 맞지 않는 블록은 처음 탑의 맨 위보다 높으면 탑 위의 블록, 아니면 탑에서 떨어진 블록이다. 그 자리에 놓일 수
  없는 블록은 버린다 (`rests`): 탑 위 블록은 가운데가 맨 위층 발자국 위에 있어야 서고, 탑 밖 블록은 책상에 놓였거나
  탑에 걸쳐 있어야 한다 (2026-12-12 실물 판 1: 맨 위층 보기가 탑 가운데에서 15 cm 떨어진 허공의 위팔을 블록으로 냈고,
  탑 위 블록으로 장면에 들어가 팔이 갇혔다. 보기 모듈도 블록 꼴이 아닌 상자를 이제 내지 않는다).
- 같은 블록을 여러 자세에서 보면 하나로 모은다: 자리의 블록은 자리로, 나머지는 가운데끼리 가까운 것으로. 믿음이 큰 것을
  남긴다.
- 어느 자세에서도 보지 못한 자리를 가르는 것(보이는 범위)은 아직이다. 그때까지는 믿던 블록 가운데 이번에 못 본 것을 모르는
  자리(`unseen`)로 달고(`observe`), 믿는 상태는 못 본 자리에 믿던 블록을 그대로 둔다(`believe`): 실물 먼 보기는 탑의
  블록을 다 보지 못해(12-12 탑 재기 8곳에서 39개 가운데 22개), 못 본 것을 빠진 것으로 믿으면 로봇 모듈 장면에서 그
  블록이 빠져 길 찾기가 그 자리로 지나가고, 규칙과 놓을 자리가 구멍 난 탑으로 셈한다 (2026-12-12).
"""

import math

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose
from jenga_msgs import Block, Slot, TowerState
from jenga_tower.diff import match_blocks
from jenga_tower.geometry import INDICES, TowerGeometry
from jenga_tower.params import JengaParams
from jenga_tower.place import FIT_YAW, FLAT_COS

TURN = np.diag([-1.0, -1.0, 1.0, 1.0])
"""블록 틀을 z 둘레로 180° 돌린다 (오른쪽에서 곱한다)."""
REST_PAD = 0.010
"""블록이 놓일 수 있는 곳의 여유 [m]: 먼 보기의 위치 오차 몇 mm"""
OVERLAP = 0.75
"""자리에 맞지 않는 블록의 가운데가 자리 블록의 가운데에서 블록 두께의 이만큼 안이면 같은 곳을 차지하는 것이라 헛것으로
버린다 (맞닿은 블록의 가운데는 두께 18 mm 넘게 떨어진다). 2026-12-12 실물 판 2: 10층 +1 자리 블록과 7.4 mm 떨어진 같은
방향 상자가 자리 맞춤에서 빠져 탑 밖 블록으로 장면에 들어가, 9층 가운데를 미는 길을 막아 판이 꺼졌다"""


def rests(geom: TowerGeometry, params: JengaParams, block: Block) -> bool:
    """자리에 맞지 않는 블록이 그곳에 놓일 수 있다: 처음 탑의 맨 위보다 높으면 가운데가 맨 위층 발자국(한 변이 블록 길이인
    정사각형) 위에 있고, 그 아래면 책상에 놓였거나(가운데가 블록을 세운 높이 아래) 탑에 걸쳐 있다(가운데가 발자국에서
    블록 반길이 안: 빠져나온 블록)."""
    c = np.asarray(block.pose.xyz_mm, dtype=float) * 1e-3
    d = c - geom.center
    axis, across = geom.axis(geom.layers), geom.across(geom.layers)
    half = params.block.length / 2 + REST_PAD

    def within(reach: float) -> bool:
        return abs(float(d @ axis)) <= reach and abs(float(d @ across)) <= reach

    if c[2] > geom.layer_top(geom.layers):
        return within(half)
    return float(c[2]) <= half or within(half + params.block.length / 2)


def slot_fit(
    geom: TowerGeometry, params: JengaParams, block: Block
) -> tuple[int, int, float, Block] | None:
    """본 블록을 처음 쌓은 탑의 자리에 맞춘다: (층, 자리, 나온 길이 [m], x를 고친 블록). 맞지 않으면 None이다."""
    T = block.pose.to_matrix()
    if T[2, 2] < FLAT_COS:
        return None
    c = T[:3, 3]
    size = params.block
    layer = round(float(c[2]) / size.thickness + 0.5)
    if not 1 <= layer <= geom.layers:
        return None
    axis, across = geom.axis(layer), geom.across(layer)
    index = round(float((c - geom.center) @ across) / size.width)
    if index not in INDICES:
        return None
    d = c - geom.slot_center(layer, index)
    along = float(d @ axis)
    if (
        abs(along) > size.length / 2 + params.push.depth
        or abs(float(d @ across)) > size.width / 2
        or abs(float(d[2])) > size.thickness / 4
    ):
        return None
    if float(T[:3, 0] @ axis) < 0.0:
        T = T @ TURN
    yaw = math.atan2(float(np.cross(axis, T[:3, 0])[2]), float(axis @ T[:3, 0]))
    if abs(yaw) > FIT_YAW:
        return None
    fixed = block.model_copy(
        update={
            "pose": Pose.from_matrix(T),
            "slot": Slot.model_validate({"layer": layer, "index": index}),
            "protrusion_mm": along * 1e3,
        }
    )
    return layer, index, along, fixed


def _near(a: Block, b: Block, limit_mm: float) -> bool:
    return math.dist(a.pose.xyz_mm, b.pose.xyz_mm) <= limit_mm


def _gather(blocks: list[Block], limit_mm: float) -> list[Block]:
    """가까운 블록을 하나로 모은다 (믿음이 큰 것부터 남긴다)."""
    kept: list[Block] = []
    for block in sorted(blocks, key=lambda b: -b.confidence):
        if not any(_near(block, k, limit_mm) for k in kept):
            kept.append(block)
    return kept


def tower_state(
    geom: TowerGeometry, params: JengaParams, blocks: list[Block], t_ms: int
) -> TowerState:
    """본 블록을 모아 탑 상태를 낸다."""
    slots: dict[tuple[int, int], Block] = {}
    top: list[Block] = []
    off: list[Block] = []
    top_of_tower = geom.layer_top(geom.layers)
    for block in blocks:
        fit = slot_fit(geom, params, block)
        if fit is not None:
            layer, index, _, fixed = fit
            held = slots.get((layer, index))
            if held is None or fixed.confidence > held.confidence:
                slots[(layer, index)] = fixed
            continue
        if not rests(geom, params, block):
            continue
        clean = block.model_copy(update={"slot": None, "protrusion_mm": None})
        (top if block.pose.xyz_mm[2] * 1e-3 > top_of_tower else off).append(clean)
    limit = params.diff.match * 1e3
    taken = list(slots.values())
    apart = OVERLAP * params.block.thickness * 1e3

    def free(block: Block) -> bool:
        return not any(_near(block, s, apart) for s in taken)

    return TowerState(
        t_ms=t_ms,
        slots=[slots[k] for k in sorted(slots)],
        top=_gather([b for b in top if free(b)], limit),
        off_tower=_gather([b for b in off if free(b)], limit),
    )


def height_layers(geom: TowerGeometry, params: JengaParams, state: TowerState) -> int:
    """탑의 높이를 층으로 (위로 올림): 탑 위 블록의 가장 높은 곳까지. 보는 자세를 고를 때 쓴다."""
    t = params.block.thickness
    top = geom.layer_top(geom.layers)
    for block in state.top:
        T = block.pose.to_matrix()
        half = params.block
        reach = (
            abs(T[2, 0]) * half.length / 2
            + abs(T[2, 1]) * half.width / 2
            + abs(T[2, 2]) * half.thickness / 2
        )
        top = max(top, float(T[2, 3]) + reach)
    return math.ceil(top / t - 1e-6)


def _key(block: Block) -> tuple[int, int]:
    assert block.slot is not None
    return block.slot.key()


def observe(
    believed: TowerState, seen: TowerState, expected: set[tuple[int, int]] | None = None
) -> TowerState:
    """이번 보기(seen)에서 못 본 믿는 자리를 모르는 자리(`unseen`)로 단 본 상태. expected(앞 다시 보기에서 본 자리)가
    있으면 그 자리는 달지 않는다: 같은 보기 자세들에서 보이던 블록이 안 보이면 빠진 것일 수 있다 (`compare`가 뺀 것으로
    센다). 한 번도 못 본 자리는 빠졌는지 모른다."""
    unknown = believed.slot_keys() - seen.slot_keys()
    if expected is not None:
        unknown -= expected
    return seen.model_copy(
        update={
            "unseen": [Slot.model_validate({"layer": k[0], "index": k[1]}) for k in sorted(unknown)]
        }
    )


def believe(
    believed: TowerState,
    seen: TowerState,
    drop: frozenset[tuple[int, int]] = frozenset(),
    keep_top_mm: float | None = None,
) -> TowerState:
    """믿는 탑 상태를 본 것(seen)으로 고친다: 본 자리는 본 블록이고, 못 본 자리는 믿던 블록 그대로 둔다. 빠졌다고 본
    자리(drop: 사람의 수나 떨어짐으로 판단한 것)만 뺀다. 장면에 있는 블록이 빠지는 것보다 없는 블록이 남는 편이 안전하다.
    탑 위와 탑 밖은 본 것이고, keep_top_mm가 있으면(다 보지 못한 보기) 본 탑 위 블록과 그만큼 [mm] 안으로 맞지 않는 믿던
    탑 위 블록도 남긴다."""
    seen_keys = seen.slot_keys()
    kept = [
        b
        for b in believed.slots
        if b.slot is not None and b.slot.key() not in seen_keys and b.slot.key() not in drop
    ]
    slots = sorted([*seen.slots, *kept], key=_key)
    top = list(seen.top)
    if keep_top_mm is not None:
        unmatched, _ = match_blocks(believed.top, seen.top, keep_top_mm)
        top += [believed.top[i] for i in unmatched]
    return seen.model_copy(update={"slots": slots, "unseen": [], "top": top})


def carry_state(state: TowerState, D: NDArray[np.float64]) -> TowerState:
    """탑이 옮겨진 만큼(D, 셀 좌표 4 × 4) 탑의 블록과 탑 위 블록을 옮긴다 (탑 밖 책상의 블록은 그대로)."""

    def carried(block: Block) -> Block:
        return block.model_copy(update={"pose": Pose.from_matrix(D @ block.pose.to_matrix())})

    return state.model_copy(
        update={"slots": [carried(b) for b in state.slots], "top": [carried(b) for b in state.top]}
    )
