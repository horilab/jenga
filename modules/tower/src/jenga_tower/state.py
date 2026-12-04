"""다시 보기의 탑 상태 (0003의 2, 4): 보는 자세 여럿에서 본 블록을 모아 탑 상태를 낸다.

- 처음 쌓은 층(1 ~ 층 수)에 눕혀 놓인 블록은 높이로 층에, 가로 자리로 -1·0·1에 맞춘다. 길이 방향으로 움직인 길이가 나온
  길이다 (민 블록, 사람이 밀다 그만둔 블록). 블록 자세는 x가 층의 길이 방향 + 쪽으로 오게 고쳐 낸다: 블록은 z 둘레 180°에
  같은 모양이라, 그래야 나온 길이의 부호가 보기마다 같다.
- 자리에 맞지 않는 블록은 처음 탑의 맨 위보다 높으면 탑 위의 블록, 아니면 탑에서 떨어진 블록이다.
- 같은 블록을 여러 자세에서 보면 하나로 모은다: 자리의 블록은 자리로, 나머지는 가운데끼리 가까운 것으로. 믿음이 큰 것을
  남긴다.
- 어느 자세에서도 보지 못한 자리를 가르는 것(보이는 범위)은 실물 인식을 만들 때 더한다 (0003의 9의 단계 6).
"""

import math

import numpy as np

from horilab_msgs import Pose
from jenga_msgs import Block, Slot, TowerState
from jenga_tower.geometry import INDICES, TowerGeometry
from jenga_tower.params import JengaParams
from jenga_tower.place import FIT_YAW, FLAT_COS

TURN = np.diag([-1.0, -1.0, 1.0, 1.0])
"""블록 틀을 z 둘레로 180° 돌린다 (오른쪽에서 곱한다)."""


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
        clean = block.model_copy(update={"slot": None, "protrusion_mm": None})
        (top if block.pose.xyz_mm[2] * 1e-3 > top_of_tower else off).append(clean)
    limit = params.diff.match * 1e3
    return TowerState(
        t_ms=t_ms,
        slots=[slots[k] for k in sorted(slots)],
        top=_gather(top, limit),
        off_tower=_gather(off, limit),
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
