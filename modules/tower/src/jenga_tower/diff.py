"""두 탑 상태의 차이 (0003의 2): 사람 차례 뒤 다시 보기에서 사람이 둔 수를 안다.

판정(누가 졌는지, 규칙에 맞는지)은 하지 않는다. 규칙 엔진과 게임이 이 결과로 한다 (0004).

- 자리의 블록은 자리로 맞춘다. 앞에 있고 이번에 없으면 빠진 것, 앞에 없고 이번에 있으면 생긴 것이다.
- 나온 길이가 기준 넘게 바뀐 블록은 밀린 채 남은 것이다 (0004의 2).
- 탑 위와 탑 밖의 블록은 자리가 없어 가운데끼리 가까운 것으로 맞춘다 (가까운 짝부터).
- 어느 한쪽에서 보지 못한 자리가 있으면 그 자리는 판단하지 않고, 결과를 "unclear"로 둔다.
"""

import math

from jenga_msgs import Block, MoveSeen, Slot, TowerState
from jenga_msgs.tower import Verdict
from jenga_tower.params import JengaParams


def _distance_mm(a: Block, b: Block) -> float:
    return math.dist(a.pose.xyz_mm, b.pose.xyz_mm)


def match_blocks(
    before: list[Block], after: list[Block], limit_mm: float
) -> tuple[list[int], list[int]]:
    """가까운 짝부터 맞춘다. 맞지 않은 (앞의 번호, 이번의 번호)를 낸다."""
    pairs = sorted(
        (_distance_mm(a, b), i, j)
        for i, a in enumerate(before)
        for j, b in enumerate(after)
        if _distance_mm(a, b) <= limit_mm
    )
    used_before: set[int] = set()
    used_after: set[int] = set()
    for _, i, j in pairs:
        if i not in used_before and j not in used_after:
            used_before.add(i)
            used_after.add(j)
    return (
        [i for i in range(len(before)) if i not in used_before],
        [j for j in range(len(after)) if j not in used_after],
    )


def _slot(key: tuple[int, int]) -> Slot:
    return Slot.model_validate({"layer": key[0], "index": key[1]})


def compare(before: TowerState, after: TowerState, params: JengaParams) -> MoveSeen:
    """앞 상태와 이번 상태의 차이."""
    shift_mm = params.diff.shift * 1e3
    match_mm = params.diff.match * 1e3

    blocks_before = {b.slot.key(): b for b in before.slots if b.slot is not None}
    blocks_after = {b.slot.key(): b for b in after.slots if b.slot is not None}
    unseen = {s.key() for s in before.unseen} | {s.key() for s in after.unseen}

    removed = sorted(k for k in blocks_before if k not in blocks_after and k not in unseen)
    appeared = sorted(k for k in blocks_after if k not in blocks_before and k not in unseen)
    shifted = sorted(
        k
        for k in blocks_before.keys() & blocks_after.keys()
        if abs((blocks_after[k].protrusion_mm or 0.0) - (blocks_before[k].protrusion_mm or 0.0))
        > shift_mm
    )

    vanished_i, placed_j = match_blocks(before.top, after.top, match_mm)
    _, fallen_j = match_blocks(before.off_tower, after.off_tower, match_mm)
    placed = [after.top[j] for j in placed_j]
    vanished = [before.top[i] for i in vanished_i]
    fallen = [after.off_tower[j] for j in fallen_j]

    verdict: Verdict
    if fallen or vanished:
        verdict = "fallen"
    elif unseen or appeared:
        verdict = "unclear"
    elif len(removed) == 1 and len(placed) == 1:
        verdict = "move"
    elif not removed and not placed:
        verdict = "none"
    else:
        verdict = "unclear"

    return MoveSeen(
        verdict=verdict,
        removed=[_slot(k) for k in removed],
        appeared=[_slot(k) for k in appeared],
        placed=placed,
        shifted=[_slot(k) for k in shifted],
        fallen=fallen,
        vanished=vanished,
        unseen=[_slot(k) for k in sorted(unseen)],
    )
