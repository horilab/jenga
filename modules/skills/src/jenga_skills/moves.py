"""보기와 대기 자세로 (0003의 3, 4).

보기 포트: 솜씨는 팔을 보는 자세에 정밀하게 세운 뒤 인식에 "보라"를 묻는다. 게임의 실행기가 그 물음을 버스로 인식에
잇고, 시험은 가짜 인식이 답한다.
"""

from horilab_msgs import Steps, ask
from horilab_robot import Moved, Named, PathTo
from jenga_msgs import Block, Look, LookWhat, Seen, Slot
from jenga_skills.names import WAIT, Reach, end_view


def look(view: str, what: LookWhat, slot: Slot | None = None) -> Steps[Seen]:
    """보는 자세에 길 찾아 가서 정밀하게 선 뒤 본다."""
    yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
    return (yield from ask(Look(view=view, what=what, slot=slot), Seen))


def go_wait() -> Steps[None]:
    """대기 자세로 길 찾아 간다."""
    yield from ask(PathTo(to=Named(name=WAIT)), Moved)


def relook(reach: Reach, height: int) -> Steps[tuple[list[Block], int]]:
    """다시 보기 (0003의 2): 둘레를 도는 보는 자세들과, 탑이 height층일 때 맨 위를 보는 자세에서 본다. 본 블록 전부와
    마지막 장의 시각을 낸다. 모으기는 탑 계산(`jenga_tower.tower_state`)이 한다."""
    views = list(reach.tour)
    top = reach.top_view_for(height)
    if top is not None:
        views.append(top)
    if not views:
        raise RuntimeError("자세 표에 다시 보기 자세가 없다 (jenga/보기/둘레/…, jenga/보기/위/…)")
    blocks: list[Block] = []
    t_ms = 0
    for view in views:
        seen = yield from look(view, "whole")
        blocks.extend(seen.blocks)
        t_ms = max(t_ms, seen.t_ms)
    return blocks, t_ms


def look_end(
    reach: Reach, layer: int, index: int, face: int, what: LookWhat
) -> Steps[list[Block] | None]:
    """자리 (layer, index) 블록의 face 쪽 끝면을 보는 자세에서 본다 (밀기 전 끝면, 민 뒤 나온 끝). 표에 그 자세가
    없으면 보지 않고 None이다."""
    if (layer, index, face) not in reach.ends:
        return None
    slot = Slot.model_validate({"layer": layer, "index": index})
    seen = yield from look(end_view(layer, index, face), what, slot)
    return seen.blocks
