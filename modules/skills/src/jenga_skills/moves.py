"""보기와 대기 자세로 (0003의 3, 4).

보기 포트: 솜씨는 팔을 보는 자세에 정밀하게 세운 뒤 인식에 "보라"를 묻는다. 게임의 실행기가 그 물음을 버스로 인식에
잇고, 시험은 가짜 인식이 답한다.
"""

from horilab_msgs import Steps, ask
from horilab_robot import Blocked, Margin, Moved, Named, PathTo
from jenga_msgs import Block, Look, LookWhat, Seen, Slot
from jenga_skills.names import TOWER, WAIT, Reach, end_view


class LookFailed(RuntimeError):
    """보기가 장을 받지 못했다 (보기 모듈이 거절했거나 상한 안에 답하지 않음: 카메라·인식 오류). 위험이 아니라 실패로
    남기고 다른 보기로 이어 간다 (jenga CLAUDE.md "큰 방향" 2·3)."""


TOUR_MARGINS = [Margin(other=TOWER, mm=0.0)]
"""다시 보기 길의 탑 묶음 여유 (탑 묶음이 장면에 있을 때만 준다: 없으면 로봇 모듈이 받지 않는다): 사람 차례 뒤의 탑 묶음은 탑보다 둘레 20 mm, 위로 75 mm 넉넉한 덩어리라(`stale_tower`)
그 겉에 장면 여유(3 mm)를 더하면 둘레를 도는 보기 자세가 막힌다 (12-12 리허설: 위팔이 덩어리 여유 안으로 0.8 mm). 보는
자세는 탑에서 200 mm 넘게 떨어져 있다"""


def look(
    view: str, what: LookWhat, slot: Slot | None = None, margins: list[Margin] | None = None
) -> Steps[Seen]:
    """보는 자세에 길 찾아 가서 정밀하게 선 뒤 본다."""
    yield from ask(PathTo(to=Named(name=view), precise=True, margins=margins or []), Moved)
    return (yield from ask(Look(view=view, what=what, slot=slot), Seen))


def go_wait() -> Steps[None]:
    """대기 자세로 길 찾아 간다."""
    yield from ask(PathTo(to=Named(name=WAIT)), Moved)


def relook(
    reach: Reach, height: int, margins: list[Margin] | None = None
) -> Steps[tuple[list[Block], int, bool]]:
    """다시 보기 (0003의 2): 둘레를 도는 보는 자세들과, 탑이 height층일 때 맨 위를 보는 자세에서 본다. 본 블록 전부와
    마지막 장의 시각을 낸다. 모으기는 탑 계산(`jenga_tower.tower_state`)이 한다. 가는 길이 막힌 보기 자세는 건너뛰고 다른
    자세로 본다 (12-12 리허설: 사람 차례 뒤 탑 덩어리에 위에서 내려다보는 자세 몇이 막혔다). 장을 받지 못한 보기
    (`LookFailed`)도 건너뛴다. 하나도 못 봤으면 마지막 막힘이나 실패를 올린다. 셋째 값은 본 자세가 다 보이는 범위의 블록을
    다 봤는지다 (`Seen.complete`, 건너뛴 자세가 있으면 거짓)."""
    views = list(reach.tour)
    top = reach.top_view_for(height)
    if top is not None:
        views.append(top)
    if not views:
        raise RuntimeError("자세 표에 다시 보기 자세가 없다 (jenga/보기/둘레/…, jenga/보기/위/…)")
    blocks: list[Block] = []
    t_ms = 0
    seen_any = False
    complete = True
    last: Blocked | LookFailed | None = None
    for view in views:
        try:
            seen = yield from look(view, "whole", margins=margins)
        except (Blocked, LookFailed) as error:
            last = error
            complete = False
            continue
        seen_any = True
        complete = complete and seen.complete
        blocks.extend(seen.blocks)
        t_ms = max(t_ms, seen.t_ms)
    if not seen_any and last is not None:
        raise last
    return blocks, t_ms, complete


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
