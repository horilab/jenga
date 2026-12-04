"""보기와 대기 자세로 (0003의 3, 4).

보기 포트: 솜씨는 팔을 보는 자세에 정밀하게 세운 뒤 인식에 "보라"를 묻는다. 게임의 실행기가 그 물음을 버스로 인식에
잇고, 시험은 가짜 인식이 답한다.
"""

from horilab_msgs import Steps, ask
from horilab_robot import Moved, Named, PathTo
from jenga_msgs import Look, LookWhat, Seen
from jenga_skills.names import WAIT


def look(view: str, what: LookWhat) -> Steps[Seen]:
    """보는 자세에 길 찾아 가서 정밀하게 선 뒤 본다."""
    yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
    return (yield from ask(Look(view=view, what=what), Seen))


def go_wait() -> Steps[None]:
    """대기 자세로 길 찾아 간다."""
    yield from ask(PathTo(to=Named(name=WAIT)), Moved)
