"""두 탑 상태의 차이로 본 수 (0003의 2): 사람 차례 뒤 다시 보기에서 사람이 둔 수를 안다.

판정은 하지 않는다. 판정은 규칙 엔진이 하고, 애매하거나 떨어진 블록이 있으면 게임이 화면에 묻는다 (0004의 1, 5).
"""

from pydantic import Field

from horilab_msgs import Message
from jenga_msgs.tower import Block, Slot, Verdict


class MoveSeen(Message):
    """차이로 본 수."""

    verdict: Verdict
    """move: 자리의 블록 하나가 빠지고 탑 위에 하나가 얹혔다. none: 빠지거나 얹힌 것이 없다. fallen: 탑에서 떨어진 블록이
    있다. unclear: 그 밖이다 (화면에 묻는다)"""
    removed: list[Slot] = Field(default_factory=list)
    """블록이 빠진 자리"""
    appeared: list[Slot] = Field(default_factory=list)
    """앞에는 비었는데 블록이 생긴 자리"""
    placed: list[Block] = Field(default_factory=list)
    """새로 탑 위에 얹힌 블록"""
    shifted: list[Slot] = Field(default_factory=list)
    """빠지지 않고 길이 방향으로 밀린 채 남은 블록의 자리 (0004의 2: 화면에 참고로 보인다)"""
    fallen: list[Block] = Field(default_factory=list)
    """새로 탑 밖(책상)에 있는 블록"""
    vanished: list[Block] = Field(default_factory=list)
    """앞에는 탑 위에 있었는데 이번에 보이지 않는 블록 (앞 상태의 자세)"""
    unseen: list[Slot] = Field(default_factory=list)
    """앞이나 이번 보기에서 있는지 없는지 알지 못한 자리"""
