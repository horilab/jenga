"""인식의 약속 (0003의 4): 게임이 팔을 보는 자세에 세운 뒤 묻는 "보라"와 그 답.

인식은 팔이 보는 자세에 선 뒤의 한 장, 그때의 팔 자세, 보정된 카메라 자리로 본 블록을 답한다. 블록을 탑의 자리에
맞추는 것(층, 자리, 어긋난 정도)은 탑 계산(`jenga_tower`)이 한다: 실물 인식, 참값 인식, 가짜 인식이 같은 셈을 쓰게
하려는 것이다. 밀기 전 끝면까지 거리와 높이는 밀기 솜씨를 만들 때 더한다 (0003의 9의 단계 8).
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Ask, Message
from jenga_msgs.tower import Block

LookWhat = Literal["pick_area", "tower"]
"""pick_area: 집는 자리의 블록. tower: 탑 맨 위와 탑 둘레의 블록."""


class Look(Ask):
    """보라: 팔이 보는 자세에 선 뒤 한 장으로 본다. 답은 `Seen`이다."""

    view: str
    """팔이 선 보는 자세의 이름 (응용 자세)"""
    what: LookWhat


class Seen(Message):
    """본 블록."""

    t_ms: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]: 본 장의 때"""
    blocks: list[Block] = Field(default_factory=list)
    """본 블록의 자세와 믿음. 자리는 비워 둔다 (탑 계산이 맞춘다)"""
