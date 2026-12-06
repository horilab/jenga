"""인식의 약속 (0003의 4): 게임이 팔을 보는 자세에 세운 뒤 묻는 "보라"와 그 답.

인식은 팔이 보는 자세에 선 뒤의 한 장, 그때의 팔 자세, 보정된 카메라 자리로 본 블록을 답한다. 블록을 탑의 자리에
맞추는 것(층, 자리, 어긋난 정도, 나온 길이)은 탑 계산(`jenga_tower`)이 한다: 실물 인식, 참값 인식, 가짜 인식이 같은 셈을
쓰게 하려는 것이다.
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Ask, Message, Pose
from jenga_msgs.tower import Block, Slot

LookWhat = Literal["pick_area", "tower", "whole", "end_face", "out_end"]
"""pick_area: 집는 자리의 블록. tower: 쌓는 동안 탑 맨 위와 탑 둘레의 블록 (위에서 보이는 것). whole: 다시 보기에서 그
자세로 보이는 탑의 블록 전부와 탑 위, 탑 둘레 책상의 블록. end_face: 밀기 전에 slot 블록의 끝면 (끝면까지 거리와 높이를
고친다). out_end: 민 뒤 반대편으로 나온 slot 블록의 끝."""


class Look(Ask):
    """보라: 팔이 보는 자세에 선 뒤 한 장으로 본다. 답은 `Seen`이다."""

    view: str
    """팔이 선 보는 자세의 이름 (응용 자세)"""
    what: LookWhat
    slot: Slot | None = None
    """end_face와 out_end에서 볼 블록의 자리"""


SeenWarning = Literal["table_height", "readings_differ"]
"""table_height: 탑 둘레 책상 높이가 벗어났다 (카메라 자세가 틀어졌을 수 있다, 0006의 5). readings_differ: 한 끝면을
두 읽기(상자 맞추기, 줄 읽기)가 다르게 냈다 (0006의 2의 5)."""


class Seen(Message):
    """본 블록."""

    t_ms: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]: 본 장의 때"""
    blocks: list[Block] = Field(default_factory=list)
    """본 블록의 자세와 믿음. 자리는 비워 둔다 (탑 계산이 맞춘다)"""
    camera: Pose | None = None
    """찍은 때의 카메라 자세 (셀 좌표계, 0006의 4). 참값과 가짜 인식은 없다"""
    table_z_mm: float | None = None
    """탑 둘레 책상 높이 (셀 z) [mm]. 재지 못했으면 없다"""
    warnings: list[SeenWarning] = Field(default_factory=list)
    model: str | None = None
    """쓴 모델 판 (이름@지문 앞 12자)"""
    frames: list[str] = Field(default_factory=list)
    """쓴 장"""
