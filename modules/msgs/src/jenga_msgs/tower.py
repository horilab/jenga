"""탑 상태 (0003의 4): 보기 한 번(보는 자세 여럿)을 모은 결과. 실물 인식과 참값 인식이 같은 메시지를 낸다.

좌표는 셀 좌표계다 (horibot 0046의 2의 셀). 블록의 자세는 블록 가운데에 두고, 블록 좌표계는 x가 길이, y가 폭, z가
두께(위) 쪽이다. 처음 쌓은 탑의 자리와 그 좌표의 약속은 `jenga_tower.geometry`에 있다.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from horilab_msgs import Message, Pose


class Slot(Message):
    """처음 쌓은 탑의 자리."""

    layer: Annotated[int, Field(ge=1)]
    """층: 맨 아래가 1이다"""
    index: Literal[-1, 0, 1]
    """층 안의 자리: 가운데가 0이다. +1은 그 층 블록의 길이 방향에서 z 둘레로 +90° 돈 쪽이다"""

    def key(self) -> tuple[int, int]:
        """(층, 자리)."""
        return (self.layer, self.index)


Face = Literal["end", "side", "top"]
"""블록의 면: 끝면(블록 x 쪽), 긴 옆면(y 쪽), 윗면·밑면(z 쪽)."""
Axis = Literal["x", "y", "z"]


class Block(Message):
    """본 블록 하나."""

    pose: Pose
    """블록 가운데의 자세 (셀 좌표계)"""
    slot: Slot | None = None
    """처음 쌓은 탑의 자리에 있으면 그 자리. 탑 위에 놓인 블록과 탑 밖의 블록은 없다"""
    protrusion_mm: float | None = None
    """자리에 있는 블록이 길이 방향으로 제자리에서 움직인 길이 [mm]. +는 블록 좌표계의 x 쪽이다. 모르면 없다"""
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    """믿음 (0 ~ 1). 참값 인식은 1이다"""
    faces: list[Face] = Field(default_factory=list)
    """실물 인식이 본 면 (0006의 4). 참값과 가짜 인식은 비워 둔다"""
    measured: list[Axis] = Field(default_factory=lambda: ["x", "y", "z"])
    """가운데를 잰 블록 축 (0006의 4). 가려서 못 잰 축은 빠진다: x가 없으면 나온 길이를 믿을 수 없다"""

    @model_validator(mode="after")
    def _protrusion_needs_slot(self) -> Self:
        if self.protrusion_mm is not None and self.slot is None:
            raise ValueError("나온 길이는 자리에 있는 블록에만 있다")
        return self


class TowerState(Message):
    """탑 상태."""

    t_ms: Annotated[int, Field(ge=0)]
    """버스 시각 [ms]: 보기에 쓴 마지막 장의 때"""
    slots: list[Block]
    """처음 쌓은 탑의 자리에 있는 블록. 빠진 자리의 블록은 없다"""
    unseen: list[Slot] = Field(default_factory=list)
    """이번 보기에서 블록이 있는지 없는지 알지 못한 자리"""
    top: list[Block] = Field(default_factory=list)
    """탑 위에 올려놓은 블록 (자리가 없다)"""
    off_tower: list[Block] = Field(default_factory=list)
    """탑에서 떨어져 책상에 있는 블록. 집는 자리의 블록은 넣지 않는다"""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        keys: list[tuple[int, int]] = []
        for block in self.slots:
            if block.slot is None:
                raise ValueError("slots의 블록에는 자리가 있어야 한다")
            keys.append(block.slot.key())
        if len(set(keys)) != len(keys):
            raise ValueError("한 자리에 블록이 둘이다")
        if {slot.key() for slot in self.unseen} & set(keys):
            raise ValueError("본 자리가 unseen에도 있다")
        if any(block.slot is not None for block in [*self.top, *self.off_tower]):
            raise ValueError("탑 위와 탑 밖의 블록에는 자리가 없다")
        return self

    def slot_keys(self) -> set[tuple[int, int]]:
        """블록이 있는 자리 (층, 자리)."""
        return {block.slot.key() for block in self.slots if block.slot is not None}


Verdict = Literal["move", "none", "fallen", "unclear"]
"""두 탑 상태의 차이로 본 판단 (`MoveSeen`)."""
