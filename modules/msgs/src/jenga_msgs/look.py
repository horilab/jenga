"""인식의 약속 (0003의 4): 게임이 팔을 보는 자세에 세운 뒤 묻는 "보라"와 그 답.

인식은 팔이 보는 자세에 선 뒤의 한 장, 그때의 팔 자세, 보정된 카메라 자리로 본 블록을 답한다. 블록을 탑의 자리에
맞추는 것(층, 자리, 어긋난 정도, 나온 길이)은 탑 계산(`jenga_tower`)이 한다: 실물 인식, 참값 인식, 가짜 인식이 같은 셈을
쓰게 하려는 것이다.

가까운 보기(`near`)와 놓은 블록 재기(`placed`)는 장면이 아는 블록(`target`)을 한 장으로 잰다 (0006의 1, 걸음 1). 길이는
mm, 각은 °다.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from horilab_msgs import Ask, Message, Pose
from jenga_msgs.tower import Block, Slot

LookWhat = Literal["pick_area", "tower", "whole", "end_face", "out_end", "near", "placed"]
"""pick_area: 집는 자리의 블록. tower: 쌓는 동안 탑 맨 위와 탑 둘레의 블록 (위에서 보이는 것). whole: 다시 보기에서 그
자세로 보이는 탑의 블록 전부와 탑 위, 탑 둘레 책상의 블록. end_face: 밀기 전에 slot 블록의 끝면 (끝면까지 거리와 높이를
고친다). out_end: 민 뒤 반대편으로 나온 slot 블록의 끝. near: 과녁 블록(`target`)의 홈을 가까이서 찾는다 (가까운 보기 v1).
placed: 놓은 블록(`target`은 겨눈 자세)을 같은 층에 먼저 놓인 이웃(`neighbours`)에 대어 잰다."""

Vec2 = Annotated[list[float], Field(min_length=2, max_length=2)]
"""두 값 (셀 x, y나 블록의 길이 쪽, 가로 쪽)."""


class Look(Ask):
    """보라: 팔이 보는 자세에 선 뒤 한 장으로 본다. 답은 `Seen`이다."""

    view: str
    """팔이 선 보는 자세의 이름 (응용 자세). 셈한 자세(가까운 보기)면 그 자세를 가리키는 이름"""
    what: LookWhat
    slot: Slot | None = None
    """end_face와 out_end에서 볼 블록의 자리"""
    target: Pose | None = None
    """near와 placed: 장면이 아는 과녁 블록의 자세 (placed는 겨눈 자세). 윗면 높이도 이것으로 안다"""
    neighbours: list[Pose] = Field(default_factory=list)
    """placed: 같은 층에 먼저 놓인 이웃 블록의 자세 (장면이 아는 것)"""

    @model_validator(mode="after")
    def _target_for_near_and_placed(self) -> Self:
        if self.what in ("near", "placed") and self.target is None:
            raise ValueError(f"{self.what} 보기는 과녁 블록의 자세(target)가 있어야 한다")
        return self


SeenWarning = Literal["table_height", "readings_differ", "camera_fix"]
"""table_height: 탑 둘레 책상 높이가 벗어났다 (카메라 자세가 틀어졌을 수 있다, 0006의 5). readings_differ: 한 끝면을
두 읽기(상자 맞추기, 줄 읽기)가 다르게 냈다 (0006의 2의 5). camera_fix: 책상 평면으로 고친 카메라 자리의 양이 받는
한계를 넘었다 (책상 아닌 면을 잡았거나 팔이 다르게 섰다): 그 장으로 계획을 내지 않아 본 것이 비어 있다 (jenga
CLAUDE.md의 실물 로봇을 움직이는 날)."""


class NearFound(Message):
    """가까운 보기의 답 (0006의 1): 과녁 블록의 홈 가운데와 길이 방향 (셀 좌표)."""

    found: bool
    why: str | None = None
    """못 찾은 까닭: no_block(과녁 둘레에 블록이 없다), groove_weak(홈 가장자리가 한쪽으로 약하다: 홈이 없거나 가렸다),
    outer_few(둘레 가장자리 점이 적다), off_center(홈과 둘레 가운데가 어긋난다), far_from_target(받았지만 과녁 창 밖:
    다른 블록), 그 밖은 맞춤의 까닭 (outside, outer_edges, groove_edges …)"""
    groove_mm: Vec2 | None = None
    """홈 가운데 (셀 x, y) [mm]"""
    block_mm: Vec2 | None = None
    """블록 윗면 가운데 (셀 x, y) [mm]"""
    yaw_deg: float | None = None
    """블록 길이 방향 (셀 x에서 z 둘레) [°]"""
    first: str = ""
    """답을 낸 첫 걸음: seg(분할 조각), depth(깊이 상자). 못 찾았으면 빈 글"""
    face_vis: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    """블록 윗면 둘레가 보인 몫 (가리지 않은 몫): 둘레가 다 보이는데 홈 가장자리가 없으면 뒤집힘이다 (2026-12-08 뒤집힌
    블록 세 장). 맞춤까지 가지 못했으면 없다"""


class PlacedFound(Message):
    """놓은 블록 재기의 답 (0006의 1의 확인 보기): 놓은 블록의 겨눈 자세와의 어긋남. 길이 쪽·가로 쪽은 겨눈 블록의 길이
    방향과 그 직각 쪽이다."""

    found: bool
    why: str | None = None
    """재지 못한 까닭 (맞춤의 까닭이나 outer_few)"""
    to_aim_mm: Vec2 | None = None
    """셀 좌표의 겨눈 자리와의 차 (길이 쪽, 가로 쪽) [mm]: 카메라 자리 오차가 든다"""
    to_aim_deg: float | None = None
    in_photo_mm: Vec2 | None = None
    """같은 사진의 이웃들에 대어 낸 어긋남의 가운데 값 (길이 쪽, 가로 쪽) [mm]: 카메라 자리 오차가 거의 빠진다. 믿을 만한
    이웃이 없으면 없다"""
    in_photo_deg: float | None = None
    neighbours: Annotated[int, Field(ge=0)] = 0
    """대어 잰 믿을 만한 이웃 수"""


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
    near: NearFound | None = None
    """near 보기의 답"""
    placed: PlacedFound | None = None
    """placed 보기의 답"""
