"""톡 치고 보기의 기록 (2026-12-10, 사용자 동의. 설계는 jenga `build/push-2026-12-09/analysis-2026-12-10.md`의
"톡 치고 보기").

블록 하나를 손가락으로 조금씩 더 밀며(그리퍼를 벌리거나 팔을 밀어), 걸음마다 카메라가 같은 자세로 찍은 장을 앞 장과
견줘 블록마다 움직인 양을 남긴다 (`jenga_perception.change`). 손가락은 끝면 앞에서 떠나므로, 과녁이 처음 움직인
걸음이 닿은 때다 (부하로는 닿음을 모른다, 2026-12-07·12-09). 문턱으로 "빡빡하다"를 가르지 않고 숫자만 남긴다: 판단이
응답의 꼴(손가락이 간 만큼 과녁이 갔나, 과녁 대비 누가 몇 분의 일 따라왔나, 떼면 돌아오나)과 결과(빠졌나,
무너졌나)를 짝지어 배우는 재료다 (0007의 10 계단 2 ~ 3).
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Message, Note, Pose, Vec3
from jenga_msgs.scene import SceneState
from jenga_msgs.tower import Slot

TapMethod = Literal["gripper", "arm"]
"""미는 손: 그리퍼를 벌려 손가락 바깥 면으로 민다(팔은 서 있다), 팔을 지킴이 직선으로 민다"""


class BlockMove(Message):
    """블록 하나가 같은 자세 두 장 사이에 장 가로·세로로 움직인 양 (보이는 면 영역의 가운데 값)."""

    block: Annotated[int, Field(ge=0)]
    """장면의 블록 번호"""
    u_mm: float
    v_mm: float
    spread_mm: Annotated[float, Field(ge=0.0)]
    """영역 안 화소 움직임의 p90 − p10: 작으면 한 덩어리로 움직였다"""
    pixels: Annotated[int, Field(ge=0)]


class TapStep(Message):
    """톡의 한 걸음: 손가락을 출발 자리에서 finger_mm까지 보낸 뒤 본 움직임 (앞 장 대비). 그리퍼 톡은 손가락이 민 채로,
    팔 톡은 팔이 출발 자리로 돌아온 뒤에 본다 (밀 때는 카메라가 팔과 같이 움직인다)."""

    finger_mm: Annotated[float, Field(ge=0.0)]
    """손가락이 출발 자리에서 간 거리 (그리퍼는 잰 폭의 반, 팔은 지킴이 직선의 끝점)"""
    blocked: bool
    """그리퍼가 그 폭 전에 막혀 섰다 / 팔의 지킴이가 걸렸다"""
    t_ms: Annotated[int, Field(ge=0)]
    """본 장면 시각"""
    aligned: bool = True
    """앞 장과 맞췄다. 아니면 움직임을 몰라 톡을 그친다"""
    moves: list[BlockMove] = Field(default_factory=list)


class TapRecord(Note):
    """톡 하나의 기록. 흐름이 톡을 마치고 내고, 실행기가 수 기록에 남긴다. 장 자체는 판 폴더의 카메라 기록에 있고,
    장면 시각(t_before, 걸음의 t_ms, t_after)으로 찾는다."""

    n: Annotated[int, Field(ge=1)]
    """이 판의 톡 차례"""
    block: Annotated[int, Field(ge=0)]
    slot: Slot | None = None
    sign: Literal[1, -1]
    """블록이 밀려 가는 쪽 (탑의 그 층 길이 방향의 +/−)"""
    method: TapMethod
    command_mm: Annotated[float, Field(gt=0.0)]
    """과녁이 이만큼 움직이면 그친다"""
    gap_mm: Annotated[float, Field(ge=0.0)]
    """출발 자리에서 손가락과 (트윈의) 끝면 사이"""
    finger_mm: Annotated[float, Field(ge=0.0)]
    """손가락이 출발 자리에서 간 가장 긴 거리"""
    camera: Pose | None = None
    """장을 찍은 카메라 자세 (셀). 참값과 가짜 인식은 없다"""
    still: bool
    """앞 장을 찍을 때 카메라가 멈춰 있었나 (horilab_vision.motion.still)"""
    t_before: Annotated[int, Field(ge=0)]
    steps: list[TapStep] = Field(default_factory=list)
    t_after: Annotated[int, Field(ge=0)]
    after: list[BlockMove] = Field(default_factory=list)
    """손가락을 출발 자리로 되돌린 뒤의 움직임 (팔 톡은 마지막 걸음과 같다)"""
    scene: SceneState
    """톡 앞의 장면 (블록 번호의 뜻)"""
    shift_mm: Vec3 | None = None
    """그리퍼 톡 자세를 자세 표의 자세에서 옮긴 양 (셀) [mm]: 자세 표를 셈한 뒤 다시 본 장들로 고친 과녁 자리의 차다
    (트윈 옮김, 2026-12-11). 없으면 자세 표 그대로"""
    probe_mm: Vec3 | None = None
    """더듬어 치기 (2026-12-11): 고친 톡 자세에서 미는 쪽으로 곧게 더 들어가 친 양 (셀) [mm]. 출발은 shift_mm에 이것을
    더한 자리다. 없으면 더듬기가 아니다"""
