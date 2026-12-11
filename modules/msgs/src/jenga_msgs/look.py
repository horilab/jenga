"""인식의 약속 (0003의 4): 게임이 팔을 보는 자세에 세운 뒤 묻는 "보라"와 그 답.

인식은 팔이 보는 자세에 선 뒤의 한 장, 그때의 팔 자세, 보정된 카메라 자리로 본 블록을 답한다. 블록을 탑의 자리에
맞추는 것(층, 자리, 어긋난 정도, 나온 길이)은 탑 계산(`jenga_tower`)이 한다: 실물 인식, 참값 인식, 가짜 인식이 같은 셈을
쓰게 하려는 것이다.
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Ask, Message, Pose, Vec3
from jenga_msgs.scene import SceneState
from jenga_msgs.tap import BlockMove
from jenga_msgs.tower import Block, Slot


def look_key(app: str) -> str:
    """보라 묻기 (묻고 답: `Look` JSON → `Seen` JSON): 보기 모듈(`python -m jenga_perception`)이 받는다 (2026-12-12)."""
    return f"{app}/perception/look"


def seen_key(app: str) -> str:
    """보기 모듈이 답마다 다시 내는 `Seen` (봉투): 묻고 답은 기록기에 가지 않는다 (0003의 6)."""
    return f"{app}/perception/seen"


LookWhat = Literal["pick_area", "tower", "whole", "end_face", "out_end", "before", "change", "twin"]
"""pick_area: 집는 자리의 블록. tower: 쌓는 동안 탑 맨 위와 탑 둘레의 블록 (위에서 보이는 것). whole: 다시 보기에서 그
자세로 보이는 탑의 블록 전부와 탑 위, 탑 둘레 책상의 블록. end_face: 밀기 전에 slot 블록의 끝면 (끝면까지 거리와 높이를
고친다). out_end: 민 뒤 반대편으로 나온 slot 블록의 끝. before: 톡 치기 앞 장을 view 이름으로 잡아 둔다 (카메라가 멈출
때까지 기다린다). change: 지금 장을 같은 view의 잡아 둔 앞 장과 견줘 블록마다 움직인 양을 낸다 (톡 치고 보기, 2026-12-10). twin: 다시
보기, 장면으로 이 장이 잘 보였나와 트윈 옮김(`TwinFix`)을 낸다 (앞 장을 잡아 두지 않는다, 2026-12-11). before와 change도
scene이 있으면 잘 보였나를 재고, before는 트윈 옮김도 낸다."""


class Look(Ask):
    """보라: 팔이 보는 자세에 선 뒤 한 장으로 본다. 답은 `Seen`이다."""

    view: str
    """팔이 선 보는 자세의 이름 (응용 자세)"""
    what: LookWhat
    slot: Slot | None = None
    """end_face와 out_end에서 볼 블록의 자리"""
    scene: SceneState | None = None
    """before·change·twin에서 블록 영역을 그릴 장면 (답의 블록 번호가 이 장면의 번호다)"""
    frames: Annotated[int, Field(ge=1, le=30)] | None = None
    """before·twin에서 받아 깊이를 겹칠 장 수 (없으면 인식의 기본): 다시 보기의 "장 수"다"""


SeenWarning = Literal["table_height", "readings_differ", "unaligned", "moving", "depth_sparse"]
"""table_height: 탑 둘레 책상 높이가 벗어났다 (카메라 자세가 틀어졌을 수 있다, 0006의 5). readings_differ: 한 끝면을
두 읽기(상자 맞추기, 줄 읽기)가 다르게 냈다 (0006의 2의 5). unaligned: change에서 앞 장과 지금 장을 맞추지 못해 움직임을
모른다. moving: before·change에서 잇단 장이 멈추지 않았다 (카메라나 탑이 아직 움직인다). depth_sparse: 장면 블록이
그려진 화소에서 깊이가 트윈과 맞는 몫이 `[look] depth_match_min` 아래다: 이 장으로는 트윈이 맞는지 볼 수 없다 (2026-12-10
그리퍼 톡 자세 1 ~ 2 %, 팔 톡 자세 30 %)."""


class SeenQuality(Message):
    """장이 잘 보였나 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번): 판단이 다시 보기와 그 방식(거리·각도·노출·장 수)을
    고르는 재료다. 장면(트윈) 블록이 장에 그려진 화소에서 잰다. 장면이 없으면 인식이 블록으로 본 화소에서 잰다."""

    pixels: Annotated[int, Field(ge=0)]
    """잰 화소 수"""
    depth_read: Annotated[float, Field(ge=0.0, le=1.0)]
    """깊이가 읽힌 몫"""
    depth_match: float | None = None
    """깊이가 트윈 면에서 `[look] match_mm` 안인 몫 (장면이 없으면 없다)"""
    depth_offset_mm: float | None = None
    """맞는 화소에서 잰 깊이 − 트윈 깊이의 가운데 값: +면 실제가 트윈보다 카메라에서 멀다"""
    washed: Annotated[float, Field(ge=0.0, le=1.0)]
    """왼쪽 눈 영상이 하얗게 날아간(250 이상) 몫"""
    distance_mm: float | None = None
    """잰 화소까지 카메라 z의 가운데 값 (트윈 깊이, 장면이 없으면 잰 깊이)"""


class TwinFix(Message):
    """장 하나로 맞춘 트윈 옮김 (2026-12-11): 장면 블록을 다 같이 shift_mm만큼 옮기면 잰 깊이 점이 트윈 면에 가장 잘
    맞는다 (점-면 거리, 옮김 3자유도). 장이 잡아 주는 쪽은 본 면의 법선이 펼치는 쪽뿐이다: 탑 옆면 하나만 보면 그 법선
    쪽만 잡히고, 나머지 쪽은 0에 둔다. 팔 셈 카메라 자세가 틀어진 만큼(12-10 톡 자세에서 10 mm쯤 가설)을 이것으로 본다."""

    shift_mm: Vec3
    """옮김 (셀 좌표) [mm]"""
    normals: Annotated[list[Vec3], Field(min_length=3, max_length=3)]
    """맞춘 점의 면 법선 n의 n nᵀ 평균 (3×3, 대각합 1): 쪽 d가 잡힌 정도는 dᵀ·normals·d다 (0이면 안 잡힘)"""
    rms_mm: Annotated[float, Field(ge=0.0)]
    """맞춘 뒤 남은 점-면 거리의 rms"""
    points: Annotated[int, Field(ge=0)]
    """맞춘 점 수"""
    source: Literal["depth", "bands"] = "depth"
    """depth: 잰 깊이 점을 트윈 면에 맞춤. bands: 장에서 찾은 층 띠를 그린 트윈의 층에 맞춤 (높이 쪽만 잡힌다, 깊이가 없는
    가까운 장에서도 난다: 2026-12-11 걸음 0. 카메라와 손가락이 같은 팔에 있어 이만큼 트윈 높이를 고치면 손가락이 과녁 층
    가운데로 간다)"""

    def held(self, direction: Vec3) -> float:
        """쪽 direction(단위 벡터)이 잡힌 정도: 맞춘 점의 법선이 그 쪽과 이루는 cos²의 평균."""
        return float(
            sum(
                direction[i] * self.normals[i][j] * direction[j] for i in range(3) for j in range(3)
            )
        )

    def support(self, direction: Vec3) -> float:
        """쪽 direction을 잡아 준 점 수 (cos²의 합 = 잡힌 정도 × 점 수). 12-10 먼 보기 v1은 잡힘 0.06에 점 3만이라
        1800쯤이었고, 그 쪽에 넣은 10 mm를 9.9 mm로 찾았다."""
        return self.held(direction) * self.points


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
    moves: list[BlockMove] = Field(default_factory=list)
    """change의 답: 블록마다 앞 장 대비 움직인 양"""
    still: bool | None = None
    """before의 답: 카메라가 멈춘 장을 잡았나"""
    quality: SeenQuality | None = None
    """이 장이 잘 보였나 (재지 않았으면 없다)"""
    fix: TwinFix | None = None
    """이 장으로 맞춘 트윈 옮김 (장면이 있고 맞출 점이 있을 때만)"""
    complete: bool = False
    """보이는 범위의 블록을 다 봤다 (가짜 인식): 못 본 자리의 블록은 없는 것이다. 실물 먼 보기는 다 보지 못해(12-12 탑
    재기 8곳에서 39개 가운데 22개) 거짓이다: 못 본 자리는 빠졌는지 모른다 (보이는 범위를 가르는 것은 아직, 2026-12-12)"""
