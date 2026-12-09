"""장면과 판단 (0003의 1·6, 0007의 10, 2026-12-09 걸음 2).

장면(`jenga_scene`)은 본 것과 한 일의 결과를 모아 블록마다 자세·흩어짐·꼴·관계를 든다. 판단(`jenga_policy.judge`)은
장면과 앞선 시도를 받아 할 수 있는 시도를 다 늘어놓고 고른다. 판단은 받은 것과 난수만으로 정한다: 실패 기억도 받는
것에 실린다 (`horilab_policy`의 약속, 기록한 결정을 다시 낼 수 있게). 시도마다 그때의 장면과 후보, 고른 것, 결과를
시도 기록(`Attempt`)으로 남긴다: 성공 어림과 결과 판정을 배우는 재료다 (0007의 7).
"""

from typing import Annotated, Literal

from pydantic import Field

from horilab_msgs import Ask, Message, Note, Pose
from jenga_msgs.tower import Slot

Shape = Literal["up", "flipped", "side", "end", "leaning", "unknown"]
"""블록 꼴: 홈이 위로 누움, 뒤집혀 누움(점 없는 밑면이 위), 긴 옆면으로 섬, 끝면으로 섬, 기댐, 모름"""
ShapeFrom = Literal["pose", "near", "none"]
"""꼴의 근거: 먼 보기 자세, 가까운 보기(홈을 찾았거나 둘레는 맞는데 홈이 없음), 없음"""
ChoiceKind = Literal["pick_place", "view", "hand_over"]
"""시도의 꼴: 집어 놓기, 다른 곳에서 보기, 사람에게 맡기기"""
NEAR_HIGH = "near-high:"
"""블록마다의 보기 후보 이름의 앞머리 (`near-high:<블록 번호>`): 그 블록의 홈 위에서 가까운 보기보다 더 높이 서서 다시 본다
(0003의 9의 걸음 3). 집기가 장면을 몰라서 실패했을 때만 얻을 것이 있다"""


class SceneBlock(Message):
    """장면의 블록 하나."""

    id: Annotated[int, Field(ge=0)]
    """장면이 매긴 번호 (인식은 블록 정체를 모른다)"""
    pose: Pose
    """블록 가운데의 자세 (셀 좌표계, 블록 x 길이, y 폭, z 두께)"""
    sigma_mm: Annotated[float, Field(gt=0.0)]
    """옆 자리의 흩어짐 (한 축 표준편차) [mm]"""
    sigma_deg: Annotated[float, Field(gt=0.0)]
    """길이 방향의 흩어짐 [°]"""
    shape: Shape
    shape_from: ShapeFrom
    seen: Annotated[int, Field(ge=0)]
    """본 횟수"""
    last_seen_ms: Annotated[int, Field(ge=0)]
    touched: bool = False
    """마지막으로 본 뒤 시도가 닿았다 (자세가 낡았을 수 있다)"""
    exist: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    """있음 믿음: 보여야 할 곳에서 안 보이면 줄어든다"""
    group: list[int] = Field(default_factory=list)
    """붙은 무리의 다른 블록 번호 (둘레 사이 1.5 mm 안)"""
    on: list[int] = Field(default_factory=list)
    """이 블록을 받치는 블록 번호 (이 블록이 그 위에 얹히거나 기댔다)"""
    slot: Slot | None = None
    """처음 쌓은 탑의 자리에 있으면 그 자리"""


class SceneState(Message):
    """장면 한 장."""

    t_ms: Annotated[int, Field(ge=0)]
    blocks: list[SceneBlock]
    views: Annotated[int, Field(ge=0)] = 0
    """넣은 보기 수"""
    fixed: Annotated[int, Field(ge=0)] = 0
    """3자유도 고침(블록 짝으로 푼 책상 위 옮김·돌림)이 풀린 보기 수"""


class Tried(Message):
    """앞선 시도 하나: 판단이 받는 실패 기억과 성공 어림의 바탕."""

    key: str
    """시도 열쇠 (`pick:3`, `view:<자세>:3`)"""
    fingerprint: str
    """그때 과녁 둘레의 장면 지문"""
    situation: str
    """상황 칸: 같은 칸의 시도끼리 성공 어림을 모은다"""
    ok: bool
    outcome: str
    """결과 이름 (held, missed, placed, high, no_contact, no_groove, found …)"""
    t_ms: Annotated[int, Field(ge=0)]


class Choice(Message):
    """판단이 늘어놓은 시도 하나와 그 값."""

    kind: ChoiceKind
    key: str
    block: int | None = None
    slot: Slot | None = None
    view: str | None = None
    situation: str = ""
    fingerprint: str = ""
    p: Annotated[float, Field(ge=0.0, le=1.0)]
    """뽑은 성공 어림"""
    p_upper: Annotated[float, Field(ge=0.0, le=1.0)]
    """성공 어림의 위 한계 (그만두기 기준에 쓴다)"""
    score: float
    blocked: bool = False
    """같은 장면에서 이미 실패했거나 앞 조건이 안 맞아 고르지 않는다"""
    why: str = ""
    """막힌 까닭이나 값의 풀이 (한 줄)"""


class JudgeRequest(Ask):
    """판단에 묻는 것: 목표 자리를 채우려면 지금 무엇을 할지. 답은 `JudgeAnswer`다."""

    goal: Slot
    """채울 자리"""
    scene: SceneState
    tried: list[Tried] = Field(default_factory=list)
    """이 판에서 앞선 시도 (차례대로)"""
    pickable: list[int] = Field(default_factory=list)
    """집기 길이가 있는 블록 번호 (흐름이 솜씨의 자세와 길 검사로 낸다: 판단은 솜씨를 부르지 않는다)"""
    views: list[str] = Field(default_factory=list)
    """갈 수 있는 보는 자세 이름"""


class JudgeAnswer(Message):
    """늘어놓은 시도 전부를 고를 차례대로 (막힌 것은 뒤). cannot이면 지금 방법으로는 못 한다."""

    ranked: list[Choice] = Field(min_length=1)
    cannot: bool = False
    reasons: list[str] = Field(default_factory=list)
    """못 할 때 블록마다 막힌 까닭 한 줄"""


class Attempt(Note):
    """시도 기록 하나 (0003의 6): 판단이 고른 시도 하나와 그 결과. 흐름이 결과가 난 뒤에 내고, 실행기가 수 기록에
    남긴다. 솜씨 걸음마다의 앞뒤(잡은 폭, 놓은 높이, 지킴이)는 바로 앞의 수 기록에 있고, 걸린 시간은 판단 물음부터 이
    기록까지의 기록 시각(`StepRecord.t`)으로 낸다."""

    n: Annotated[int, Field(ge=1)]
    """이 판의 시도 차례"""
    goal: Slot | None = None
    scene: SceneState
    """판단에 준 장면"""
    choice: Choice
    """고른 시도 (늘어놓은 것의 첫째)"""
    ranked: list[Choice]
    ok: bool
    """뜻한 것을 했다: 집어 놓기는 놓았다, 보기는 봤다, 맡기기는 사람이 마쳤다"""
    outcome: str
    """결과 이름: 솜씨가 낸 것(placed, missed, high, no_contact), seen, handed_over, stopped"""
    measured: dict[str, float] = Field(default_factory=dict)
    """한 사진 안에서 잰 값 [mm, °] (가까운 보기 홈 차, 놓인 어긋남 …)"""
    human: str | None = None
    """사람이 끼어든 까닭 (잠금이나 멈춤의 까닭)"""
