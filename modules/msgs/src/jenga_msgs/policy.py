"""정책이 받는 것과 내는 것 (0003의 5): 1층 고르기와 2층 솜씨 값. 정책 실행기(horilab_runner)가 버스로 나른다.

정책은 받은 것만으로 정한다: 탑 상태, 규칙 엔진이 준 후보, 남은 시도, 이 판에서 앞서 더듬은 기록. 그래서 기록한 결정을
같은 판의 정책으로 다시 낼 수 있다. 받는 것은 게임 흐름이 내는 물음(`Ask`)이기도 하다: 실행기가 타입으로 정책을 골라
묻는다.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from horilab_msgs import Ask, Message
from jenga_msgs.tower import Slot, TowerState


class Probe(Message):
    """더듬기 한 번의 결과 (0003의 3의 밀기). 지킴이에 서서 다시 민 것도 하나로 남는다."""

    slot: Slot
    load_change_percent: float | None = None
    """미는 동안 서보 부하가 가장 크게 바뀐 양 [%]. 모르면 없다"""
    tripped: bool
    """지킴이에 섰는지"""
    pushed_mm: Annotated[float, Field(ge=0.0)]
    """끝면에 닿은 뒤 민 거리 [mm]"""


class SelectRequest(Ask):
    """1층 고르기에 묻는 것: 어느 블록을 건드릴지. 답은 `SelectAnswer`다."""

    rules: str
    """규칙 묶음 (`normal@1`)"""
    tower: TowerState
    candidates: list[Slot] = Field(min_length=1)
    """규칙 엔진이 준 후보 가운데 로봇이 밀고 잡는 자세가 있는 자리"""
    attempts_left: Annotated[int, Field(ge=1)]
    probes: list[Probe] = Field(default_factory=list)
    """이 판에서 앞서 더듬은 기록 (차례대로)"""


class Scored(Message):
    slot: Slot
    score: float


class SelectAnswer(Message):
    """후보 전부를 고를 차례대로 (점수가 높은 것부터)."""

    ranked: list[Scored] = Field(min_length=1)


SkillAction = Literal["push", "continue", "stop", "slower"]
"""push: 밀기 전에 값을 낸다. continue: 더듬기에서 기준 안이라 나머지를 민다. stop: 빡빡해서 그만둔다 (시도가 남았을 때만).
slower: 꼭 빼야 하는 블록이 빡빡해서 더 천천히 다시 민다."""


class SkillRequest(Ask):
    """2층 솜씨 값에 묻는 것: 밀기 전(probe 없음)이나 민 뒤(probe 있음). 답은 `SkillAnswer`다."""

    rules: str
    slot: Slot
    last_attempt: bool
    """꼭 빼야 하는 블록이다 (그만둘 수 없다)"""
    probe: Probe | None = None
    retries: Annotated[int, Field(ge=0)] = 0
    """꼭 빼야 하는 블록을 다시 민 횟수"""


class SkillAnswer(Message):
    action: SkillAction
    speed_mm_s: Annotated[float, Field(gt=0.0)]
    probe_mm: Annotated[float, Field(gt=0.0)]
    """더듬기 길이 [mm] (밀기 전에 쓴다)"""
    guard_load_change_percent: Annotated[float, Field(gt=0.0)]
    """지킴이의 부하 바뀜 기준 [%] (horibot 0050의 9). 게임이 안전 상한으로 자른다 (0003의 2)"""


class PushReading(Message):
    """보며 밀기 걸음 장의 읽기 [mm] (`jenga_skills.tap.Watch`): 시도의 처음 장 대비 블록 움직임에서, 같은 장 안의
    아래층(기준) 움직임을 뺀 크기다. 장을 못 읽었으면(seen 거짓) 나머지는 0이다."""

    target_mm: float = 0.0
    """과녁 (못 보면 0)"""
    upper_mm: float = 0.0
    """위층(과녁 층보다 위)"""
    neighbor_mm: float = 0.0
    """과녁·기준 밖 블록 가운데 가장 많이 움직인 것"""
    reference_mm: float = 0.0
    """기준 자체의 옮김: 카메라가 비켜 섰거나 탑이 통째로 미끄러졌다 (그 장만으로는 못 가린다)"""
    target_seen: bool = False
    seen: bool = False


class PushStepRequest(Ask):
    """2층 밀기 걸음에 묻는 것 (0007의 1, 2026-12-12): 보며 밀기에서 걸음마다 더 밀지(얼마나)·그만둘지. 답은
    `PushStepAnswer`다. 시뮬레이션 학습도 같은 것을 만들어 묻는다: 정책 입력은 이것에서 같은 셈으로 나온다
    (`jenga_policy.push.observation`)."""

    rules: str
    slot: Slot
    must_extract: bool
    """꼭 빼야 하는 블록이다 (그만둘 수 없다, 0004의 2)"""
    middle: bool
    """가운데 블록이다 (옆에서 과녁이 안 보인다)"""
    readings: list[PushReading] = Field(default_factory=list)
    """이 시도의 걸음 장 읽기 (차례대로. 첫 걸음 전에는 비었다)"""
    steps_mm: list[Annotated[float, Field(gt=0.0)]] = Field(default_factory=list)
    """걸음마다 더 민 깊이 [mm] (readings와 같은 수)"""
    pushed_mm: float
    """믿은 끝면에서 손가락이 간 깊이 [mm] (끝면 앞이면 음수)"""

    @model_validator(mode="after")
    def _one_reading_per_step(self) -> Self:
        if len(self.readings) != len(self.steps_mm):
            raise ValueError(
                f"걸음마다 읽기가 하나다: 읽기 {len(self.readings)}개, 걸음 {len(self.steps_mm)}개"
            )
        return self


PushAction = Literal["push", "stop"]
"""push: step_mm만큼 더 민다. stop: 그만둔다 (꼭 빼야 하는 블록이면 게임이 받지 않는다)"""


class PushStepAnswer(Message):
    action: PushAction
    step_mm: Annotated[float, Field(ge=0.0)] = 0.0
    """push일 때 더 밀 깊이 [mm]. 게임이 안전 상한으로 자른다 (0007의 8)"""
