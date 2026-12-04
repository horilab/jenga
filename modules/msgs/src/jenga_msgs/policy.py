"""정책이 받는 것과 내는 것 (0003의 5): 1층 고르기와 2층 솜씨 값. 정책 실행기(horilab_runner)가 버스로 나른다.

정책은 받은 것만으로 정한다: 탑 상태, 규칙 엔진이 준 후보, 남은 시도, 이 판에서 앞서 더듬은 기록. 그래서 기록한 결정을
같은 판의 정책으로 다시 낼 수 있다. 받는 것은 게임 흐름이 내는 물음(`Ask`)이기도 하다: 실행기가 타입으로 정책을 골라
묻는다.
"""

from typing import Annotated, Literal

from pydantic import Field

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
