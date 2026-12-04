"""판과 화면 (0003의 2, 6, 0004): 화면에 묻는 것, 무너짐 알림, 판의 끝, 판 정보.

- 게임 흐름은 화면에도 물음을 낸다 (`horilab_msgs.steps`): 판 시작, 옮긴 블록이 없거나 애매할 때, 탑에서 떨어진 블록이
  보일 때. 화면은 백엔드가 잇고(화면을 만들 때), 시험과 가짜 셋은 가짜 화면이 답한다.
- "무너졌다"는 사람이 아무 때나 화면에서 누른다. 시뮬레이션에서는 참값 판정이 같은 길로 알린다. 게임은 알림을 모아 두고
  흐름이 정한 때(솜씨 사이, 차례의 경계)에 묻는다 (`CheckCollapse`). 진 쪽은 알린 시각에 차례였던 쪽이다 (0004의 5).
"""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from horilab_msgs import Ask, Message, RunInfo
from jenga_msgs.move import MoveSeen
from jenga_msgs.tower import Block

Side = Literal["human", "robot"]
"""두는 쪽."""

LossReason = Literal["collapse", "no_candidate", "no_reach", "stuck", "no_place", "lost_block"]
"""진 까닭: collapse 무너짐(블록이 탑에서 떨어짐), no_candidate 더 건드릴 블록이 없음, no_reach 로봇이 빼는 자세가 있는
블록이 없음, stuck 꼭 빼야 할 블록을 끝내 못 뺌, no_place 로봇이 놓을 평평한 곳을 못 찾음, lost_block 로봇이 놓친 블록을
다시 집지 못함 (0004의 2, 5)."""


class StartGame(Ask):
    """판 시작: 사람이 규칙 묶음과 먼저 두는 쪽을 고르고 "판 시작"을 누를 때까지 기다린다. 로봇이 먼저면 같은 누름이
    잠금을 푼다 (0003의 2). 답은 `GameStart`다."""

    rules: list[str] = Field(min_length=1)
    """고를 수 있는 규칙 묶음 (`normal@1`): 엔진이 읽을 수 있는 것만"""


class GameStart(Message):
    """판을 시작했다."""

    rules: str
    """고른 규칙 묶음"""
    first: Side
    """먼저 두는 쪽"""
    t_ms: Annotated[int, Field(ge=0)]
    """"판 시작"을 누른 버스 시각 [ms]: 이때부터 무너짐을 센다"""


class ConfirmMove(Ask):
    """사람 차례 뒤 다시 보기에서 옮긴 블록이 없거나 애매하면 묻는다: "블록을 빼서 위에 놓았나요?" (0004의 1). 답은
    `MoveConfirmed`다."""

    seen: MoveSeen


class MoveConfirmed(Message):
    moved: bool
    """참이면 옮겼다 (로봇 차례로 간다). 거짓이면 "내 차례 끝"을 실수로 누른 것이라 사람 차례가 이어진다"""


class ConfirmFallen(Ask):
    """다시 보기에서 탑에서 떨어진 블록이 보이면 묻는다: 무너졌는지, 언제인지 (0004의 5). 답은 `FallenConfirmed`다."""

    blocks: list[Block] = Field(min_length=1)
    """떨어진 것으로 보이는 블록"""


class FallenConfirmed(Message):
    during: Side | None
    """무너진 때 차례였던 쪽. 무너지지 않았으면(잘못 본 것) 없다"""


class CheckCollapse(Ask):
    """판 시작 뒤 "무너졌다" 알림이 있었는지 묻는다. 게임이 모아 둔 알림으로 바로 답한다. 답은 `Collapse`다."""


class Collapse(Message):
    t_ms: Annotated[int, Field(ge=0)] | None = None
    """가장 이른 알림의 버스 시각 [ms]. 알림이 없으면 없다"""


class GameResult(Message):
    """판의 끝."""

    loser: Side
    reason: LossReason
    t_ms: Annotated[int, Field(ge=0)]
    """판정한 버스 시각 [ms] (무너짐은 알린 시각)"""


class RulesUsed(Message):
    """판에 쓴 규칙 묶음 (0004의 6)."""

    label: str
    """이름과 판 (`normal@1`)"""
    fingerprint: str
    """값 전부의 지문"""
    values: dict[str, JsonValue]


class GameInfo(RunInfo):
    """판 정보 (0003의 6의 game.json): 바탕 몫에 젠가 몫을 더했다."""

    seed: int | None = None
    """판의 씨앗: 정책 실행기와 가짜 사람이 쓴다"""
    policies: dict[str, str] = Field(default_factory=dict)
    """정책 이름 → 판"""
    rules: RulesUsed | None = None
    first: Side | None = None
    result: GameResult | None = None
    """판이 판정으로 끝났으면 진 쪽과 까닭"""
