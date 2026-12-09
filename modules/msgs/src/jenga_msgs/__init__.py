"""젠가 메시지 (docs/decisions/0003-run-side-structure.md의 1, 2, 4, 5).

정의의 원본은 이 패키지의 Pydantic 모델이다. 정의 파일(`schema/jenga-msgs.json`)은 `uv run tools/schemas.py`로 뽑는다.
"""

from jenga_msgs.game import (
    CheckCollapse,
    Collapse,
    ConfirmFallen,
    ConfirmMove,
    FallenConfirmed,
    GameInfo,
    GameResult,
    GameStart,
    LossReason,
    MoveConfirmed,
    RulesUsed,
    Side,
    StartGame,
)
from jenga_msgs.look import Look, LookWhat, NearFound, PlacedFound, Seen, SeenWarning, Vec2
from jenga_msgs.move import MoveSeen
from jenga_msgs.policy import (
    Probe,
    Scored,
    SelectAnswer,
    SelectRequest,
    SkillAction,
    SkillAnswer,
    SkillRequest,
)
from jenga_msgs.poses import PoseTable
from jenga_msgs.scene import (
    NEAR_HIGH,
    Attempt,
    Choice,
    ChoiceKind,
    JudgeAnswer,
    JudgeRequest,
    SceneBlock,
    SceneState,
    Shape,
    ShapeFrom,
    Tried,
)
from jenga_msgs.tower import Axis, Block, Face, Slot, TowerState

__all__ = [
    "NEAR_HIGH",
    "Attempt",
    "Axis",
    "Block",
    "CheckCollapse",
    "Choice",
    "ChoiceKind",
    "Collapse",
    "ConfirmFallen",
    "ConfirmMove",
    "Face",
    "FallenConfirmed",
    "GameInfo",
    "GameResult",
    "GameStart",
    "JudgeAnswer",
    "JudgeRequest",
    "Look",
    "LookWhat",
    "LossReason",
    "MoveConfirmed",
    "MoveSeen",
    "NearFound",
    "PlacedFound",
    "PoseTable",
    "Probe",
    "RulesUsed",
    "SceneBlock",
    "SceneState",
    "Scored",
    "Seen",
    "SeenWarning",
    "SelectAnswer",
    "SelectRequest",
    "Shape",
    "ShapeFrom",
    "Side",
    "SkillAction",
    "SkillAnswer",
    "SkillRequest",
    "Slot",
    "StartGame",
    "TowerState",
    "Tried",
    "Vec2",
]
