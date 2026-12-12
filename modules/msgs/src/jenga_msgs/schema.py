"""정의 파일 (JSON Schema): 젠가 메시지와 그 안의 바탕 타입 (horibot 0046의 7).

화면의 TypeScript 타입은 이 정의 파일에서 뽑는다 (화면을 만들 때). 메시지는 보내는 쪽이 만든 꼴로 읽히므로
직렬화 모양으로 낸다. 파일은 `uv run tools/schemas.py`가 쓰고, 지금 타입과 같은지는 `tests/test_schemas.py`가 본다.
"""

from typing import Any

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from horilab_msgs import Envelope, Health, RunInfo, Shutdown, StepRecord
from jenga_msgs.game import (
    CheckCollapse,
    Collapse,
    ConfirmFallen,
    ConfirmMove,
    FallenConfirmed,
    GameInfo,
    GameStart,
    MoveConfirmed,
    StartGame,
)
from jenga_msgs.look import Look, Seen
from jenga_msgs.move import MoveSeen
from jenga_msgs.policy import (
    PushStepAnswer,
    PushStepRequest,
    SelectAnswer,
    SelectRequest,
    SkillAnswer,
    SkillRequest,
)
from jenga_msgs.poses import PoseTable
from jenga_msgs.scene import Attempt, JudgeAnswer, JudgeRequest
from jenga_msgs.tap import TapRecord
from jenga_msgs.tower import TowerState

MODELS: tuple[type[BaseModel], ...] = (
    TowerState,
    MoveSeen,
    Look,
    Seen,
    SelectRequest,
    SelectAnswer,
    SkillRequest,
    SkillAnswer,
    PushStepRequest,
    PushStepAnswer,
    JudgeRequest,
    JudgeAnswer,
    Attempt,
    TapRecord,
    StartGame,
    GameStart,
    ConfirmMove,
    MoveConfirmed,
    ConfirmFallen,
    FallenConfirmed,
    CheckCollapse,
    Collapse,
    GameInfo,
    PoseTable,
    Envelope,
    Health,
    Shutdown,
    RunInfo,
    StepRecord,
)
"""정의 파일의 뿌리가 되는 메시지. 안에서 쓰는 타입은 따라 들어간다. 바탕 메시지는 버스로 오가는 것만 넣는다."""


def schema() -> dict[str, Any]:
    """정의 파일의 내용."""
    _, out = models_json_schema(
        [(model, "serialization") for model in MODELS],
        ref_template="#/$defs/{model}",
        title="jenga 메시지",
    )
    return out
