"""정의 파일 (JSON Schema): 화면과 백엔드가 주고받는 바탕 타입 (jenga 0005의 4, horibot 0046의 7).

`@horilab/web`의 TypeScript 타입(`base/web/src/api.ts`)은 이 정의 파일에서 뽑는다. 파일은 `uv run tools/schemas.py`가
쓰고, 지금 타입과 같은지는 `tests/test_schemas.py`가 본다.
"""

from typing import Any

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from horilab_gateway.models import (
    Full,
    LockRef,
    Part,
    Press,
    PressBody,
    PressReply,
    RobotView,
    Tick,
    UnlockBody,
)

MODELS: tuple[type[BaseModel], ...] = (
    Full,
    Part,
    Tick,
    RobotView,
    PressBody,
    LockRef,
    UnlockBody,
    PressReply,
    Press,
)
"""정의 파일의 뿌리가 되는 타입. 안에서 쓰는 타입은 따라 들어간다."""


def schema() -> dict[str, Any]:
    """정의 파일의 내용."""
    _, out = models_json_schema(
        [(model, "serialization") for model in MODELS],
        ref_template="#/$defs/{model}",
        title="horilab 화면",
    )
    return out
