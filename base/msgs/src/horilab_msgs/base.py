"""메시지의 틀 (horibot 0046의 7, 11의 재기 5 결과).

- 모르는 칸은 받지 않는다 (horibot API의 `deny_unknown_fields`와 같다).
- 칸의 설명은 칸 아래의 docstring이다. 정의 파일(JSON Schema)의 설명으로 나간다.
- 정의 파일에서 기본값이 있는 칸도 "있어야 하는 칸"으로 낸다. 화면의 TypeScript 타입이 갈래를 가르려면 그래야 한다
  (재기 5).
- 길이가 정해진 배열은 tuple이 아니라 길이를 준 list로 적는다. tuple은 TypeScript에서 `unknown`이 된다 (재기 5).
- 칸 이름에 단위를 붙인다 (`_mm`, `_deg`, `_ms`). 코드 안에서는 SI로 바꿔 쓴다 (horibot conventions.md의 코드).
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    """모든 메시지의 바탕."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        use_attribute_docstrings=True,
        json_schema_serialization_defaults_required=True,
    )


Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
"""세 값 (x, y, z)."""

Quat = Annotated[list[float], Field(min_length=4, max_length=4)]
"""단위 사원수 (x, y, z, w)."""
