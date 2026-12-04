"""젠가 메시지 (docs/decisions/0003-run-side-structure.md의 1, 4, 5).

정의의 원본은 이 패키지의 Pydantic 모델이다. 정의 파일(`schema/jenga-msgs.json`)은 `uv run tools/schemas.py`로 뽑는다.
게임 상태와 수 기록은 그것을 쓰는 단계에서 더한다 (0003의 9의 단계 8).
"""

from jenga_msgs.look import Look, LookWhat, Seen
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
from jenga_msgs.tower import Block, Slot, TowerState

__all__ = [
    "Block",
    "Look",
    "LookWhat",
    "MoveSeen",
    "Probe",
    "Scored",
    "Seen",
    "SelectAnswer",
    "SelectRequest",
    "SkillAction",
    "SkillAnswer",
    "SkillRequest",
    "Slot",
    "TowerState",
]
