"""화면의 백엔드 틀 (jenga docs/decisions/0005-game-screen.md의 4).

- `Gateway`: FastAPI 앱, 출처 검사, 상태 밀기(`Hub`), 누름 받기와 그 기록(`Press`).
- `RobotSide`: 로봇 쪽 포트 (정지, 사람 확인, 상태). 차례 1은 백엔드 안의 흉내(`DemoRobot`)다.
- `Server`: uvicorn을 스레드 하나에서 돌린다.

사람 확인을 보내는 곳은 이 패키지의 잠금 풀기 하나다 (horibot 0046의 4의 경계 9). 젠가를 모른다 (경계 6).
"""

from horilab_gateway.app import Gateway
from horilab_gateway.hub import Hub
from horilab_gateway.models import (
    SCREEN_NAMES,
    Full,
    LockRef,
    LockView,
    Part,
    Press,
    PressBody,
    PressReply,
    RobotKind,
    RobotView,
    ScreenKind,
    ServerMessage,
    Tick,
    UnlockBody,
)
from horilab_gateway.robot import UNLOCK_AFTER_MS, DemoRobot, RobotSide
from horilab_gateway.serve import Server

__all__ = [
    "SCREEN_NAMES",
    "UNLOCK_AFTER_MS",
    "DemoRobot",
    "Full",
    "Gateway",
    "Hub",
    "LockRef",
    "LockView",
    "Part",
    "Press",
    "PressBody",
    "PressReply",
    "RobotKind",
    "RobotSide",
    "RobotView",
    "ScreenKind",
    "Server",
    "ServerMessage",
    "Tick",
    "UnlockBody",
]
