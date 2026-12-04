"""게임 모듈 (docs/decisions/0003-run-side-structure.md의 1, 2): 처음 쌓기와 판.

흐름은 로봇, 인식, 화면, 정책에 보낼 물음을 내는 단계 생성기다 (`horilab_msgs.steps`). 모듈(`jenga_game.module`)은
실행기에 가짜 셋을 꽂고 정책은 정책 실행기에 버스로 묻는다. 로봇과 인식을 버스로 묻는 길은 버스 어댑터와 같이
더한다 (0003의 9의 단계 5).
"""

from jenga_game.game import (
    GAME_OVER,
    HUMAN_TURN,
    TAKE_BLOCK,
    GameReport,
    RobotMove,
    play_game,
)
from jenga_game.stacking import (
    BUILT,
    CANNOT_PICK,
    CANNOT_PLACE,
    REFILL,
    SIDE_FIRST,
    STRAIGHTEN,
    TIDY,
    StackReport,
    build_tower,
    choose,
)

__all__ = [
    "BUILT",
    "CANNOT_PICK",
    "CANNOT_PLACE",
    "GAME_OVER",
    "HUMAN_TURN",
    "REFILL",
    "SIDE_FIRST",
    "STRAIGHTEN",
    "TAKE_BLOCK",
    "TIDY",
    "GameReport",
    "RobotMove",
    "StackReport",
    "build_tower",
    "choose",
    "play_game",
]
