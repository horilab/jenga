"""솜씨 (docs/decisions/0003-run-side-structure.md의 1, 3): 보기, 집기, 쌓기, 대기 자세로.

솜씨는 로봇과 인식에 보낼 물음을 하나씩 내는 단계 생성기다 (`horilab_msgs.steps`). 로봇 포트는 `horilab_robot`, 보기
포트는 `jenga_msgs`의 `Look`과 `Seen`이고 `look`이 묻는다. 시험용 가짜 세상과 가짜 인식은 `jenga_skills.fake`에 있다.
밀기, 빼기, 탑 위에 놓기는 0003의 9의 단계 8에서 더한다.
"""

from jenga_skills.moves import go_wait, look
from jenga_skills.names import (
    DESK,
    PICK_AREA,
    PICK_VIEW,
    TOWER,
    WAIT,
    pick_name,
    slot_name,
    stack_start,
    top_view,
)
from jenga_skills.pick import pick
from jenga_skills.scene import block_box, pick_area_scene, stale_tower, tower_scene
from jenga_skills.stack import Stacked, stack

__all__ = [
    "DESK",
    "PICK_AREA",
    "PICK_VIEW",
    "TOWER",
    "WAIT",
    "Stacked",
    "block_box",
    "go_wait",
    "look",
    "pick",
    "pick_area_scene",
    "pick_name",
    "slot_name",
    "stack",
    "stack_start",
    "stale_tower",
    "top_view",
    "tower_scene",
]
