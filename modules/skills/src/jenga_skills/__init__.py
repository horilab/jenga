"""솜씨 (docs/decisions/0003-run-side-structure.md의 1, 3): 보기, 다시 보기, 집기, 쌓기, 밀기, 빼기, 탑 위에 놓기, 대기
자세로.

솜씨는 로봇과 인식에 보낼 물음을 하나씩 내는 단계 생성기다 (`horilab_msgs.steps`). 로봇 포트는 `horilab_robot`, 보기
포트는 `jenga_msgs`의 `Look`과 `Seen`이고 `look`이 묻는다. 시험용 가짜 세상과 가짜 인식은 `jenga_skills.fake`에 있다.
"""

from jenga_skills.moves import go_wait, look, look_end, relook
from jenga_skills.names import (
    NEAR_VIEW,
    PICK_AREA,
    PICK_VIEW,
    PLACED_VIEW,
    TOWER,
    WAIT,
    Reach,
    end_view,
    fallen_name,
    grab_start,
    pick_name,
    place_start,
    push_start,
    slot_name,
    stack_start,
    top_name,
    top_view,
    tour_view,
)
from jenga_skills.pick import Picked, look_near, pick
from jenga_skills.pull import Pulled, pull_out
from jenga_skills.push import Pusher
from jenga_skills.scene import block_box, game_scene, pick_area_scene, stale_tower, tower_scene
from jenga_skills.stack import Placed, Stacked, stack
from jenga_skills.top import place_top

__all__ = [
    "NEAR_VIEW",
    "PICK_AREA",
    "PICK_VIEW",
    "PLACED_VIEW",
    "TOWER",
    "WAIT",
    "Picked",
    "Placed",
    "Pulled",
    "Pusher",
    "Reach",
    "Stacked",
    "block_box",
    "end_view",
    "fallen_name",
    "game_scene",
    "go_wait",
    "grab_start",
    "look",
    "look_end",
    "look_near",
    "pick",
    "pick_area_scene",
    "pick_name",
    "place_start",
    "place_top",
    "pull_out",
    "push_start",
    "relook",
    "slot_name",
    "stack",
    "stack_start",
    "stale_tower",
    "top_name",
    "top_view",
    "tour_view",
    "tower_scene",
]
