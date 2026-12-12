"""솜씨 (docs/decisions/0003-run-side-structure.md의 1, 3): 보기, 다시 보기, 집기, 쌓기, 밀기, 빼기, 탑 위에 놓기, 대기
자세로.

솜씨는 로봇과 인식에 보낼 물음을 하나씩 내는 단계 생성기다 (`horilab_msgs.steps`). 로봇 포트는 `horilab_robot`, 보기
포트는 `jenga_msgs`의 `Look`과 `Seen`이고 `look`이 묻는다. 시험용 가짜 세상과 가짜 인식은 `jenga_skills.fake`에 있다.
"""

from jenga_skills.moves import TOUR_MARGINS, LookFailed, go_wait, look, look_end, relook
from jenga_skills.names import (
    PICK_AREA,
    PICK_VIEW,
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
    tap_view,
    top_name,
    top_view,
    tour_view,
)
from jenga_skills.pick import pick
from jenga_skills.pull import Pull, Pulled, grab_tool, pull_out
from jenga_skills.push import Pusher
from jenga_skills.scene import block_box, game_scene, pick_area_scene, stale_tower, tower_scene
from jenga_skills.stack import Stacked, stack
from jenga_skills.tap import (
    Pushed,
    Stand,
    Watch,
    leave_stand,
    push_reading,
    push_steps,
    push_watched,
    scene_layers,
    tap_arm,
    tap_gripper,
    watch,
    watch_stop,
    watched_stand,
)
from jenga_skills.top import place_tool, place_top

__all__ = [
    "PICK_AREA",
    "PICK_VIEW",
    "TOUR_MARGINS",
    "TOWER",
    "WAIT",
    "LookFailed",
    "Pull",
    "Pulled",
    "Pushed",
    "Pusher",
    "Reach",
    "Stacked",
    "Stand",
    "Watch",
    "block_box",
    "end_view",
    "fallen_name",
    "game_scene",
    "go_wait",
    "grab_start",
    "grab_tool",
    "leave_stand",
    "look",
    "look_end",
    "pick",
    "pick_area_scene",
    "pick_name",
    "place_start",
    "place_tool",
    "place_top",
    "pull_out",
    "push_reading",
    "push_start",
    "push_steps",
    "push_watched",
    "relook",
    "scene_layers",
    "slot_name",
    "stack",
    "stack_start",
    "stale_tower",
    "tap_arm",
    "tap_gripper",
    "tap_view",
    "top_name",
    "top_view",
    "tour_view",
    "tower_scene",
    "watch",
    "watch_stop",
    "watched_stand",
]
