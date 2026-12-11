"""탑 계산 (docs/decisions/0003-run-side-structure.md의 1): 게임, 정책, 인식, 시뮬레이션이 같이 쓰는 탑의 말.

계산만 한다. Zenoh, 버스, 모듈 틀, 로봇을 부르지 않는다 (구조 검사): 자리와 쌓는 차례, 다시 보기의 탑 상태와 두 상태의
차이, 규칙 엔진(0004), 솜씨의 끝점 자세(집기·쌓기, 밀기·빼기·탑 위에 놓기), 탑 위에 놓을 자리.
"""

from jenga_tower.build import build_order
from jenga_tower.diff import compare
from jenga_tower.extract import (
    TOOL_TURN,
    T_block_push,
    T_block_side,
    block_frame,
    default_side,
    eta_toward,
    facing,
    out_length,
    push_frame,
    side_toward,
)
from jenga_tower.geometry import INDICES, TowerGeometry, Z
from jenga_tower.grasp import T_block_tool, groove_grasp, moved
from jenga_tower.locate import Located, carried, locate_tower, moved_by, place_frame
from jenga_tower.params import JengaParams, load_params
from jenga_tower.pick import PICK_PITCH, pick_spots
from jenga_tower.place import (
    SlotFit,
    TopLayer,
    approach_offsets,
    fit_block,
    is_side,
    misplaced,
    next_slots,
    place_target,
    side_blocked,
    top_layer,
)
from jenga_tower.rules import (
    Loss,
    RuleEngine,
    RuleError,
    RuleSet,
    RuleViolation,
    Turn,
    load_rules,
    parse_rules,
)
from jenga_tower.state import (
    believe,
    carry_state,
    height_layers,
    observe,
    slot_fit,
    tower_state,
)
from jenga_tower.top import Box3, TopSpot, box_of, overlap, spot_block, top_spots

__all__ = [
    "INDICES",
    "PICK_PITCH",
    "TOOL_TURN",
    "Box3",
    "JengaParams",
    "Located",
    "Loss",
    "RuleEngine",
    "RuleError",
    "RuleSet",
    "RuleViolation",
    "SlotFit",
    "T_block_push",
    "T_block_side",
    "T_block_tool",
    "TopLayer",
    "TopSpot",
    "TowerGeometry",
    "Turn",
    "Z",
    "approach_offsets",
    "believe",
    "block_frame",
    "box_of",
    "build_order",
    "carried",
    "carry_state",
    "compare",
    "default_side",
    "eta_toward",
    "facing",
    "fit_block",
    "groove_grasp",
    "height_layers",
    "is_side",
    "load_params",
    "load_rules",
    "locate_tower",
    "misplaced",
    "moved",
    "moved_by",
    "next_slots",
    "observe",
    "out_length",
    "overlap",
    "parse_rules",
    "pick_spots",
    "place_frame",
    "place_target",
    "push_frame",
    "side_blocked",
    "side_toward",
    "slot_fit",
    "spot_block",
    "top_layer",
    "top_spots",
    "tower_state",
]
