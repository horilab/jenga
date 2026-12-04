"""탑 계산 (docs/decisions/0003-run-side-structure.md의 1): 게임, 정책, 인식, 시뮬레이션이 같이 쓰는 탑의 말.

계산만 한다. Zenoh, 버스, 모듈 틀, 로봇을 부르지 않는다 (구조 검사). 규칙 엔진(0004)과 밀기·빼기·놓기의 끝점 자세는
그것을 쓰는 단계에서 더한다 (0003의 9).
"""

from jenga_tower.build import build_order
from jenga_tower.diff import compare
from jenga_tower.geometry import INDICES, TowerGeometry, Z
from jenga_tower.grasp import T_block_tool, groove_grasp, moved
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
    LossReason,
    RuleEngine,
    RuleError,
    RuleSet,
    RuleViolation,
    Side,
    Turn,
    load_rules,
    parse_rules,
)

__all__ = [
    "INDICES",
    "PICK_PITCH",
    "JengaParams",
    "Loss",
    "LossReason",
    "RuleEngine",
    "RuleError",
    "RuleSet",
    "RuleViolation",
    "Side",
    "SlotFit",
    "T_block_tool",
    "TopLayer",
    "TowerGeometry",
    "Turn",
    "Z",
    "approach_offsets",
    "build_order",
    "compare",
    "fit_block",
    "groove_grasp",
    "is_side",
    "load_params",
    "load_rules",
    "misplaced",
    "moved",
    "next_slots",
    "parse_rules",
    "pick_spots",
    "place_target",
    "side_blocked",
    "top_layer",
]
