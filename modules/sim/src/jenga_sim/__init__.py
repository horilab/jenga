"""젠가 시뮬레이션 (docs/decisions/0003-run-side-structure.md의 1, 9의 단계 4): 블록 MJCF 조각과 탑만 환경.

- `block_mjcf`: horibot 시뮬레이션 서버에 넘기는 블록 조각 (이름 규칙, 무게, 마찰, 닿는 모양의 비트, 받침점).
- `surface_heights`: 블록 하나의 받침점 높이 (두께 차, 휨, 뒤틀림). 블록마다의 성질은 이것으로 `block_mjcf`에 넣는다.
- `tower_layout`, `pick_layout`: 판마다 다시 놓는 처음 자리.
- `TowerEnv`: 팔 없이 책상, 블록, 닿음 센서를 단 미는 손가락.

시뮬레이션 입구(horibot_sim)는 이 패키지와 평가 도구만 쓴다 (경계 4). 참값 인식과 사람 흉내는 단계 5에서 더한다.
"""

from jenga_sim.blocks import (
    GROOVE_CONAFFINITY,
    GROOVE_CONTYPE,
    OUTER_CONAFFINITY,
    OUTER_CONTYPE,
    SUPPORT_CONAFFINITY,
    SUPPORT_CONTYPE,
    TOUCH_BIT,
    WORLD_BIT,
    block_mjcf,
    block_names,
    grasp_opening,
    groove_pieces,
    support_points,
    surface_heights,
)
from jenga_sim.layout import parked, pick_layout, tower_layout
from jenga_sim.tower_env import Push, TowerEnv, env_mjcf

__all__ = [
    "GROOVE_CONAFFINITY",
    "GROOVE_CONTYPE",
    "OUTER_CONAFFINITY",
    "OUTER_CONTYPE",
    "SUPPORT_CONAFFINITY",
    "SUPPORT_CONTYPE",
    "TOUCH_BIT",
    "WORLD_BIT",
    "Push",
    "TowerEnv",
    "block_mjcf",
    "block_names",
    "env_mjcf",
    "grasp_opening",
    "groove_pieces",
    "parked",
    "pick_layout",
    "support_points",
    "surface_heights",
    "tower_layout",
]
