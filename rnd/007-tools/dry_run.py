"""움직이지 않고 미리 해 보기 (갈래 007, 2026-12-23): 블록 하나를 물어 빼는 길과 탑 위에 놓는 길을 실제 움직임과 같은 걸음·같은 여유로 본다.

손에 든 뒤에 막힌 것을 알면 놓을 곳이 없고, 도구로 민 뒤에 알면 민 것이 헛일이다. 처음에는 출발 자세까지의 길만 장면 여유 3 mm로
보았는데, 실제로 내려놓는 직선은 여유 2 mm라, 놓을 수 있는 자리도 못 가는 것으로 나와 셋째 블록부터 자리가 없었다 (12-23 리허설).
걸음은 `jenga_skills.pull_out`과 `tower_place.put_down`의 것이다.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from tower_place import (  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
    NO_TOUCH_MM,
    REAL_THICKNESS_MM,
)

from horilab_msgs import Pose
from horilab_robot import ChainStep, Contact, Grip, Line, Margin
from jenga_skills import TOWER, place_tool
from jenga_skills.pull import grab_tool
from jenga_skills.top import HOVER, RETREAT_CLEAR
from jenga_tower import JengaParams, TopSpot, TowerGeometry, Z, moved, push_frame

F = NDArray[np.float64]
MM = 1e-3


def grab_steps(
    params: JengaParams,
    geom: TowerGeometry,
    layer: int,
    sign: int,
    eta: int,
    T_block: F,
    tool_x: F | None,
    name: str,
) -> list[ChainStep]:
    """출발 자세에 선 뒤 나온 끝(T_block: 나온 블록의 자세)을 물어 다 뺄 때까지."""
    e = params.extract
    T = grab_tool(params, geom, layer, sign, eta, T_block, tool_x)
    fingers = [Contact(part="fingers", other=name)]
    out = push_frame(geom, layer, sign, T_block)[:3, 0]
    return [
        Line(to=Pose.from_matrix(moved(T, -T[:3, 2] * e.approach)), allowed=fingers),
        Line(to=Pose.from_matrix(T), allowed=fingers),
        Grip(action="close", width_mm=REAL_THICKNESS_MM),
        Line(to=Pose.from_matrix(moved(T, out * e.pull)), allowed=fingers),
    ]


def place_steps(
    params: JengaParams, spot: TopSpot, held: F, start_tcp: Pose
) -> tuple[Pose, list[ChainStep]] | None:
    """(먼저 가서 서는 곳, 거기서 내려놓고 물러날 때까지). 출발 자세의 손가락 쪽으로 놓을 수 없으면 None이다."""
    T = place_tool(spot.T_block, held, start_tcp.to_matrix())
    if T is None:
        return None
    tower = [Margin(other=TOWER, mm=params.top.tower_margin / MM)]
    down = moved(T, Z * NO_TOUCH_MM * MM)
    steps: list[ChainStep] = [
        Line(to=Pose.from_matrix(moved(T, Z * params.top.lift)), margins=tower),
        Line(to=Pose.from_matrix(down), margins=tower),
        Grip(action="release", width_mm=params.extract.open / MM),
        Line(to=Pose.from_matrix(moved(down, -down[:3, 2] * RETREAT_CLEAR)), margins=tower),
    ]
    return Pose.from_matrix(moved(start_tcp.to_matrix(), Z * HOVER)), steps
