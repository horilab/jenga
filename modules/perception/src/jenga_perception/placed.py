"""놓은 블록 재기 (jenga 0006의 1의 확인 보기, 0003의 9의 걸음 1): 놓은 뒤 위에서 찍은 한 장에서 놓은 블록과 그 층에
먼저 놓인 이웃을 같은 윗면 평면에서 가장자리 셈(`near.edge_fit`)으로 맞추고, 겨눈 두 자리의 차를 빼서 같은 사진 안의
어긋남을 낸다. 셀 좌표의 겨눈 자리와의 차는 카메라 자리 오차(2026-12-08에 2.6 ~ 4.3 mm, 한쪽으로 치우침)가 그대로 들지만,
같은 사진 안의 이웃과의 차에서는 거의 빠진다 (걸음 0의 실험 4: 1층 길이 쪽 −0.5 ~ +0.1 mm, 가로 쪽 0.0 ~ −1.9 mm).

이웃과 1 mm 띄워 놓으므로(params [stack] gap_mm) 붙은 변으로 보는 변은 둘레 맞춤에서 빠지고 그 축은 홈으로 낸다
(`near`의 받는 조건). 아래층 둘레에 대어 재기는 위에서 본 장에서 가려 아직 하지 않는다 (걸음 0: 대지 못했다). 길이는 m다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from horilab_vision.plane import wrap180
from jenga_perception.near import OUTER_MIN, OUTER_P, Shot, edge_fit

TURN_SPAN_DEG = 6.0
"""놓은 블록의 넓게 찾기 돌림 폭: 놓을 때 돌아가는 것을 덮는다 (걸음 0의 실험 4와 같은 값)"""


@dataclass(frozen=True)
class Slot:
    """놓으려던 자리: 셀 (x, y) [m]와 길이 방향 [rad]. 윗면 높이는 사진(`Shot.top`)에 있다."""

    xy: np.ndarray
    yaw: float
    name: str = ""


@dataclass(frozen=True)
class Relative:
    """같은 사진의 이웃 하나에 대어 잰 놓은 블록의 어긋남 (겨눈 두 자리의 차를 뺀 것). 길이 쪽·가로 쪽은 놓은 블록의
    겨눈 방향으로 [mm], 돌림 [°]."""

    name: str
    along_mm: float
    across_mm: float
    turn_deg: float
    reliable: bool
    """이웃의 둘레 가장자리 점이 받는 조건만큼 나왔다"""


@dataclass(frozen=True)
class PlacedSeen:
    found: bool
    why: str | None
    to_aim_mm: tuple[float, float] | None
    """셀 좌표의 겨눈 자리와의 차 (길이 쪽, 가로 쪽) [mm]: 카메라 자리 오차가 든다"""
    to_aim_deg: float | None
    neighbours: list[Relative] = field(default_factory=list)
    in_photo_mm: tuple[float, float] | None = None
    """믿을 만한 이웃들에 대어 낸 어긋남의 가운데 값 (길이 쪽, 가로 쪽) [mm]. 이웃이 없으면 None"""
    in_photo_deg: float | None = None
    fit: dict[str, Any] = field(default_factory=dict)


def _axes(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    axis = np.array([math.cos(yaw), math.sin(yaw)])
    return axis, np.array([-axis[1], axis[0]])


def _reliable(e: dict[str, Any]) -> bool:
    return "block_xy" in e and e.get("outer_n", 0) >= OUTER_MIN * e.get(
        "outer_avail", len(OUTER_P)
    ) / len(OUTER_P)


def measure_placed(shot: Shot, placed: Slot, neighbours: Sequence[Slot] = ()) -> PlacedSeen:
    """놓은 블록(placed)과 같은 층에 먼저 놓인 이웃들을 한 사진에서 잰다."""
    e = edge_fit(shot, placed.xy, placed.yaw, turn_span_deg=TURN_SPAN_DEG)
    if "block_xy" not in e:
        return PlacedSeen(False, str(e.get("why")), None, None, fit=e)
    axis, across = _axes(placed.yaw)
    d = (np.asarray(e["block_xy"]) - placed.xy) * 1000
    to_aim = (float(d @ axis), float(d @ across))
    to_aim_deg = wrap180(math.degrees(e["yaw"] - placed.yaw))
    rel: list[Relative] = []
    for n in neighbours:
        ne = edge_fit(shot, n.xy, n.yaw, turn_span_deg=TURN_SPAN_DEG)
        if "block_xy" not in ne:
            continue
        left = (np.asarray(e["block_xy"]) - np.asarray(ne["block_xy"])) * 1000 - (
            placed.xy - n.xy
        ) * 1000
        turn = wrap180(math.degrees((e["yaw"] - ne["yaw"]) - (placed.yaw - n.yaw)))
        rel.append(Relative(n.name, float(left @ axis), float(left @ across), turn, _reliable(ne)))
    good = [r for r in rel if r.reliable]
    in_photo = (
        (
            float(np.median([r.along_mm for r in good])),
            float(np.median([r.across_mm for r in good])),
        )
        if good
        else None
    )
    in_photo_deg = float(np.median([r.turn_deg for r in good])) if good else None
    found = bool(e.get("ok")) and _reliable(e)
    why = None if found else str(e.get("why") or "outer_few")
    return PlacedSeen(found, why, to_aim, to_aim_deg, rel, in_photo, in_photo_deg, e)
