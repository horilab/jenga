"""밑동 관절이 떠는 빠르기 비키기의 시험 (갈래 007).

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_calm.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from calm import (  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
    Calm,
    base_speed,
    calm_percent,
)
from horibot_bus import bus

HERE = [0.0] * 6


def way(j1: float, j5: float = 0.0) -> list[float]:
    return [j1, 0.0, 0.0, 0.0, j5, 0.0]


def test_base_joint_takes_the_speed_the_leading_joint_leaves_it() -> None:
    assert base_speed(HERE, way(40.0), 0.5) == pytest.approx(15.0)  # 제가 이끈다
    assert base_speed(HERE, way(40.0, 80.0), 0.5) == pytest.approx(7.5)
    assert base_speed(HERE, HERE, 0.5) == 0.0


@pytest.mark.parametrize(
    "legs, want",
    [
        ([way(40.0)], None),  # 15°/s: 띠 위
        ([way(40.0, 80.0)], None),  # 7.5°/s: 띠 아래
        ([way(96.0, 114.3)], 79.0),  # 12.6°/s (12-23 실물 판 1, 6.9초 동안 떨 빠르기)
        ([way(74.0, 98.2), way(149.0, 98.2)], 92.0),  # 11.3과 15°/s: 둘 다 비키는 것
        ([way(4.0, 5.0)], None),  # 짧아서 그 빠르기까지 안 오른다
    ],
)
def test_move_is_slowed_only_when_the_base_would_shake(legs: Any, want: float | None) -> None:
    percent = calm_percent(HERE, legs, 0.5)
    assert percent == want


def test_only_waypoint_moves_without_a_speed_are_touched() -> None:
    sent: list[Any] = []
    state = Space(controller=Space(q_deg=HERE, speed_percent=50.0))
    raw = Space(state=state, move=lambda motion, **more: sent.append((motion, more)), table="판")
    robot = Calm(raw)
    assert robot.table == "판"
    robot.move(bus.WaypointsMove(q_deg=[way(96.0, 114.3)]), precise=True)
    robot.move(bus.WaypointsMove(q_deg=[way(96.0, 114.3)], speed_percent=40.0))
    robot.move(bus.JointMove(to=bus.NamedGoal(name="쉬기")))
    assert [m.speed_percent for m, _ in sent] == [79.0, 40.0, None]
    assert sent[0][1] == {"precise": True}
