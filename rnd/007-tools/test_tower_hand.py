"""도구를 건네받기의 시험 (갈래 007): 실물에서 잰 그리퍼의 판정대로 답하는 가짜 로봇으로 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_hand.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

from horilab_msgs import Pose
from horilab_robot import Done, Grip, Gripped, Lock, Moved, PathTo, Unlocked, WaitUnlock
from jenga_tower import load_params

P = load_params(Path(__file__).resolve().parents[2] / "params" / "jenga.toml")
WALL_MM = 16.1
"""홈에 넣은 손가락이 벌어지다 막히는 폭: 12-07 실물 블록 (docs/status.md). 도구 머리의 홈도 같은 꼴이다"""
SAME_MM = 1.0
"""목표 폭에서 이 안에 오면 컨트롤러는 "막힌 것 없이 넓혔다"로 답한다 (horibot robot.toml의 grasp_tolerance_mm)"""
UP = Pose(xyz_mm=[170.0, -165.0, 206.0], quat_xyzw=[1.0, 0.0, 0.0, 0.0])


class Fingers:
    """실물 그리퍼처럼 답하는 로봇. 처음 missing번은 사람이 도구를 끼우지 않은 채 잠금을 푼다."""

    def __init__(self, missing: int = 0) -> None:
        self.missing = missing
        self.asked: list[Any] = []

    @property
    def state(self):
        tcp = Space(xyz_mm=UP.xyz_mm, quat_xyzw=UP.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=[0.0] * 6))

    def answer(self, q):
        self.asked.append(q)
        if isinstance(q, Grip):
            width = q.width_mm
            if q.action == "expand":
                width = q.width_mm if self.missing > 0 else min(q.width_mm, WALL_MM)
                self.missing -= 1
            return Gripped(holding=abs(q.width_mm - width) > SAME_MM, width_mm=width)
        if isinstance(q, PathTo):
            return Moved(tcp=UP)
        return Unlocked(t_ms=0) if isinstance(q, WaitUnlock) else Done()


def taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: int = 0, covered: int = 0):
    """covered: 사람 손이 표식을 가린 채인 노출 훑기 수."""
    bot: Any = Fingers(missing)
    looks: list[bool] = []

    def tune(j6: float) -> bool:
        looks.append(len(looks) >= covered)
        return looks[-1]

    sight: Any = None
    arm = pt.ToolArm(bot, bot, sight, P, {}, tmp_path, lambda: False)
    monkeypatch.setattr(arm, "hand_joints", lambda: [0.0] * 6)
    monkeypatch.setattr(arm, "tune", tune)
    monkeypatch.setattr(pt, "HAND_WAIT_S", 0.0)
    arm.take()
    return arm, bot.asked, looks


def test_tool_in_the_fingers_is_seen_as_held(tmp_path: Path, monkeypatch) -> None:
    """12-22 실물: 14 mm를 향해 벌려, 문 도구를 세 번 다 "못 잡았다"로 보고 쉬러 가며 떨어뜨렸다."""
    arm, asked, looks = taken(tmp_path, monkeypatch)
    assert arm.holding and arm.gripped
    assert [q.action for q in asked if isinstance(q, Grip)].count("expand") == 1
    assert looks == [True]


def test_marks_are_looked_for_again_until_the_hand_is_away(tmp_path: Path, monkeypatch) -> None:
    """12-22 실물 영상: 물고 난 뒤 몇 초는 사람 손가락이 표식을 가린다. 끝내 안 보여도 판은 이어 간다 (깊이로 본다)."""
    assert taken(tmp_path, monkeypatch, covered=2)[2] == [False, False, True]
    assert taken(tmp_path, monkeypatch, covered=99)[2] == [False] * pt.HAND_TRIES


def test_fingers_do_not_close_before_the_person_holds_the_tool(tmp_path: Path, monkeypatch) -> None:
    """못 물었다고 보았을 때도 도구는 손가락에 걸려 있을 수 있다. 사람이 잡았다고 알릴 때까지 벌린 채 기다리고, 몇 번이고 다시 받는다."""
    arm, asked, _ = taken(tmp_path, monkeypatch, missing=5)
    assert arm.holding and arm.gripped
    opened = False
    for before, q in zip([None, *asked], asked, strict=False):
        if isinstance(q, Grip) and q.action == "expand":
            opened = True
        elif isinstance(q, Grip) and opened:
            assert isinstance(before, WaitUnlock)
            opened = False
    assert sum(isinstance(q, Lock) for q in asked) == 6 + 5
