"""약하게 물고 당기기의 시험 (갈래 007, 2026-12-28).

컨트롤러의 잡기는 힘이 하나다 (10 N쯤). 꽉 물면 손가락이 블록을 제 각도로 더 돌리고 위층의 무게를 더 진다: 갈래 008의 트윈에서 3 N으로 물면 같은 물기
100개에서 무너짐이 5에서 1로 줄었다. 폭을 조금씩 좁히다 손가락이 목표를 못 따라오는 데서 그치면 컨트롤러를 고치지 않고 약하게 물 수 있다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-pull/rnd/007-tools/test_light_grip.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_grip as tg  # pyright: ignore[reportMissingImports]
import tower_place as tp  # pyright: ignore[reportMissingImports]
from test_tower_grip import Bench  # pyright: ignore[reportMissingImports]
from test_tower_place import (  # pyright: ignore[reportMissingImports]
    GRABS,
    PLACES,
    RULES,
    Arm,
    Down,
    P,
)

from horilab_msgs import Steps, run
from horilab_robot import (
    Detach,
    Grip,
    Gripped,
    GuardedLine,
    ReadState,
    RobotState,
    Stopped,
)
from jenga_skills import Reach

WAYS = [((9, 0), 1, 1), ((10, 0), 1, -1), ((8, 0), -1, -1)]


class Soft(Bench):
    """블록에 걸리면 목표까지 못 오므라지는 손가락을 단 가짜 탑."""

    def answer(self, q: Any) -> Any:
        feel = self.truth.feeling(self.robot.answer, lambda: self.robot.tcp)
        return tg.lightly(feel, lambda: self.truth.nipped)(q)

    def grips(self) -> list[tuple[str, float, int]]:
        """그리퍼에 시킨 것과 그때까지 당긴 걸음의 수."""
        pulls, out = 0, []
        for q in self.robot.log:
            pulls += isinstance(q, GuardedLine)
            if isinstance(q, Grip):
                out.append((q.action, q.width_mm, pulls))
        return out


@pytest.mark.parametrize("way", WAYS)
def test_a_block_is_pulled_with_a_light_grip_and_carried_with_a_firm_one(way) -> None:
    """탑 속에서는 약하게 물고, 다 나온 뒤에 한 번만 꽉 문다."""
    b = Soft(*way, light=True)
    assert b.pull() == "held"
    assert not b.truth.falls and b.moved() < 1.0, b.said
    pulls = sum(isinstance(q, GuardedLine) for q in b.robot.log)
    closed = [g for g in b.grips() if g[0] == "close"]
    assert closed == [("close", 0.0, pulls)] and pulls >= 4
    assert b.robot.holding
    soft = [w for action, w, k in b.grips() if action == "move" and k == 0]
    assert soft[-1] < tp.REAL_THICKNESS_MM < soft[1]  # 블록보다 조금 좁은 데서 그쳤다
    assert soft[-1] > tg.LEAST_MM


def test_the_light_grip_writes_down_what_the_fingers_felt() -> None:
    """실물에서 어느 폭에서 닿고 얼마나 단단한지는 아직 모른다: 오므린 걸음마다의 목표와 폭을 기록에 남겨 판 뒤에 읽는다."""
    b = Soft(light=True)
    assert b.pull() == "held"
    grip = next(r for r in b.rows if r["what"] == "grip")
    gaps = [width - to for to, width in grip["felt"]]
    assert len(gaps) >= 3 and gaps[-1] >= tg.PUSH_MM > max(gaps[:-1])
    assert grip["width_mm"] == pytest.approx(grip["felt"][-1][1], abs=1e-3)
    steps = np.diff([to for to, _ in grip["felt"]])
    assert np.allclose(steps, -tg.CREEP_MM)
    firm = Bench()
    assert firm.pull() == "held"
    assert next(r for r in firm.rows if r["what"] == "grip")["felt"] is None


def test_the_grip_as_before_unless_it_is_asked_to_be_light() -> None:
    b = Soft()
    assert b.pull() == "held"
    assert [g for g in b.grips() if g[2] == 0][-1][:2] == ("close", 0.0)
    assert not b.truth.nipped


def test_fingers_that_feel_nothing_close_firmly() -> None:
    """조금씩 오므려도 걸리는 것이 없으면 꽉 오므려 본다: 그래도 없으면 못 문 것이다."""
    b = Soft(light=True)
    b.world.slips = 1
    assert b.pull() == "missed"
    kinds = [g[0] for g in b.grips()]
    assert kinds.count("close") == 1 and kinds[-1] == "move"
    assert min(w for a, w, _ in b.grips() if a == "move") >= tg.LEAST_MM - 1e-9
    assert b.rows[-1]["end"] == "missed" and not b.robot.holding


def stuck(b: Soft, detail: str) -> Any:
    """처음 오므리는 걸음에서 멈춤으로 끝나는 로봇."""
    answer, first = b.robot.answer, [True]

    def respond(q: Any) -> Any:
        if isinstance(q, Grip) and q.width_mm == tg.TOUCH_MM and first[0]:
            first[0] = False
            raise Stopped("stop", q, detail)
        return answer(q)

    return respond


def test_fingers_caught_by_something_thicker_close_firmly(monkeypatch) -> None:
    """끌려 나온 위 블록 밑에 손가락이 끼면 (12-23 실물 11층) 컨트롤러는 폭을 옮기는 길이 막혔다고 끝낸다. 팔이 선 것이 아니라 판을 멈추지 않고, 전처럼
    꽉 오므려 본다. 다른 까닭의 멈춤은 그대로 멈춤이다."""
    b = Soft(light=True)
    monkeypatch.setattr(b.robot, "answer", stuck(b, "여는 길이 막혀 20.4 mm에서 섰다"))
    assert b.pull() == "held"
    assert [g[0] for g in b.grips()].count("close") == 1
    grip = next(r for r in b.rows if r["what"] == "grip")
    assert len(grip["felt"]) == 1 and grip["felt"][0][1] > tg.TOUCH_MM + 0.9
    b = Soft(light=True)
    monkeypatch.setattr(b.robot, "answer", stuck(b, "사람이 멈춤을 눌렀다"))
    with pytest.raises(Stopped):
        b.pull()


@pytest.mark.parametrize("at", (1, 3))
def test_a_block_that_slips_out_of_the_light_grip_is_let_go(at: int) -> None:
    """당기다 손가락에서 빠졌으면 빈손으로 끝까지 가지 않는다: 손을 벌리고 물러나 못 문 것으로 답한다."""
    b = Soft(light=True)
    left = [at]

    def now() -> bool:
        left[0] -= 1
        return left[0] == 0

    b.truth.slips_now = now
    assert b.pull() == "missed"
    assert sum(isinstance(q, GuardedLine) for q in b.robot.log) == at
    assert b.world.held is None and not b.robot.attached and not b.truth.nipped
    assert b.grips()[-1][:2] == ("move", P.extract.open * 1e3)
    assert not any(a in ("close", "release") for a, _, _ in b.grips())
    assert b.rows[-1]["end"] == "missed"


def test_a_block_that_is_gone_when_the_hand_closes_firmly_is_missed(monkeypatch) -> None:
    """다 나온 뒤 꽉 물 때 빈손이면 든 것으로 치지 않는다: 그대로 두면 빈손으로 탑 위까지 간다."""
    b = Soft(light=True)
    answer = b.robot.answer

    def lost(q: Any) -> Any:
        if isinstance(q, Grip) and q.action == "close":
            b.truth.slip()
            answer(Grip(action="move", width_mm=0.0))
            return Gripped(holding=False, width_mm=0.1)
        return answer(q)

    monkeypatch.setattr(b.robot, "answer", lost)
    assert b.pull() == "missed"
    assert not b.robot.attached and b.rows[-1]["end"] == "missed"
    assert b.grips()[-1][:2] == ("move", P.extract.open * 1e3)


def test_a_block_that_drags_the_layer_above_is_let_go_from_a_light_grip() -> None:
    """약하게 문 것은 컨트롤러가 쥔 것으로 치지 않아 "쥔 것 풀기"를 받지 않는다: 폭을 벌려 놓는다."""
    b = Soft(light=True)
    drag = b.truth.risen
    b.truth.risen = lambda tcp: 1.5 if b.truth.rest is not None else drag(tcp)  # type: ignore[method-assign]
    assert b.pull() == "stuck"
    assert b.world.held is None and not b.robot.attached and not b.robot.holding
    assert not any(a == "release" for a, _, _ in b.grips())


# ---- 약하게 물었는지 아는 법 ----


def fingers(width: float, target: float, held: Any = None) -> Any:
    return SimpleNamespace(width_mm=width, target_mm=target, held=held)


@pytest.mark.parametrize(
    "gripper, holds",
    [
        (fingers(17.70, 17.35), True),
        (fingers(17.40, 17.35), False),  # 블록이 빠져 목표까지 오므라졌다
        (fingers(30.0, 30.0), False),
        (fingers(16.1, 21.0), False),  # 도구를 벌려 무는 중이다
        (fingers(12.0, 12.0), False),
        (fingers(0.12, 0.0), False),
        (fingers(16.5, 0.0, held=SimpleNamespace(outward=False)), False),  # 꽉 물었다
        (None, False),
    ],
)
def test_a_light_grip_is_known_from_the_fingers_alone(gripper: Any, holds: bool) -> None:
    """컨트롤러는 쥔 것이 없다고 안다. 프로그램이 죽었다 다시 떠도 알아보게, 기억이 아니라 손가락의 목표와 폭으로 안다."""
    assert tg.nipped(gripper) == holds


def test_a_light_grip_counts_as_holding_and_is_let_go_by_opening() -> None:
    asked: list[Any] = []
    on = [True]

    def answer(q: Any) -> Any:
        asked.append(q)
        if isinstance(q, Grip):
            return Gripped(holding=False, width_mm=q.width_mm)
        return RobotState(tcp=None, holding=False, temp_c=[], temp_warn_c=45.0, temp_rest_c=50.0)

    respond = tg.lightly(answer, lambda: on[0])
    assert respond(ReadState()).holding
    respond(Grip(action="release", width_mm=30.0))
    assert asked[-1] == Grip(action="move", width_mm=30.0)
    on[0] = False
    assert not respond(ReadState()).holding
    respond(Grip(action="release", width_mm=30.0))
    assert asked[-1] == Grip(action="release", width_mm=30.0)


def test_the_arm_knows_a_lightly_held_block_after_a_restart() -> None:
    """다시 뜬 프로그램은 컨트롤러에게 무엇을 쥐었는지 묻는다: 약하게 문 블록을 빈손으로 알면 문 채로 쉬러 간다."""
    arm: Any = pt.ToolArm.__new__(pt.ToolArm)
    arm.robot = SimpleNamespace(state=SimpleNamespace(controller=SimpleNamespace(gripper=None)))
    assert arm.gripped() is None
    arm.robot.state.controller.gripper = fingers(17.7, 17.35)
    assert arm.gripped() == pt.TOWER
    arm.robot.state.controller.gripper = fingers(17.4, 17.35)
    assert arm.gripped() is None
    arm.robot.state.controller.gripper = fingers(16.1, 21.0, SimpleNamespace(outward=True))
    assert arm.gripped() == pt.TOOL


def test_a_missed_block_is_gripped_firmly_the_next_time(monkeypatch) -> None:
    """약하게 물다 놓친 블록은 다음에는 꽉 문다. 켜지 않으면 처음부터 꽉 문다."""
    given: list[bool] = []

    def seeing(*told: Any, light: bool = False) -> Steps[tg.Taken]:
        given.append(light)
        yield from ()
        return tg.Taken("held" if len(given) % 2 == 0 else "missed", np.eye(4))

    monkeypatch.setattr(tp, "pull_seeing", seeing)
    for light in (True, False):
        g = Down(P, RULES, Reach.from_names([*PLACES, *GRABS]))
        g.state = g.leveled(g.state)
        eyes: Any = object()
        g.eyes, g.pending, g.light = eyes, (11, 0, 1), light
        g.engine.touch(g.turn, (11, 0), g.state)
        run(g.extract(), Arm().answer)
    assert given == [True, False, False, False]


@pytest.mark.parametrize("bite", ("", "~3", "0.3~3", "0.3"))
def test_a_learned_pull_is_used_with_the_grip_it_was_learned_with(
    tmp_path: Path, bite: str
) -> None:
    """배운 당기기는 배울 때와 같은 힘으로 문 블록에만 쓴다: 무는 힘이 다르면 배운 이득이 맞지 않는다 (값 망 파일의 `bite`, 갈래 008)."""
    np.savez(tmp_path / "q.npz", bite=bite)
    light = "~" in bite
    assert pt.wrong_grip(tmp_path / "q.npz", light) is None
    assert "--light" in str(pt.wrong_grip(tmp_path / "q.npz", not light))
    # 무는 법을 적지 않던 앞의 값 망은 꽉 문 물기로 배웠다
    np.savez(tmp_path / "old.npz", nets=1)
    assert pt.wrong_grip(tmp_path / "old.npz", False) is None
    assert pt.wrong_grip(tmp_path / "old.npz", True) is not None


def test_the_scene_lets_go_of_a_block_that_slipped() -> None:
    b = Soft(light=True)
    b.truth.slips_now = lambda: True
    assert b.pull() == "missed"
    assert any(isinstance(q, Detach) for q in b.robot.log)
