"""도구를 건네받고 돌려주기의 시험 (갈래 007): 실물 그리퍼처럼 답하고, 도구를 떨어뜨리면 세는 가짜 손(`real_hand`)으로 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_hand.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from real_hand import GRIPPED, PERSON, RealHand  # pyright: ignore[reportMissingImports]
from test_arm_heat import Arm as Body  # pyright: ignore[reportMissingImports]
from test_tower_place import game  # pyright: ignore[reportMissingImports]
from tool_sight import ToolWorld  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, run
from horilab_robot import (
    Attach,
    Blocked,
    Detach,
    Done,
    Grip,
    Gripped,
    Joints,
    Line,
    Lock,
    Moved,
    PathTo,
    ReadState,
    Refused,
    Rest,
    RobotState,
    Stopped,
    Unlocked,
    WaitUnlock,
)
from horilab_runtime import Interrupted
from jenga_tower import load_params

P = load_params(Path(__file__).resolve().parents[2] / "params" / "jenga.toml")
HALF = np.array([P.block.length, P.block.width, P.block.thickness]) / 2
UP = Pose(xyz_mm=[170.0, -165.0, 206.0], quat_xyzw=[1.0, 0.0, 0.0, 0.0])


class Arm:
    """물음마다 그대로 되는 팔. 받지 않을 물음은 refuse에 적는다."""

    def __init__(self) -> None:
        self.asked: list[Any] = []
        self.refuse: dict[type, Exception] = {}
        self.held: str | None = None

    @property
    def state(self):
        tcp = Space(xyz_mm=UP.xyz_mm, quat_xyzw=UP.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=[0.0] * 6))

    def answer(self, q):
        self.asked.append(q)
        if type(q) in self.refuse:
            raise self.refuse[type(q)]
        if isinstance(q, Grip):
            return Gripped(holding=False, width_mm=q.width_mm)
        if isinstance(q, PathTo):
            return Moved(tcp=UP)
        if isinstance(q, ReadState):
            temps: Any = {"temp_c": [30.0] * 7, "temp_warn_c": 45.0, "temp_rest_c": 50.0}
            return RobotState(tcp=UP, holding=False, **temps)
        return Unlocked(t_ms=0) if isinstance(q, WaitUnlock) else Done()


class Rig:
    """도구를 받는 팔과 그 손. forgets: 사람이 끼우지 않고 누르는 차례, doubts: 문 것을 못 물었다고 답하는 차례, covered: 사람 손이 표식을
    가린 채인 노출 훑기 수."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        forgets: tuple[int, ...] = (),
        doubts: tuple[int, ...] = (),
        covered: int = 0,
        bot: Any = None,
    ) -> None:
        self.bot: Any = Arm() if bot is None else bot
        self.stop_after: int | None = None
        """이만큼 누르면 끄기 신호가 와 있다"""
        self.looks: list[bool] = []
        presses, grips = [0], [0]

        def due(n: list[int], when: tuple[int, ...]) -> bool:
            n[0] += 1
            return n[0] in when

        self.hand = RealHand(
            self.bot.answer,
            lambda _: None,
            lambda: due(presses, forgets),
            lambda: due(grips, doubts),
        )
        self.bot.answer = self.hand
        self.covered = covered
        sight: Any = None
        self.arm = pt.ToolArm(self.bot, self.bot, sight, P, {}, tmp_path, self.stopping)
        self.bot.answer = self.arm.careful(self.bot.answer)
        monkeypatch.setattr(self.arm, "hand_joints", lambda: [0.0] * 6)
        monkeypatch.setattr(self.arm, "tune", self.tune)
        monkeypatch.setattr(pt, "HAND_WAIT_S", 0.0)

    def stopping(self) -> bool:
        presses = sum(isinstance(q, WaitUnlock) for q in self.bot.asked)
        return self.stop_after is not None and presses >= self.stop_after

    def tune(self, j6: float) -> bool:
        self.looks.append(len(self.looks) >= self.covered)
        reader: Any = Space()
        self.arm.reader = reader if self.looks[-1] else None
        return self.looks[-1]

    def asks(self, kind: type) -> list[Any]:
        return [q for q in self.bot.asked if isinstance(q, kind)]


def test_tool_in_the_fingers_is_seen_as_held(tmp_path: Path, monkeypatch) -> None:
    """12-22 실물: 14 mm를 향해 벌려, 문 도구를 세 번 다 "못 잡았다"로 보고 쉬러 가며 떨어뜨렸다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    assert rig.arm.holding and rig.arm.on and rig.hand.tool == GRIPPED
    assert [q.action for q in rig.asks(Grip)].count("expand") == 1
    assert rig.looks == [True] and not rig.hand.drops


class Heavy(Arm):
    """무게를 버티는 팔: 마지막에 간 쪽이 선 부하를 정한다. 건네받는 자리에는 늘 되밀려 선다 (12-27 밤 판)."""

    def __init__(self) -> None:
        super().__init__()
        self.body = Body((-9.0, 10.0))
        self.locked_at: list[float] = []
        """잠금을 걸고 사람을 기다리기 시작할 때마다의 부하 (J2, J3 가운데 큰 것) [%]"""

    @property
    def state(self):
        c = super().state.controller
        c.q_deg, c.load_percent = list(self.body.q), self.body.read()
        return Space(controller=c)

    def answer(self, q):
        out = super().answer(q)
        if isinstance(q, PathTo) and isinstance(q.to, Joints):
            to = list(q.to.q_deg)
            if max(abs(a - b) for a, b in zip(to, self.body.q, strict=True)) > 2.0:
                self.body = Body((-9.0, 10.0))  # 먼 길 끝에서는 지나쳤다가 되밀려 선다
                self.body.q = to
            else:
                self.body.go(to)
        if isinstance(q, Lock):
            self.locked_at.append(max(abs(v) for v in self.body.load[1:3]))
        return out


def test_the_arm_stands_easy_while_it_waits_for_the_person(tmp_path: Path, monkeypatch) -> None:
    """12-27 실물: 도구를 주고받는 자리에서 사람을 기다린 22분이 팔을 달군 열의 77 %였고 판은 과열로 끝났다."""
    monkeypatch.setattr(pt, "LOAD_S", 0.0)
    rig = Rig(tmp_path, monkeypatch, bot=Heavy())
    monkeypatch.setattr(rig.arm, "hand_joints", lambda: [-64.0, 32.0, 64.0, 176.0, 89.0, 0.0])
    monkeypatch.setattr(rig.arm, "settle", lambda *a, **k: True)
    rig.arm.take()
    assert rig.arm.holding and rig.bot.locked_at == [5.0]
    rig.bot.body = Body((-9.0, 10.0))  # 밀고 왔다
    rig.arm.give_back()
    assert rig.bot.locked_at == [5.0, 5.0, 5.0] and not rig.hand.drops
    assert sum("다시 섰다" in line for line in rig.arm.notes) == 2


def test_the_person_is_called_even_if_the_arm_cannot_lean(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pt, "LOAD_S", 0.0)
    rig = Rig(tmp_path, monkeypatch, bot=Heavy())
    monkeypatch.setattr(rig.arm, "settle", lambda *a, **k: True)
    answer, far = rig.bot.answer, [True]

    def stuck(q):
        if isinstance(q, PathTo) and not far[0]:
            raise Blocked(q, "막힘")
        far[0] = far[0] and not isinstance(q, PathTo)
        return answer(q)

    rig.bot.answer = stuck
    rig.arm.take()
    assert rig.arm.holding and not rig.hand.drops


def test_rehearsal_sees_the_tool_as_soon_as_it_is_gripped(tmp_path: Path, monkeypatch) -> None:
    """12-24 리허설: 문 직후의 가짜 장에 도구가 없어, 표식을 한 번도 못 찾고 판 내내 깊이로만 밀었다."""
    rig = Rig(tmp_path, monkeypatch)
    world = ToolWorld({}, HALF, lambda i: None)
    rig.arm.world = world
    seen: list[bool] = []

    def tune(j6: float) -> bool:
        seen.append(world.tip is not None)
        return rig.tune(j6)

    monkeypatch.setattr(rig.arm, "tune", tune)
    rig.arm.take()
    assert seen == [True]
    rig.arm.hand_over()
    assert world.tip is None


def test_marks_are_looked_for_again_until_the_hand_is_away(tmp_path: Path, monkeypatch) -> None:
    """12-22 실물 영상: 물고 난 뒤 몇 초는 사람 손가락이 표식을 가린다. 끝내 안 보여도 판은 이어 간다 (깊이로 본다)."""
    for covered, looks in ((2, [False, False, True]), (99, [False] * pt.HAND_TRIES)):
        rig = Rig(tmp_path, monkeypatch, covered=covered)
        rig.arm.take()
        assert rig.looks == looks and rig.arm.holding


@pytest.mark.parametrize("wrong", ["forgets", "doubts"])
def test_fingers_do_not_close_before_the_person_holds_the_tool(
    tmp_path: Path, monkeypatch, wrong: str
) -> None:
    """못 물었다고 보았을 때도 도구는 손가락에 걸려 있을 수 있다. 사람이 잡았다고 알릴 때까지 벌린 채 기다리고, 몇 번이고 다시 받는다."""
    rig = Rig(tmp_path, monkeypatch, **{wrong: (1, 2, 3, 4, 5)})  # type: ignore[arg-type]
    rig.arm.take()
    assert rig.arm.holding and rig.hand.tool == GRIPPED and not rig.hand.drops
    assert len(rig.asks(Lock)) == 6 + 5


def test_side_may_say_that_the_tool_is_held(tmp_path: Path, monkeypatch) -> None:
    """12-22 실물: 문 도구를 세 번 다 "못 잡았다"로 보았다. 사진을 본 곁이 물렸다고 하면 사람을 다시 부르지 않는다. 묻는 때는 잠금을 걸기
    전이다: 건 잠금은 사람이 눌러야 풀린다."""
    for word, locks in (("held", 1), ("again", 3)):
        rig = Rig(tmp_path, monkeypatch, doubts=(1,))
        rig.arm.desk.script.append(word)
        when: list[int] = []
        rig.arm.desk.draw = lambda file, us, rig=rig, when=when: when.append(len(rig.asks(Lock)))
        rig.arm.take()
        assert rig.arm.holding and rig.hand.tool == GRIPPED and not rig.hand.drops
        assert when == [1] and len(rig.asks(Lock)) == locks


def test_tool_is_gripped_again_when_the_side_says_so(tmp_path: Path, monkeypatch) -> None:
    """표식이 하나도 안 보이면 헛물었거나 돌아 물린 것일 수 있다: 곁이 다시 물라고 하면, 사람이 도구를 잡은 뒤에 손가락을 모은다."""
    rig = Rig(tmp_path, monkeypatch, covered=pt.HAND_TRIES)
    rig.arm.desk.script.append("again")
    checked: list[int] = []
    rig.arm.take(lambda: checked.append(1))
    assert rig.arm.holding and rig.arm.found is not None and not rig.hand.drops
    assert [q.reason for q in rig.asks(Lock)] == [pt.PUT_ON, pt.CATCH, pt.PUT_ON]
    assert len(rig.asks(Attach)) == 2 and len(rig.asks(Detach)) == 1 and checked == [1]


def test_camera_that_fails_after_the_grip_does_not_drop_the_tool(
    tmp_path: Path, monkeypatch
) -> None:
    """도구를 문 뒤에 장이 안 오면 깊이로만 보고 이어 간다. 전에는 "도구 받기"를 접고, 다음 받기가 문 손가락부터 오므렸다."""
    rig = Rig(tmp_path, monkeypatch)

    def broken(j6: float) -> bool:
        raise RuntimeError("장이 오지 않았다")

    monkeypatch.setattr(rig.arm, "tune", broken)
    rig.arm.take()
    assert rig.arm.holding and rig.arm.reader is None and rig.hand.tool == GRIPPED
    assert not rig.hand.drops


def test_tool_is_given_back_when_the_robot_cannot_go_on_with_it(
    tmp_path: Path, monkeypatch
) -> None:
    """쥔 도구를 장면에 못 붙이면 길 찾기가 도구를 모른다: 그대로 움직이지 않고 그 자리에서 돌려준다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.bot.refuse[Attach] = Refused(Rest(), "bad_state", "팔이 서 있지 않다")
    with pytest.raises(Refused):
        rig.arm.take()
    assert not rig.arm.on and rig.hand.tool == PERSON and not rig.hand.drops


@pytest.mark.parametrize(("stop_after", "doubts"), [(1, ()), (2, (1,)), (3, (1,))])
def test_run_stopped_while_the_person_puts_the_tool_on(
    tmp_path: Path, monkeypatch, stop_after: int, doubts: tuple[int, ...]
) -> None:
    """도구를 기다리는 동안 그만두기로 했으면 물지 않는다. 사람이 이미 끼웠을 수 있으니, 빼낸 뒤에 움직인다."""
    rig = Rig(tmp_path, monkeypatch, doubts=doubts)
    rig.stop_after = stop_after
    with pytest.raises(Interrupted):
        rig.arm.take()
    rig.bot.answer(PathTo.model_construct(to=None))  # 물러난다
    rig.bot.answer(Rest())
    assert not rig.arm.on and rig.hand.tool == PERSON and not rig.hand.drops


def test_tool_is_given_back_only_into_a_hand(tmp_path: Path, monkeypatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    rig.arm.give_back()
    rig.bot.answer(PathTo.model_construct(to=None))
    assert not rig.arm.on and not rig.arm.holding
    assert rig.hand.tool == PERSON and not rig.hand.drops


@pytest.mark.parametrize("q", [Rest(), Grip(action="move", width_mm=0.0)])
def test_nothing_closes_the_fingers_on_the_tool(tmp_path: Path, monkeypatch, q: Any) -> None:
    """마지막 울타리: 어느 길로 왔든, 도구가 손가락에 있으면 사람이 잡았다고 알린 뒤에만 오므리거나 쉬러 간다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    rig.bot.answer(q)
    assert not rig.arm.on and rig.hand.tool == PERSON and not rig.hand.drops
    assert rig.bot.asked[-1] is q


def test_fingers_that_did_not_close_still_hold_the_tool(tmp_path: Path, monkeypatch) -> None:
    """오므리라는 말을 로봇이 받지 않았으면 도구는 아직 물려 있다: 다음에 다시 사람에게 묻는다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    rig.bot.refuse[Grip] = Refused(Rest(), "bad_state", "응답이 깨졌다")
    with pytest.raises(Refused):
        rig.arm.give_back()
    assert rig.arm.on
    del rig.bot.refuse[Grip]
    rig.arm.give_back()
    assert not rig.arm.on and rig.hand.tool == PERSON


def test_arm_that_stopped_is_left_as_it_is(tmp_path: Path, monkeypatch) -> None:
    """보호 정지면 손가락도 움직이지 않는다: 사람을 부르지 않고 그대로 올린다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.bot.refuse[Attach] = Stopped("protective", Rest(), "부딪힘")
    with pytest.raises(Stopped):
        rig.arm.take()
    assert rig.arm.on and rig.hand.tool == GRIPPED and not rig.hand.drops


def test_way_to_the_hand_over_place_that_is_blocked_is_told(tmp_path: Path, monkeypatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    rig.bot.refuse[PathTo] = Blocked(Rest(), "막힘")
    with pytest.raises(Blocked):
        rig.arm.give_back()
    assert rig.arm.on and rig.hand.tool == GRIPPED and not rig.hand.drops


def test_tool_is_given_back_where_the_arm_stands_when_every_way_is_blocked(
    tmp_path: Path, monkeypatch
) -> None:
    """돌려줄 자리로도 대기 자세로도 길이 없으면, 쥔 채 서 있지 않고 그 자리에서 돌려준다."""
    rig = Rig(tmp_path, monkeypatch)
    rig.arm.take()
    rig.bot.refuse |= {kind: Blocked(Rest(), "막힘") for kind in (PathTo, Line)}
    g: Any = game()
    play = pt.Play(g, rig.arm, lambda steps: run(steps, rig.bot.answer))
    play.return_tool()
    assert not rig.arm.on and not rig.arm.holding
    assert rig.hand.tool == PERSON and not rig.hand.drops
