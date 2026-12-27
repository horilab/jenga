"""끊긴 판을 이어서 하기의 시험 (갈래 007): 다시 띄워도, 도중에 팔이 서도 탑을 처음부터 보지 않고 멈춘 데서 간다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_resume.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import resume  # pyright: ignore[reportMissingImports]
import tower_look as tl  # pyright: ignore[reportMissingImports]
from real_hand import GRIPPED, PERSON, RealHand  # pyright: ignore[reportMissingImports]
from test_tower_look import NAMES, World, look, quick  # pyright: ignore[reportMissingImports]
from test_tower_place import RULES, P  # pyright: ignore[reportMissingImports]
from test_tower_run import BLOCK, OVER, Bench  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, run
from horilab_robot import (
    Attach,
    Chain,
    Detach,
    Done,
    Grip,
    Gripped,
    GuardedLine,
    Joints,
    Line,
    Lock,
    Locked,
    Moved,
    Named,
    PathTo,
    ReadState,
    Refused,
    Rest,
    RobotState,
    SceneSet,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    Wake,
)
from horilab_runtime import Interrupted
from jenga_msgs import Look, PlaceTower
from jenga_skills import WAIT, Reach

MOVES = (PathTo, Line, GuardedLine, Wake, Rest)
RUN = "2026-12-23_19-{:02d}-00_real-push-tower"


def arm_of(tmp_path: Path, bot: Any = None) -> pt.ToolArm:
    nothing: Any = None
    return pt.ToolArm(bot, bot, nothing, P, {}, tmp_path, lambda: False)


def nothing_run(steps: Any) -> Any:
    raise AssertionError("로봇에 묻지 않는다")


# ---- 적고 읽기 ----


def played(tmp_path: Path) -> tuple[Any, pt.Play, pt.ToolArm]:
    """탑을 보고 이것저것 해 본 판."""
    world = World({(11, 0): 38.0, (9, 1): -30.0})
    g = quick(world)
    look(g, world)
    tool = arm_of(tmp_path)
    play = pt.Play(g, tool, nothing_run)
    play.looked, play.clean = True, False
    g.hunting, g.hand, g.pending = False, BLOCK, (9, 1, -1)
    g.grab_blocked = {(1, 0, 1, -1)}
    play.result.tries, play.result.pushed = 2, [BLOCK]
    play.result.placed, play.result.given = ["11층 +0"], ["11층 +0"]
    play.mine, play.stuck, play.carried = {(9, 1)}, {(9, 1), (8, 0)}, {(8, 0)}
    play.left, play.known = [(9, 1, -1)], {(11, 0): (11, 0, 1)}
    play.fails[(11, 0)] = 1
    play.laid = {"11층 +0": OVER}
    play.seen_drift = np.array([0.001, -0.002, 0.0])
    tool.look_us, tool.bare_us, tool.near_us, tool.unread = 20000.0, 5000.0, 10000.0, True
    tool.grabs[(11, 0)] = 2
    tool.away = {(9, 1)}
    tool.fixes = {"jenga/보기/둘레/03": np.eye(4) + 0.001}
    tool.nudges = {(1, 0): np.array([0.003, 0.0, -0.001])}
    play.person.facing, play.person.step = True, "look"
    return g, play, tool


def test_what_the_run_knew_comes_back_the_same(tmp_path: Path) -> None:
    g, play, tool = played(tmp_path / "a")
    keeper = resume.Keeper(tmp_path / "a", g, play, tool)
    keeper.save("shutdown")
    found = resume.latest(tmp_path / RUN.format(1), time.time())
    assert found is None, "다른 묶음의 것은 잇지 않는다"

    before = resume.know(g, play, tool)
    saved = resume.Saved.model_validate_json((tmp_path / "a" / resume.FILE).read_text("utf-8"))
    assert saved.known == before and saved.ended == "shutdown"
    new: Any = tl.QuickGame(P, RULES, Reach.from_names(NAMES))
    arm = arm_of(tmp_path / "b")
    again = pt.Play(new, arm, nothing_run)
    resume.carry_on(saved, new, again, arm)
    assert resume.know(new, again, arm) == before
    assert again.looked and not again.woke and new.facing


@pytest.fixture(autouse=True)
def folders(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()


def test_push_that_was_cut_off_counts_as_a_try_of_the_robot(tmp_path: Path) -> None:
    """도구가 닿은 채 판이 죽었다: 민 것이고, 나와 있으면 사람이 밀어 둔 것이 아니라 로봇이 민 것이다."""
    g, play, tool = played(tmp_path / "a")
    play.pushing = (12, 0)
    saved = resume.Saved(at=time.time(), known=resume.know(g, play, tool))
    resume.carry_on(saved, g, play, tool)
    assert play.result.tries == 3 and (12, 0) in play.mine and play.pushing is None


def test_run_that_was_over_goes_on_with_new_counts_and_the_same_tower(tmp_path: Path) -> None:
    g, play, tool = played(tmp_path / "a")
    saved = resume.Saved(at=time.time(), ended="played", known=resume.know(g, play, tool))
    resume.carry_on(saved, g, play, tool)
    assert play.result == pt.Result() and not play.fails and not play.stuck
    assert play.carried == {(8, 0)} and play.left == [(9, 1, -1)] and "11층 +0" in play.laid
    assert not play.person.facing and play.person.step == ""


def leave(folder: Path, name: str, *, known: bool = True, at: float = 1000.0) -> Path:
    """판 하나가 남긴 것."""
    out = folder / name
    out.mkdir()
    g, play, tool = played(out)
    play.looked = known
    resume.Keeper(out, g, play, tool).save()
    text = (out / resume.FILE).read_text("utf-8")
    saved = resume.Saved.model_validate_json(text).model_copy(update={"at": at})
    (out / resume.FILE).write_text(saved.model_dump_json(), "utf-8")
    return out


def test_newest_run_of_the_same_stack_is_carried_on(tmp_path: Path) -> None:
    leave(tmp_path, RUN.format(1))
    newest = leave(tmp_path, RUN.format(5))
    leave(tmp_path, "2026-12-23_19-09-00_sim-h1")
    (tmp_path / RUN.format(7)).mkdir()  # 시작 말 전에 그만둔 판은 아무것도 남기지 않았다
    here = tmp_path / RUN.format(8)
    here.mkdir()
    found = resume.latest(here, 1500.0)
    assert found is not None and found[0] == newest


def test_run_that_started_anew_hides_the_older_ones(tmp_path: Path) -> None:
    """새로 쌓은 탑으로 시작했다가 보기 전에 꺼졌으면, 그 앞 탑의 것을 잇지 않는다."""
    leave(tmp_path, RUN.format(1))
    leave(tmp_path, RUN.format(5), known=False)
    assert resume.latest(tmp_path / RUN.format(8), 1500.0) is None


def test_old_or_broken_leftovers_are_not_carried_on(tmp_path: Path) -> None:
    out = leave(tmp_path, RUN.format(1))
    here = tmp_path / RUN.format(8)
    assert resume.latest(here, 1000.0 + resume.MAX_AGE_S + 1) is None
    assert resume.latest(here, 1500.0) is not None
    (out / resume.FILE).write_text('{"at": 1', "utf-8")
    assert resume.latest(here, 1500.0) is None


def test_block_the_robot_pushed_yesterday_is_still_the_robots(tmp_path: Path) -> None:
    """탑을 그대로 두고 다음 날 다시 띄우면 (12-28): 탑은 새로 보지만, 나와 있는 블록은 사람이 밀어 준 것으로 세지 않는다."""
    leave(tmp_path, RUN.format(1))
    here = tmp_path / RUN.format(8)
    assert resume.latest(here, 1000.0 + 24 * 3600) is None
    assert resume.mine_before(here) == {(9, 1)}
    assert resume.mine_before(tmp_path / "2026-12-24_19-00-00_다른-묶음") == set()


def test_run_goes_on_when_the_file_cannot_be_written(tmp_path: Path) -> None:
    g, play, tool = played(tmp_path / "a")
    keeper = resume.Keeper(tmp_path / "a" / "없는 폴더", g, play, tool)
    keeper.save()
    del g.outs
    keeper.save()
    assert sum("못 적었다" in line for line in tool.notes) == 1, "한 번만 말한다"


def test_what_is_known_is_written_before_every_move(tmp_path: Path) -> None:
    g, play, tool = played(tmp_path / "a")
    keeper = resume.Keeper(tmp_path / "a", g, play, tool)
    file = tmp_path / "a" / resume.FILE
    seen: list[str | None] = []

    def answer(q: Any) -> Any:
        known = resume.Saved.model_validate_json(file.read_text("utf-8")).known
        seen.append(None if known is None else known.hand)
        return Done()

    respond = keeper.before(answer)
    respond(PathTo(to=Named(name="x")))
    g.hand = None
    respond(ReadState())  # 읽기만 한다
    respond(Grip(action="close", width_mm=10.0))
    assert seen == [BLOCK, BLOCK, None]
    assert not [p for p in os.listdir(tmp_path / "a") if p.endswith(".tmp")]


# ---- 탑을 다시 보지 않기 ----


def test_tower_seen_before_is_used_without_a_look(tmp_path: Path) -> None:
    world = World({(11, 0): 38.0})
    g = quick(world)
    look(g, world)
    tool = arm_of(tmp_path / "a")
    play = pt.Play(g, tool, nothing_run)
    play.looked = True
    saved = resume.Saved(at=0.0, known=resume.know(g, play, tool))

    new: Any = tl.QuickGame(P, RULES, Reach.from_names(NAMES))
    new.cloud, new.dry_grab, new.dry_place = world.cloud, world.dry, world.dry
    arm = arm_of(tmp_path / "b")
    resume.carry_on(saved, new, pt.Play(new, arm, nothing_run), arm)
    world.log.clear()
    run(new.take_up(), world.answer)
    kinds = [type(q) for q in world.log]
    assert Look not in kinds and new.tower_scene
    # 탑이 장면에 든 뒤에 다른 것을 한다
    assert kinds[0] is SceneSet and PlaceTower in kinds
    place = next(q for q in world.log if isinstance(q, PlaceTower))
    assert place.center_mm == pytest.approx([v * 1e3 for v in g.p.tower.center])
    assert new.reach.push == g.reach.push and new.reach.grab == g.reach.grab
    assert new.ready_blocks() == g.ready_blocks() == [(11, 0, 1)]
    assert new.secure(11, 0, 1)


class Table(Bench):
    """보기를 세는 판."""

    def __init__(self, ends: dict[tuple[int, int], list[tuple[str, float]]]) -> None:
        super().__init__(ends)
        self.looks = 0

    def look(self) -> None:
        self.looks += 1
        self.log.append("보기")
        self.clean = True

    def new_turn(self) -> None:
        pass


def test_run_carried_on_looks_only_when_the_tower_was_touched() -> None:
    """사용자 2026-12-22: "탑은 앆까 봤잖아 왜 또 둘러보냐고"."""
    for clean, looks in ((True, 0), (False, 1)):
        play = Table({(12, 0): [("out", 38.0)]})
        play.looked, play.clean = True, clean
        play.play(tries=1, blocks=1)
        first = play.log.index("받음 1")
        assert play.log[:first].count("보기") == looks


def test_failed_hand_over_does_not_lead_to_another_look() -> None:
    """도구를 받다 틀어졌으면 탑은 그대로다: 다시 둘러보지 않고 바로 다시 받는다."""

    class Dropped(Table):
        broken = 1

        def take(self, meanwhile: Any) -> None:
            if self.broken:
                self.broken -= 1
                raise RuntimeError("표식 셈이 틀어졌다")
            super().take(meanwhile)

    play = Dropped({(12, 0): [("out", 38.0)]})
    play.play(tries=1, blocks=1)
    assert play.log[: play.log.index("밀기 12")] == ["보기", "받음 2"]


def test_block_that_cannot_be_pulled_does_not_lead_to_another_look() -> None:
    """건드리지 않고 접은 블록 뒤에는 탑이 그대로다."""
    play = Table({(12, 0): [("out", 38.0)]})
    g: Any = play.g
    g.ready_blocks = lambda: [(11, 0, 1)]
    g.engine.candidates = lambda turn, state: {(11, 0), (12, 0)}
    g.state = None
    g.secure = lambda *b, pushed=True: pushed
    play.play(tries=1, blocks=1)
    assert play.log[: play.log.index("밀기 12")] == ["보기", "받음 0"]
    assert play.result.given == ["11층 +0"]


def test_block_the_tool_was_pushing_when_the_run_died_is_not_the_persons() -> None:
    play = Table({(12, 0): [("out", 38.0)]})
    play.mine.add((12, 0))
    play.outs[(12, 0)] = 33.0
    assert play.ready() == [(12, 0, 1)] and play.result.given == []


# ---- 팔이 어떤 채로 남아 있든 일어나기 ----


class Body:
    """켜고 서고 잠기고 쥐는 것을 실물 컨트롤러(horibot arm.rs)처럼 하는 로봇: 멈췄거나 수동이거나 잠겼으면 움직이지 않고, 쥔 채로는 쉬러 가지
    않는다. trips: 이 번호째 움직임에서 보호 정지가 난다. 사람은 잠시 뒤 A를 누르고, 그 뒤 자동 모드로 되돌린다."""

    def __init__(self, phase: str = "off", grip: str | None = None, lock: str | None = None):
        self.phase, self.grip, self.locked = phase, grip, lock
        self.safety, self.mode, self.control = "normal", "auto", False
        self.held: str | None = None
        self.trips: set[int] = set()
        self.presses: set[int] = set()
        """이 번호째 움직임에서 사람이 멈춤을 누른다 (잠금이 걸린다)"""
        self.moves = 0
        self.between = False
        """움직임 사이에 섰다: 그 뒤의 움직임은 거절된다"""
        self.asked: list[Any] = []
        self.patience = 3
        self.alone = False
        """아무도 A를 누르지 않는다"""
        self.hand: RealHand | None = None
        self.tcp = OVER

    @property
    def state(self) -> Any:
        if self.safety != "normal" or self.mode != "auto":
            self.patience -= not self.alone
            if self.patience <= 0:
                self.patience = 3
                if self.safety != "normal":
                    self.safety = "normal"
                else:
                    self.mode = "auto"
        if self.hand is not None and self.hand.sure:
            held: Any = Space(outward=True, width_mm=16.1)
        else:
            held = None if self.grip is None else Space(outward=False, width_mm=18.0)
        lock = None if self.locked is None else Space(reason=self.locked)
        tcp = Space(xyz_mm=self.tcp.xyz_mm, quat_xyzw=self.tcp.quat_xyzw)
        c = Space(phase=self.phase, safety=self.safety, mode=self.mode, lock=lock, tcp=tcp)
        width = 30.0 if held is None else held.width_mm
        c.gripper = Space(held=held, width_mm=width, target_mm=width)
        c.reason, c.q_deg = None, [0.0] * 6
        c.control = Space(kind="robot_module") if self.control else None
        return Space(connected=True, controller=c, lease=Space() if self.control else None)

    def halt(self, how: str) -> None:
        """움직이지 않을 때 섰다."""
        self.between, self.control = True, False
        if how == "trips":
            self.safety, self.mode = "stopped", "manual"
        if how == "presses":
            self.locked = "사람 쪽이 응용을 세웠다"

    def fall(self, q: Any) -> None:
        self.moves += 1
        if self.moves in self.trips:
            self.safety, self.mode, self.control = "stopped", "manual", False
            raise Stopped("protective", q, "부딪힘")
        if self.moves in self.presses:
            self.locked, self.control = "사람 쪽이 응용을 세웠다", False
            raise Stopped("stop", q, None)

    def answer(self, q: Any) -> Any:
        self.asked.append(q)
        if isinstance(q, MOVES) or isinstance(q, Grip):
            good = self.safety == "normal" and self.mode == "auto" and self.control
            if self.between and not (good and self.locked is None):
                self.between = False
                raise Refused(q, "bad_state", "섰다")
            assert good and self.locked is None, f"움직일 수 없는 팔에 {type(q).__name__}"
            assert isinstance(q, Wake) or self.phase == "ready"
            self.fall(q)
        if isinstance(q, TakeControl):
            self.control = True
        elif isinstance(q, Wake):
            self.phase = "ready"
        elif isinstance(q, Rest):
            assert self.grip is None, "쥔 채로는 쉬러 가지 않는다"
            self.phase = "off"
        elif isinstance(q, Lock):
            self.locked = self.locked or q.reason
            return Locked(t_ms=0)
        elif isinstance(q, WaitUnlock):
            self.locked = None
            return Unlocked(t_ms=0)
        elif isinstance(q, Attach):
            self.held = q.name
        elif isinstance(q, Detach):
            assert self.held == q.name, "붙이지 않은 것이다"
            self.held = None
        elif isinstance(q, Grip):
            if q.action == "release":
                self.grip = None
            return Gripped(holding=False, width_mm=q.width_mm)
        elif isinstance(q, ReadState):
            temps: Any = {"temp_c": [30.0] * 7, "temp_warn_c": 45.0, "temp_rest_c": 50.0}
            return RobotState(tcp=self.tcp, holding=self.grip is not None, **temps)
        elif isinstance(q, PathTo | Line | GuardedLine):
            return Moved(tcp=OVER)
        return Done()


class Stage:
    """앞 판이 끊긴 채 남은 팔과, 이어서 하려는 판."""

    def __init__(self, body: Body, tmp_path: Path, tool: str = PERSON, looked: bool = True) -> None:
        self.body: Any = body
        self.hand = RealHand(body.answer, lambda _: None)
        self.hand.tool, self.hand.sure = tool, tool == GRIPPED
        body.hand = self.hand
        self.hand.block = lambda: body.grip is not None
        self.bot: Any = body
        self.bot.answer = self.hand
        self.quit = False
        nothing: Any = None
        self.tool = pt.ToolArm(self.bot, self.bot, nothing, P, {}, tmp_path, lambda: self.quit)
        whole = pt.asked_again(pt.halted(self.hand, self.bot), self.tool.note)
        self.bot.answer = self.tool.careful(whole)
        self.tool.hand_joints = lambda: [1.0] * 6  # type: ignore[method-assign]
        self.g: Any = tl.QuickGame(P, RULES, Reach.from_names(NAMES))
        self.g.take_up = self.take_up
        self.play = pt.Play(self.g, self.tool, lambda steps: run(steps, self.bot.answer))
        self.play.looked = looked
        self.took_up = 0

    def take_up(self) -> Any:
        self.took_up += 1
        self.g.tower_scene = True
        yield from ()

    def told(self, text: str) -> bool:
        return any(text in line for line in self.tool.notes)

    def order(self, *kinds: type | str) -> list[int]:
        """물음의 차례 (잠금은 말의 한 토막으로 찾는다)."""
        out = []
        for kind in kinds:
            for k, q in enumerate(self.body.asked):
                if isinstance(kind, str) and isinstance(q, Lock) and kind in q.reason:
                    out.append(k)
                    break
                if isinstance(kind, type) and isinstance(q, kind):
                    out.append(k)
                    break
            else:
                raise AssertionError(f"{kind}이 없다: {self.body.asked}")
        return out


@pytest.fixture(autouse=True)
def quick_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    monkeypatch.setattr(pt, "POLL_S", 0.0)
    monkeypatch.setattr(pt, "STOP_S", 0.0)


def test_arm_that_stands_moves_only_after_the_person_says_so(tmp_path: Path) -> None:
    """다시 띄운 프로그램은 팔이 선 채로 시작한다. 그 사이 사람이 탑이나 손가락에 손을 대고 있을 수 있어, 비킨 것을 듣고 움직인다."""
    s = Stage(Body("ready"), tmp_path / "a")
    s.play.rise()
    lock, unlock, go = s.order("손을 치우", WaitUnlock, PathTo)
    assert lock < unlock < go
    s.body.asked.clear()
    s.play.rise()
    assert not any(isinstance(q, Lock) for q in s.body.asked), "같은 프로그램이면 다시 묻지 않는다"


def test_lock_left_behind_is_one_press_and_not_two(tmp_path: Path) -> None:
    s = Stage(Body("ready", lock=pt.PUT_ON), tmp_path / "a")
    s.play.rise()
    assert sum(isinstance(q, WaitUnlock) for q in s.body.asked) == 1


def test_tower_is_in_the_scene_before_the_arm_wakes(tmp_path: Path) -> None:
    """12-17: 손목 카메라가 탑에 닿았다. 앞 판이 본 탑을 알면 일어나는 길도 그것을 피한다."""
    s = Stage(Body(), tmp_path / "a")
    s.play.run = lambda steps: (s.body.asked.append("장면"), run(steps, s.bot.answer))[1]  # type: ignore[method-assign]
    s.play.rise()
    kinds = [q if isinstance(q, str) else type(q) for q in s.body.asked]
    assert s.took_up == 1 and kinds.index("장면") < kinds.index(Wake)
    wake = next(q for q in s.body.asked if isinstance(q, Wake))
    assert wake.to == Named(name=WAIT) and s.play.woke


def test_first_run_wakes_without_a_tower(tmp_path: Path) -> None:
    s = Stage(Body(), tmp_path / "a", looked=False)
    s.play.rise()
    assert s.took_up == 0 and s.body.phase == "ready"


def test_lock_left_by_a_dead_run_is_opened_by_the_person_first(tmp_path: Path) -> None:
    """사람을 기다리다 죽은 판은 잠금을 남긴다. 전에는 일어나기가 거절되어 새 판도 끝났다. 닫힌 손가락에 도구가 걸쳐 있을 수 있다."""
    s = Stage(Body("ready", lock=pt.PUT_ON), tmp_path / "a", tool="닫힌 손가락에 걸침")
    s.play.rise()
    assert not s.hand.drops and s.hand.tool == PERSON
    unlock, go = s.order(WaitUnlock, PathTo)
    assert unlock < go and s.told("남은 잠금")


def test_tool_left_in_the_fingers_goes_back_to_the_person(tmp_path: Path) -> None:
    s = Stage(Body("ready"), tmp_path / "a", tool=GRIPPED)
    s.play.rise()
    assert not s.hand.drops and s.hand.tool == PERSON and not s.tool.on
    attach, go, catch, off = s.order(Attach, PathTo, "도구를 잡고", "도구를 손가락에서 빼고")
    assert attach < go < catch < off, "길 찾기가 도구를 안 뒤에 움직인다"
    assert s.body.held is None


def test_tool_that_may_be_in_the_fingers_is_handed_over_where_it_is(tmp_path: Path) -> None:
    """앞 판은 물렸을 수 있다고 적었는데 컨트롤러는 쥔 것이 없다고 한다 (12-22의 "못 물었다"): 움직이지 않고 그 자리에서 건넨다."""
    s = Stage(Body("ready"), tmp_path / "a", tool=GRIPPED)
    s.hand.sure = False
    s.tool.on = True
    s.play.rise()
    assert not s.hand.drops and s.hand.tool == PERSON
    catch, off, go = s.order("도구를 잡고", "도구를 손가락에서 빼고", PathTo)
    assert catch < off < go


def test_block_left_in_the_fingers_goes_to_the_person_before_any_move(tmp_path: Path) -> None:
    """새 프로그램의 장면에는 든 블록이 없다: 든 채 움직이면 길 찾기가 그것을 모른다."""
    for hand in (BLOCK, None):
        s = Stage(Body("ready", grip="블록"), tmp_path / "a")
        s.g.hand = hand
        s.play.rise()
        lock, unlock, release, go = s.order("받쳐 쥔", WaitUnlock, Grip, PathTo)
        assert lock < unlock < release < go
        assert s.body.grip is None and s.g.hand is None


@pytest.mark.parametrize("pulled_mm", [0.0, 5.0, 35.0, 80.0])
def test_block_the_dead_run_gripped_is_where_the_fingers_are(
    tmp_path: Path, pulled_mm: float
) -> None:
    """물기만 하고 죽었으면 그 자리에 풀어 놓고 이어서 뺀다. 빼다 죽었으면 사람이 받고, 그 블록은 탑에 없다: 없는 블록을 두 번씩 물러 가
    1분을 썼다 (12-23 리허설 a2)."""
    s = Stage(Body("ready", grip="블록"), tmp_path / "a")
    s.g.pending = (11, 0, 1)
    T = s.g.believed((11, 0))
    T[:3, 3] += s.g.geom.axis(11) * (37.5 - 9.0 + pulled_mm) * 1e-3
    s.body.tcp = Pose.from_matrix(T)
    s.play.known = {(11, 0): (11, 0, 1)}
    s.play.rise()
    there = pulled_mm < 10.0
    assert s.told("받쳐 쥐기") != there and s.told("풀어 놓는다") == there
    assert (s.g.believed((11, 0)) is not None) == there
    assert s.body.grip is None and s.g.pending is None and s.body.phase == "ready"


def test_arm_that_stopped_waits_for_the_person_and_says_why(tmp_path: Path) -> None:
    body = Body("ready")
    body.safety, body.mode = "stopped", "manual"
    s = Stage(body, tmp_path / "a")
    s.play.rise()
    assert s.told("보호 정지") and s.told("자동") and s.body.phase == "ready"


def test_waiting_for_the_person_ends_when_the_run_is_switched_off(tmp_path: Path) -> None:
    body = Body("ready")
    body.safety, body.alone = "stopped", True
    s = Stage(body, tmp_path / "a")
    s.quit = True
    with pytest.raises(Interrupted):
        s.play.rise()
    assert not any(isinstance(q, MOVES) for q in body.asked)


# ---- 판 도중에 팔이 서기 ----


def plays(s: Stage, do: Callable[[int], None]) -> None:
    """판 하나를 do로 갈음한다 (몇 번째 부름인지를 준다)."""
    calls: list[int] = []

    def play(tries: int, blocks: int) -> None:
        calls.append(1)
        do(len(calls))

    s.play.play = play  # type: ignore[method-assign]
    s.play.go_on(5, 2)


@pytest.mark.parametrize("how", ["trips", "presses"])
def test_run_goes_on_after_the_arm_stopped(tmp_path: Path, how: str) -> None:
    """보호 정지나 사람의 멈춤으로 프로그램이 끝나면, 다시 띄우고 처음부터 본다. 사람이 풀면 그 자리에서 이어 간다."""
    s = Stage(Body(), tmp_path / "a")
    s.play.clean = True
    getattr(s.body, how).add(2)
    seen: list[bool] = []

    def do(k: int) -> None:
        seen.append(s.play.clean)
        if k == 1:
            s.bot.answer(PathTo(to=Named(name="x")))

    plays(s, do)
    assert seen == [True, False], "선 뒤에는 탑이 밀렸을 수 있다: 한 번 본다"
    assert s.body.phase == "ready" and any("팔이 섰다" in t for t in s.play.result.trouble)
    assert s.told("보호 정지") == (how == "trips") and s.told("남은 잠금") == (how == "presses")


@pytest.mark.parametrize("how", ["trips", "presses", "lost"])
def test_stop_between_two_moves_is_a_stop_too(tmp_path: Path, how: str) -> None:
    """움직임 사이에 서면 다음 움직임이 거절로 돌아온다. 전에는 여섯 번 다시 묻고 판이 틀어졌다. lost: 조종권만 잃었다."""
    s = Stage(Body(), tmp_path / "a")

    def do(k: int) -> None:
        if k == 1:
            s.body.halt(how)
            s.bot.answer(PathTo(to=Named(name="x")))

    plays(s, do)
    assert s.body.phase == "ready" and any("팔이 섰다" in t for t in s.play.result.trouble)
    assert not s.told("다시 묻는다")
    assert s.told("보호 정지") == (how == "trips") and s.told("남은 잠금") == (how == "presses")


def test_move_refused_by_an_arm_that_can_move_is_asked_again(tmp_path: Path) -> None:
    """서보 답 하나가 깨져 거절된 것은 선 것이 아니다."""
    s = Stage(Body("ready"), tmp_path / "a")
    s.bot.answer(TakeControl())
    garbled = iter([True, False])

    def answer(q: Any) -> Any:
        if isinstance(q, PathTo) and next(garbled):
            raise Refused(q, "bad_state", "서보 1: 응답이 깨졌다")
        return s.body.answer(q)

    respond = pt.asked_again(pt.halted(answer, s.bot), s.tool.note)
    assert respond(PathTo(to=Named(name="x"))) == Moved(tcp=OVER) and s.told("다시 묻는다")


def test_path_looked_for_while_the_person_attaches_the_tool_is_no_stop(tmp_path: Path) -> None:
    """사람을 기다리는 잠금은 우리가 건 것이다: 그동안의 길 찾기가 거절돼도 선 것이 아니다."""
    s = Stage(Body("ready"), tmp_path / "a")
    s.bot.answer(TakeControl())
    s.bot.answer(Lock(reason=pt.PUT_ON))

    def answer(q: Any) -> Any:
        raise Refused(q, "failed", "셈하지 못했다")

    with pytest.raises(Refused):
        pt.halted(answer, s.bot)(Chain(steps=[]))


def test_tool_in_the_fingers_when_the_arm_stopped_is_given_back(tmp_path: Path) -> None:
    s = Stage(Body(), tmp_path / "a")

    def do(k: int) -> None:
        if k == 1:
            s.hand.tool, s.hand.sure, s.tool.on = GRIPPED, True, True
            s.tool.attach()
            s.body.trips.add(s.body.moves + 1)
            s.bot.answer(PathTo(to=Joints(q_deg=[0.0] * 6)))

    plays(s, do)
    assert not s.hand.drops and s.hand.tool == PERSON and not s.tool.holding
    assert sum(isinstance(q, Attach) for q in s.body.asked) == 1, "장면에는 이미 붙어 있다"


def test_block_gripped_in_the_tower_when_the_arm_stopped_stays_there(tmp_path: Path) -> None:
    """같은 프로그램이 이어 가면 블록이 탑 속에 있는 것을 안다: 사람을 부르지 않고 그 자리에 풀어 놓는다."""
    s = Stage(Body(), tmp_path / "a")

    def do(k: int) -> None:
        if k == 1:
            s.g.pending, s.body.grip = (11, 0, 1), "블록"
            s.body.trips.add(s.body.moves + 1)
            s.bot.answer(PathTo(to=Named(name="x")))

    plays(s, do)
    assert s.body.grip is None and not any(isinstance(q, Lock) for q in s.body.asked)


def test_push_that_ended_in_a_stop_counts_and_is_looked_for_from_two_places(
    tmp_path: Path,
) -> None:
    s = Stage(Body(), tmp_path / "a")
    s.g.hunting = False

    def do(k: int) -> None:
        if k == 1:
            s.play.pushing = (12, 0)
            s.body.trips.add(s.body.moves + 1)
            s.bot.answer(PathTo(to=Named(name="x")))

    plays(s, do)
    assert s.play.result.tries == 1 and s.play.mine == {(12, 0)}
    assert s.play.pushing is None and s.g.hunting


def test_arm_that_keeps_stopping_ends_the_run(tmp_path: Path) -> None:
    s = Stage(Body(), tmp_path / "a")
    s.body.trips = set(range(2, 99))
    with pytest.raises(Stopped):
        plays(s, lambda k: s.bot.answer(PathTo(to=Named(name="x"))))
    assert len(s.tool.desk.asked) == 1


def test_arm_that_keeps_stopping_goes_on_when_the_side_says_so(tmp_path: Path) -> None:
    s = Stage(Body(), tmp_path / "a")
    s.tool.desk.script.extend(["again", "again"])
    done: list[int] = []

    def do(k: int) -> None:
        if k <= pt.RISES + 2:
            s.body.trips.add(s.body.moves + 1)
        s.bot.answer(PathTo(to=Named(name="x")))
        done.append(k)

    plays(s, do)
    assert done == [pt.RISES + 3] and len(s.tool.desk.asked) == 2


@pytest.mark.parametrize("script", [["again"], []])
def test_mistake_in_the_code_does_not_end_the_run_when_the_side_goes_on(
    tmp_path: Path, script: list[str]
) -> None:
    """예상하지 못한 틀림도 판을 끝내기 전에 묻는다: 곁이 그 자리에서 고치고 이어 간다. 답이 없으면 전처럼 끝난다."""
    s = Stage(Body(), tmp_path / "a")
    s.tool.desk.script.extend(script)
    seen: list[bool] = []

    def do(k: int) -> None:
        seen.append(s.play.clean)
        s.play.clean = True
        if k == 1:
            raise ValueError("셈이 틀어졌다")

    if script:
        plays(s, do)
        assert seen == [False, False] and s.body.phase == "ready"
        assert any("셈이 틀어졌다" in t for t in s.play.result.trouble)
    else:
        with pytest.raises(ValueError, match="틀어졌다"):
            plays(s, do)


def test_arm_that_stopped_is_put_to_rest_after_the_person_frees_it(tmp_path: Path) -> None:
    """전에는 보호 정지 뒤 프로그램이 끝나 팔이 도구를 쥔 채 토크를 켜고 서 있었다."""
    s = Stage(Body("ready"), tmp_path / "a", tool=GRIPPED)
    s.tool.on, s.quit = True, True
    s.bot.answer(TakeControl())
    s.tool.attach()
    s.body.safety, s.body.mode, s.body.control = "stopped", "manual", False
    s.body.trips = {2}
    pt.put_away(s.tool, s.bot, s.play)
    assert s.body.phase == "off" and s.hand.tool == PERSON and not s.hand.drops
    assert s.tool.notes[-1].endswith("쉬는 자세")


# ---- 시작 말 ----


def test_word_to_start(tmp_path: Path) -> None:
    for word in (pt.GO_FILE, pt.FRESH_FILE, pt.STOP_FILE):
        folder = tmp_path / f"문-{word}"
        folder.mkdir()
        threading.Timer(0.05, (folder / word).touch).start()
        assert pt.wait_word(folder, threading.Event(), 0.01) == word
    stopping = threading.Event()
    stopping.set()
    assert pt.wait_word(tmp_path, stopping, 0.01) == pt.STOP_FILE


def test_block_whose_push_was_cut_off_is_found_again_and_is_the_robots(tmp_path: Path) -> None:
    """밀던 채로 죽으면 얼마나 나왔는지 적지 못했다. 30 mm 나온 블록은 한 곳(둘레/03)에서 안 보이기도 해서, 두 곳에서 찾는다."""
    world = World({(11, 0): 30.0})
    g = quick(world)
    look(g, world)
    tool = arm_of(tmp_path / "a")
    play = pt.Play(g, tool, nothing_run)
    play.looked, play.pushing, g.hunting = True, (11, 0), False
    saved = resume.Saved(at=0.0, known=resume.know(g, play, tool))
    resume.carry_on(saved, g, play, tool)
    look(g, world)
    assert play.ready() == [(11, 0, 1)] and play.result.given == []
