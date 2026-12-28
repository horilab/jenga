"""판이 끝까지 가는지의 시험 (갈래 007): 실물 판을 끝낸 고장을 그대로 넣는다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_run.py
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_place as tp  # pyright: ignore[reportMissingImports]
from desk import Desk, Skip  # pyright: ignore[reportMissingImports]
from real_hand import HOLDS  # pyright: ignore[reportMissingImports]
from test_tower_look import (  # pyright: ignore[reportMissingImports]
    NAMES,
    Table,
    quick,
)
from test_tower_place import RULES, P  # pyright: ignore[reportMissingImports]
from tower_look import QuickGame  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose, Wait, Waited, run
from horilab_robot import (
    Blocked,
    Checked,
    Detach,
    Done,
    Grip,
    Gripped,
    HeatGate,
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
    StepChecked,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    Wake,
)
from horilab_runtime import Interrupted
from jenga_skills import Reach
from jenga_skills.names import slot_name

BROKEN = "상태를 읽지 못했다: j1: 서보 1: 응답이 깨졌다"
"""12-22 22:56:36 실물 컨트롤러의 답"""


class Sleepy:
    """일어나기를 처음 broken번 거절하는 로봇. 거절한 뒤에도 쉬는 자세에 토크가 꺼진 채다."""

    def __init__(self, broken: int, phase: str = "off") -> None:
        self.broken = broken
        self.phase = phase
        self.asked: list[Any] = []

    @property
    def state(self):
        return Space(controller=Space(phase=self.phase))

    def answer(self, q):
        self.asked.append(q)
        if self.broken > 0:
            self.broken -= 1
            raise Refused(q, "bad_state", BROKEN)
        if isinstance(q, PathTo) and self.phase != "ready":
            raise Blocked(q, "쉬는 자세 받침대와 닿는다")
        self.phase = "ready"
        return Moved()


def test_one_broken_reply_does_not_end_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """12-22 실물 판 2: 서보 답 하나가 깨져 일어나기가 거절되자, 쉬는 자세에서 곧장 대기 자세로 가려다 받침대에 막혀 판이 끝났다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    said: list[str] = []
    bot: Any = Sleepy(broken=2)
    pt.wake_up(bot, bot, said.append)
    assert [type(q) for q in bot.asked] == [Wake] * 3
    assert all(
        q.to is not None for q in bot.asked
    )  # 갈 곳 없이 일어나면 카메라가 탑에 닿는다 (12-17)
    assert len(said) == 2 and BROKEN in said[0]


def test_robot_that_is_up_goes_to_wait_by_a_path() -> None:
    bot: Any = Sleepy(broken=0, phase="ready")
    pt.wake_up(bot, bot, lambda _: None)
    assert [type(q) for q in bot.asked] == [PathTo]


def test_robot_that_keeps_refusing_is_told_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=99)
    with pytest.raises(Refused, match="응답이 깨졌다"):
        pt.wake_up(bot, bot, lambda _: None)
    assert len(bot.asked) == pt.AGAIN


def test_rest_is_asked_again_too(monkeypatch: pytest.MonkeyPatch) -> None:
    """쉬러 가기가 한 번 거절됐다고 팔이 토크를 켠 채 서 있으면 안 된다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=1, phase="ready")
    pt.persist(lambda: bot.answer(Rest()), lambda _: None)
    assert [type(q) for q in bot.asked] == [Rest] * 2


def test_one_broken_reply_in_the_middle_is_asked_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """일어나기만이 아니라 어느 움직임이든 서보 답 하나로 접지 않는다: 받지 않은 것은 움직이지 않은 것이다."""
    monkeypatch.setattr(pt, "AGAIN_S", 0.0)
    bot: Any = Sleepy(broken=1, phase="ready")
    said: list[str] = []
    q: Any = Line.model_construct(to=None)
    assert isinstance(pt.asked_again(bot.answer, said.append)(q), Moved)
    assert bot.asked == [q, q] and len(said) == 1


class Palm:
    """블록을 쥐었는지 아는 로봇. 실물 컨트롤러처럼 쥔 채로는 쉬러 가지 않고, 쥔 것 없이 풀지 않고, 붙이지 않은 것을 떼지 않는다."""

    def __init__(self, holding: bool = False, held: str | None = None, phase: str = "ready"):
        self.holding = holding
        self.held = held
        """장면에서 손에 붙인 것"""
        self.phase = phase
        self.stuck = 0
        """대기 자세나 쉬는 자세로 가는 길이 이만큼 막힌다"""
        self.asked: list[Any] = []

    @property
    def state(self):
        c = Space(phase=self.phase, safety="normal", mode="auto", lock=None)
        return Space(connected=True, controller=c)

    def answer(self, q):
        self.asked.append(q)
        if isinstance(q, PathTo | Rest) and self.stuck > 0:
            self.stuck -= 1
            raise Blocked(q, "막힘")
        if isinstance(q, Rest):
            if self.holding:
                raise Refused(q, "bad_state", HOLDS)
            self.phase = "off"
            return Done()
        if isinstance(q, Grip):
            if q.action == "release" and not self.holding:
                raise Refused(q, "bad_state", "잡은 것이 없다")
            self.holding = False
            return Gripped(holding=False, width_mm=q.width_mm)
        if isinstance(q, Detach):
            if self.held != q.name:
                raise Refused(q, "bad_value", "붙이지 않은 것이다")
            self.held = None
            return Done()
        if isinstance(q, ReadState):
            temps: Any = {"temp_c": [30.0] * 7, "temp_warn_c": 45.0, "temp_rest_c": 50.0}
            return RobotState(tcp=OVER, holding=self.holding, **temps)
        if isinstance(q, WaitUnlock):
            return Unlocked(t_ms=0)
        if isinstance(q, Lock):
            return Locked(t_ms=0)
        return Done() if isinstance(q, SceneSet | TakeControl) else Moved(tcp=OVER)


OVER = Pose(xyz_mm=[170.0, 100.0, 260.0], quat_xyzw=[0.5, 0.5, 0.5, 0.5])
BLOCK = slot_name(11, 0)


def switched_off(bot: Any, hand: str | None = None, pending: Any = None) -> list[str]:
    """블록을 다루던 판을 그 자리에서 끈다: 물은 차례 (Grip은 한 일로, PathTo는 갈 곳으로 적는다)."""
    g: Any = QuickGame(P, RULES, Reach.from_names(NAMES))
    g.hand, g.pending = hand, pending
    said: list[str] = []
    tool: Any = Space(
        on=False, holding=False, holder=None, note=said.append, bot=bot, robot=bot, desk=Desk()
    )
    tool.waiting, tool.stopping = lambda: False, lambda: True
    tool.gripped = lambda: "블록" if bot.holding else None
    play = pt.Play(g, tool, lambda steps: run(steps, bot.answer))
    play.woke = True
    pt.put_away(tool, bot, play)
    bot.said = said
    return [q.action if isinstance(q, Grip) else type(q).__name__ for q in bot.asked]


def test_block_in_the_hand_is_given_to_the_person_before_the_arm_rests() -> None:
    """실물 컨트롤러는 쥔 채로 쉬러 가지 않는다: 전에는 블록을 든 채 끄면 팔이 토크를 켠 채 서 있었고, 리허설의 그리퍼는 아무것도 쥐지 않아
    몰랐다. 블록은 사람이 받쳐 쥐고 누른 뒤에 놓는다."""
    bot: Any = Palm(holding=True, held=BLOCK)
    did = switched_off(bot, hand=BLOCK)
    assert bot.phase == "off" and bot.held is None
    order = [did.index(name) for name in ("Line", "Lock", "WaitUnlock", "release", "Rest")]
    assert order == sorted(order)


@pytest.mark.parametrize("held", [None, BLOCK])
def test_block_still_in_the_tower_is_let_go_where_it_is(held: str | None) -> None:
    """빼는 도중에 끄면 (물기만 했거나, 장면에 붙여 당기던 중) 그 자리에 풀어 놓고 물러난다. 사람을 부르지 않는다."""
    bot: Any = Palm(holding=True, held=held)
    did = switched_off(bot, pending=(11, 0, 1))
    assert bot.phase == "off" and bot.held is None and "Lock" not in did
    assert did.index("release") < did.index("Line") < did.index("Rest")


@pytest.mark.parametrize("held", [None, BLOCK])
def test_block_already_laid_is_not_asked_for(held: str | None) -> None:
    """놓은 바로 뒤에 끄면 손에는 아무것도 없다: 없는 블록을 받으라고 사람을 부르지 않는다."""
    bot: Any = Palm(holding=False, held=held)
    did = switched_off(bot, hand=BLOCK)
    assert bot.phase == "off" and bot.held is None and "Lock" not in did and "release" not in did


def test_way_to_rest_is_looked_for_from_further_back() -> None:
    """손가락이 블록을 둘러싼 채면 거기서는 어느 길도 시작하지 못한다: 곧게 물러난 뒤 다시 찾는다. 끄기도 같다."""
    bot: Any = Palm()
    bot.stuck = 2
    did = switched_off(bot)
    assert bot.phase == "off" and did.count("Line") == 2


def test_arm_that_never_woke_is_left_at_rest() -> None:
    bot: Any = Palm(phase="off")
    assert switched_off(bot) == []


def test_arm_that_stays_up_is_told() -> None:
    """끝내 못 쉬면 팔이 토크를 켠 채 서 있는 것을 말한다: 사용자에게 바로 알려야 한다."""
    bot: Any = Palm()
    bot.stuck = 99
    switched_off(bot)
    assert bot.phase == "ready" and any("팔이 선 채다" in text for text in bot.said)


def test_run_ends_when_the_stop_file_appears(tmp_path: Path) -> None:
    """판이 막히면 사용자를 세워 두지 않고 바로 쉬는 자세로 보내 끈다: 프로세스를 죽이면 팔이 선 채 토크가 켜져 있다."""
    stopping, file = threading.Event(), tmp_path / pt.STOP_FILE
    thread = threading.Thread(target=pt.stop_when, args=(file, stopping, 0.01), daemon=True)
    thread.start()
    time.sleep(0.05)
    assert not stopping.is_set()
    file.touch()
    assert stopping.wait(2.0)
    thread.join(2.0)
    assert not thread.is_alive()


class Hunt(pt.Play):
    """둘러보기와 빼기만 하는 판: 장마다 보이는 나온 블록(sights)을 차례로 준다."""

    def __init__(self, sights: list[list[tuple[int, int, int]]]) -> None:
        self.taken: set[tuple[int, int]] = set()
        self.looks: list[bool] = []
        self.pulled: list[tuple[int, int, int]] = []
        g: Any = Space(
            hunting=True,
            ready_blocks=lambda: sights[len(self.looks) - 1],
            place_options=lambda held, eta: iter([("자리", eta)]),
            believed=lambda k: None if k in self.taken else 1,
        )
        tool: Any = Space(note=lambda _: None, desk=Desk())
        super().__init__(g, tool, lambda steps: None)

    def look(self) -> None:
        self.looks.append(self.g.hunting)

    def new_turn(self) -> None:
        pass

    def pull_left(self, block: tuple[int, int, int]) -> bool:
        self.pulled.append(block)
        self.taken.add(block[:2])
        return True

    def tool_turn(self, tries: int, need: int = 1) -> bool:
        return False


def test_known_blocks_are_not_forgotten_and_two_places_are_looked_at_only_when_needed() -> None:
    """둘째 블록이 한 곳의 장에서 안 보여도 뺀다. 두 곳에서 보는 것은 처음과, 알던 것을 다 뺀 뒤 (아래에 가려 있던 9층이 드러난다)뿐이다."""
    a, b, hidden = (11, 0, 1), (10, 0, 1), (9, 0, 1)
    play = Hunt([[a, b], [], [hidden], []])
    play.play(tries=5, blocks=2)
    assert play.pulled == [a, b, hidden]
    assert play.looks == [True, False, True, True]


class Warm(Palm):
    """달아오른 팔: 토크를 끄고 쉬면 기다릴 때마다 식는다."""

    def __init__(self, temp_c: float) -> None:
        super().__init__()
        self.temp_c = temp_c

    def answer(self, q) -> Any:
        if isinstance(q, Wait):
            assert self.phase == "off", "힘을 준 채 식히려 한다"
            self.asked.append(q)
            self.temp_c -= 1.0
            return Waited()
        if isinstance(q, Wake):
            self.asked.append(q)
            self.phase = "ready"
            return Done()
        out = super().answer(q)
        if isinstance(q, ReadState):
            temps = [None, 31.0, self.temp_c, 30.0, 30.0, 29.0, None]
            return out.model_copy(update={"temp_c": temps})
        return out


@pytest.mark.parametrize("temp_c, rests", [(40.0, 0), (43.0, 1)])
def test_hot_arm_rests_between_two_jobs(temp_c: float, rests: int) -> None:
    """12-27 실물: 38°C에서 시작한 둘째 도구 차례가 45°C까지 가고 과열 보호 정지로 끝났다. 45°C(알림)에 닿을 일은 식힌 뒤에 한다."""
    bot: Any = Warm(temp_c)
    play = Hunt([[]])
    g: Any = play.g
    g.gate = HeatGate(delta_c=4.0, cool_margin_c=3.0, check_s=60.0)
    play.run = lambda steps: run(steps, bot.answer)
    play.cool()
    names = [type(q).__name__ for q in bot.asked]
    assert names.count("Rest") == names.count("Wake") == rests
    assert bot.phase == "ready"
    if rests:
        assert bot.temp_c < 38.0


def test_arm_whose_heat_cannot_be_read_goes_on() -> None:
    bot: Any = Warm(43.0)
    answer = bot.answer

    def blind(q):
        out = answer(q)
        return out.model_copy(update={"temp_c": [None] * 7})

    play = Hunt([[]])
    play.run = lambda steps: run(steps, blind)
    play.cool()
    assert [type(q) for q in bot.asked] == [ReadState]


def test_play_cools_before_each_job() -> None:
    """식히는 때는 일 사이뿐이다: 손에 든 것이 없다."""
    play = Hunt([[(11, 0, 1), (10, 0, 1)], [], []])
    did: list[str] = []
    pull = play.pull_left
    play.cool = lambda: did.append("식히기")  # type: ignore[method-assign]
    play.pull_left = lambda block: did.append("빼기") or pull(block)  # type: ignore[method-assign]
    play.play(tries=5, blocks=2)
    assert did[:4] == ["식히기", "빼기", "식히기", "빼기"]


class Collapse(Hunt):
    """첫 블록을 빼다가 탑이 무너지는 판."""

    def __init__(self, *answers: str) -> None:
        block = (11, 0, 1)
        super().__init__([[block], [], [], []])
        self.did: list[str] = []
        tool: Any = self.tool
        tool.desk = Desk(script=answers, say=self.did.append)
        tool.note = self.did.append

    def pull_left(self, block: tuple[int, int, int]) -> bool:
        self.taken.add(block[:2])
        self.g.lost = True
        raise tp.Fallen("탑이 안 보인다")

    def back_off(self) -> None:
        self.did.append("물러나 건넨다")


def test_run_ends_when_the_tower_fell_while_pulling() -> None:
    """무너진 줄 모르고 다음 블록으로 넘어가거나 다시 둘러보지 않는다: 든 블록을 건넨 뒤 묻고, 답이 없으면 마친다."""
    play = Collapse()
    play.play(tries=5, blocks=2)
    assert len(play.looks) == 1
    asked = next(i for i, text in enumerate(play.did) if "무너졌나" in text)
    assert play.did.index("물러나 건넨다") < asked


@pytest.mark.parametrize("answer, looks", [("again", 2), ("go", 1)])
def test_run_goes_on_when_the_side_says_the_tower_stands(answer: str, looks: int) -> None:
    play = Collapse(answer)
    play.play(tries=5, blocks=2)
    assert len(play.looks) == looks and not play.g.lost


def test_tower_that_was_never_seen_is_looked_at_again_before_the_run_ends() -> None:
    """첫 보기에서 탑을 못 찾았는데 설정에 적힌 자리에 있다고 보고 이어 가지 않는다."""
    play = Collapse()

    def look() -> None:
        play.looks.append(True)
        play.g.lost = True

    play.look = look  # type: ignore[method-assign]
    play.play(tries=5, blocks=2)
    assert len(play.looks) == pt.LOOKS and not play.looked


def seeing() -> Any:
    """둘러본 뒤의 게임."""
    return Space(
        fell=[],
        p=Space(tower=Space(center=(0.17, 0.196), yaw=0.0)),
        state=Space(slots=[], top=[], off_tower=[]),
        top_drift=lambda: None,
        look_around=lambda: iter(()),
        accept=lambda seen: iter(()),
    )


def test_tower_read_only_by_the_model_after_the_depth_had_it_is_not_there() -> None:
    """위가 무너져도 인식은 남은 아래층으로 탑 자리를 낸다: 앞에 깊이로 풀리던 탑이 이제 깊이로 안 풀리면 서 있지 않다."""
    world = Table()
    g = quick(world)
    play = pt.Play(g, Space(note=lambda _: None), lambda steps: run(steps, world.answer))  # type: ignore[arg-type]
    for _ in range(2):
        play.look()
        assert not play.lost
    world.gone = {(k, i) for k in range(9, 14) for i in (-1, 0, 1)}
    play.look()
    assert play.lost


def test_block_that_fell_after_it_was_laid_is_not_counted_and_the_run_goes_on() -> None:
    """놓은 블록이 다음 보기에서 그 자리에 없으면 놓은 수에서 뺀다: 떨어진 것까지 세어 다 했다고 끝내지 않는다."""
    laid = {"9층 +0": (14, 1), "8층 +0": (14, -1)}

    def at(name: str) -> Pose:
        return Pose(xyz_mm=[100.0, 40.0 * laid[name][1], 245.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])

    said: list[str] = []
    g = seeing()
    play = pt.Play(g, Space(note=said.append), lambda steps: None)  # type: ignore[arg-type]
    for name in laid:
        play.result.placed.append(name)
        play.laid[name] = at(name)
    play.look()
    assert play.result.placed == ["9층 +0", "8층 +0"] and play.result.fell == []
    # 다음 보기에서 둘째가 없다 (믿는 자리는 인식이 고쳐 4 mm 다르다)
    moved = at("8층 +0")
    g.fell = [moved.model_copy(update={"xyz_mm": [104.0, *moved.xyz_mm[1:]]})]
    play.look()
    assert play.result.placed == ["9층 +0"] and play.result.fell == ["8층 +0"]
    assert any("8층 +0" in text and "떨어졌다" in text for text in said)


class Bench(pt.Play):
    """도구 차례만 하는 판: 블록마다 밀기의 결말(판정, 나온 양 [mm])을 차례로 준다."""

    def __init__(self, ends: dict[tuple[int, int], list[tuple[str, float]]]) -> None:
        self.ends = {k: list(v) for k, v in ends.items()}
        self.outs = {k: 0.0 for k in ends}
        self.taken: set[tuple[int, int]] = set()
        """뺀 블록"""
        self.log: list[str] = []
        self.checked: list[tuple[int, int]] = []
        self.waits = True
        g: Any = Space(
            turn=None,
            pending=None,
            hand=None,
            held=None,
            engine=Space(attempts_left=lambda turn: 3),
            secure=self.secure,
            out_mm=lambda layer, index, sign: self.outs[(layer, index)],
            believed=lambda key: None if key in self.taken else 1,
            still_holding=lambda: None,
            ready_blocks=lambda: [(*k, 1) for k, out in self.outs.items() if out >= 32.0],
            place_options=lambda held, eta: iter([("자리", eta)]),
        )
        self.off = False
        """끄기 신호가 왔다"""
        tool: Any = Space(
            note=lambda _: None,
            attempts=[],
            on=False,
            holding=False,
            bot=Space(held=None),
            stopping=lambda: self.off,
            take=self.take,
            give_back=self.give_back,
            push=self.push,
            waiting=lambda: self.waits,
            desk=Desk(),
        )
        super().__init__(g, tool, lambda steps: None)

    def secure(self, layer: int, index: int, sign: int, pushed: bool = True) -> bool:
        self.checked.append((layer, index))
        return True

    def candidates(self) -> list[tuple[int, int, int]]:
        return [(*k, 1) for k in self.ends if k not in self.carried]

    def take(self, meanwhile: Any) -> None:
        self.log.append(f"받음 {len(self.checked)}")
        self.tool.on = True
        meanwhile()

    def give_back(self) -> None:
        self.log.append("돌려줌")
        self.tool.on = False

    def push(self, g: Any, layer: int, index: int, sign: int) -> pt.Attempt:
        verdict, out = self.ends[(layer, index)].pop(0)
        self.outs[(layer, index)] = out
        self.log.append(f"밀기 {layer}")
        a = pt.Attempt(layer, index, sign, verdict)
        a.steps = 9
        self.tool.attempts.append(a)
        return a

    def look_after_push(self, keys: list[tuple[int, int]]) -> None:
        pass

    def take_out(self, name: str) -> bool:
        assert self.g.pending is not None
        self.log.append(f"빼기 {self.g.pending[0]}")
        self.taken.add(self.g.pending[:2])
        return True


def test_block_that_came_out_far_enough_is_pulled_though_the_push_was_cut_short() -> None:
    play = Bench({(10, 0): [("blocked", 33.0)], (9, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 10", "돌려줌", "빼기 10"]


def test_block_that_was_sliding_is_pushed_on_at_once() -> None:
    """12-23 리허설 e4: 10층이 25.9 mm 나온 채 밀기가 막히자 버리고 판이 끝났다. 그만큼으로는 맨 손가락이 못 문다 (26 mm부터): 도구를 쥔
    채 이어서 더 민다."""
    play = Bench({(10, 0): [("blocked", 25.9), ("out", 38.0)], (9, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 10", "밀기 10", "돌려줌", "빼기 10"]


def test_three_tight_blocks_do_not_end_the_run() -> None:
    """전에는 처음 고른 셋이 다 안 나오면 시도가 남아도 끝났다. 도구는 한 번만 건네받는다."""
    tight = {(k, 0): [("tight", 1.0)] for k in (12, 11, 10)}
    play = Bench({**tight, (9, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", *(f"밀기 {k}" for k in (12, 11, 10, 9)), "돌려줌", "빼기 9"]
    assert play.result.tries == 4


def test_blocks_that_are_needed_are_all_pushed_in_one_hand_over() -> None:
    """도구를 건네받을 때마다 사람이 세 번 누른다: 놓을 블록이 둘이면 둘 다 밀어 낸 뒤 돌려준다. 나머지는 다음 보기 뒤에 도구 없이 뺀다."""
    ends = {(12, 0): [("out", 38.0)], (9, 0): [("tight", 1.0)], (8, 0): [("out", 38.0)]}
    play = Bench({**ends, (7, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5, need=2)
    assert play.log == ["받음 1", "밀기 12", "밀기 9", "밀기 8", "돌려줌", "빼기 12"]
    assert play.result.pushed == ["jenga/탑/12/0", "jenga/탑/08/0"]
    play.outs[(12, 0)] = 0.0  # 뺐다
    assert play.ready() == [(8, 0, 1)] and not play.result.given
    # 나와 있는 블록을 도구로 다시 밀지 않는다
    assert [b[0] for b in play.untried()] == [7]


def test_block_pushed_with_another_is_pulled_though_the_next_picture_misses_it() -> None:
    play = Bench({(12, 0): [("out", 38.0)], (8, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5, need=2)
    play.g.ready_blocks = lambda: []
    assert play.ready() == [(8, 0, 1)]


def test_block_pushed_before_the_run_was_switched_off_is_the_robots_own() -> None:
    """둘째를 미는 동안 꺼져도, 먼저 밀어 낸 것은 로봇이 민 블록이고 다음에 뺄 것이다. 도구를 쥔 채 다음 블록으로 가지 않는다."""
    play = Bench({(12, 0): [("out", 38.0)], (8, 0): [("out", 38.0)]})
    push = play.tool.push

    def last(*args: Any) -> pt.Attempt:
        play.off = True
        return push(*args)

    play.tool.push = last  # type: ignore[method-assign]
    with pytest.raises(Interrupted):
        play.tool_turn(tries=5, need=2)
    assert play.log == ["받음 1", "밀기 12"]
    assert play.result.pushed == ["jenga/탑/12/0"] and play.result.tries == 1
    assert play.ready() == [(12, 0, 1)] and not play.result.given


def test_untried_blocks_are_worth_a_second_hand_over() -> None:
    """사람이 바로 눌러 셋만 확인했는데 셋 다 빡빡하면, 남은 시도로 다른 블록을 민다. 해 본 블록은 다시 고르지 않는다."""
    blocks = {(k, 0): [("tight", 1.0)] for k in (12, 11, 10, 9)}
    play = Bench({**blocks, (8, 0): [("out", 38.0)]})
    play.waits = False
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 12", "밀기 11", "밀기 10", "돌려줌"]
    play.log.clear()
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 4", "밀기 9", "밀기 8", "돌려줌", "빼기 8"]


def test_what_is_left_is_decided_after_looking_again() -> None:
    """12-23 리허설 k4: 세 블록이 위층을 끌고 간 뒤, 다시 보기 전의 탑으로 남은 후보를 세어 시도 두 번을 남기고 끝났다."""
    play = Bench({(12, 0): [("dragged", 4.0)], (9, 0): [("out", 38.0)]})
    seen: list[tuple[int, int, int]] = [(12, 0, 1)]
    play.candidates = lambda: [b for b in seen if b[:2] not in play.carried]  # type: ignore[method-assign]
    assert play.tool_turn(tries=5)
    seen.append((9, 0, 1))  # 다시 둘러봤다
    assert play.tool_turn(tries=5)
    assert play.log[-3:] == ["밀기 9", "돌려줌", "빼기 9"]


def test_hand_over_that_failed_is_tried_once_more() -> None:
    """도구를 받으러 가는 길이 한 번 막혔다고 남은 시도를 버리지 않는다. 두 번 안 되면 그만둔다."""

    class Dropped(Bench):
        broken = 1

        def take(self, meanwhile: Any) -> None:
            if self.broken:
                self.broken -= 1
                raise Blocked(PathTo(to=Named(name="x")), "막힘")
            super().take(meanwhile)

    play = Dropped({(12, 0): [("out", 38.0)]})
    assert play.tool_turn(tries=5)
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "밀기 12", "돌려줌", "빼기 12"]
    never = Dropped({(12, 0): [("out", 38.0)]})
    never.broken = 9
    assert never.tool_turn(tries=5) and not never.tool_turn(tries=5)


@pytest.mark.parametrize(("broken", "pushes"), [(1, 1), (2, 0)])
def test_first_look_that_failed_is_tried_once_more(broken: int, pushes: int) -> None:
    """첫 둘러보기가 한 번 틀어졌다고 (장이 늦다, 답이 깨졌다) 판을 끝내지 않는다. 잇달아 두 번이면 탑을 못 본 것이다."""

    class Blink(Bench):
        blinks = broken

        def look(self) -> None:
            if self.blinks:
                self.blinks -= 1
                raise RuntimeError("장을 못 받았다")

        def new_turn(self) -> None:
            pass

    play = Blink({(12, 0): [("out", 38.0)]})
    play.play(tries=1, blocks=1)
    assert play.result.tries == pushes


class Whole(Bench):
    """처음부터 끝까지 두는 판: 둘러보기는 blinks번 뒤부터 되고, 다 민 블록은 늘 빠져 놓인다."""

    def __init__(
        self,
        ends: dict[tuple[int, int], list[tuple[str, float]]],
        script: list[str] | None = None,
        blinks: int = 0,
    ) -> None:
        super().__init__(ends)
        self.tool.desk.script.extend(script or [])
        self.blinks = blinks

    @property
    def asked(self) -> list[str]:
        return [row["what"] for row in self.tool.desk.asked]

    def start_over(self) -> None:
        tool: Any = self.tool
        g: Any = self.g
        tool.away, tool.nudges, tool.grabs = set(), {}, {}
        g.fit_poses, g.p, g.grab_blocked = lambda tower: None, Space(tower=None), set()
        super().start_over()

    def look(self) -> None:
        if self.blinks:
            self.blinks -= 1
            raise RuntimeError("장을 못 받았다")
        self.log.append("둘러봄")
        self.clean = True

    def new_turn(self) -> None:
        pass

    def pull_left(self, block: tuple[int, int, int]) -> bool:
        self.g.pending = block
        return self.take_out(f"{block[0]}층 {block[1]:+d}")

    def take_out(self, name: str) -> bool:
        key = self.g.pending[:2]  # type: ignore[index]
        super().take_out(name)
        self.outs[key], self.clean = 0.0, False
        self.result.placed.append(name)
        return True


def test_run_goes_on_to_the_last_block_with_two_pushes_for_each_hand_over() -> None:
    """저녁에는 목표 하나로 끝내지 않는다: 밀 수 있는 블록이 있는 한 이어 간다. 도구는 두 블록마다 한 번 건네받는다. 나와 있는 블록의 바로
    위아래층은 나중에 민다: 둘레가 움직이면 물기 어렵다."""
    play = Whole({(k, 0): [("out", 38.0)] for k in (12, 11, 10)})
    play.play(tries=99, blocks=99)
    pushed = [w for w in play.log if w not in ("둘러봄",) and "받음" not in w]
    assert pushed == [
        *("밀기 12", "밀기 10", "돌려줌", "빼기 12", "빼기 10"),
        *("밀기 11", "돌려줌", "빼기 11"),
    ]
    assert len(play.asked) == 1 and "밀 수 있는 블록이 없다" in play.asked[0]


def test_side_may_send_the_run_on_when_it_would_end() -> None:
    """민 블록이 다 빡빡하면 더 밀 것이 없어 판이 끝난다. 곁이 (고친 뒤) 다시 하라고 하면 접은 블록까지 다시 해 본다."""
    play = Whole({(12, 0): [("tight", 1.0), ("out", 38.0)]}, ["again"])
    play.play(tries=99, blocks=99)
    assert [w for w in play.log if "밀기" in w or "빼기" in w] == ["밀기 12", "밀기 12", "빼기 12"]
    assert len(play.asked) == 2, "둘째에는 답이 없어 끝난다"


def test_run_that_has_used_its_tries_ends_without_a_question() -> None:
    play = Whole({(k, 0): [("tight", 1.0)] for k in (12, 11, 10)}, ["again"] * 9)
    play.play(tries=2, blocks=2)
    assert play.result.tries == 2 and not play.asked


@pytest.mark.parametrize(("script", "pushes"), [(["again"], 1), ([], 0)])
def test_tower_that_was_never_seen_is_asked_about(script: list[str], pushes: int) -> None:
    play = Whole({(12, 0): [("out", 38.0)]}, script, blinks=pt.LOOKS)
    play.play(tries=99, blocks=99)
    assert play.result.tries == pushes and "탑을" in play.asked[0]


def test_run_ends_after_the_block_in_hand_when_it_is_the_last() -> None:
    """사용자가 그만하자고 하면 하던 블록까지만 하고 끝낸다: 묻지 않고, 도구를 또 건네받지 않는다."""
    play = Whole({(k, 0): [("out", 38.0)] for k in (12, 11, 10)})
    play.last = lambda: bool(play.result.placed)
    play.play(tries=99, blocks=99)
    assert play.result.placed == ["12층 +0"] and not play.asked
    assert play.log[-1] == "빼기 12"


def test_block_the_side_gave_up_is_not_touched_again() -> None:
    """끼어들어 접으라고 한 블록: 나온 만큼 나와 있어도 다시 밀지도 빼지도 않고, 다음 블록으로 간다."""

    class Folded(Whole):
        def push(self, g: Any, layer: int, index: int, sign: int) -> pt.Attempt:
            assert self.tool.desk.jobs == 1
            a = super().push(g, layer, index, sign)
            if layer == 12:
                raise Skip("곁에서 접으라고 했다")
            return a

    play = Folded({(12, 0): [("blocked", 33.0)] * 3, (11, 0): [("out", 38.0)]})
    play.play(tries=99, blocks=99)
    assert [w for w in play.log if "밀기" in w or "빼기" in w] == ["밀기 12", "밀기 11", "빼기 11"]
    assert play.carried == {(12, 0)} and play.tool.desk.jobs == 0


def test_push_cut_short_is_tried_once_more_after_the_others() -> None:
    play = Bench({(12, 0): [("blocked", 3.0), ("out", 38.0)], (11, 0): [("tight", 1.0)]})
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 12", "밀기 11", "밀기 12", "돌려줌", "빼기 12"]

    play = Bench({(12, 0): [("blocked", 3.0)] * 9})
    assert play.tool_turn(tries=5)  # 더 없는지는 다시 보고 정한다
    assert not play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 12", "밀기 12", "돌려줌"]


def test_tries_are_never_more_than_asked() -> None:
    play = Bench({(k, 0): [("tight", 1.0)] for k in (12, 11, 10, 9)})
    assert not play.tool_turn(tries=2)
    assert play.log == ["받음 1", "밀기 12", "밀기 11", "돌려줌"]


def test_block_that_carries_the_tower_is_left_alone_even_when_it_sticks_out() -> None:
    """위층을 끌고 온 블록은 물 만큼 나와 있어도 뽑지 않는다: 뽑으면 위층이 같이 온다."""
    play = Bench({(12, 0): [("dragged", 34.0)], (11, 0): [("tight", 1.0)]})
    assert play.tool_turn(tries=5)
    assert play.ready() == [] and play.untried() == []
    assert play.carried == {(12, 0)}, "조금 밀어 보고 그친 블록은 탑을 옮기지 않았다"


def test_person_who_is_quick_does_not_wait_for_the_other_blocks_to_be_checked() -> None:
    """둘째 블록부터는 사람이 도구를 끼우는 동안 확인한다. 사람이 벌써 눌렀으면 밀 수 있는 것 셋에서 그친다."""
    blocks = {(k, 0): [("tight", 1.0)] * 2 for k in range(12, 3, -1)}
    slow = Bench(blocks)
    slow.tool_turn(tries=5)
    assert len(slow.checked) == pt.ENOUGH
    quick = Bench(blocks)
    quick.waits = False
    quick.tool_turn(tries=5)
    assert len(quick.checked) == pt.AT_LEAST


def test_broken_check_while_the_person_waits_does_not_drop_the_tool() -> None:
    play = Bench({(12, 0): [("out", 38.0)], (11, 0): [("out", 38.0)]})

    def secure(layer: int, index: int, sign: int, pushed: bool = True) -> bool:
        if layer == 11:
            raise Refused(Named(name="x"), "bad_state", BROKEN)  # type: ignore[arg-type]
        return True

    play.g.secure = secure  # type: ignore[method-assign]
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 0", "밀기 12", "돌려줌", "빼기 12"]


LIMIT = "j3: 2.08 s의 2.7926 rad가 소프트 한계 밖이다 (관절 각 보정을 뺀 서보 각)"
"""12-22 23:48 리허설 c2: 네 번째 블록을 놓은 뒤 물러나는 직선을 컨트롤러가 움직이기 전에 거절했고, 판은 멈춤으로 알고 끝났다"""


def test_a_way_the_servo_cannot_take_is_blocked_and_not_the_end() -> None:
    q: Any = Line.model_construct(to=None)

    def refuse(cause: Any, detail: str) -> Any:
        def answer(asked: Any) -> Any:
            raise Stopped(cause, asked, detail)

        return pt.not_the_end(answer)

    with pytest.raises(Blocked, match="소프트 한계"):
        refuse("stop", LIMIT)(q)
    for cause, detail in (("protective", LIMIT), ("stop", "사람이 멈춤을 눌렀다")):
        with pytest.raises(Stopped):
            refuse(cause, detail)(q)


def test_dry_run_leaves_out_poses_the_servo_cannot_reach() -> None:
    """계획은 실제 관절 각으로 한계를 보고, 서보는 보정(j3은 많아야 0.7°)을 뺀 각으로 본다."""

    def dry(j3: float) -> str:
        step = StepChecked(ok=True, end_deg=[0.0, 0.0, j3, 180.0, 0.0, 0.0], duration_s=1.0)
        fake: Any = Space(bot=Space(answer=lambda q: Checked(passed=True, steps=[step])))
        return pt.QuickAnswers.dry(fake, Named(name="x"), 18.0, [])

    assert dry(158.0) == ""
    assert "j3" in dry(159.6)


STOP_VALUE = -0.2
"""톡 친 자리에서 값 망이 "그만둘 때"에 매긴 값 (12-27 실물 판의 톡 열한 번은 -0.19 ~ -0.32)"""


class Tapping(Bench):
    """톡 쳐 보고 고르는 판: 블록마다 톡의 값을 준다 (None이면 값을 못 얻은 톡: 닿지 않았거나 길이 막혔다)."""

    def __init__(
        self,
        ends: dict[tuple[int, int], list[tuple[str, float]]],
        values: dict[tuple[int, int], float | str | None],
        taps: int = 6,
    ) -> None:
        super().__init__(ends)
        self.values = values
        self.taps = taps
        self.tool.push = self.push_or_tap

    def push_or_tap(
        self, g: Any, layer: int, index: int, sign: int, tap: bool = False
    ) -> pt.Attempt:
        if not tap:
            return self.push(g, layer, index, sign)
        self.log.append(f"톡 {layer}")
        value = self.values[(layer, index)]
        verdict = value if isinstance(value, str) else "tapped" if value is not None else "missed"
        a = pt.Attempt(layer, index, sign, verdict)
        a.steps, a.tap = 4, True
        a.value = value if isinstance(value, float) else None
        a.stop_value = None if a.value is None else STOP_VALUE
        self.tool.attempts.append(a)
        return a


def test_blocks_are_tapped_first_and_the_one_worth_most_is_pushed_first() -> None:
    """사용자가 두는 법: 톡 쳐 보고 고른다. 후보를 하나씩 조금만 밀어 보고, 배운 값이 가장 높은 블록부터 민다. 톡은 시도로 세지 않는다."""
    out = [("out", 38.0)]
    play = Tapping(
        {(12, 0): out, (11, 0): out, (10, 0): out}, {(12, 0): -0.4, (11, 0): 0.7, (10, 0): 0.1}
    )
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 3", "톡 12", "톡 11", "톡 10", "밀기 11", "돌려줌", "빼기 11"]
    assert play.result.tries == 1
    # 다음 도구 차례에는 쳐 본 블록을 다시 치지 않고, 남은 것 가운데 값이 높은 것부터 민다
    play.log.clear()
    play.checked.clear()
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "밀기 10", "돌려줌", "빼기 10"]
    assert play.result.taps == 3


def test_a_tap_that_got_no_value_goes_last_and_a_carried_block_is_left_alone() -> None:
    out = [("out", 38.0)]
    play = Tapping(
        {(12, 0): out, (11, 0): out, (10, 0): [("tight", 1.0)], (9, 0): out},
        {(12, 0): None, (11, 0): "dragged", (10, 0): 0.3, (9, 0): -0.2},
    )
    assert play.tool_turn(tries=5)
    # 11층은 톡에 위층이 끌려왔다: 밀지 않는다. 10층(값이 가장 높다)이 안 나오면 다음 값, 값을 못 얻은 12층은 맨 뒤다
    assert play.log == [
        "받음 4",
        "톡 12",
        "톡 11",
        "톡 10",
        "톡 9",
        "밀기 10",
        "밀기 9",
        "돌려줌",
        "빼기 9",
    ]
    assert (11, 0) in play.carried


def test_the_blocks_to_choose_from_are_filled_up_again_before_every_push() -> None:
    """시뮬레이션에서 성공률을 잰 차례다: 쳐 보고 아직 밀지 않은 블록이 늘 taps개가 되게 채운 뒤 가장 높은 것을 민다. 12-27 실물 판은 도구를
    받을 때 한 번만 쳐 보아, 값이 낮은 블록에 시도 셋을 썼다."""
    tight = {(k, 0): [("tight", 1.0)] for k in (12, 11, 10, 9)}
    play = Tapping(
        {**tight, (8, 0): [("out", 38.0)]},
        {(12, 0): -0.1, (11, 0): 0.3, (10, 0): 0.2, (9, 0): 0.6, (8, 0): 0.7},
        taps=2,
    )
    assert play.tool_turn(tries=5)
    assert play.log == [
        "받음 2",
        *("톡 12", "톡 11", "밀기 11"),
        *("톡 10", "밀기 10"),
        *("톡 9", "밀기 9"),
        *("톡 8", "밀기 8"),
        *("돌려줌", "빼기 8"),
    ]


def test_a_tap_that_got_no_value_is_made_up_for_with_another_block() -> None:
    """12-27 실물 판의 5층과 4층은 설 길이 막혀 값이 없었다: 여섯을 쳤다고 세어 후보가 넷뿐이었다."""
    out = [("out", 38.0)]
    play = Tapping(
        {(12, 0): out, (11, 0): out, (10, 0): out}, {(12, 0): None, (11, 0): 0.1, (10, 0): 0.4}, 2
    )
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "톡 12", "톡 11", "톡 10", "밀기 10", "돌려줌", "빼기 10"]


def test_more_blocks_are_tapped_while_none_is_worth_a_try() -> None:
    """값 망 스스로 "그만두는 쪽이 낫다"고 매긴 블록뿐이면, 밀어서 시도를 쓰기 전에 다른 블록을 더 쳐 본다."""
    out = [("out", 38.0)]
    play = Tapping(
        {(12, 0): out, (11, 0): out, (10, 0): out, (9, 0): out},
        {(12, 0): -0.6, (11, 0): -0.3, (10, 0): 0.4, (9, 0): 0.9},
        taps=2,
    )
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "톡 12", "톡 11", "톡 10", "밀기 10", "돌려줌", "빼기 10"]
    # 다 쳐 봐도 그런 것이 없으면 그 가운데 가장 나은 것을 민다: 시뮬레이션과 같다
    play = Tapping({(12, 0): out, (11, 0): out}, {(12, 0): -0.6, (11, 0): -0.3}, taps=2)
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "톡 12", "톡 11", "밀기 11", "돌려줌", "빼기 11"]


def test_what_came_out_is_pulled_before_a_block_that_is_not_worth_a_try() -> None:
    """12-27 실물 판은 7층이 나온 뒤 "그만두는 쪽이 낫다"는 8층과 6층을 밀어 시도 둘을 버렸다: 나온 것부터 뺀다."""
    out = [("out", 38.0)]
    ends = {(12, 0): out, (9, 0): out, (6, 0): out}
    play = Tapping(ends, {(12, 0): 0.3, (9, 0): -0.6, (6, 0): None})
    assert play.tool_turn(tries=5, need=2)
    assert play.log == ["받음 3", "톡 12", "톡 9", "톡 6", "밀기 12", "돌려줌", "빼기 12"]
    assert play.result.tries == 1


def test_a_sliding_block_is_pushed_on_before_anything_else_is_tapped() -> None:
    ends = {(12, 0): [("blocked", 20.0), ("out", 38.0)], (11, 0): [("out", 38.0)]}
    play = Tapping(ends, {(12, 0): 0.3, (11, 0): 0.6}, taps=1)
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "톡 12", "밀기 12", "밀기 12", "돌려줌", "빼기 12"]


def test_blocks_to_tap_are_checked_before_the_person_is_called() -> None:
    """물고 놓을 길은 도구를 쥐기 전에만 확인된다. 칠 블록은 사람을 부르기 전에 다 확인하고(도구를 들고 기다리게 하지 않는다), 밀 때마다 채울
    것은 끼우는 동안 확인한다."""
    blocks = {(k, 0): [("tight", 1.0)] * 2 for k in range(16, 3, -1)}
    values: dict[tuple[int, int], float | str | None] = {k: 0.3 for k in blocks}
    slow = Tapping(blocks, values)
    slow.tool_turn(tries=1)
    assert slow.log[0] == "받음 6" and len(slow.checked) == 6 + pt.SPARE
    quick = Tapping(blocks, values)
    quick.waits = False
    quick.tool_turn(tries=1)
    assert quick.log[0] == "받음 6" and len(quick.checked) == 6


def test_the_second_hand_over_starts_from_the_values_already_known() -> None:
    """앞 차례에 쳐 본 값이 높은 블록은 다시 치지 않고 맨 앞에 선다: 손으로 만든 차례에서 뒤에 있어도 빠지지 않는다."""
    out = [("out", 38.0)]
    play = Tapping(
        {(k, 0): out for k in (12, 11, 10, 9)},
        {(12, 0): 0.1, (11, 0): 0.5, (10, 0): 0.4, (9, 0): 0.0},
        taps=3,
    )
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 3", "톡 12", "톡 11", "톡 10", "밀기 11", "돌려줌", "빼기 11"]
    play.log.clear()
    assert [b[0] for b in play.untried()] == [10, 12, 9], "11층은 뺐다"
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 7", "톡 9", "밀기 10", "돌려줌", "빼기 10"]


def test_the_number_of_blocks_for_each_hand_over_is_set_by_an_option() -> None:
    """--per-tool 1: 하나가 나오면 바로 돌려주고 뺀다. 시뮬레이션에서 잰 차례이고, 다음 블록이 탑을 무너뜨려도 앞 블록은 놓은 뒤다."""
    play = Whole({(k, 0): [("out", 38.0)] for k in (12, 9)})
    play.per_tool = 1
    play.play(tries=99, blocks=2)
    pushed = [w for w in play.log if w not in ("둘러봄",) and "받음" not in w]
    assert pushed == ["밀기 12", "돌려줌", "빼기 12", "밀기 9", "돌려줌", "빼기 9"]


def test_without_the_tap_option_nothing_is_tapped() -> None:
    play = Tapping({(12, 0): [("out", 38.0)]}, {(12, 0): 0.5}, taps=0)
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 1", "밀기 12", "돌려줌", "빼기 12"]
