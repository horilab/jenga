"""2026-12-27 실물 판에서 틀어진 세 가지가 다시 나지 않는지 (갈래 007).

그 판은 둘째 도구 차례에서 휨을 한 번도 읽지 못했고(도구가 손 안에서 6도 돌아가 물렸다), 위층이 끌려오는 11층을 끝까지 밀어 탑을
무너뜨린 뒤에도 모르고 다음 블록을 밀었고, 노출을 바꾸라는 물음에 카메라가 두 번 답하지 않아 밀기 둘을 접었다.

uv run pytest build/wt/007-tools/rnd/007-tools -n 0
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tool_sight as ts  # pyright: ignore[reportMissingImports]
import tower_feel as tf  # pyright: ignore[reportMissingImports]
import tower_look as tl  # pyright: ignore[reportMissingImports]
from desk import Desk  # pyright: ignore[reportMissingImports]
from test_tower_look import (  # pyright: ignore[reportMissingImports]
    Table,
    facing,
    places,
)
from test_tower_near import Bench, Eyes  # pyright: ignore[reportMissingImports]
from test_tower_run import Bench as Turn  # pyright: ignore[reportMissingImports]
from test_tower_run import Tapping  # pyright: ignore[reportMissingImports]

from horilab_msgs import run
from horilab_robot import Blocked


class Inked(Eyes):
    """표식이 칠해진 도구를 쥔 눈: 도구는 실물처럼 손 안에서 옮겨지고 돌아가 있다 (`tool_sight.MARKS_HELD`)."""

    hidden = False
    """참이면 사람 손이 표식을 가렸다"""
    hide: tuple[str, ...] = ()
    """딴 것이 가린 벌"""

    def shots(self, count: int, tag: str) -> ts.Shots:
        s = super().shots(count, tag)
        held = ts.MARKS_HELD.of(fr.load_priors(0.0))
        images = []
        for k, image in enumerate(s.images):
            ink = fr.synth(
                held,
                deflection_mm=self.world.flex_mm,
                seed=self.taken * 10 + k,
                inked=not self.hidden,
                hide=self.hide,
            )
            u, v = np.mean([m.center for m in held], axis=0)
            box = np.s_[int(v) - 230 : int(v) + 230, int(u) - 60 : int(u) + 60]
            image = image.copy()
            image[box] = ink[box]
            images.append(image)
        return ts.Shots(tuple(images), s.depths, s.K, s.T_cam, s.t_ms)


def bench(tmp_path: Path, key: tuple[int, int] = (9, 0)) -> tuple[Bench, Inked]:
    b = Bench(tmp_path, (0.0, 0.0), (0.0, 0.0), key=key)
    b.arm.sight = eyes = Inked(b.world, lambda: b.robot.T)
    b.arm.tuned = False
    return b, eyes


@pytest.mark.parametrize("hidden", [False, True], ids=["건네받을 때 봄", "손에 가렸음"])
def test_flex_is_read_at_the_tower_with_a_tool_held_turned(tmp_path: Path, hidden: bool) -> None:
    """건네받은 자리에서 표식을 못 봤어도 탑 앞에서 처음부터 찾는다."""
    b, eyes = bench(tmp_path)
    eyes.hidden = hidden
    assert b.arm.tune(0.0) is not hidden
    b.arm.found, b.arm.reader = b.arm.reader, None
    eyes.hidden = False
    zero = None
    for _ in range(2):  # 둘째 밀기는 앞에서 찾은 놓임을 이어 쓴다
        _, zero = b.arm.zero(b.attempt, "t", 0.0, (b.blocks, b.d))
        assert zero is not None and set(zero.offset_px) == {"+x", "-x"}
        assert b.arm.found is not None and b.arm.found.sure
    assert zero is not None
    for mm in (0.0, 0.4, 1.2):
        b.world.flex_mm = mm
        flex, why = b.arm.flex_of(eyes.shots(2, "t/01"), zero, "t-01")
        assert flex == pytest.approx(mm, abs=0.1), why


def test_one_set_alone_is_not_taken_for_the_marks(tmp_path: Path) -> None:
    """도구 없는 실물 장에서도 한 벌은 우연히 읽힌다 (12-23과 12-27의 54장 가운데 아홉 장). 도구를 쥔 장에서는 늘 두 벌이 다 읽혔다: 한 벌로 잡은 자리에서
    휨을 읽으면 딴 무늬를 재는 것이라, 그때는 깊이로만 본다."""
    b, eyes = bench(tmp_path)
    eyes.hide = ("-x",)
    assert not b.arm.tune(0.0) and b.arm.reader is None
    b.arm.found = None
    _, zero = b.arm.zero(b.attempt, "t", 0.0, (b.blocks, b.d))
    assert zero is None and b.arm.reader is None and b.arm.found is None
    assert b.arm.flex_of(eyes.shots(2, "t/01"), zero, "t-01")[0] is None


# 걸음마다 읽힌 위층 면의 수 (`steps.jsonl`의 faces): 무너진 11층과, 위가 서 있던 밀기들
FELL_11 = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
STOOD = {
    "12-23 11층": [3, 3, 2, 3, 1, 3, 2, 3],
    "12-23 12층": [1, 0, 1, 1, 0, 0, 1],
    "7층": [11] * 30 + [8] * 7,
}


def test_top_that_is_gone_is_noticed_at_the_second_step() -> None:
    assert not any(tf.gone(FELL_11[:k]) for k in range(len(FELL_11) + 1))
    assert not tf.gone([*FELL_11, 0]), "한 장이 틀린 것일 수 있다"
    assert tf.gone([*FELL_11, 0, 0]) and tf.gone([*FELL_11, 0, 1])
    for name, seen in STOOD.items():
        assert not any(tf.gone(seen[:k]) for k in range(len(seen) + 1)), name


def test_push_stops_when_the_layers_above_are_gone(tmp_path: Path) -> None:
    b = Bench(tmp_path, (0.0, 0.0), (0.0, 0.0), key=(9, 0))
    move, count = b.world.move, 0

    def falls(tip: np.ndarray, tcp: np.ndarray | None = None) -> None:
        nonlocal count
        move(tip, tcp)
        count += 1
        if count == 8:  # 여덟째 움직임에서 위층들이 떨어진다
            for i, key in enumerate(b.blocks):
                if key[0] > 9:
                    b.world.blocks[i] = b.world.blocks[i].copy()
                    b.world.blocks[i][:3, 3] += (0.6, 0.6, -0.3)

    b.world.move = falls  # type: ignore[method-assign]
    done: list[Any] = []
    b.arm.record = lambda *row: done.append(row)  # type: ignore[method-assign]
    a = b.attempt
    game: Any = FakeGame()
    moved = b.arm.advance(game, a, b.frame, b.stand, b.blocks)
    assert a.verdict == "gone" and "위층" in a.why
    # 위층이 사라진 뒤에 읽은 것으로 믿는 탑을 고치지 않는다
    assert moved is None and a.block_mm == 0.0
    assert sum(sum(k > 9 for k, _ in row[1].faces or {}) <= 1 for row in done) == tf.GONE_STEPS


OUT = [("out", 38.0)]


def watch(play: Turn, stands: bool | None) -> None:
    """도구 차례 뒤에 탑이 서 있는지 보는 눈: None이면 아무 데서도 못 봤다 (갈 길이 막혔다)."""

    def standing(unseen: bool = True) -> Any:
        play.log.append("탑이 섰나 봄")
        yield from ()
        return unseen if stands is None else stands

    play.g.standing = standing
    play.g.lost = False
    play.run = run_all


def run_all(steps: Any) -> Any:
    return run(steps, lambda q: None)


@pytest.mark.parametrize("stands", [True, False, None])
def test_after_the_top_is_gone_nothing_more_is_pushed_or_pulled(stands: bool | None) -> None:
    """그 판은 무너진 뒤에도 다음 블록을 밀었고, 앞서 밀어 낸 8층을 빼러 갔을 것이다. 도구를 돌려주고 탑부터 본다."""
    play = Turn({(12, 0): OUT, (9, 0): [("gone", 27.0)], (7, 0): OUT})
    watch(play, stands)
    assert play.tool_turn(tries=5, need=3)
    assert play.log == ["받음 1", "밀기 12", "밀기 9", "돌려줌", "탑이 섰나 봄"]
    assert not play.clean and (9, 0) in play.carried
    # 서 있는 것을 보지 못했으면 (아무 데서도 못 봤어도) 무너졌는지 묻는다
    assert play.lost is (stands is not True)


def test_a_tap_that_lost_the_top_ends_the_tool_turn_too() -> None:
    play = Tapping({(12, 0): OUT, (11, 0): OUT}, {(12, 0): "gone", (11, 0): 0.7})
    watch(play, False)
    assert play.tool_turn(tries=5)
    assert play.log == ["받음 2", "톡 12", "돌려줌", "탑이 섰나 봄"] and play.lost


@pytest.mark.parametrize("answer", ["", "again"])
def test_the_run_asks_and_ends_when_the_top_is_gone(answer: str) -> None:
    """곁의 답이 없으면 판을 마친다. 다시 보라고 하면 다 둘러보고 이어 간다."""
    play = Turn({(12, 0): [("gone", 20.0)], (9, 0): OUT})
    watch(play, False)
    said: list[str] = []
    play.tool.desk = Desk(script=[answer] if answer else [], say=said.append)
    play.new_turn = lambda: None  # type: ignore[method-assign]
    play.cool = lambda: None  # type: ignore[method-assign]
    play.look = lambda: play.log.append("둘러봄")  # type: ignore[method-assign]
    play.ready = lambda: []  # type: ignore[method-assign]
    play.run = lambda steps: None if getattr(steps, "__name__", "") == "start" else run_all(steps)
    play.play(tries=2, blocks=2)
    assert any("무너졌나" in text for text in said)
    first = ["둘러봄", "받음 1", "밀기 12", "돌려줌", "탑이 섰나 봄"]
    then = ["둘러봄", "받음 3", "밀기 9", "돌려줌", "빼기 9", "둘러봄"]
    assert play.log == (first + then if answer else first)


def test_a_tower_that_could_not_be_looked_at_after_it_was_doubted_is_not_called_standing() -> None:
    world = Table()
    g = facing(world)
    assert run(g.standing(unseen=False), world.answer) is True and places(world) == ["03"]

    def shut(q: Any) -> Any:
        raise Blocked(q, "벽")

    assert run(g.standing(unseen=False), shut) is False and g.lost
    assert isinstance(g, tl.QuickGame)


class FakeGame:
    """규칙 엔진에 알릴 것만 받는 판."""

    turn = Space(touched=[(9, 0)])


@pytest.mark.parametrize("silent", [1, 2, 3])
def test_exposure_is_asked_again_when_the_camera_does_not_answer(
    silent: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from horibot_bus.camera import Camera, CameraError

    asked: list[float] = []

    class Silent(Camera):
        def __init__(self) -> None:
            pass

        def control(self, *, exposure: Any = None, **_: Any) -> Any:
            asked.append(exposure.exposure_us)
            if len(asked) <= silent:
                raise CameraError.__new__(CameraError)

    waits: list[float] = []
    monkeypatch.setattr(ts.time, "sleep", waits.append)
    sight = ts.RealSight(Silent(), None)
    if silent < ts.ASK_TIMES:
        sight.exposure(5000.0)
        assert asked == [5000.0] * (silent + 1) and len(waits) == silent
    else:
        with pytest.raises(CameraError):
            sight.exposure(5000.0)
        assert len(asked) == ts.ASK_TIMES
