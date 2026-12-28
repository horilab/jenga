"""오므리며 돌아간 블록을 되돌리고 당기기와, 배운 손짓으로 당기기의 시험 (갈래 007, 2026-12-28).

12-27 실물 판에서 손가락이 블록을 제 각도로 돌려 (나온 끝이 1.2° 숙었다) 위층이 딸려 왔다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-pull/rnd/007-tools/test_tower_pull.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_grip as tg  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from test_tower_grip import Bench, P  # pyright: ignore[reportMissingImports]

from horilab_msgs import run
from horilab_robot import GuardedLine
from jenga_skills import slot_name

WAYS = [((9, 0), 1, 1), ((10, 0), 1, -1), ((8, 0), -1, -1)]
"""손을 위아래로 뒤집어 무는 것과 양쪽으로 빼는 것"""


class Rolling(Bench):
    """손가락이 오므려지며 문 블록의 나온 끝을 rolls [°]만큼 드는 가짜 탑 (음수면 숙인다). 숙은 채 당기면 위층이 따라온다."""

    def __init__(self, *way: Any, rolls: float, **more: Any) -> None:
        super().__init__(*way, **more)
        self.rolls = rolls
        close = self.world.grasp

        def grasp(tcp: np.ndarray, action: Any, width: float) -> float | None:
            before = self.world.held
            got = close(tcp, action, width)
            if action == "close":
                self.closed_at = tcp.copy()
            if before is None and self.world.held is not None:
                turn = np.eye(4)
                angle = math.radians(rolls) * -self.lifts(tcp)
                turn[:3, :3] = tg.about_z(angle)
                block = self.world._tool_block
                assert block is not None
                self.world._tool_block = turn @ block
            return got

        self.world.grasp = grasp
        self.closed_at = np.eye(4)
        """오므린 자리의 손"""

    def lifts(self, tcp: np.ndarray) -> float:
        """손을 도구 z 둘레로 +로 돌리면 블록의 나온 끝이 드는가(-1) 숙는가(+1)의 거꾸로: 도구 x가 위인가 × 도구 y가 나온 쪽인가."""
        out = self.geom.axis(self.key[0]) * self.sign
        return math.copysign(1.0, float(tcp[2, 0])) * math.copysign(1.0, float(tcp[:3, 1] @ out))

    def tilts(self) -> list[float]:
        """당기는 걸음마다 블록이 기운 각 [°]."""
        block = self.world._tool_block
        assert block is not None
        out, tilts = self.geom.axis(self.key[0]) * self.sign, []
        for q in self.robot.log:
            if isinstance(q, GuardedLine):
                axis = (q.to.to_matrix() @ block)[:3, 0]
                up = float(axis[2]) * math.copysign(1.0, float(axis @ out))
                tilts.append(math.degrees(math.asin(up)))
        return tilts


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("rolls", (-1.2, 1.2))
def test_the_hand_turns_back_the_block_it_turned(way, rolls) -> None:
    """오므린 뒤 옆면을 다시 읽어, 블록이 돈 만큼 손을 되돌린 다음 당긴다."""
    b = Rolling(*way, rolls=rolls)
    assert b.pull() == "held"
    assert all(abs(t) < 0.45 for t in b.tilts()[1:]), (b.tilts(), b.said)
    grip = next(r for r in b.rows if r["what"] == "grip")
    assert grip["tilt"] == pytest.approx(rolls, abs=0.4)
    turn = next(r for r in b.rows if r["what"] == "square")
    assert turn["rolled"] == pytest.approx(-rolls, abs=0.4)
    assert abs(turn["tilt"]) < 0.4


def test_a_block_that_hardly_turned_is_pulled_as_it_is() -> None:
    b = Rolling(*WAYS[0], rolls=0.0)
    assert b.pull() == "held"
    assert not [r for r in b.rows if r["what"] == "square"]


def test_a_turn_that_was_not_read_is_left_alone(monkeypatch) -> None:
    """옆면이 좁게 보여 높이만 읽었으면 기울기는 믿는 값이지 잰 값이 아니다: 그것으로 손을 돌리지 않는다."""
    read = tg.Frame.side

    def level(self: tg.Frame, block, others, half, opened) -> tg.Side | None:
        s = read(self, block, others, half, opened)
        return None if s is None else tg.replace(s, level_only=True, roll_deg=s.roll_deg + 2.0)

    monkeypatch.setattr(tg.Frame, "side", level)
    b = Rolling(*WAYS[0], rolls=-1.2)
    assert b.pull() == "held"
    assert not [r for r in b.rows if r["what"] == "square"]
    assert next(r for r in b.rows if r["what"] == "grip")["tilt"] is None


def test_what_every_face_did_is_in_the_numbers() -> None:
    """배운 당기기가 보는 것은 면마다 따라온 양이다. 위층 전체의 가운데 값만 남기면 그 걸음을 다시 배울 수 없다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    assert b.pull() == "held"
    steps = [r for r in b.rows if r["what"] == "step" and r["run"] is not None]
    assert {"+1 out", "-1 out"} <= set(steps[0]["faces"])
    assert set().union(*(r["faces"] for r in steps)) <= set(tg.FACES)
    assert all(abs(v) < 2.0 for v in steps[0]["faces"].values())  # 톱니의 놀음만큼만
    assert all(isinstance(r["tilt"], float) for r in steps)


# ---- 배운 손짓으로 당기기 ----


@dataclass
class Order:
    let_go: bool = False
    back: bool = False
    roll: float = 0.0
    lift: float = 0.0
    run: float = 0.0
    climb: float = 0.0
    shake: float = 0.0
    hand_back: bool = False
    more: tuple[tuple[str, Any], ...] = ()


@dataclass
class Script:
    """적힌 차례대로 시키는 것 (갈래 008 `real_pull.Puller`의 자리)."""

    orders: list[tuple[str, Order]]
    total: float = 99.0
    seen: list[tuple[dict[str, float] | None, float, float]] = field(default_factory=list)
    began: tuple[Any, ...] = ()

    def saw(self, faces: dict[str, float] | None, rise: float, tilt: float) -> None:
        self.seen.append((faces, rise, tilt))

    def next(self) -> tuple[str, Order]:
        return self.orders.pop(0)


def pull_by(b: Bench, script: Script) -> str:
    layer, index = b.key
    T = b.believed[b.key]
    out = float((T[:3, 3] - b.geom.slot_center(layer, index)) @ b.geom.axis(layer))
    inside = 75.0 - out * b.sign * 1e3
    others = {k: B for k, B in b.believed.items() if k != b.key}
    beside = [slot_name(*k) for k in others if abs(k[0] - layer) <= 1]

    def start(*began: Any) -> Any:
        script.began = began
        return script

    steps = tg.pull_out(
        tg_params(75.0 - inside), b.geom, b.key, b.sign, b.eta, T, slot_name(layer, index),
        beside, others, inside, b, start,
    )  # fmt: skip
    done = run(steps, b.robot.answer)
    b.relation = done.held
    return done.outcome


def tg_params(out_mm: float) -> Any:
    import tower_place as tp  # pyright: ignore[reportMissingImports]

    return tp.pull_at(P, out_mm)


@pytest.mark.parametrize("way", WAYS)
def test_orders_move_the_hand_as_the_twin_does(way) -> None:
    """시킨 대로 간다: 돌리면 나온 끝이 들리고, 높이면 오르고, 당기면 나오고, 도로 넣으면 처음 문 자리로 돌아간다."""
    b = Rolling(*way, rolls=-1.0)
    script = Script(
        [
            ("각 되돌리기", Order(roll=1.0)),
            ("높이며", Order(lift=0.5, run=3.0)),
            ("끝을 들며", Order(roll=0.5, run=4.0, climb=0.5)),
            ("도로 넣고 낮추기", Order(back=True, lift=-1.0)),
            ("곧게", Order(run=3.0)),
            ("놓기", Order(let_go=True)),
        ]
    )
    assert pull_by(b, script) == "stuck"
    assert b.world.held is None and not b.robot.holding
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    out, start = b.geom.axis(b.key[0]) * b.sign, b.closed_at
    far = [float((T[:3, 3] - start[:3, 3]) @ out) * 1e3 for T in goes]
    high = [float(T[2, 3] - start[2, 3]) * 1e3 for T in goes]
    s = b.lifts(start)
    rolled = [math.degrees(math.asin(float((start[:3, :3].T @ T[:3, :3])[0, 1]) * s)) for T in goes]
    assert far == pytest.approx([0, 0, 3, 3, 7, 0, 0, 3], abs=0.05)
    assert high == pytest.approx([0, 0.5, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0], abs=0.05)
    assert rolled == pytest.approx([1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5], abs=0.02)
    # 물고 난 뒤와 시킨 움직임마다 한 번씩 본다: 당기지 않았으면 면을 넣지 않는다
    faces = [f for f, _, _ in script.seen]
    assert [f is None for f in faces] == [True, True, False, False, True, False]
    tilts = [t for _, _, t in script.seen]
    assert tilts == pytest.approx([-1.0, 0.0, 0.0, 0.5, 0.5, 0.5], abs=0.45)


def test_what_the_puller_is_told_at_the_start() -> None:
    b = Rolling(*WAYS[0], rolls=0.0)
    script = Script([("놓기", Order(let_go=True))])
    pull_by(b, script)
    key, place, bitten = script.began
    assert (key, place) == ((9, 0), 0.0) and bitten == pytest.approx(34.0, abs=0.1)


def test_after_the_last_order_the_block_is_carried_clear() -> None:
    """배운 손짓은 블록이 탑에서 다 빠질 때까지다. 그 뒤는 셈한 끝까지 곧게 가서, 든 블록이 탑에서 떨어져 있게 한다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    script = Script([("곧게", Order(run=5.0)), ("끝까지 한 번에", Order(run=32.0))], total=37.0)
    assert pull_by(b, script) == "held"
    assert not script.orders and not b.truth.falls
    last = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)][-1]
    out = b.geom.axis(9) * b.sign
    assert float((last[:3, 3] - b.closed_at[:3, 3]) @ out) * 1e3 == pytest.approx(51.0, abs=0.1)
    kinds = [(r["what"], r.get("act")) for r in b.rows]
    assert ("step", "곧게") in kinds and ("step", "끝까지 한 번에") in kinds


def test_a_shake_goes_aside_and_comes_back() -> None:
    b = Rolling(*WAYS[0], rolls=0.0)
    script = Script([("흔들며", Order(run=3.0, shake=2.0)), ("놓기", Order(let_go=True))])
    pull_by(b, script)
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    across = np.cross(tg.UP, b.geom.axis(9) * b.sign)
    aside = [float((T[:3, 3] - b.closed_at[:3, 3]) @ across) * 1e3 for T in goes]
    assert sorted(aside) == pytest.approx([-2.0, 0.0, 2.0], abs=0.05) and aside[-1] == 0.0


def test_a_lost_block_ends_the_learned_pull(monkeypatch) -> None:
    b = Rolling(*WAYS[0], rolls=0.0)
    answer = b.robot.answer
    count = 0

    def trip(q: Any) -> Any:
        nonlocal count
        got: Any = answer(q)
        if isinstance(q, GuardedLine):
            count += 1
            if count == 2:
                return got.model_copy(update={"tripped": True})
        return got

    monkeypatch.setattr(b.robot, "answer", trip)
    script = Script([("곧게", Order(run=3.0)) for _ in range(5)])
    assert pull_by(b, script) == "stuck"
    end = b.rows[-1]
    assert end["what"] == "end" and end["end"] == "stuck" and end["act"] == "곧게"
    assert end["to"] == pytest.approx(6.0)


# ---- 빼기 전에 해 보기 (갈래 008 `pull_practice`) ----


def tried(n: int, part: str) -> tuple[tuple[str, Any], ...]:
    return (("mode", "practice"), ("trial", n), ("part", part), ("tag", f"연습{n:02d}-{part}"))


def test_after_a_practice_the_rule_pulls_the_block_out() -> None:
    """조금 당겼다 도로 넣기를 몇 번 해 본 뒤 넘기면, 손이 그 높이에 있는 채 규칙이 처음부터 당겨 뺀다. 해 보느라 넣은 것은 다시 하기로 세지 않는다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    script = Script(
        [
            ("연습 1 나감", Order(run=3.0, more=tried(1, "out"))),
            ("연습 1 돌아옴", Order(run=-3.0, more=tried(1, "back"))),
            ("연습 2 맞춤", Order(lift=-0.5, more=tried(2, "set"))),
            ("연습 2 나감", Order(run=3.0, climb=0.5, more=tried(2, "out"))),
            ("연습 2 돌아옴", Order(run=-3.0, climb=-0.5, more=tried(2, "back"))),
            ("연습 끝", Order(hand_back=True, more=(("mode", "practice"), ("part", "handed")))),
        ]
    )
    assert pull_by(b, script) == "held"
    assert not script.orders and not b.truth.falls
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    out, start = b.geom.axis(b.key[0]) * b.sign, b.closed_at
    far = [float((T[:3, 3] - start[:3, 3]) @ out) * 1e3 for T in goes]
    high = [float(T[2, 3] - start[2, 3]) * 1e3 for T in goes]
    assert far[:5] == pytest.approx([3, 0, 0, 3, 0], abs=0.05)
    assert high[:5] == pytest.approx([0, 0, -0.5, 0.0, -0.5], abs=0.05)
    # 넘겨받은 규칙은 손이 있던 높이에서 처음 걸음부터 간다
    assert far[5] == pytest.approx(3.0, abs=0.05) and high[5] == pytest.approx(-0.5, abs=0.05)
    assert far[-1] > 30.0
    # 나간 길과 돌아온 길은 면을 넣고, 제자리에서 맞춘 것은 넣지 않는다
    faces = [f for f, _, _ in script.seen]
    assert [f is None for f in faces] == [True, False, False, True, False, False]
    whats = [(r["what"], r.get("part")) for r in b.rows]
    at = whats.index(("handed", "handed"))
    assert whats[1:at] == [
        ("step", "out"),
        ("step", "back"),
        ("square", "set"),
        ("step", "out"),
        ("step", "back"),
    ]
    practice = b.rows[1:at]
    assert [r["at"] for r in practice] == pytest.approx([3, 0, 0, 3, 0], abs=0.05)
    assert [r["run"] for r in practice if r["what"] == "step"] == pytest.approx(
        [3, -3, 3, -3], abs=0.1
    )
    assert all(r["tries"] == 0 for r in b.rows)  # 도로 넣은 횟수로 세지 않았다
    after = b.rows[at + 1 :]
    assert all("mode" not in r for r in after) and after[-1]["end"] == "held"
    assert not [r for r in after if r["what"] == "square"]  # 넘겨받고 각을 되돌리지 않는다


def test_the_frames_of_a_practice_carry_its_name() -> None:
    """같은 자리에 여러 번 서므로 자리만으로는 장을 못 가른다: 고르는 쪽이 준 이름이 꼬리표가 된다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    tags: list[str] = []
    frame = b.frame

    def seen(tag: str, us: float | None = None, rest: bool = False) -> Any:
        tags.append(tag)
        return frame(tag, us, rest)

    b.frame = seen  # type: ignore[method-assign]
    script = Script(
        [
            ("연습 1 나감", Order(run=3.0, more=tried(1, "out"))),
            ("연습 1 돌아옴", Order(run=-3.0, more=tried(1, "back"))),
            ("놓기", Order(let_go=True)),
        ]
    )
    pull_by(b, script)
    assert "09+0-연습01-out" in tags and "09+0-연습01-back" in tags


def test_handing_back_with_the_block_still_out_goes_on_from_there() -> None:
    """넘겨받은 규칙은 블록이 있는 그 자리에서 이어 당긴다: 도로 넣다 걸려 다 못 넣은 채 넘겨도 억지로 밀어 넣지 않는다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    script = Script([("나감", Order(run=3.0)), ("끝", Order(hand_back=True))])
    assert pull_by(b, script) == "held"
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    out = b.geom.axis(b.key[0]) * b.sign
    far = [float((T[:3, 3] - b.closed_at[:3, 3]) @ out) * 1e3 for T in goes]
    assert far[:2] == pytest.approx([3, 7], abs=0.05)
    handed = next(r for r in b.rows if r["what"] == "handed")
    assert handed["at"] == pytest.approx(3.0, abs=0.05)


@dataclass
class Holding(Script):
    """지킴이에 서도 블록을 쥐고 있겠다고 하는 것 (갈래 008 `pull_practice.Practice`)."""

    hold: bool = True
    held: list[float] = field(default_factory=list)

    def held_up(self, reached: float) -> bool:
        self.held.append(reached)
        return self.hold


def halt(b: Bench, monkeypatch: Any, nth: int, short_mm: float) -> None:
    """nth번째 지킴이 직선이 끝에서 short_mm 못 미쳐 지킴이에 선다."""
    answer = b.robot.answer
    out = b.geom.axis(b.key[0]) * b.sign
    count = 0

    def trip(q: Any) -> Any:
        nonlocal count
        if not isinstance(q, GuardedLine):
            return answer(q)
        count += 1
        if count != nth:
            return answer(q)
        T = q.to.to_matrix()
        T[:3, 3] -= out * short_mm * 1e-3
        got: Any = answer(q.model_copy(update={"to": type(q.to).from_matrix(T)}))
        return got.model_copy(update={"tripped": True})

    monkeypatch.setattr(b.robot, "answer", trip)


def test_a_puller_that_holds_on_is_asked_what_next_after_a_trip(monkeypatch) -> None:
    """지킴이에 섰을 때 고르는 쪽이 쥐고 있겠다고 하면(`held_up`) 블록을 놓지 않는다: 손이 선 자리를 알려 주고, 그 움직임이 바꾸려던 손의 높이는
    없던 것으로 하고, 다음 움직임을 묻는다. 걸림은 판을 끝낼 일이 아니라 고르는 쪽이 받아야 할 일이다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    halt(b, monkeypatch, nth=1, short_mm=1.2)
    script = Holding(
        [
            ("연습 1 나감", Order(run=3.0, climb=0.5, more=tried(1, "out"))),
            ("연습 1 되돌림", Order(back=True, more=tried(1, "undo"))),
            ("연습 끝", Order(hand_back=True, more=(("mode", "practice"), ("part", "handed")))),
        ]
    )
    assert pull_by(b, script) == "held"
    assert script.held == pytest.approx([1.8], abs=0.05) and not script.orders
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    out, start = b.geom.axis(b.key[0]) * b.sign, b.closed_at
    far = [float((T[:3, 3] - start[:3, 3]) @ out) * 1e3 for T in goes]
    high = [float(T[2, 3] - start[2, 3]) * 1e3 for T in goes]
    # 선 뒤에는 처음 문 자리로, 오르기 전의 높이로 돌아오고, 규칙이 거기서 당긴다
    assert far[:3] == pytest.approx([1.8, 0, 3], abs=0.05)
    assert high[1:3] == pytest.approx([0, 0], abs=0.05)
    whats = [(r["what"], r.get("part")) for r in b.rows]
    assert whats[1:4] == [("tripped", "out"), ("back", "undo"), ("handed", "handed")]
    tripped = b.rows[1]
    assert tripped["to"] == pytest.approx(3.0) and tripped["reached"] == pytest.approx(
        1.8, abs=0.05
    )
    assert tripped["at"] == pytest.approx(1.8, abs=0.05) and tripped["mode"] == "practice"
    assert b.rows[2]["low"] == pytest.approx(0.0) and b.rows[2]["at"] == 0.0
    assert [r["end"] for r in b.rows if r["what"] == "end"] == ["held"]
    assert all(r["tries"] == 0 for r in b.rows[3:])  # 되돌린 것도 규칙의 다시 하기로 세지 않는다


def test_a_trip_while_setting_the_hand_is_taken_back_too(monkeypatch) -> None:
    """손을 높이거나 돌리다 섰으면 그 높이와 각도 없던 것이 된다."""
    b = Rolling(*WAYS[0], rolls=0.0)
    halt(b, monkeypatch, nth=2, short_mm=0.0)
    script = Holding(
        [
            ("연습 2 맞춤", Order(roll=0.5, lift=1.0, more=tried(2, "set"))),
            ("연습 2 되돌림", Order(back=True, more=tried(2, "undo"))),
            ("연습 끝", Order(hand_back=True)),
        ]
    )
    assert pull_by(b, script) == "held"
    assert script.held == pytest.approx([0.0], abs=0.05)
    handed = next(r for r in b.rows if r["what"] == "handed")
    assert handed["low"] == pytest.approx(0.0) and handed["rolled_all"] == pytest.approx(0.0)
    goes = [q.to.to_matrix() for q in b.robot.log if isinstance(q, GuardedLine)]
    high = [float(T[2, 3] - b.closed_at[2, 3]) * 1e3 for T in goes]
    assert high[:3] == pytest.approx([0.0, 1.0, 0.0], abs=0.05)  # 돌리고, 높이다 서고, 되돌아온다


def test_a_puller_may_still_let_the_block_go_after_a_trip(monkeypatch) -> None:
    b = Rolling(*WAYS[0], rolls=0.0)
    halt(b, monkeypatch, nth=1, short_mm=1.2)
    script = Holding([("연습 1 나감", Order(run=3.0, more=tried(1, "out")))], hold=False)
    assert pull_by(b, script) == "stuck"
    assert script.held == pytest.approx([1.8], abs=0.05)
    end = b.rows[-1]
    assert (end["what"], end["end"], end["part"]) == ("end", "stuck", "out")
    assert b.world.held is None and not b.robot.holding
