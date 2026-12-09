"""판 (0003의 2, 0004): 판 시작부터 끝까지 로봇 차례와 사람 차례를 번갈아 둔다.

- 판 시작: 처음 쌓기가 대기 자세에서 잠금을 건 뒤, 화면에서 규칙 묶음과 먼저 두는 쪽을 골라 "판 시작"을 누른다. 로봇이
  먼저면 같은 누름이 잠금을 풀고, 사람이 먼저면 잠금을 둔 채 사람 차례다.
- 차례의 경계는 잠금을 건 때(로봇 → 사람)와 푼 때(사람 → 로봇)이고, 로봇 포트가 그 버스 시각을 준다. "무너졌다" 알림은
  알린 시각에 차례였던 쪽이 진다 (0004의 5). 흐름은 알림을 차례의 처음, 솜씨 사이, 넘기기 앞에서 묻는다.
- 로봇 차례: 무너짐 알림 → 열 거르기 → 다시 보기 (사람 차례 뒤면 두 상태의 차이로 사람이 둔 수를 보고, 옮긴 것이 없거나
  애매하면 화면에 묻고, 떨어진 블록이 보이면 화면에 확인받는다) → 시도마다 1층 정책이 고른 블록을 민다 (2층 정책이
  빠르기와 더듬기, 계속·그만을 낸다) → 빼기 → 탑 위에 놓기 → 놓은 뒤 확인 보기 → 대기 자세에서 잠금을 걸어 넘긴다.
- 사람 차례: 잠금이 풀리기를 기다린다. 풀리면 다시 보기 전까지 탑 묶음을 덩어리로 덮는다.
- 규칙과 판정은 규칙 엔진에 묻는다 (0004의 6). 꼭 빼야 하는 블록이 지킴이에 서면 정책이 낸 대로 더 천천히 다시 밀되,
  안전 상한(지킴이 기준의 상한, 다시 미는 횟수의 상한)을 넘으면 끝내 못 뺀 것이다 (0003의 2). 손가락은 처음 탑 면에서
  미는 깊이까지만 들어간다: 앞서 밀린 블록은 그만큼 덜 민다.
- 멈춤: 사람이 할 일을 마친 뒤 조종권을 다시 받아 나가는 직선으로 나오고, 다시 본 뒤 이어 간다. 도중이던 솜씨는 이어 하지
  않는다. 시도 수는 이어서 세고, 꼭 빼야 하는 블록이었으면 그 블록을 다시 민다. 다 민 블록은 빼러 가고, 든 블록은 놓으러
  간다. 로봇 차례 안의 다시 보기에서 떨어진 블록이 보이면 화면에 확인받는다.
- 판이 끝나면 블록을 든 채면 사람에게 건넨 뒤(옆에서 문 블록은 책상에 내려놓지 못한다: 아래 손가락이 블록 밑에 있다),
  대기 자세에서 잠금을 걸고 사람이 치운 뒤 풀기를 기다린다. 한 번 띄운 묶음이 판 하나다 (0003의 6).
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Detach,
    Done,
    Grip,
    Gripped,
    GuardedLine,
    HeatGate,
    Line,
    Lock,
    Locked,
    Moved,
    Named,
    ReadState,
    Resume,
    RobotState,
    StopCause,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    heat_gate,
)
from jenga_msgs import (
    Block,
    CheckCollapse,
    Collapse,
    ConfirmFallen,
    ConfirmMove,
    FallenConfirmed,
    GameResult,
    GameStart,
    LossReason,
    MoveConfirmed,
    MoveSeen,
    Probe,
    SelectAnswer,
    SelectRequest,
    Side,
    SkillAnswer,
    SkillRequest,
    Slot,
    StartGame,
    TowerState,
)
from jenga_skills import (
    TOWER,
    WAIT,
    Pusher,
    Reach,
    game_scene,
    go_wait,
    look,
    look_end,
    place_top,
    pull_out,
    relook,
    slot_name,
    stale_tower,
)
from jenga_tower import (
    JengaParams,
    RuleEngine,
    RuleSet,
    TopSpot,
    TowerGeometry,
    Turn,
    compare,
    height_layers,
    moved,
    slot_fit,
    top_spots,
    tower_state,
)

MM = 1e-3

HUMAN_TURN = "사람 차례입니다. 블록 하나를 빼서 탑 위에 놓은 뒤 '내 차례 끝'을 눌러 주세요"
TAKE_BLOCK = (
    "판이 끝났습니다. 로봇이 든 블록을 손으로 받쳐 쥔 뒤 잠금을 풀어 주세요. 풀면 손가락을 엽니다"
)
GAME_OVER = "판이 끝났습니다 ({winner} 이김). 블록을 치운 뒤 잠금을 풀어 주세요"
WINNER = {"human": "로봇", "robot": "사람"}
"""진 쪽 → 이긴 쪽의 이름"""


def other(side: Side) -> Side:
    return "robot" if side == "human" else "human"


@dataclass
class RobotMove:
    """로봇 차례 하나."""

    touched: list[tuple[int, int]] = field(default_factory=list)
    """건드린 블록의 자리 (차례대로)"""
    extracted: tuple[int, int] | None = None
    placed: tuple[int, int, int] | None = None
    """놓은 자리 (층, 자리, sign)"""


@dataclass
class GameReport:
    """판에서 한 일."""

    rules: str = ""
    first: Side | None = None
    start_ms: int | None = None
    result: GameResult | None = None
    robot_turns: list[RobotMove] = field(default_factory=list)
    human_moves: list[MoveSeen] = field(default_factory=list)
    """사람 차례마다 차이로 본 수"""
    probes: list[Probe] = field(default_factory=list)
    mistakes: int = 0
    """실수로 누른 "내 차례 끝" (옮긴 블록이 없었다)"""
    locks: list[str] = field(default_factory=list)
    stops: list[StopCause] = field(default_factory=list)
    rests: int = 0


class _Game:
    def __init__(self, params: JengaParams, rules: dict[str, RuleSet], reach: Reach) -> None:
        if not rules:
            raise ValueError("고를 수 있는 규칙 묶음이 없다")
        self.p = params
        self.geom = TowerGeometry(params)
        self.rulesets = rules
        self.reach = reach
        self.gate = HeatGate(
            delta_c=params.heat.turn_delta_c,
            cool_margin_c=params.heat.cool_margin_c,
            check_s=params.heat.check_s,
        )
        self.report = GameReport()
        self.state: TowerState = self.geom.built_state()
        """믿는 탑 상태: 로봇이 마지막으로 보고 고친 것"""
        self.boundaries: list[tuple[int, Side]] = []
        """차례가 시작된 버스 시각과 그 쪽"""
        self.t_ms = 0
        """마지막으로 안 버스 시각"""
        self.engine = RuleEngine(next(iter(rules.values())))
        self.human_moved = False
        """사람 차례가 끝나 아직 다시 보지 않았다"""
        # 로봇 차례의 상태: 멈춤에서 이어 갈 때 쓴다
        self.turn = Turn("robot")
        self.move = RobotMove()
        self.must: tuple[int, int, int] | None = None
        """꼭 빼야 하는데 아직 다 밀지 못한 블록 (층, 자리, sign)"""
        self.pending: tuple[int, int, int] | None = None
        """다 밀어 빼러 갈 블록"""
        self.hand: str | None = None
        """든 블록의 장면 이름"""
        self.eta = 1
        self.retries = 0
        self.stale = False
        """멈춘 뒤라 다시 봐야 한다"""

    # ---- 판 ----

    def run(self) -> Steps[GameReport]:
        start = yield from ask(StartGame(rules=sorted(self.rulesets)), GameStart)
        if start.rules not in self.rulesets:
            raise ValueError(f"고를 수 없는 규칙 묶음이다: {start.rules}")
        rules = self.rulesets[start.rules]
        self.engine = RuleEngine(rules)
        self.report.rules, self.report.first = rules.label, start.first
        self.report.start_ms = start.t_ms
        self.boundary(start.t_ms, start.first)
        self.state = self.state.model_copy(update={"t_ms": start.t_ms})
        side = start.first
        if side == "robot":
            unlocked = yield from ask(WaitUnlock(), Unlocked)
            self.t_ms = max(self.t_ms, unlocked.t_ms)
        while self.report.result is None:
            if side == "human":
                yield from self.human_turn()
            else:
                yield from self.robot_turn()
            side = other(side)
        yield from self.finish()
        return self.report

    def human_turn(self) -> Steps[None]:
        """사람 차례: 잠금이 풀리기를 기다린다. 다음 로봇 차례가 다시 본 탑과 견주어 사람이 둔 수를 본다."""
        unlocked = yield from ask(WaitUnlock(), Unlocked)
        self.boundary(unlocked.t_ms, "robot")
        self.human_moved = True
        height = height_layers(self.geom, self.p, self.state)
        yield from ask(stale_tower(self.geom, self.p, height), Done)

    def boundary(self, t_ms: int, side: Side) -> None:
        self.boundaries.append((t_ms, side))
        self.t_ms = max(self.t_ms, t_ms)

    def side_at(self, t_ms: int) -> Side | None:
        """그 시각에 차례였던 쪽. 판 시작 전이면 None이다."""
        out: Side | None = None
        for t, side in self.boundaries:
            if t <= t_ms:
                out = side
        return out

    def lose(self, loser: Side, reason: LossReason, t_ms: int | None = None) -> None:
        if self.report.result is None:
            t = self.t_ms if t_ms is None else t_ms
            self.report.result = GameResult(loser=loser, reason=reason, t_ms=t)

    def collapsed(self) -> Steps[bool]:
        """판 시작 뒤 "무너졌다" 알림이 있었으면 그때 차례인 쪽이 지고 참이다."""
        c = yield from ask(CheckCollapse(), Collapse)
        if c.t_ms is None:
            return False
        loser = self.side_at(c.t_ms)
        if loser is None:
            return False
        self.lose(loser, "collapse", c.t_ms)
        return True

    def fallen(self, diff: MoveSeen) -> Steps[bool]:
        """다시 본 탑에서 떨어진 블록이 보이면 화면에 확인받는다. 무너졌으면 그때 차례인 쪽이 지고 참이다."""
        if diff.verdict != "fallen":
            return False
        answer = yield from ask(
            ConfirmFallen(blocks=[*diff.fallen, *diff.vanished]), FallenConfirmed
        )
        if answer.during is None:
            return False
        self.lose(answer.during, "collapse")
        return True

    def finish(self) -> Steps[None]:
        """판의 끝: 든 블록은 사람에게 건네고, 대기 자세에서 잠금을 걸어 사람이 치우기를 기다린다."""
        result = self.report.result
        assert result is not None
        while True:
            try:
                if self.hand is not None:
                    yield from go_wait()
                    yield from self.lock(TAKE_BLOCK)
                    yield from ask(WaitUnlock(), Unlocked)
                    yield from ask(
                        Grip(action="release", width_mm=self.p.extract.open / MM), Gripped
                    )
                    yield from ask(Detach(name=self.hand, group=TOWER), Done)
                    self.hand = None
                yield from go_wait()
                yield from self.lock(GAME_OVER.format(winner=WINNER[result.loser]))
                yield from ask(WaitUnlock(), Unlocked)
                return
            except Stopped as stopped:
                yield from self.recover(stopped)

    def lock(self, reason: str) -> Steps[int]:
        locked = yield from ask(Lock(reason=reason), Locked)
        self.report.locks.append(reason)
        self.t_ms = max(self.t_ms, locked.t_ms)
        return locked.t_ms

    # ---- 로봇 차례 ----

    def robot_turn(self) -> Steps[None]:
        """로봇 차례: 넘기거나(잠금) 판이 끝나면 돌아간다. 사람이 실수로 넘겼으면 잠금을 다시 걸고 돌아간다."""
        self.turn = Turn("robot")
        self.move = RobotMove()
        self.report.robot_turns.append(self.move)
        self.must = self.pending = self.hand = None
        self.retries = 0
        self.stale = False
        opened = False
        while self.report.result is None:
            try:
                if not opened:
                    opened = True
                    if not (yield from self.open_turn()):
                        return
                if (yield from self.step()):
                    return
            except Stopped as stopped:
                yield from self.recover(stopped)

    def open_turn(self) -> Steps[bool]:
        """차례를 연다: 무너짐 알림, 열 거르기, 다시 보기, 사람이 둔 수. 이어 두면 참이다."""
        if (yield from self.collapsed()):
            return False
        if (yield from heat_gate(self.gate, Named(name=WAIT))):
            self.report.rests += 1
        seen = yield from self.look_around()
        if self.human_moved:
            diff = compare(self.state, seen, self.p)
            if (yield from self.fallen(diff)):
                return False
            if diff.verdict in ("none", "unclear"):
                answer = yield from ask(ConfirmMove(seen=diff), MoveConfirmed)
                if not answer.moved:
                    self.report.mistakes += 1
                    yield from go_wait()
                    yield from self.hand_over()
                    return False
            self.report.human_moves.append(diff)
            self.human_moved = False
        yield from self.accept(seen)
        return True

    def step(self) -> Steps[bool]:
        """로봇 차례의 다음 일 하나. 넘겼거나 판이 끝났으면 참이다. 일마다 앞에서 무너짐 알림을 묻는다."""
        if (yield from self.collapsed()):
            return True
        if self.stale:
            self.stale = False
            seen = yield from self.look_around()
            if (yield from self.fallen(compare(self.state, seen, self.p))):
                return True
            yield from self.accept(seen)
        if self.hand is not None:
            return (yield from self.place())
        if self.turn.extracted is not None:
            return (yield from self.end_turn())
        if self.pending is not None:
            yield from self.extract()
            return self.report.result is not None
        if self.must is not None:
            layer, index, sign = self.must
            yield from self.attempt(layer, index, sign, new=False)
            return self.report.result is not None
        reachable = self.reach.removable()
        candidates = self.engine.candidates(self.turn, self.state, reachable)
        if not candidates:
            loss = self.engine.stuck_without_candidates(self.turn, self.state, reachable)
            self.lose("robot", "no_candidate" if loss is None else loss.reason)
            return True
        answer = yield from ask(
            SelectRequest(
                rules=self.engine.rules.label,
                tower=self.state,
                candidates=[_slot(k) for k in candidates],
                attempts_left=self.engine.attempts_left(self.turn),
                probes=list(self.report.probes),
            ),
            SelectAnswer,
        )
        ranked = [s.slot.key() for s in answer.ranked if s.slot.key() in candidates]
        layer, index = (ranked or candidates)[0]
        sign = self.reach.ways(layer, index)[0][0]
        yield from self.attempt(layer, index, sign, new=True)
        return self.report.result is not None

    def attempt(self, layer: int, index: int, sign: int, *, new: bool) -> Steps[None]:
        """블록 하나를 민다. new면 끝면에 닿을 때 한 시도로 센다. 다 밀면 빼러 갈 블록으로 둔다."""
        if (yield from heat_gate(self.gate, Named(name=WAIT))):
            self.report.rests += 1
        key = (layer, index)
        if new:
            self.retries = 0
        must = self.engine.last_attempt(self.turn) if new else True
        values = yield from ask(
            SkillRequest(
                rules=self.engine.rules.label,
                slot=_slot(key),
                last_attempt=must,
                retries=self.retries,
            ),
            SkillAnswer,
        )
        speed, guard = self.clamp(values)
        T = yield from self.block_pose(key, -sign, "end_face")
        direction = self.geom.axis(layer) * sign
        ahead = float((T[:3, 3] - self.geom.slot_center(layer, index)) @ direction)
        depth = self.p.push.depth - ahead
        """끝면에서 더 밀 길이: 손가락은 처음 탑 면에서 미는 깊이까지만 들어간다"""
        pusher = Pusher(self.p, self.geom, layer, index, sign, slot_name(layer, index))
        yield from pusher.approach(T, speed)
        if new:
            must = self.engine.touch(self.turn, key, self.state)
            self.move.touched.append(key)
        if must:
            self.must = (layer, index, sign)
        target = min(values.probe_mm * MM, depth) if new else depth
        while depth > 0.0:
            done = yield from pusher.push(target, speed, guard)
            probe = Probe(
                slot=_slot(key),
                load_change_percent=done.load_change_percent,
                tripped=done.tripped,
                pushed_mm=pusher.pushed_mm,
            )
            self.report.probes.append(probe)
            yield from self.shift(key, ahead, pusher)
            if not done.tripped and target >= depth:
                break
            decision = yield from ask(
                SkillRequest(
                    rules=self.engine.rules.label,
                    slot=_slot(key),
                    last_attempt=must,
                    probe=probe,
                    retries=self.retries,
                ),
                SkillAnswer,
            )
            speed, guard = self.clamp(decision)
            if decision.action == "stop" and self.engine.may_abandon(self.turn):
                yield from pusher.retract()
                return
            if done.tripped:
                self.retries += 1
                if self.retries > self.p.push.max_retries:
                    yield from pusher.retract()
                    self.lose("robot", "stuck")
                    return
                yield from pusher.back_off()
            target = depth
        self.must, self.pending = None, (layer, index, sign)
        yield from pusher.retract()

    def clamp(self, answer: SkillAnswer) -> tuple[float, float]:
        """정책이 낸 빠르기와 지킴이 기준을 안전 상한으로 자른다 (0003의 2)."""
        speed = min(answer.speed_mm_s, self.p.push.max_speed / MM)
        guard = min(answer.guard_load_change_percent, self.p.push.guard_cap_percent)
        return speed, guard

    def block_pose(
        self, key: tuple[int, int], face: int, what: Literal["end_face", "out_end"]
    ) -> Steps[NDArray[np.float64]]:
        """자리 블록의 자세: 그 끝면을 보는 자세가 있으면 보고, 없으면 믿는 상태에서."""
        layer, index = key
        blocks = yield from look_end(self.reach, layer, index, face, what)
        for block in blocks or []:
            fit = slot_fit(self.geom, self.p, block)
            if fit is not None and fit[:2] == key:
                return fit[3].pose.to_matrix()
        for block in self.state.slots:
            if block.slot is not None and block.slot.key() == key:
                return block.pose.to_matrix()
        raise RuntimeError(f"{key} 자리의 블록이 보이지 않는다")

    def shift(self, key: tuple[int, int], ahead: float, pusher: Pusher) -> Steps[None]:
        """민 만큼 믿는 상태와 장면에서 블록을 옮긴다 (0003의 3의 장면)."""
        slots: list[Block] = []
        direction_sign = pusher.sign
        for block in self.state.slots:
            if block.slot is not None and block.slot.key() == key:
                T = block.pose.to_matrix()
                T[:3, 3] = pusher.frame[:3, 3]
                T = moved(T, pusher.frame[:3, 0] * pusher.at)
                block = block.model_copy(
                    update={
                        "pose": Pose.from_matrix(T),
                        "protrusion_mm": direction_sign * (ahead + pusher.at) / MM,
                    }
                )
            slots.append(block)
        self.state = self.state.model_copy(update={"slots": slots})
        yield from ask(game_scene(self.state, self.p), Done)

    def extract(self) -> Steps[None]:
        """다 민 블록의 나온 끝을 물어 뺀다. 못 빼면 그만두고(시도가 남았으면), 아니면 진다."""
        assert self.pending is not None
        layer, index, sign = self.pending
        key = (layer, index)
        etas = [eta for s, eta in self.reach.ways(layer, index) if s == sign]
        self.eta = next((e for e in etas if any(self.spots(e))), etas[0])
        name = slot_name(layer, index)
        # 빼는 동안 쥔 블록이 닿아도 되는 블록: 위아래 층과 같은 층 이웃 (틈 1 mm로 붙어 있어 미끄러져 나온다, 2026-12-09)
        neighbours = [
            slot_name(*b.slot.key())
            for b in self.state.slots
            if b.slot is not None
            and abs(b.slot.layer - layer) <= 1
            and b.slot.key() != (layer, index)
        ]
        for _ in range(self.p.extract.retries + 1):
            T = yield from self.block_pose(key, sign, "out_end")
            outcome = yield from pull_out(
                self.p, self.geom, layer, index, sign, self.eta, T, name, neighbours
            )
            if outcome == "held":
                self.took(key)
                return
            if outcome == "stuck":
                break
        self.pending = None
        if not self.engine.may_abandon(self.turn):
            self.lose("robot", "stuck")

    def took(self, key: tuple[int, int]) -> None:
        """뺀 블록을 들었다."""
        self.hand, self.pending = slot_name(*key), None
        self.engine.extract(self.turn)
        self.move.extracted = key
        slots = [b for b in self.state.slots if b.slot is None or b.slot.key() != key]
        self.state = self.state.model_copy(update={"slots": slots})

    def spots(self, eta: int) -> Iterator[TopSpot]:
        return top_spots(
            self.geom,
            self.p,
            self.state,
            overhang=self.p.top.overhang,
            allowed=self.reach.can_place(eta),
        )

    def place(self) -> Steps[bool]:
        """든 블록을 탑 위에 놓고 넘긴다. 넘겼거나 판이 끝났으면 참이다."""
        assert self.hand is not None
        placed: TopSpot | None = None
        for spot in islice(self.spots(self.eta), self.p.stack.retries + 1):
            outcome = yield from place_top(self.p, spot, self.eta, self.hand)
            if outcome == "placed":
                placed = spot
                break
        if placed is None:
            self.lose("robot", "no_place")
            return True
        self.hand = None
        self.move.placed = (placed.layer, placed.index, placed.sign)
        top = [*self.state.top, Block(pose=Pose.from_matrix(placed.T_block))]
        self.state = self.state.model_copy(update={"top": top})
        return (yield from self.end_turn())

    def end_turn(self) -> Steps[bool]:
        """놓은 뒤: 맨 위를 보고 떨어진 블록이 없는지 본 뒤(0003의 4), 대기 자세에서 넘긴다."""
        view = self.reach.top_view_for(height_layers(self.geom, self.p, self.state))
        if view is not None:
            seen = yield from look(view, "whole")
            self.t_ms = max(self.t_ms, seen.t_ms)
            check = tower_state(self.geom, self.p, seen.blocks, seen.t_ms)
            after = self.state.model_copy(
                update={"t_ms": seen.t_ms, "top": check.top, "off_tower": check.off_tower}
            )
            if (yield from self.fallen(compare(self.state, after, self.p))):
                return True
            yield from self.accept(after)
        yield from go_wait()
        if (yield from self.collapsed()):
            return True
        if not self.engine.candidates(Turn("human"), self.state):
            # 사람이 뺄 수 있는 층에 블록이 남지 않았다: 사람 차례를 열지 않고 사람이 진다 (0004의 2).
            # 실물에서는 탑이 먼저 무너지지만, 물리가 없는 가짜 셋에서는 생긴다
            self.lose("human", "no_candidate")
            return True
        yield from self.hand_over()
        return True

    def hand_over(self) -> Steps[None]:
        """대기 자세에서 잠금을 걸어 사람에게 넘긴다."""
        t = yield from self.lock(HUMAN_TURN)
        self.boundary(t, "human")

    # ---- 보기와 멈춤 ----

    def look_around(self) -> Steps[TowerState]:
        """다시 보기: 탑 상태를 낸다 (받아들이는 것은 `accept`)."""
        height = height_layers(self.geom, self.p, self.state)
        blocks, t_ms = yield from relook(self.reach, height)
        self.t_ms = max(self.t_ms, t_ms)
        return tower_state(self.geom, self.p, blocks, t_ms)

    def accept(self, state: TowerState) -> Steps[None]:
        """본 탑 상태를 믿고 장면의 탑 묶음을 바꾼다."""
        self.state = state
        yield from ask(game_scene(state, self.p), Done)

    def recover(self, stopped: Stopped) -> Steps[None]:
        """멈춤에서 이어 간다: 사람이 할 일을 마치기를 기다려 조종권을 다시 받고, 나가는 직선으로 나온 뒤 탑 묶음을
        덩어리로 덮는다. 쥔 것은 로봇 상태로 다시 안다. 다음 일 앞에서 다시 본다."""
        q = stopped.during
        exit_line = None
        if isinstance(q, Line | GuardedLine) and q.exit_to is not None:
            exit_line = Line(to=q.exit_to, allowed=q.allowed)
        cause = stopped.cause
        while True:
            self.report.stops.append(cause)
            try:
                yield from ask(Resume(cause=cause), Done)
                yield from ask(TakeControl(), Done)
                if exit_line is not None:
                    yield from ask(exit_line, Moved)
                break
            except Stopped as again:
                cause = again.cause
        height = height_layers(self.geom, self.p, self.state)
        yield from ask(stale_tower(self.geom, self.p, height), Done)
        state = yield from ask(ReadState(), RobotState)
        if state.holding and self.hand is None and self.pending is not None:
            self.took(self.pending[:2])  # 빼다 섰고 나가는 직선이 빼기를 마쳤다
        elif self.hand is not None and not state.holding:
            self.hand = None  # 놓고 물러나다 섰다 (든 채 쥔 것을 푸는 길은 놓기뿐이다)
        self.stale = True


def _slot(key: tuple[int, int]) -> Slot:
    return Slot.model_validate({"layer": key[0], "index": key[1]})


def play_game(params: JengaParams, rules: dict[str, RuleSet], reach: Reach) -> Steps[GameReport]:
    """처음 쌓기 뒤 잠금이 걸린 채로 판을 시작해 끝까지 둔다. rules는 고를 수 있는 규칙 묶음(이름과 판 → 묶음),
    reach는 자세 표에서 읽은 로봇이 할 수 있는 것이다."""
    return (yield from _Game(params, rules, reach).run())
