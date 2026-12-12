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

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Detach,
    Done,
    Grip,
    Gripped,
    GuardedLine,
    HeatGate,
    Line,
    Lock,
    Locked,
    Margin,
    Moved,
    Named,
    Posed,
    ReadState,
    Resume,
    RobotState,
    StopCause,
    Stopped,
    TakeControl,
    ToolPoses,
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
    PlaceTower,
    Probe,
    SceneBlock,
    SceneState,
    Seen,
    SelectAnswer,
    SelectRequest,
    Side,
    SkillAnswer,
    SkillRequest,
    Slot,
    StartGame,
    TowerPlaced,
    TowerState,
)
from jenga_skills import (
    TOUR_MARGINS,
    TOWER,
    WAIT,
    LookFailed,
    Pusher,
    Reach,
    game_scene,
    go_wait,
    grab_start,
    grab_tool,
    look,
    look_end,
    place_start,
    place_tool,
    place_top,
    pull_out,
    push_start,
    push_steps,
    relook,
    slot_name,
    stale_tower,
    tap_view,
    watched_stand,
)
from jenga_tower import (
    JengaParams,
    Located,
    RuleEngine,
    RuleSet,
    TopSpot,
    TowerGeometry,
    Turn,
    believe,
    carried,
    carry_state,
    compare,
    height_layers,
    locate_tower,
    moved,
    moved_by,
    observe,
    slot_fit,
    top_spots,
    tower_state,
)

MM = 1e-3
PLACE_MM = 2.0
"""다시 보기로 찾은 탑 자리가 믿는 자리에서 이만큼 [mm] 넘게 벗어나면 탑 자리를 바꾸고 응용 자세를 옮긴다 (탑 찾기의
흩어짐: 12-12 탑 재기 장에서 손 고른 자리와 1.3 mm)"""
PLACE_DEG = 0.7
"""탑 방향이 이만큼 [°] 넘게 달라도 그렇다 (12-12: 0.5°)"""
OUT_ALONG_MM = 15.0
"""못 문 뒤 다시 본 나온 끝은 믿는 자세에서 블록 길이 방향으로 이만큼 [mm] 안이어야 쓴다 (12-09 실물: 실제 끝면이 셈보다
6 ~ 8 mm 멀어 빈 곳을 물었다). 먼 보기로 민 블록을 재는 읽기는 실물 답으로 맞춘 적이 없어(12-12) 못 문 뒤에만 쓴다"""
OUT_ACROSS_MM = 6.0
"""가로와 높이로는 이만큼 [mm] 안"""
LOOK_AGAIN_VIEWS = 2
"""못 문 뒤 나온 끝을 다시 볼 다시 보기 자세의 수: 끝점을 아는 자세는 나온 끝에 가까운 것부터"""
SCENE_SIGMA_MM = 1.4
"""보기 모듈에 줄 장면 블록 자리의 흩어짐 (12-09 여러 각도 탑 재기 셋이 ±1.4 mm, `jenga_game.tapping`과 같다)"""
WATCHED_MAX_STEP_MM = 10.0
"""보며 밀기에서 정책이 낸 한 걸음의 상한 [mm] (배운 정책의 가장 큰 걸음)"""
PUSH_OUT_STEP_MM = 2.5
"""밀기 자세에서 마저 밀 때 지킴이 직선 하나의 길이 [mm]: 3 mm/s로 0.83초. 12-09 실물에서 끝면을 2 mm씩 민 0.85초
토막 125개는 부하가 10.4 %를 넘지 않았고, 헛걸림 셋은 다 지킴이 직선을 떠나고 1.0 ~ 1.2초 뒤였다"""
LEAVE_CLEAR_MM = 5.0
"""톡 자세에서 물러난 자리에서 그리퍼를 밀기 열림(솜씨가 쓰는 가장 넓은 폭)으로 벌려도 미는 손가락과 끝면 줄 사이에 남을
거리 [mm]: 로봇 모듈 장면 여유 3 mm에 팔이 선 자리의 오차(12-12 리허설의 시뮬레이션 팔 1.4 mm)를 더함 (`leave_stand`)"""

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
    places: list[Located] = field(default_factory=list)
    """다시 보기에서 탑을 찾아 탑 자리를 바꾼 것 (차례대로)"""
    blocked: list[str] = field(default_factory=list)
    """길이 막혀 다른 자리·도구 축·놓을 곳으로 넘어간 것 (까닭)"""
    looks_again: list[str] = field(default_factory=list)
    """못 문 뒤 나온 끝을 다시 본 것 (보기 자세와 믿는 자세에서의 차)"""
    look_errors: list[str] = field(default_factory=list)
    """장을 못 받은 보기 (카메라·인식 오류): 실패로 남기고 이어 갔다"""
    pushes: list[str] = field(default_factory=list)
    """보며 밀기마다 그친 까닭과 걸음 수 (정책 실행기의 결정 기록에 걸음마다의 물음과 답이 있다)"""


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
        self.blocked: set[tuple[int, int]] = set()
        """이 차례에 다가가는 길이 막힌 자리 (다시 고르지 않는다)"""
        self.tower_scene = False
        """탑 묶음을 장면에 넣었다 (판 처음 다시 보기 앞에는 없다)"""
        self.tcps: dict[str, Pose] = {}
        """밀기·잡기·놓기 출발 자세의 도구 끝점 (로봇에 물은 것: 표가 바뀌면 다시 묻는다)"""
        self.held: NDArray[np.float64] | None = None
        """든 블록과 도구의 관계 (블록 좌표의 무는 도구 자세, `jenga_skills.Pull.held`). 놓기가 그대로 쓴다"""
        self._spots: tuple[TowerState, list[TopSpot]] | None = None
        """`top_spots`를 셈한 상태와 그 답"""
        self.last_seen: set[tuple[int, int]] | None = None
        """앞 다시 보기에서 본 자리 (판 처음 다시 보기 앞에는 없다)"""
        self.look_complete = False
        """마지막 다시 보기가 보이는 범위의 블록을 다 봤다 (`Seen.complete`, 가짜 인식)"""
        self.pushes = 0
        """보며 밀기의 차례 (기록 `TapRecord.n`)"""
        self.grab_blocked: set[tuple[int, int, int, int]] = set()
        """이 판에서 빼는 길이 막힌 물기 꼴 (층의 홀짝, 자리, 미는 쪽, 무는 쪽): 같은 꼴의 블록은 더 밀어 내지 않는다
        (`ways`). 12-12 리허설 3: 5·9·11·7층 −1을 차례로 끝까지 밀었는데, 넷 다 나온 끝을 옆+로 물러 들어가는 직선이 같은
        자리(카메라 ↔ 같은 층 +1 블록 3 mm)에서 막혀 네 블록이 38 mm 나온 채 남았다"""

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
        self.tower_scene = True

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
                    self.hand = self.held = None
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
        self.held = None
        self.retries = 0
        self.stale = False
        self.blocked = set()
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
        diff: MoveSeen | None = None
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
        yield from self.accept(seen, self.dropped(seen, diff))
        return True

    def step(self) -> Steps[bool]:
        """로봇 차례의 다음 일 하나. 넘겼거나 판이 끝났으면 참이다. 일마다 앞에서 무너짐 알림을 묻는다."""
        if (yield from self.collapsed()):
            return True
        if self.stale:
            self.stale = False
            seen = yield from self.look_around()
            diff = compare(self.state, seen, self.p)
            if (yield from self.fallen(diff)):
                return True
            yield from self.accept(seen, self.dropped(seen, diff))
        if self.hand is not None:
            return (yield from self.place())
        if self.turn.extracted is not None:
            return (yield from self.end_turn())
        if self.pending is not None:
            yield from self.extract()
            return self.report.result is not None
        if self.must is not None:
            layer, index, sign = self.must
            try:
                yield from self.attempt(layer, index, sign, new=False)
            except (Blocked, LookFailed) as error:
                # 꼭 빼야 하는 블록을 다시 밀다 막혔다(장을 못 받았다): 못 뺀 것이다 (판을 끄지 않고 규칙대로 끝낸다)
                self.failure_log(error).append(f"{layer}층 {index:+d} 꼭 빼야 하는데: {error}")
                self.must = None
                self.lose("robot", "stuck")
            return self.report.result is not None
        reachable = {k for k in self.reach.removable() - self.blocked if self.ways(*k)}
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
        ranked = [s.slot.key() for s in answer.ranked if s.slot.key() in candidates] or candidates
        # 보며 밀 수 있는 블록(그리퍼 톡 자세가 있는 옆 블록)을 정책이 고른 차례대로 먼저 민다: 가운데 블록은 옆에서
        # 과녁이 안 보여 걸음마다의 읽기가 모자란다 (Fable 검토 (3)의 3, 2026-12-12)
        watched = [k for k in ranked if self.watch_sign(*k) is not None]
        layer, index = (watched or ranked)[0]
        sign = self.watch_sign(layer, index) or self.ways(layer, index)[0][0]
        touched = len(self.move.touched)
        try:
            yield from self.attempt(layer, index, sign, new=True)
        except (Blocked, LookFailed) as error:
            # 장을 못 받은 것(카메라·인식 오류)도 막힘과 같이 위험이 아니라 실패다
            self.blocked.add((layer, index))
            log = self.failure_log(error)
            if len(self.move.touched) > touched:
                # 끝면에 닿은 뒤에 막혔다: 실패한 시도로 남기고 이어 간다 (12-12 판 2는 여기서 판이 꺼졌다). 꼭 빼야
                # 하는 블록이었으면 못 뺀 것이다
                log.append(f"{layer}층 {index:+d} 닿은 뒤: {error}")
                if self.must is not None:
                    self.must = None
                    self.lose("robot", "stuck")
            else:
                # 다가가는 길이 막혔다: 건드리지 않은 것이다 (0003의 2). 이 차례에는 그 자리를 다시 고르지 않는다
                log.append(f"{layer}층 {index:+d}: {error}")
        return self.report.result is not None

    def failure_log(self, error: Exception) -> list[str]:
        """실패를 남길 기록: 장을 못 받았으면 보기 오류, 아니면 막힘."""
        return self.report.look_errors if isinstance(error, LookFailed) else self.report.blocked

    def watch_sign(self, layer: int, index: int) -> int | None:
        """그 블록을 보며 밀 쪽: 그리퍼 톡 자세가 있고 그 쪽으로 밀어 뺄 길이 있는 sign (없으면 None)."""
        for sign, _ in self.ways(layer, index):
            if (layer, index, sign) in self.reach.taps:
                return sign
        return None

    def scene_state(self) -> tuple[SceneState, dict[tuple[int, int], int]]:
        """보기 모듈에 줄 장면(블록마다 번호와 믿는 자세)과 자리 → 번호. 걸음 장의 블록 움직임이 이 번호로 온다."""
        blocks: list[SceneBlock] = []
        ids: dict[tuple[int, int], int] = {}
        for block in [*self.state.slots, *self.state.top]:
            k = len(blocks)
            if block.slot is not None:
                ids[block.slot.key()] = k
            blocks.append(
                SceneBlock(
                    id=k,
                    pose=block.pose,
                    sigma_mm=SCENE_SIGMA_MM,
                    sigma_deg=0.5,
                    shape="unknown",
                    shape_from="none",
                    seen=1,
                    last_seen_ms=self.state.t_ms,
                    slot=block.slot,
                )
            )
        return SceneState(t_ms=self.state.t_ms, blocks=blocks), ids

    def attempt(self, layer: int, index: int, sign: int, *, new: bool) -> Steps[None]:
        """블록 하나를 민다. new면 끝면에 닿을 때 한 시도로 센다. 다 밀면 빼러 갈 블록으로 둔다. 그리퍼 톡 자세가 있는
        쪽이면 보며 밀고(`attempt_watched`), 아니면 부하로 더듬는다 (가운데 블록, 정책 0판의 옛 길)."""
        if (layer, index, sign) in self.reach.taps:
            yield from self.attempt_watched(layer, index, sign, new=new)
            return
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

    def attempt_watched(self, layer: int, index: int, sign: int, *, new: bool) -> Steps[None]:
        """보며 밀기로 더듬고 걸음마다 2층 밀기 걸음 정책에 묻는다 (0007의 1, Fable 검토 걸음 2, 2026-12-12).

        1. 옆 블록의 톡 자세에 서서 앞 장을 찍는다 (`watched_stand`): 믿는 블록 자리가 자세 표를 셈한 자리에서 벗어난
           만큼 옮겨 선다. 여기서 막히면 건드리지 않은 것이다.
        2. 시도로 센다. 걸음마다 그 걸음 장의 읽기를 붙여 정책에 묻는다 (`push_steps`). 정책이 그만이라 하면 이 시도를
           접는다 (꼭 빼야 하면 정책 실행 쪽이 그만을 받지 않는다). 지킴이는 안전 그물이고 걸리면 그만과 같이 본다.
        3. 톡 자세에서 갈 수 있는 끝(트윈 끝면 너머 `[tap] reach_mm`, 실물 톡 판에서 간 길)까지 밀었으면 밀기 자세에서 미는
           깊이까지 마저 밀고(`push_out`, 12-09에 실물로 간 길) 빼러 간다.
        """
        if (yield from heat_gate(self.gate, Named(name=WAIT))):
            self.report.rests += 1
        key = (layer, index)
        if new:
            self.retries = 0
        must = self.engine.last_attempt(self.turn) if new else True
        scene, ids = self.scene_state()
        block = ids.get(key)
        T = self.believed(key)
        if block is None or T is None:
            raise RuntimeError(f"{key} 자리의 블록이 장면에 없다")
        tp = self.p.tap
        shift = (T[:3, 3] - self.geom.slot_center(layer, index)) / MM
        axis = self.geom.axis(layer) * sign
        push = (float(axis[0]), float(axis[1]), float(axis[2]))
        margins = [Margin(other=TOWER, mm=tp.probe_tower_margin / MM)]
        leave = self.leave_mm()
        stand = yield from watched_stand(
            layer,
            index,
            sign,
            scene,
            tp.open / MM,
            (float(shift[0]), float(shift[1]), float(shift[2])),
            base=self.tcps.get(tap_view(layer, index, sign)),
            push_mm=push,
            leave_mm=leave,
            margins=margins,
        )
        if new:
            must = self.engine.touch(self.turn, key, self.state)
            self.move.touched.append(key)
        if must:
            self.must = (layer, index, sign)
        self.pushes += 1
        try:
            pushed = yield from push_steps(
                stand,
                layer,
                index,
                sign,
                self.pushes,
                block,
                scene,
                push,
                tp.gap / MM,
                tp.reach / MM,
                tp.free / MM,
                WATCHED_MAX_STEP_MM,
                tp.push_speed / MM,
                tp.guard_percent,
                margins,
                rules=self.engine.rules.label,
                must_extract=must,
                leave_mm=leave,
            )
        except LookFailed as error:
            # 걸음 장을 못 받았다 (카메라·인식 오류): 위험이 아니라 실패다 (손은 톡 자세에서 물러나 있다). 못 본 걸음과
            # 같이 본다: 그만둘 수 있으면 이 시도를 접고, 꼭 빼야 하면 밀기 자세에서 지킴이로 마저 민다
            self.report.look_errors.append(f"{layer}층 {index:+d} 보며 밀기: {error}")
            self.report.pushes.append(f"{layer}층 {index:+d}: 장 못 받음")
            if not must and self.engine.may_abandon(self.turn):
                return
            yield from self.push_out(layer, index, sign, must)
            return
        record = pushed.record
        self.report.probes.append(
            Probe(
                slot=_slot(key),
                tripped=pushed.end != "reached",
                pushed_mm=max(0.0, record.finger_mm - tp.gap / MM),
            )
        )
        self.report.pushes.append(f"{layer}층 {index:+d}: {pushed.end}, {len(record.steps)}걸음")
        if pushed.end != "reached" and not must and self.engine.may_abandon(self.turn):
            return  # 정책이 그만이라 했거나 안전 그물이 걸렸다: 이 시도를 접는다
        yield from self.push_out(layer, index, sign, must)

    def leave_mm(self) -> float:
        """보며 밀기 뒤 톡 자세에서 물러날 거리 [mm] (`leave_stand`): 그리퍼를 톡 열림에서 밀기 열림으로 벌리면 미는 손가락이
        그 반만큼 끝면 쪽으로 가고, 톡 자세의 손가락은 끝면 gap 앞이다. 지금 값으로 (58 − 32) / 2 + 5 − 6 = 12 mm."""
        open_more = (self.p.push.open - self.p.tap.open) / 2 / MM
        return max(0.0, open_more + LEAVE_CLEAR_MM - self.p.tap.gap / MM)

    def push_out(self, layer: int, index: int, sign: int, must: bool) -> Steps[None]:
        """보며 더듬은 블록을 밀기 자세에서 미는 깊이까지 마저 민다 (손가락은 처음 탑 면에서 미는 깊이까지만 들어간다).
        지킴이는 안전 그물이다: 걸리면 그만둘 수 있을 때 그만두고, 꼭 빼야 하면 물러났다 다시 민다 (상한을 넘으면 못
        뺀 것이다)."""
        key = (layer, index)
        speed = min(self.p.tap.push_speed, self.p.push.max_speed) / MM
        guard = min(self.p.tap.guard_percent, self.p.push.guard_cap_percent)
        T = yield from self.block_pose(key, -sign, "end_face")
        direction = self.geom.axis(layer) * sign
        ahead = float((T[:3, 3] - self.geom.slot_center(layer, index)) @ direction)
        depth = self.p.push.depth - ahead
        pusher = Pusher(self.p, self.geom, layer, index, sign, slot_name(layer, index))
        yield from pusher.approach(T, speed)
        reached = 0.0
        while reached < depth - 1e-9:
            # 지킴이 직선은 짧게 (PUSH_OUT_STEP_MM): 12-09에 3 mm/s 지킴이 직선의 헛걸림은 다 떠나고 1초 넘어서였다
            target = min(reached + PUSH_OUT_STEP_MM * MM, depth)
            done = yield from pusher.push(target, speed, guard)
            if not done.tripped:
                reached = target
                continue
            self.report.probes.append(
                Probe(
                    slot=_slot(key),
                    load_change_percent=done.load_change_percent,
                    tripped=True,
                    pushed_mm=pusher.pushed_mm,
                )
            )
            yield from self.shift(key, ahead, pusher)
            if not must and self.engine.may_abandon(self.turn):
                yield from pusher.retract()
                return
            self.retries += 1
            if self.retries > self.p.push.max_retries:
                yield from pusher.retract()
                self.lose("robot", "stuck")
                return
            yield from pusher.back_off()
        yield from self.shift(key, ahead, pusher)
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
        try:
            blocks = yield from look_end(self.reach, layer, index, face, what)
        except LookFailed as error:
            # 장을 못 받았다: 믿는 상태로 이어 간다
            self.report.look_errors.append(f"{layer}층 {index:+d} {what}: {error}")
            blocks = None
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
        believed = self.believed(key)
        # 문 관계는 블록에 대한 것이라 민 뒤의 자세로 셈해도 같다

        def fits(eta: int) -> bool:
            """그 도구 축으로 물면 놓을 자리가 있다 (출발 자세의 손가락 쪽까지 맞는 것)."""
            if believed is None:
                return any(self.spots(eta))
            relation = self.expected_held(layer, index, sign, eta, believed)
            return any(self.place_options(relation, eta))

        self.eta = next((e for e in etas if fits(e)), etas[0])
        name = slot_name(layer, index)
        # 빼는 동안 쥔 블록이 닿아도 되는 블록: 위아래 층과 같은 층 이웃 (틈 1 mm로 붙어 있어 미끄러져 나온다, 2026-12-09)
        neighbours = [
            slot_name(*b.slot.key())
            for b in self.state.slots
            if b.slot is not None
            and abs(b.slot.layer - layer) <= 1
            and b.slot.key() != (layer, index)
        ]
        etas = [self.eta] + [e for e in etas if e != self.eta]
        tries = 0
        missed = False
        while tries < self.p.extract.retries + 1 and etas:
            tries += 1
            T = yield from self.block_pose(key, sign, "out_end")
            if missed and (layer, index, sign) not in self.reach.ends:
                # 끝면 보기 자세가 표에 없다: 못 문 뒤에는 다시 보기 자세에서 나온 끝을 다시 본다 ([extract] retries)
                again = yield from self.look_again(key, sign)
                if again is not None:
                    T = again
            # 물다 서서 이어 가면(`recover`) 문 관계를 모른다: 출발 자세로 셈한 관계를 먼저 둔다
            self.held = self.expected_held(layer, index, sign, etas[0], T)
            try:
                pull = yield from pull_out(
                    self.p, self.geom, layer, index, sign, etas[0], T, name, neighbours
                )
            except Blocked as error:
                if (yield from self.still_holding()):
                    raise  # 문 뒤에 막혔다: 쥔 채로 다른 길을 찾지 않는다
                # 무는 길이 막혔다: 다른 도구 축으로 (12-12 리허설). 같은 꼴의 블록은 이 판에서 더 밀어 내지 않는다
                self.report.blocked.append(f"빼기 {layer}층 {index:+d} 옆{etas[0]:+d}: {error}")
                self.grab_blocked.add((layer % 2, index, sign, etas[0]))
                etas.pop(0)
                continue
            self.eta = etas[0]
            if pull.outcome == "held":
                self.held = pull.held
                self.took(key)
                return
            if pull.outcome == "stuck":
                break
            missed = True
        self.pending = self.held = None
        if not self.engine.may_abandon(self.turn):
            self.lose("robot", "stuck")

    def look_again(self, key: tuple[int, int], sign: int) -> Steps[NDArray[np.float64] | None]:
        """못 문 뒤 나온 끝을 다시 본다: 다시 보기 자세에서 LOOK_AGAIN_VIEWS곳까지 (끝점을 아는 자세는 나온 끝에 가까운
        것부터, 길이 막힌 자세는 건너뛴다). 그 자리 블록이 믿는 자세에서 OUT_ALONG_MM·OUT_ACROSS_MM 안으로 보이면 그
        자세를 믿는 상태와 장면에 넣고 낸다. 못 보거나 벗어났으면 None이다 (믿는 자세 그대로)."""
        believed = self.believed(key)
        if believed is None:
            return None
        layer, index = key
        axis, across = self.geom.axis(layer), self.geom.across(layer)
        end = believed[:3, 3] + axis * sign * self.p.block.length / 2

        def distance(view: str) -> float:
            tcp = self.tcps.get(view)
            return math.inf if tcp is None else float(np.linalg.norm(tcp.to_matrix()[:3, 3] - end))

        views = sorted(self.reach.tour, key=distance)[:LOOK_AGAIN_VIEWS]
        margins = TOUR_MARGINS if self.tower_scene else None
        where = f"{layer}층 {index:+d}"
        for view in views:
            try:
                seen = yield from look(view, "whole", margins=margins)
            except (Blocked, LookFailed) as error:
                self.report.looks_again.append(f"{where} {view}: {error}")
                continue
            self.t_ms = max(self.t_ms, seen.t_ms)
            fits = (slot_fit(self.geom, self.p, b) for b in seen.blocks)
            fit = next((f for f in fits if f is not None and f[:2] == key), None)
            if fit is None:
                self.report.looks_again.append(f"{where} {view}: 안 보임")
                continue
            T = fit[3].pose.to_matrix()
            d = T[:3, 3] - believed[:3, 3]
            along, side, up = (float(v) / MM for v in (d @ axis, d @ across, d[2]))
            ok = abs(along) <= OUT_ALONG_MM and max(abs(side), abs(up)) <= OUT_ACROSS_MM
            self.report.looks_again.append(
                f"{where} {view}: 길이 {along:+.1f}, 가로 {side:+.1f}, 높이 {up:+.1f} mm"
                + ("" if ok else " (벗어나 안 씀)")
            )
            if not ok:
                continue
            # 다시 본 블록 (자리와 나온 길이를 맞춘 것)으로 믿는 상태를 고친다
            slots = [
                fit[3] if b.slot is not None and b.slot.key() == key else b
                for b in self.state.slots
            ]
            self.state = self.state.model_copy(update={"slots": slots})
            yield from ask(game_scene(self.state, self.p), Done)
            return T
        return None

    def took(self, key: tuple[int, int]) -> None:
        """뺀 블록을 들었다."""
        if self.last_seen is not None:
            self.last_seen.discard(key)
        self.hand, self.pending = slot_name(*key), None
        self.engine.extract(self.turn)
        self.move.extracted = key
        slots = [b for b in self.state.slots if b.slot is None or b.slot.key() != key]
        self.state = self.state.model_copy(update={"slots": slots})

    def still_holding(self) -> Steps[bool]:
        """로봇 상태로 쥔 것이 있는지 본다."""
        state = yield from ask(ReadState(), RobotState)
        return state.holding

    def spots(self, eta: int) -> Iterator[TopSpot]:
        return top_spots(
            self.geom,
            self.p,
            self.state,
            overhang=self.p.top.overhang,
            allowed=self.reach.can_place(eta),
        )

    def ways(self, layer: int, index: int) -> list[tuple[int, int]]:
        """그 블록을 빼는 법 (미는 sign, 무는 eta) 가운데 빼면 놓을 자리가 있는 것: 문 관계(잡기 출발 자세의 끝점으로
        셈한다)로 놓을 수 있는 놓기 출발 자세가 있다 (2026-12-12 리허설 16·17: 4층 가운데는 −쪽 옆−로만 빼는데, 그 관계와
        맞는 14층 놓기 출발 자세는 그리퍼가 맨 위층에 2.7 mm라 빠져, 밀고 뺀 뒤 놓을 곳이 없었다). 출발 자세의 끝점을
        모르면 표의 빼는 법 그대로다. 이 판에서 빼는 길이 막힌 꼴(`grab_blocked`)은 뺀다."""
        ways = [
            (sign, eta)
            for sign, eta in self.reach.ways(layer, index)
            if (layer % 2, index, sign, eta) not in self.grab_blocked
        ]
        T = self.believed((layer, index))
        if not self.tcps or T is None:
            return ways
        return [
            (sign, eta)
            for sign, eta in ways
            if any(self.place_options(self.expected_held(layer, index, sign, eta, T), eta))
        ]

    def top_spots(self) -> list[TopSpot]:
        """믿는 탑 상태에서 놓기 출발 자세가 있는(어느 도구 축이든) 놓을 자리, 낮은 층부터. 상태마다 한 번 셈한다."""
        if self._spots is None or self._spots[0] is not self.state:
            place = self.reach.place

            def allowed(layer: int, index: int, sign: int) -> bool:
                return any((layer, index, sign, e) in place for e in (1, -1))

            spots = top_spots(
                self.geom, self.p, self.state, overhang=self.p.top.overhang, allowed=allowed
            )
            self._spots = (self.state, list(spots))
        return self._spots[1]

    def believed(self, key: tuple[int, int]) -> NDArray[np.float64] | None:
        """믿는 탑 상태에서 자리 블록의 자세."""
        for block in self.state.slots:
            if block.slot is not None and block.slot.key() == key:
                return block.pose.to_matrix()
        return None

    def expected_held(
        self, layer: int, index: int, sign: int, eta: int, T_block: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """잡기 출발 자세의 끝점으로 셈한, 블록(T_block)을 도구 축 eta로 물면 될 블록과 도구의 관계 (`pull_out`과 같은 셈)."""
        tcp = self.tcps.get(grab_start(layer, index, sign, eta))
        tool_x = None if tcp is None else tcp.to_matrix()[:3, 0]
        return np.linalg.inv(T_block) @ grab_tool(
            self.p, self.geom, layer, sign, eta, T_block, tool_x
        )

    def place_options(
        self, held: NDArray[np.float64] | None, eta: int
    ) -> Iterator[tuple[TopSpot, int]]:
        """든 블록을 놓을 (자리, 놓기 도구 축): 낮은 층부터 (`top_spots`). 블록과 도구의 관계(held)를 알면 두 도구 축
        가운데 출발 자세의 끝점에서 그 관계로 놓을 수 있는 것만 (`place_tool`, 블록이 대칭이라 다른 도구 축도 될 수 있다).
        모르면 문 도구 축 eta만이다. 끝점을 모르는 출발 자세는 가서 본다."""
        place = self.reach.place
        ways = (eta,) if held is None else (eta, -eta)
        for spot in self.top_spots():
            for e in ways:
                if (spot.layer, spot.index, spot.sign, e) not in place:
                    continue
                tcp = self.tcps.get(place_start(spot.layer, spot.index, spot.sign, e))
                if (
                    held is not None
                    and tcp is not None
                    and place_tool(spot.T_block, held, tcp.to_matrix()) is None
                ):
                    continue
                yield spot, e

    def place(self) -> Steps[bool]:
        """든 블록을 탑 위에 놓고 넘긴다. 넘겼거나 판이 끝났으면 참이다."""
        assert self.hand is not None
        placed: TopSpot | None = None
        options = self.place_options(self.held, self.eta)
        for spot, eta in islice(options, self.p.stack.retries + 1):
            try:
                start = self.tcps.get(place_start(spot.layer, spot.index, spot.sign, eta))
                outcome = yield from place_top(self.p, spot, eta, self.hand, self.held, start)
            except Blocked as error:
                if not (yield from self.still_holding()):
                    raise  # 놓은 뒤 물러나다 막혔다: 손가락이 블록에 걸린 채라 사람이 본다
                self.report.blocked.append(f"놓기 {spot.layer}층 {spot.index:+d}: {error}")
                continue
            if outcome == "placed":
                placed = spot
                break
        if placed is None:
            self.lose("robot", "no_place")
            return True
        self.hand = self.held = None
        self.move.placed = (placed.layer, placed.index, placed.sign)
        top = [*self.state.top, Block(pose=Pose.from_matrix(placed.T_block))]
        self.state = self.state.model_copy(update={"top": top})
        return (yield from self.end_turn())

    def end_turn(self) -> Steps[bool]:
        """놓은 뒤: 맨 위를 보고 떨어진 블록이 없는지 본 뒤(0003의 4), 대기 자세에서 넘긴다."""
        view = self.reach.top_view_for(height_layers(self.geom, self.p, self.state))
        seen: Seen | None = None
        if view is not None:
            try:
                seen = yield from look(view, "whole")
            except LookFailed as error:
                # 장을 못 받았다: 위험이 아니라 실패로 남기고 넘긴다 (다음 차례 다시 보기가 본다)
                self.report.look_errors.append(f"{view}: {error}")
        if seen is not None:
            self.t_ms = max(self.t_ms, seen.t_ms)
            check = tower_state(self.geom, self.p, seen.blocks, seen.t_ms)
            after = self.state.model_copy(
                update={"t_ms": seen.t_ms, "top": check.top, "off_tower": check.off_tower}
            )
            if (yield from self.fallen(compare(self.state, after, self.p))):
                return True
            yield from self.accept(after, complete=seen.complete)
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
        """다시 보기: 탑 상태를 낸다 (받아들이는 것은 `accept`). 본 블록으로 탑을 찾아(`locate_tower`) 믿는 탑 자리에서
        PLACE_MM이나 PLACE_DEG 넘게 벗어났으면 탑 자리를 그리로 바꾸고 응용 자세를 옮긴다 (`PlaceTower`): 사람이 탑을
        다시 쌓거나 옮겨도 로봇이 보고 안다 (2026-12-12 사용자 "다시 쌓는다고 탑을 인식 못하면 되겠냐고")."""
        height = height_layers(self.geom, self.p, self.state)
        margins = TOUR_MARGINS if self.tower_scene else None
        blocks, t_ms, self.look_complete = yield from relook(self.reach, height, margins)
        self.t_ms = max(self.t_ms, t_ms)
        found = locate_tower(self.p, blocks)
        if found is not None:
            d, turn = moved_by(self.p.tower, found.place)
            if d > PLACE_MM * MM or turn > math.radians(PLACE_DEG):
                # 믿는 블록도 탑과 같이 옮긴다 (못 본 자리는 믿는 블록 그대로 둔다)
                self.state = carry_state(self.state, carried(self.p.tower, found.place))
                self.p = found.params(self.p)
                self.geom = TowerGeometry(self.p)
                self.report.places.append(found)
                # 옮긴 자세의 부딪힘 검사가 찾은 자리의 탑을 보게 장면에 먼저 넣는다 (12-12 리허설: 판 처음에는 장면에
                # 탑이 없어, 탑 블록에 여유 3 mm 안인 밀기 출발 자세가 남았다)
                seen = observe(self.state, tower_state(self.geom, self.p, blocks, t_ms))
                yield from ask(game_scene(believe(self.state, seen), self.p), Done)
                self.tower_scene = True
                placed = yield from ask(
                    PlaceTower(
                        center_mm=[v / MM for v in found.place.center],
                        yaw_deg=math.degrees(found.place.yaw),
                    ),
                    TowerPlaced,
                )
                self.reach = Reach.from_names(placed.kept)
                self.tcps = {}
                self._spots = None
        if not self.tcps:
            yield from self.tool_poses()
        # 못 본 믿는 자리는 모르는 자리다 (실물 먼 보기는 탑의 블록을 다 보지 못한다, `jenga_tower.observe`). 앞 다시
        # 보기에서 보던 자리가 안 보이면 빠진 것일 수 있다
        seen = tower_state(self.geom, self.p, blocks, t_ms)
        expected = self.state.slot_keys() if self.look_complete else self.last_seen
        observed = observe(self.state, seen, expected)
        self.last_seen = seen.slot_keys()
        return observed

    def dropped(self, seen: TowerState, diff: MoveSeen | None) -> frozenset[tuple[int, int]]:
        """믿는 상태에서 뺄 자리: 다 본 보기면 못 본 자리 다, 아니면 사람의 수·떨어짐으로 빠졌다고 판단한 자리만 (`gone`)."""
        if self.look_complete:
            return frozenset(self.state.slot_keys() - seen.slot_keys())
        return frozenset() if diff is None else gone(diff)

    def tool_poses(self) -> Steps[None]:
        """밀기·잡기·놓기 출발 자세, 톡 자세와 다시 보기 자세의 도구 끝점을 로봇에 묻는다 (움직이지 않는다, 로봇 모듈 FK). 놓기는 이것으로 든 블록과
        손가락 쪽이 맞는 출발 자세를 가서 보기 전에 고른다 (2026-12-12 리허설 15: 자세 표의 잡기·놓기 출발 자세는 손가락이
        위로 벌어지는 것과 아래로 벌어지는 것이 섞여 있다). 보며 밀기는 톡 자세의 끝점에서 옮겨 서고 민다 (`watched_stand`의
        base)."""
        names = sorted(
            [push_start(*k) for k in self.reach.push]
            + [grab_start(*k) for k in self.reach.grab]
            + [place_start(*k) for k in self.reach.place]
            + [tap_view(*k) for k in self.reach.taps]
            + list(self.reach.tour)
        )
        if names:
            found = yield from ask(ToolPoses(names=names), Posed)
            self.tcps = dict(found.tcp)

    def accept(
        self,
        state: TowerState,
        drop: frozenset[tuple[int, int]] = frozenset(),
        complete: bool | None = None,
    ) -> Steps[None]:
        """본 탑 상태로 믿는 상태를 고치고(못 본 자리는 믿던 블록 그대로, 빠졌다고 판단한 drop만 뺀다,
        `jenga_tower.believe`) 장면의 탑 묶음을 바꾼다: 장면에 못 본 블록이 빠지면 길 찾기가 그 자리로 지나간다. 다 보지
        못한 보기(complete가 거짓, 없으면 마지막 다시 보기)면 못 본 탑 위 블록도 남긴다."""
        whole = self.look_complete if complete is None else complete
        keep_top = None if whole else self.p.diff.match / MM
        self.state = believe(self.state, state, drop, keep_top)
        yield from ask(game_scene(self.state, self.p), Done)
        self.tower_scene = True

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
        self.tower_scene = True
        state = yield from ask(ReadState(), RobotState)
        if state.holding and self.hand is None and self.pending is not None:
            self.took(self.pending[:2])  # 빼다 섰고 나가는 직선이 빼기를 마쳤다
        elif self.hand is not None and not state.holding:
            self.hand = None  # 놓고 물러나다 섰다 (든 채 쥔 것을 푸는 길은 놓기뿐이다)
        self.stale = True


def gone(diff: MoveSeen) -> frozenset[tuple[int, int]]:
    """빠졌다고 판단한 자리: 사람의 수나 떨어짐으로 본 차이에서 뺀 자리. 애매하면 빼지 않는다 (`believe`)."""
    if diff.verdict not in ("move", "fallen"):
        return frozenset()
    return frozenset(s.key() for s in diff.removed)


def _slot(key: tuple[int, int]) -> Slot:
    return Slot.model_validate({"layer": key[0], "index": key[1]})


def play_game(params: JengaParams, rules: dict[str, RuleSet], reach: Reach) -> Steps[GameReport]:
    """처음 쌓기 뒤 잠금이 걸린 채로 판을 시작해 끝까지 둔다. rules는 고를 수 있는 규칙 묶음(이름과 판 → 묶음),
    reach는 자세 표에서 읽은 로봇이 할 수 있는 것이다."""
    return (yield from _Game(params, rules, reach).run())
