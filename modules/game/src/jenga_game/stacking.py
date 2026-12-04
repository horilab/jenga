"""처음 쌓기 흐름 (0003의 2): 집는 자리의 블록을 쌓는 차례대로 탑 자리에 쌓는다.

- 늘 탑 맨 위를 본 것에서 다음 일을 고른다: 흩어진 블록, 어긋난 블록, 빈자리. 그래서 한 층을 쌓은 뒤, 잠금이 풀린 뒤,
  멈춤에서 이어 갈 때 같은 길로 간다. 한 층을 놓는 동안에는 탑을 보지 않는다.
- 허용 폭을 넘게 어긋난 블록은 다시 집어 놓는다. 한 자리에 다시 놓기나 놓기를 정한 횟수만큼 해도 안 되면 사람에게
  맡긴다.
- 사람에게 맡기기: 대기 자세로 가서 잠금을 걸고, 풀리면 탑 묶음을 덩어리로 덮은 뒤 다시 본다 (사람이 탑을 만졌을 수
  있어서다). 집는 자리가 비었을 때, 탑 둘레에 블록이 흩어졌을 때(쌓다 무너짐)도 같다.
- 블록마다 집기 전에 열을 거른다 (0002의 3).
- 멈추면 사람이 할 일을 마친 뒤 조종권을 다시 받아 나가는 직선으로 나오고, 다시 본다. 도중이던 솜씨는 이어 하지
  않는다 (0003의 2의 표).
- 다 쌓으면 대기 자세에서 잠금을 걸고 끝난다. 이 잠금은 "판 시작"이 푼다 (0004의 1, 0003의 9의 단계 8).
"""

from collections import Counter
from dataclasses import dataclass, field

from horilab_msgs import Steps, ask
from horilab_robot import (
    Done,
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
from jenga_msgs import Block
from jenga_skills import (
    PICK_AREA,
    PICK_VIEW,
    TOWER,
    WAIT,
    go_wait,
    look,
    pick,
    pick_area_scene,
    pick_name,
    slot_name,
    stack,
    stale_tower,
    top_view,
    tower_scene,
)
from jenga_tower import (
    JengaParams,
    TopLayer,
    TowerGeometry,
    build_order,
    is_side,
    misplaced,
    next_slots,
    side_blocked,
    top_layer,
)

REFILL = "집는 자리에 블록을 홈이 위로 오게 눕혀 채워 주세요"
CANNOT_PICK = "블록을 집지 못했습니다. 집는 자리의 블록을 홈이 위로 오게 놓아 주세요"
TIDY = "탑 둘레에 흩어진 블록을 치워 주세요"
STRAIGHTEN = "{layer}층의 블록을 반듯하게 놓아 주세요"
CANNOT_PLACE = "{layer}층에 블록을 놓지 못했습니다. 탑을 살펴 주세요"
SIDE_FIRST = "{layer}층의 가운데 블록을 집는 자리로 옮겨 주세요 (끝 블록을 먼저 놓아야 합니다)"
BUILT = "탑을 다 쌓았습니다. 반듯하게 모은 뒤 '판 시작'을 눌러 주세요"


@dataclass
class StackReport:
    """처음 쌓기에서 한 일."""

    placed: int = 0
    """빈자리에 놓은 블록 수"""
    replaced: int = 0
    """어긋나 다시 놓은 수"""
    rests: int = 0
    """열 거르기로 쉬러 다녀온 수"""
    locks: list[str] = field(default_factory=list)
    """걸었던 잠금의 까닭 (차례대로)"""
    stops: list[StopCause] = field(default_factory=list)
    """멈춘 까닭 (차례대로)"""


@dataclass
class _Hand:
    name: str | None = None
    """들었거나 잡으려던 블록의 장면 이름"""
    holding: bool = False


class _Stacking:
    def __init__(self, params: JengaParams) -> None:
        self.p = params
        self.geom = TowerGeometry(params)
        self.order = build_order(params)
        self.gate = HeatGate(
            delta_c=params.heat.delta_c,
            cool_margin_c=params.heat.cool_margin_c,
            check_s=params.heat.check_s,
        )
        self.report = StackReport()
        self.hand = _Hand()
        self.tries: Counter[tuple[int, int]] = Counter()
        self.layer = 1
        """지금 쌓거나 보는 층: 보는 자세와 덮는 덩어리의 높이를 고른다"""

    def run(self) -> Steps[StackReport]:
        while True:
            try:
                if (yield from self.step()):
                    return self.report
            except Stopped as stopped:
                yield from self.recover(stopped)

    def step(self) -> Steps[bool]:
        """탑 맨 위를 보고 다음 일 하나를 한다. 다 쌓아 잠금을 걸었으면 참이다."""
        top = yield from self.look_top()
        if top.loose:
            yield from self.hand_over(TIDY)
            return False
        bad = [fit for fit in top.fits.values() if misplaced(self.p, fit)]
        if bad:
            yield from self.replace(top, bad[0].index)
            return False
        if blocked := side_blocked(self.p, top):
            yield from self.hand_over(SIDE_FIRST.format(layer=blocked[0][0]))
            return False
        todo = next_slots(self.order, top, self.p.tower.layers)
        if todo:
            yield from self.fill(todo)
            return False
        yield from go_wait()
        yield from ask(Lock(reason=BUILT), Locked)
        self.report.locks.append(BUILT)
        return True

    def look_top(self) -> Steps[TopLayer]:
        """탑 맨 위를 보고 장면의 탑 묶음을 바꾼다."""
        seen = yield from look(top_view(self.layer), "tower")
        top = top_layer(self.geom, self.p, seen.blocks)
        yield from ask(tower_scene(self.geom, self.p, top), Done)
        return top

    def fill(self, todo: list[tuple[int, int]]) -> Steps[None]:
        """빈자리를 차례대로 채운다. 사람에게 맡기거나 놓지 못하면 멈추고 돌아간다 (다시 본다)."""
        for layer, index in todo:
            self.layer = layer
            if not self.hand.holding:
                if (yield from heat_gate(self.gate, Named(name=WAIT))):
                    self.report.rests += 1
                if not (yield from self.fetch()):
                    return
            if not (yield from self.place(layer, index)):
                return
            self.report.placed += 1

    def fetch(self) -> Steps[bool]:
        """집는 자리에서 블록 하나를 집어 든다. 사람에게 맡겼으면 거짓이다."""
        fails = 0
        while True:
            seen = yield from look(PICK_VIEW, "pick_area")
            yield from ask(pick_area_scene(seen.blocks, self.p), Done)
            if not seen.blocks:
                yield from self.hand_over(REFILL)
                return False
            i = choose(seen.blocks)
            if (yield from self.grab(seen.blocks[i], pick_name(i), PICK_AREA)):
                return True
            fails += 1
            if fails > self.p.pick.retries:
                yield from self.hand_over(CANNOT_PICK)
                return False

    def grab(self, block: Block, name: str, group: str) -> Steps[bool]:
        self.hand.name = name
        self.hand.holding = yield from pick(block, name, group, self.p)
        return self.hand.holding

    def place(self, layer: int, index: int) -> Steps[bool]:
        """든 블록을 자리에 놓는다. 놓았으면 참이다. 놓지 못하면 든 채 나오고, 여러 번 못 놓았으면 사람에게 맡긴다."""
        assert self.hand.name is not None
        outcome = yield from stack(layer, index, self.hand.name, self.geom, self.p)
        if outcome == "placed":
            self.hand = _Hand()
            self.tries[(layer, index)] = 0
            return True
        self.tries[(layer, index)] += 1
        if self.tries[(layer, index)] > self.p.stack.retries:
            self.tries[(layer, index)] = 0
            yield from self.hand_over(CANNOT_PLACE.format(layer=layer))
        return False

    def replace(self, top: TopLayer, index: int) -> Steps[None]:
        """맨 위층의 어긋난 블록을 집어 다시 놓는다. 블록을 들고 있거나, 옆으로 들어와 놓을 자리인데 가운데 블록이 있거나,
        여러 번 해도 안 되면 사람에게 맡긴다."""
        layer, block = top.layer, top.fits[index].block
        key = (layer, index)
        if (
            self.hand.holding
            or (is_side(self.p, layer, index) and 0 in top.fits)
            or self.tries[key] >= self.p.stack.retries
        ):
            self.tries[key] = 0
            yield from self.hand_over(STRAIGHTEN.format(layer=layer))
            return
        self.tries[key] += 1
        self.layer = layer
        if not (yield from self.grab(block, slot_name(layer, index), TOWER)):
            return
        outcome = yield from stack(layer, index, slot_name(layer, index), self.geom, self.p)
        if outcome == "placed":
            self.hand = _Hand()
            self.report.replaced += 1

    def hand_over(self, reason: str) -> Steps[None]:
        """사람에게 맡긴다: 대기 자세에서 잠금을 걸고, 풀리면 탑 묶음을 덩어리로 덮는다."""
        yield from go_wait()
        yield from ask(Lock(reason=reason), Locked)
        self.report.locks.append(reason)
        yield from ask(WaitUnlock(), Unlocked)
        yield from ask(stale_tower(self.geom, self.p, self.layer), Done)

    def recover(self, stopped: Stopped) -> Steps[None]:
        """멈춤에서 이어 간다: 사람이 할 일을 마치기를 기다려 조종권을 다시 받고, 나가는 직선으로 나온 뒤 탑 묶음을
        덩어리로 덮는다. 든 것이 있는지는 로봇 상태로 다시 안다."""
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
        yield from ask(stale_tower(self.geom, self.p, self.layer), Done)
        state = yield from ask(ReadState(), RobotState)
        self.hand.holding = state.holding
        if not state.holding:
            self.hand.name = None


def choose(blocks: list[Block]) -> int:
    """집는 자리에서 집을 블록: 가장 높이 있는 것(기대어 얹힌 블록부터, 0001의 비전), 그다음 믿음이 큰 것."""
    return max(
        range(len(blocks)),
        key=lambda i: (round(blocks[i].pose.xyz_mm[2], 1), blocks[i].confidence, -i),
    )


def build_tower(params: JengaParams) -> Steps[StackReport]:
    """처음 쌓기: 탑을 다 쌓고 대기 자세에서 잠금을 건다."""
    return (yield from _Stacking(params).run())
