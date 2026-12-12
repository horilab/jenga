"""가짜 사람, 가짜 화면, 프로세스 안의 정책 (0003의 8): 시험과, 가짜 셋으로 도는 게임 모듈이 쓴다.

- 가짜 사람은 잠금의 까닭대로 가짜 세상에 한다: 처음 쌓기의 집는 자리 채우기, 흩어진 블록 치우기, 탑 반듯하게 하기,
  맨 위층의 가운데 블록 치우기. 판 중에는 사람 차례마다 규칙 엔진이 허락하는 블록 하나를 빼서 탑 위 평평한 곳에 눕혀
  놓는다. 시험은 차례마다 할 일을 정할 수 있다 (`plan`): 실수로 넘기기, 밀다 그만두기, 탑을 쳐서 무너뜨리기.
- 가짜 화면은 판 시작(정한 규칙 묶음과 먼저 두는 쪽), 옮겼는지와 무너졌는지의 확인(참값), "무너졌다" 알림을 답한다.
- 프로세스 안의 정책은 명세 파일의 정책을 씨앗을 정한 난수로 돌린다 (모듈은 정책 실행기에 버스로 묻는다).
"""

import math
from collections.abc import Iterable
from dataclasses import replace
from typing import Literal

import numpy as np

from horilab_msgs import Ask, Pose
from horilab_policy import Decision, Policy, PolicySpec, decide, make_policy, seeded
from horilab_robot import Lock, Named, PathTo
from jenga_game.game import HUMAN_TURN, TAKE_BLOCK
from jenga_game.stacking import BUILT, CANNOT_PICK, REFILL, SIDE_FIRST, STRAIGHTEN, TIDY
from jenga_msgs import (
    Block,
    CheckCollapse,
    Collapse,
    ConfirmFallen,
    ConfirmMove,
    FallenConfirmed,
    GameStart,
    JudgeRequest,
    MoveConfirmed,
    PlaceTower,
    PushStepRequest,
    SelectRequest,
    Side,
    SkillRequest,
    StartGame,
    TowerPlaced,
    TowerState,
)
from jenga_skills import WAIT, Reach
from jenga_skills.fake import Fakes, fake_table
from jenga_tower import (
    JengaParams,
    RuleEngine,
    RuleSet,
    Turn,
    moved,
    place_target,
    top_spots,
    tower_state,
)
from jenga_tower.params import TowerPlace

PICK_AREA_FULL = 5
"""가짜 집는 자리에 한 번에 들어가는 블록 수"""
TOPPLE_FROM = 10
"""사람이 탑을 쳐서 무너뜨리면 이 층부터 떨어진다"""
HUMAN_REACH = 60
"""가짜 사람이 블록을 놓는 가장 높은 층: 로봇보다 높이 놓는다"""

TurnPlan = Literal["move", "mistake", "shift", "topple", "topple_silent"]
"""사람 차례에 할 일: move 블록 하나를 빼서 위에 놓기. mistake 아무것도 옮기지 않고 넘기기. shift 다른 블록을 밀다
그만둔 뒤 옮기기. topple 탑을 쳐서 무너뜨리고 "무너졌다"를 누르기. topple_silent 무너뜨리고 누르지 않기."""


class FakeHuman:
    """잠금의 까닭대로 가짜 세상에 한다."""

    def __init__(self, fakes: Fakes, supply: int, *, seed: int = 0) -> None:
        self.fakes = fakes
        self.supply = supply
        """아직 집는 자리에 두지 않은 블록 수"""
        self.refills = 0
        self.topple_on_refill: dict[int, int] = {}
        """몇 번째 채우기에서 몇 층부터 탑을 쳐서 무너뜨리는지 (시험)"""
        self.rng = np.random.default_rng(seed)
        self.rules: RuleSet | None = None
        """판의 규칙 묶음 (판을 시작하면 화면이 준다)"""
        self.plan: list[TurnPlan] = []
        """차례마다 할 일 (시험). 비면 move다"""
        self.moved_last = False
        """마지막 사람 차례에 블록을 옮겼다"""
        self.screen: FakeScreen | None = None
        self.turns = 0

    def __call__(self, reason: str) -> None:
        world = self.fakes.world
        layers = world.params.tower.layers
        if reason == REFILL:
            self.refills += 1
            n = min(PICK_AREA_FULL - len(world.pick_area()), self.supply)
            world.fill_pick_area(n)
            self.supply -= n
            if self.refills in self.topple_on_refill:
                world.topple(self.topple_on_refill[self.refills])
        elif reason == CANNOT_PICK:
            world.lay_flat_pick_area()
        elif reason == TIDY:
            slots = set(world.tower_slots().values())
            loose = [i for i in world.tower_view() if i not in slots]
            world.remove(loose)
            self.supply += len(loose)
        elif reason in {STRAIGHTEN.format(layer=k) for k in range(1, layers + 1)}:
            world.straighten()
        elif reason == SIDE_FIRST.format(layer=layers):
            centre = world.tower_slots()[(layers, 0)]
            world.remove([centre])
            self.supply += 1
        elif reason == BUILT:
            world.straighten()
            if self.rules is not None:
                self.play()
        elif reason == HUMAN_TURN:
            self.play()
        elif reason == TAKE_BLOCK:
            held = world.held
            if held is not None:
                del world.blocks[held]
                world.held = None

    def truth(self) -> TowerState:
        """가짜 세상의 탑 상태 (참값)."""
        world = self.fakes.world
        blocks = [Block(pose=Pose.from_matrix(world.blocks[i])) for i in world.around_tower()]
        return tower_state(world.geom, world.params, blocks, 0)

    def play(self) -> None:
        """사람 차례 하나."""
        assert self.rules is not None, "판을 시작하기 전이다"
        self.turns += 1
        plan = self.plan.pop(0) if self.plan else "move"
        world = self.fakes.world
        self.moved_last = False
        if plan == "mistake":
            return
        if plan in ("topple", "topple_silent"):
            world.topple(TOPPLE_FROM)
            if self.screen is not None:
                self.screen.fell = "human"
                if plan == "topple":
                    self.screen.reports.append(self.fakes.robot.now_ms())
            return
        engine = RuleEngine(self.rules)
        state = self.truth()
        turn = Turn("human")
        if plan == "shift":
            key = self.choose(engine.candidates(turn, state))
            i = world.block_at(*key)
            assert i is not None
            world.blocks[i] = moved(world.blocks[i], world.geom.axis(key[0]) * 0.010)
            engine.touch(turn, key, state)
        key = self.choose(engine.candidates(turn, state))
        engine.touch(turn, key, state)
        i = world.block_at(*key)
        assert i is not None
        p = world.params
        spots = (
            spot
            for overhang in (0.0, p.top.overhang)
            for spot in top_spots(world.geom, p, state, overhang=overhang, max_layer=HUMAN_REACH)
        )
        spot = next(spots, None)
        assert spot is not None, "가짜 사람이 놓을 곳이 없다"
        world.blocks[i] = spot.T_block.copy()
        self.moved_last = True

    def choose(self, candidates: list[tuple[int, int]]) -> tuple[int, int]:
        assert candidates, "가짜 사람이 뺄 블록이 없다"
        return candidates[int(self.rng.integers(len(candidates)))]


class FakeScreen:
    """가짜 화면."""

    def __init__(self, fakes: Fakes, human: FakeHuman, rules: RuleSet, first: Side) -> None:
        self.fakes = fakes
        self.human = human
        self.rules = rules
        self.first: Side = first
        self.reports: list[int] = []
        """"무너졌다"를 누른 버스 시각"""
        self.fell: Side | None = None
        """참값: 블록이 떨어진 때 차례였던 쪽 (시험과 가짜 사람이 정한다)"""
        self.asked: list[Ask] = []
        human.screen = self

    def answer(self, q: Ask) -> object:
        self.asked.append(q)
        robot = self.fakes.robot
        if isinstance(q, StartGame):
            assert self.rules.label in q.rules, f"고를 수 없는 묶음이다: {self.rules.label}"
            self.human.rules = self.rules
            if self.first == "robot":
                self.fakes.world.straighten()  # 사람이 탑을 모은 뒤 누른다
                robot.locked = None  # 같은 누름이 잠금을 푼다
            return GameStart(rules=self.rules.label, first=self.first, t_ms=robot.now_ms())
        if isinstance(q, ConfirmMove):
            return MoveConfirmed(moved=self.human.moved_last)
        if isinstance(q, ConfirmFallen):
            return FallenConfirmed(during=self.fell)
        if isinstance(q, CheckCollapse):
            return Collapse(t_ms=min(self.reports) if self.reports else None)
        raise TypeError(f"가짜 화면이 모르는 물음이다: {type(q).__name__}")


class FakePolicies:
    """프로세스 안의 정책: 명세마다 씨앗을 정한 난수로 결정하고 기록을 남긴다."""

    def __init__(self, specs: Iterable[PolicySpec], seed: int) -> None:
        self.served: dict[type, tuple[Policy, np.random.Generator]] = {}
        for spec in specs:
            policy = make_policy(spec)
            self.served[policy.request] = (policy, seeded(seed, spec.name))
        self.decisions: list[Decision] = []

    def answer(self, q: Ask) -> object:
        policy, rng = self.served[type(q)]
        answer, record = decide(policy, q, rng, len(self.decisions) + 1)
        self.decisions.append(record)
        return answer


SCREEN_ASKS = (StartGame, ConfirmMove, ConfirmFallen, CheckCollapse)
POLICY_ASKS = (SelectRequest, SkillRequest, JudgeRequest, PushStepRequest)


class GameFakes:
    """판을 가짜로 돌리는 셋: 가짜 로봇·세상·인식, 가짜 사람과 화면, 프로세스 안의 정책. `answer`를 실행기에 준다."""

    def __init__(
        self,
        params: JengaParams,
        *,
        rules: RuleSet,
        first: Side,
        policies: Iterable[PolicySpec] = (),
        seed: int = 0,
        built: bool = True,
        **robot: object,
    ) -> None:
        self.params = params
        reach, poses = fake_table(params)
        self.reach: Reach = reach
        robot.setdefault("motion_s", 1.0)
        robot.setdefault("human_s", 20.0)
        self.fakes = Fakes(params, poses=poses, **robot)
        self.world, self.robot = self.fakes.world, self.fakes.robot
        if built:
            geom = self.world.geom
            for layer, index in geom.slots():
                self.world.add(place_target(geom, params, layer, index))
            supply = 0
        else:
            self.world.fill_pick_area(PICK_AREA_FULL)
            supply = params.tower.layers * 3 - PICK_AREA_FULL
        self.human = FakeHuman(self.fakes, supply, seed=seed)
        self.robot.human = self.human
        self.screen = FakeScreen(self.fakes, self.human, rules, first)
        self.policies = FakePolicies(policies, seed)
        if built:
            self.robot.answer(PathTo(to=Named(name=WAIT)))
            self.robot.answer(Lock(reason=BUILT))

    def answer(self, q: Ask) -> object:
        if isinstance(q, PlaceTower):
            # 탑을 찾은 자리로 가짜 로봇의 출발 자세 끝점을 다시 셈한다 (실물은 로봇 모듈의 IK로 관절 각을 다시 푼다)
            self.robot.log.append(q)
            place = TowerPlace(
                center=(q.center_mm[0] * 1e-3, q.center_mm[1] * 1e-3),
                yaw=math.radians(q.yaw_deg),
                layers=self.params.tower.layers,
            )
            reach, poses = fake_table(replace(self.params, tower=place))
            self.robot.poses.update(poses)
            return TowerPlaced(kept=sorted(reach.names))
        if isinstance(q, SCREEN_ASKS):
            self.robot.log.append(q)
            return self.screen.answer(q)
        if isinstance(q, POLICY_ASKS):
            self.robot.log.append(q)
            return self.policies.answer(q)
        return self.fakes.answer(q)


def fake_setup(params: JengaParams) -> tuple[Fakes, FakeHuman]:
    """빈 탑과 블록 한 벌: 집는 자리에 다섯, 나머지는 사람 손에 (처음 쌓기만 도는 가짜 셋)."""
    fakes = Fakes(params)
    fakes.world.fill_pick_area(PICK_AREA_FULL)
    human = FakeHuman(fakes, supply=params.tower.layers * 3 - PICK_AREA_FULL)
    fakes.robot.human = human
    return fakes, human
