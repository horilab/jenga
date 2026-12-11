"""시뮬레이션 리허설 (2026-12-12 실물 묶음): 실물 판과 같은 길로 한 판을 두되, 블록이 없는 horibot 시뮬레이션에서 돈다.

로봇 물음은 시뮬레이션 로봇 모듈에 버스로 보내 길 찾기, IK(탑 자리 옮기기 포함), 장면 검사, 잠금을 진짜로 본다 (쥔 것
풀기는 벌리기로: 시뮬레이션 그리퍼는 잡은 것이 없다). 같은 물음을 가짜 세상(`GameFakes`)에도 보내, 블록이 어떻게
되는지(보기, 잡기, 지킴이, 사람의 수, 화면)는 가짜 세상이 답한다 (그림자). 시뮬레이션에는 블록이 없어서다. 이동의 끝점은
시뮬레이션 로봇의 것이다 (실물과 같이 솜씨가 그것으로 손가락 쪽을 고른다). 시뮬레이션 컨트롤러의 잠금은 묶음의 흉내
사람(`horibot-remote unlock`)이 푼다.

가짜 세상의 탑은 `there`(사람이 쌓은 자리)에 둔다: 게임은 값 파일의 탑 자리로 시작해, 다시 보기에서 탑을 찾아 자세를
옮긴다 (실물과 같다).
"""

from __future__ import annotations

from dataclasses import replace

from horilab_msgs import Ask
from horilab_robot import (
    Attach,
    Chain,
    Detach,
    Go,
    Grip,
    GuardedLine,
    Line,
    Lock,
    Moved,
    PathTo,
    ReadState,
    Rest,
    Resume,
    SceneSet,
    TakeControl,
    ToolPoses,
    WaitUnlock,
    Wake,
)
from jenga_game.fake import POLICY_ASKS, SCREEN_ASKS, GameFakes
from jenga_game.real import RealAnswers
from jenga_msgs import Look, PlaceTower
from jenga_tower import TowerGeometry, carried
from jenga_tower.params import TowerPlace

ROBOT_ASKS = (
    PathTo,
    Go,
    Line,
    GuardedLine,
    Grip,
    Chain,
    SceneSet,
    Attach,
    Detach,
    Lock,
    WaitUnlock,
    Resume,
    TakeControl,
    ToolPoses,
    ReadState,
    Rest,
    Wake,
)


def move_tower(fakes: GameFakes, there: TowerPlace) -> None:
    """가짜 세상의 탑을 there로 옮긴다 (사람이 그 자리에 쌓았다)."""
    world = fakes.world
    D = carried(world.params.tower, there)
    world.params = replace(world.params, tower=there)
    world.geom = TowerGeometry(world.params)
    for i, T in list(world.blocks.items()):
        world.blocks[i] = D @ T


class Rehearsal:
    """리허설의 답: 로봇 물음은 시뮬레이션 로봇 모듈(진짜 길)과 가짜 세상(블록의 결과) 둘 다에 보내고 가짜 세상의 답을
    낸다. 로봇 모듈이 막거나 거절하면 그 예외가 흐름에 간다 (리허설이 찾으려는 것). 탑 자리 옮기기는 로봇 모듈의 IK 답을
    낸다. 보라와 화면은 가짜 세상만 답한다."""

    def __init__(self, real: RealAnswers, fakes: GameFakes) -> None:
        self.real = real
        self.fakes = fakes

    def answer(self, q: Ask) -> object:
        if isinstance(q, POLICY_ASKS):
            raise TypeError("정책 물음은 게임 모듈이 정책 실행기에 묻는다")
        if isinstance(q, PlaceTower):
            placed = self.real.answer(q)
            self.fakes.answer(q)
            return placed
        if isinstance(q, (Look, *SCREEN_ASKS)):
            return self.fakes.answer(q)
        if isinstance(q, ToolPoses):
            # 출발 자세의 끝점은 시뮬레이션 로봇 모듈의 FK다 (가짜 세상의 표는 젠가 쪽 공식이라 손가락 쪽이 다를 수 있다)
            return self.real.bot.answer(q)
        if isinstance(q, Grip) and q.action == "release":
            # 시뮬레이션 그리퍼는 잡은 것이 없어 컨트롤러가 쥔 것 풀기를 받지 않는다: 그 폭으로 벌리기만 보낸다
            self.real.bot.answer(Grip(action="move", width_mm=q.width_mm))
        elif isinstance(q, PathTo | Go | Line):
            # 끝점은 시뮬레이션 로봇의 것을 낸다: 솜씨는 출발 자세에 선 도구 x로 미는 손가락과 무는 쪽을 고른다. 가짜
            # 세상의 출발 자세 끝점은 젠가 쪽 공식이라 표가 고른 손목과 다를 수 있다 (12-12 리허설 14: 반대쪽 손가락으로
            # 고쳐 서는 직선이 J6 한계에 막혔다). 가짜 세상도 움직여 블록의 결과를 이어 셈한다
            moved = self.real.bot.answer(q)
            fake = self.fakes.answer(q)
            return moved if isinstance(moved, Moved) and moved.tcp is not None else fake
        elif isinstance(q, ROBOT_ASKS):
            self.real.bot.answer(q)
        return self.fakes.answer(q)
