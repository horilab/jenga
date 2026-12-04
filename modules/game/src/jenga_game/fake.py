"""가짜 사람 (0003의 8): 잠금이 걸리면 사람이 하는 일을 가짜 세상에 한다. 시험과, 가짜 셋으로 도는 게임 모듈이 쓴다."""

from jenga_game.stacking import REFILL, SIDE_FIRST, STRAIGHTEN, TIDY
from jenga_skills.fake import Fakes
from jenga_tower import JengaParams

PICK_AREA_FULL = 5
"""가짜 집는 자리에 한 번에 들어가는 블록 수"""


class FakeHuman:
    """잠금의 까닭대로 가짜 세상에 한다: 집는 자리 채우기, 흩어진 블록 치우기, 탑 반듯하게 하기, 맨 위층의 가운데
    블록 치우기."""

    def __init__(self, fakes: Fakes, supply: int) -> None:
        self.fakes = fakes
        self.supply = supply
        """아직 집는 자리에 두지 않은 블록 수"""
        self.refills = 0
        self.topple_on_refill: dict[int, int] = {}
        """몇 번째 채우기에서 몇 층부터 탑을 쳐서 무너뜨리는지 (시험)"""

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


def fake_setup(params: JengaParams) -> tuple[Fakes, FakeHuman]:
    """빈 탑과 블록 한 벌: 집는 자리에 다섯, 나머지는 사람 손에 (게임 모듈의 가짜 셋)."""
    fakes = Fakes(params)
    fakes.world.fill_pick_area(PICK_AREA_FULL)
    human = FakeHuman(fakes, supply=params.tower.layers * 3 - PICK_AREA_FULL)
    fakes.robot.human = human
    return fakes, human
