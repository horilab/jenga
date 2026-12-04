"""1층 고르기, 정책 0판 (0003의 5): 어느 블록을 건드릴지.

- 양옆 블록이 다 있는 가운데 블록을 먼저 본다: 위층 무게를 양옆이 받쳐 가운데가 덜 눌린다는 손 젠가의 어림이다.
- 이 판에서 앞서 더듬어 빡빡했던(지킴이에 선) 블록은 뒤로 둔다.
- 점수가 같으면 씨앗을 정한 마구 고르기로 차례를 정한다. 후보 전부를 점수와 같이 낸다.
"""

import numpy as np

from horilab_policy import PolicySpec, value
from jenga_msgs import Scored, SelectAnswer, SelectRequest


class SelectPolicy:
    request = SelectRequest
    answer = SelectAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        self.centre_with_sides = value(spec, "centre_with_sides")
        """양옆이 있는 가운데 블록에 더하는 점수"""
        self.tight_before = value(spec, "tight_before")
        """앞서 빡빡했던 블록에 더하는 점수"""

    def score(self, request: SelectRequest, key: tuple[int, int]) -> float:
        present = request.tower.slot_keys()
        layer, index = key
        score = 0.0
        if index == 0 and {(layer, -1), (layer, 1)} <= present:
            score += self.centre_with_sides
        if any(p.tripped and p.slot.key() == key for p in request.probes):
            score += self.tight_before
        return score

    def decide(self, request: SelectRequest, rng: np.random.Generator) -> SelectAnswer:
        order = rng.permutation(len(request.candidates))
        scored = [
            (self.score(request, slot.key()), int(order[i]), slot)
            for i, slot in enumerate(request.candidates)
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return SelectAnswer(ranked=[Scored(slot=slot, score=score) for score, _, slot in scored])


def make(spec: PolicySpec) -> SelectPolicy:
    return SelectPolicy(spec)
