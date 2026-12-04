"""2층 솜씨 값, 정책 0판 (0003의 5, 0004의 2): 밀기 전에는 빠르기, 더듬기 길이, 지킴이 기준을 내고, 더듬은 뒤에는
계속·그만을 정한다.

- 더듬기에서 지킴이에 서지 않았으면(기준 안) 계속 민다.
- 섰으면 시도가 남았을 때는 그만둔다 (빡빡함). 꼭 빼야 하는 블록이면 더 천천히 다시 민다.
- 처음 값은 가정이고 블록 날 기록으로 바꾼다 (명세 파일의 values). 기준의 안전 상한과 다시 미는 횟수는 게임이 지킨다.
"""

import numpy as np

from horilab_policy import PolicySpec, value
from jenga_msgs import SkillAction, SkillAnswer, SkillRequest


class SkillPolicy:
    request = SkillRequest
    answer = SkillAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        self.speed_mm_s = value(spec, "speed_mm_s")
        self.probe_mm = value(spec, "probe_mm")
        self.guard_load_change_percent = value(spec, "guard_load_change_percent")
        self.slower = value(spec, "slower")
        """꼭 빼야 하는 블록을 다시 밀 때마다 빠르기에 곱한다"""

    def decide(self, request: SkillRequest, rng: np.random.Generator) -> SkillAnswer:
        speed = self.speed_mm_s * self.slower**request.retries
        probe = request.probe
        action: SkillAction
        if probe is None:
            action = "push"
        elif not probe.tripped:
            action = "continue"
        elif request.last_attempt:
            action = "slower"
            speed *= self.slower
        else:
            action = "stop"
        return SkillAnswer(
            action=action,
            speed_mm_s=speed,
            probe_mm=self.probe_mm,
            guard_load_change_percent=self.guard_load_change_percent,
        )


def make(spec: PolicySpec) -> SkillPolicy:
    return SkillPolicy(spec)
