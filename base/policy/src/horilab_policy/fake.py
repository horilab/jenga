"""시험용 정책: 받은 수에 난수 하나를 더해 낸다 (실행기와 다시 내기 시험)."""

from typing import Annotated

import numpy as np
from pydantic import Field

from horilab_msgs import Message
from horilab_policy.contract import PolicySpec


class Number(Message):
    value: float


class Noisy(Message):
    value: float
    noise: Annotated[float, Field(ge=0.0, lt=1.0)]


class AddNoise:
    """value + 난수 (0~1)."""

    request = Number
    answer = Noisy

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec

    def decide(self, request: Number, rng: np.random.Generator) -> Noisy:
        noise = float(rng.random())
        return Noisy(value=request.value + noise, noise=noise)


def make(spec: PolicySpec) -> AddNoise:
    return AddNoise(spec)
