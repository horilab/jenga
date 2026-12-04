"""정책 약속 (jenga 0003의 5): 층마다 정책이 받는 것과 내는 것, 판, 명세, 결정 기록.

- 정책은 계산만 한다: 받은 것과 난수만으로 낸다. 통신과 기록은 정책 실행기(horilab_runner)가 한다 (경계 7).
- 명세 파일(`<이름>.toml`)이 정책의 이름, 층, 판, 만드는 함수, 규칙 묶음, 값을 담는다. 손으로 짠 정책은 판 "0"이다.
- 결정마다 받은 것 전부, 낸 것, 결정 전의 난수 상태, 판을 남긴다. 그래서 같은 판의 정책으로 같은 결정을 다시 낸다
  (`replay`).
"""

import importlib
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import numpy as np
from pydantic import Field, JsonValue

from horilab_msgs import Message

Tier = Literal[1, 2, 3]
"""정책의 층 (horibot 0046의 2층 약속): 1 고르기, 2 솜씨 값, 3 흐름 목표"""


class PolicySpec(Message):
    """정책 명세."""

    name: str
    """정책 이름: 키의 한 마디가 된다 (`<응용>/policy/<이름>`)"""
    tier: Tier
    version: str
    """판: 손으로 짠 것은 "0", 학습한 것은 보관소의 판"""
    entry: str
    """명세를 받아 정책을 만드는 함수 (`패키지.모듈:함수`)"""
    rules: str | None = None
    """규칙 묶음 (`normal@1`). 묶음마다 따로 학습하고 평가한다 (jenga 0004의 6)"""
    values: dict[str, JsonValue] = Field(default_factory=dict)
    """정책의 값 (손으로 짠 정책의 처음 값은 가정이다)"""


class Policy(Protocol):
    """정책 하나. `decide`는 받은 것과 난수만으로 낸다."""

    spec: PolicySpec
    request: type[Message]
    """받는 메시지 타입"""
    answer: type[Message]
    """내는 메시지 타입"""

    def decide(self, request: Any, rng: np.random.Generator) -> Message: ...


class Decision(Message):
    """결정 하나의 기록."""

    policy: str
    version: str
    tier: Tier
    n: Annotated[int, Field(ge=1)]
    """이 정책이 낸 결정의 차례"""
    request: JsonValue
    answer: JsonValue
    rng: JsonValue
    """결정 전의 난수 상태 (numpy 비트 생성기의 상태)"""


def value(spec: PolicySpec, key: str, default: float | None = None) -> float:
    """명세의 숫자 값. 없으면 default이고, default도 없거나 숫자가 아니면 ValueError다."""
    found = spec.values.get(key, default)
    if isinstance(found, bool) or not isinstance(found, int | float):
        raise ValueError(f"{spec.name}의 values.{key}는 숫자여야 한다: {found!r}")
    return float(found)


def load_spec(path: Path) -> PolicySpec:
    """명세 파일에서."""
    return PolicySpec.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def make_policy(spec: PolicySpec) -> Policy:
    """명세의 만드는 함수로 정책을 만든다."""
    module, _, function = spec.entry.partition(":")
    if not module or not function:
        raise ValueError(f"entry는 `패키지.모듈:함수`다: {spec.entry!r}")
    policy: Policy = getattr(importlib.import_module(module), function)(spec)
    return policy


def decide(
    policy: Policy, request: Message, rng: np.random.Generator, n: int
) -> tuple[Message, Decision]:
    """결정을 내고 그 기록을 만든다."""
    state: JsonValue = dict(rng.bit_generator.state)
    answer = policy.decide(request, rng)
    if not isinstance(answer, policy.answer):
        raise TypeError(
            f"{policy.spec.name}이 {type(answer).__name__}을 냈다 ({policy.answer.__name__}이어야 한다)"
        )
    record = Decision(
        policy=policy.spec.name,
        version=policy.spec.version,
        tier=policy.spec.tier,
        n=n,
        request=request.model_dump(mode="json"),
        answer=answer.model_dump(mode="json"),
        rng=state,
    )
    return answer, record


def replay(policy: Policy, record: Decision) -> Message:
    """기록한 결정을 같은 받은 것과 난수 상태로 다시 낸다. 같은 판이면 같은 것이 나와야 한다."""
    if (policy.spec.name, policy.spec.version) != (record.policy, record.version):
        raise ValueError(
            f"판이 다르다: {policy.spec.name}@{policy.spec.version}, 기록은 {record.policy}@{record.version}"
        )
    rng = np.random.Generator(np.random.PCG64())
    if not isinstance(record.rng, dict):
        raise ValueError("기록의 난수 상태가 틀렸다")
    rng.bit_generator.state = record.rng
    return policy.decide(policy.request.model_validate(record.request), rng)


def seeded(seed: int, name: str) -> np.random.Generator:
    """판의 씨앗과 정책 이름으로 정한 난수 생성기: 정책마다 따로 돌고, 같은 씨앗이면 같다."""
    return np.random.Generator(np.random.PCG64([seed, *name.encode()]))
