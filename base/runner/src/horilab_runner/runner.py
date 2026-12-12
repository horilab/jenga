"""정책 실행기 (jenga 0003의 5): 정책 판을 불러 버스로 결정을 내고, 결정마다 기록을 낸다.

- 정책마다 `<응용>/policy/<이름>`에서 묻고 답한다: 물음은 정책이 받는 메시지(JSON), 답은 내는 메시지다.
- 결정마다 받은 것 전부, 낸 것, 결정 전의 난수 상태, 정책 판(`Decision`)을 `<응용>/decisions/<이름>`으로 낸다. 묻고 답은
  기록기에 가지 않아서다 (0003의 6). 그래서 나중에 같은 결정을 다시 낸다 (`horilab_policy.replay`).
- 난수는 판의 씨앗과 정책 이름으로 정한다: 같은 씨앗이면 같은 결정이다.
- 내는 정책의 명세를 `<응용>/policies`에서 답한다: 게임이 판 정보에 정책 판을 남긴다.
- 그림자 칸 (jenga 0008, 2026-12-12): 정책마다 같은 물음을 받아 결정만 내고 기록하는 정책을 붙인다 (`shadows`). 답은
  본 정책의 것만 나가고, 그림자의 결정은 그 이름의 결정 기록으로만 남는다. 그래서 학습한 판을 실물 판에서 로봇을 움직이지
  않고 견준다. 그림자가 못 정하면 판을 막지 않고 건강 경고로 남긴다.
"""

import threading
from types import TracebackType
from typing import Self

import zenoh
from pydantic import BaseModel, Field, ValidationError

from horilab_msgs import Message
from horilab_policy import Policy, PolicySpec, decide, seeded
from horilab_runtime import Module, keys


class PolicyError(RuntimeError):
    """정책이 답하지 못했다."""


class Served(Message):
    """정책 실행기가 내는 정책."""

    specs: list[PolicySpec]
    seed: int
    shadows: dict[str, list[PolicySpec]] = Field(default_factory=dict)
    """정책 이름 → 그 물음에 결정만 내고 기록하는 그림자 정책들"""


class _Served:
    def __init__(self, policy: Policy, seed: int) -> None:
        self.policy = policy
        self.rng = seeded(seed, policy.spec.name)
        self.n = 0
        self.lock = threading.Lock()


class Runner:
    """모듈 안에서 정책들을 버스에 내놓는다. `with` 문 동안 답한다."""

    def __init__(
        self,
        module: Module,
        policies: list[Policy],
        *,
        seed: int,
        shadows: dict[str, list[Policy]] | None = None,
    ) -> None:
        shadows = shadows or {}
        names = [p.spec.name for p in policies] + [
            s.spec.name for group in shadows.values() for s in group
        ]
        if len(set(names)) != len(names):
            raise ValueError(f"정책 이름이 겹친다: {names}")
        for name in names:
            keys.check_name(name)
        mains = {p.spec.name: p for p in policies}
        for name, group in shadows.items():
            if name not in mains:
                raise ValueError(f"그림자를 붙일 정책 {name}이 없다: {sorted(mains)}")
            for s in group:
                if s.request is not mains[name].request:
                    raise ValueError(
                        f"그림자 {s.spec.name}은 {name}과 같은 물음({mains[name].request.__name__})을 받아야 한다"
                    )
        self.module = module
        self.seed = seed
        self.served = [_Served(p, seed) for p in policies]
        self.shadows = {name: [_Served(s, seed) for s in group] for name, group in shadows.items()}
        self._queryables: list[zenoh.Queryable[None]] = []

    def __enter__(self) -> Self:
        session = self.module.session
        for served in self.served:
            key = keys.policy(self.module.app, served.policy.spec.name)
            self._queryables.append(
                session.declare_queryable(key, lambda q, s=served: self._answer(s, q))
            )
        listing = Served(
            specs=[s.policy.spec for s in self.served],
            seed=self.seed,
            shadows={name: [s.policy.spec for s in group] for name, group in self.shadows.items()},
        )
        self._queryables.append(
            session.declare_queryable(
                keys.policies(self.module.app),
                lambda q: q.reply(q.key_expr, listing.model_dump_json()),
            )
        )
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for queryable in self._queryables:
            queryable.undeclare()
        self._queryables = []

    def _answer(self, served: _Served, query: zenoh.Query) -> None:
        policy = served.policy
        try:
            payload = query.payload
            if payload is None:
                raise ValueError("물음에 내용이 없다")
            request = policy.request.model_validate_json(payload.to_bytes())
            with served.lock:
                served.n += 1
                answer, record = decide(policy, request, served.rng, served.n)
        except (ValidationError, ValueError, TypeError) as error:
            query.reply_err(f"{policy.spec.name}: {error}")
            return
        query.reply(query.key_expr, answer.model_dump_json())
        self.module.publish(keys.decisions(self.module.app, policy.spec.name), record)
        for shadow in self.shadows.get(policy.spec.name, []):
            name = shadow.policy.spec.name
            try:
                with shadow.lock:
                    shadow.n += 1
                    _, kept = decide(shadow.policy, request, shadow.rng, shadow.n)
            except (ValidationError, ValueError, TypeError) as error:
                self.module.health("warning", f"그림자 {name}: {error}")
                continue
            self.module.publish(keys.decisions(self.module.app, name), kept)


def ask[A: BaseModel](
    session: zenoh.Session,
    app: str,
    name: str,
    request: Message,
    answer: type[A],
    *,
    timeout_s: float = 5.0,
) -> A:
    """정책에 묻는다 (게임 쪽). 답이 없거나 정책이 거절하면 `PolicyError`다."""
    replies = session.get(
        keys.policy(app, name), payload=request.model_dump_json(), timeout=timeout_s
    )
    for reply in replies:
        if reply.ok is not None:
            return answer.model_validate_json(reply.ok.payload.to_bytes())
        raise PolicyError(reply.err.payload.to_string() if reply.err is not None else "답이 틀렸다")
    raise PolicyError(f"{name} 정책이 {timeout_s:g}초 안에 답하지 않았다")


def served(session: zenoh.Session, app: str, *, timeout_s: float = 5.0) -> Served:
    """정책 실행기가 내는 정책의 명세와 씨앗을 묻는다. 답이 없으면 `PolicyError`다."""
    for reply in session.get(keys.policies(app), timeout=timeout_s):
        if reply.ok is not None:
            return Served.model_validate_json(reply.ok.payload.to_bytes())
    raise PolicyError(f"정책 실행기가 {timeout_s:g}초 안에 답하지 않았다")
