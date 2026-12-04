"""규칙 엔진 (0004의 6): 규칙 묶음(`params/rules/<이름>.toml`)을 읽어 판정한다. 계산만 한다.

게임 흐름, 정책, 시뮬레이션의 사람 흉내는 여기에 묻기만 한다: 뺄 수 있는 블록, 이번 차례에 건드릴 수 있는 블록, 남은
시도 수와 이번 블록을 꼭 빼야 하는지, 진 쪽. 규칙이 바뀌어도 그 코드는 그대로다.

- 엔진이 아는 갈래만 받는다 (`load_rules`가 모르는 값을 거절한다). 새 규칙은 엔진에 갈래를 더하고 묶음의 판을 올린다.
- 진 쪽은 늘 그때 차례인 쪽이다 (0004의 5): 무너짐, 건드릴 블록이 없음, 꼭 빼야 할 블록을 못 뺌, 로봇이 놓을 곳이나
  다시 집을 블록을 찾지 못함.
"""

import hashlib
import json
import tomllib
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from jenga_msgs import TowerState

Side = Literal["human", "robot"]
SIDES: tuple[Side, ...] = ("human", "robot")

LossReason = Literal["collapse", "no_candidate", "no_reach", "stuck", "no_place", "lost_block"]
"""진 까닭: collapse 무너짐(블록이 탑에서 떨어짐), no_candidate 더 건드릴 블록이 없음, no_reach 로봇이 빼는 자세가 있는
블록이 없음, stuck 꼭 빼야 할 블록을 끝내 못 뺌, no_place 로봇이 놓을 평평한 곳을 못 찾음, lost_block 로봇이 놓친 블록을
다시 집지 못함."""

KNOWN = {
    "abandoned": {"leave"},
    "where": {"anywhere"},
    "collapse": {"any_block"},
    "no_candidate": {"lose"},
}
"""엔진이 아는 갈래"""


class RuleError(ValueError):
    """규칙 묶음이 틀렸거나 엔진이 모르는 규칙이다."""


class RuleViolation(RuntimeError):
    """규칙이 허락하지 않는 수다 (흐름이 틀렸다)."""


@dataclass(frozen=True)
class RuleSet:
    """규칙 묶음 하나 (0004의 6)."""

    name: str
    version: int
    layers: int
    remove: dict[Side, tuple[int, int]]
    """쪽마다 뺄 수 있는 층 [처음, 끝]"""
    attempt_limit: int
    abandoned: str
    where: str
    collapse: str
    no_candidate: str
    time_limit_s: float

    @property
    def label(self) -> str:
        """이름과 판 (`normal@1`): 정책 명세와 학습 데이터에 적는다."""
        return f"{self.name}@{self.version}"

    def values(self) -> dict[str, Any]:
        """값 전부 (판 정보에 남긴다)."""
        return asdict(self)

    def fingerprint(self) -> str:
        """값 전부의 지문 (SHA-256 앞 8자리)."""
        text = json.dumps(self.values(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()[:8]


def _known(key: str, value: str) -> str:
    if value not in KNOWN[key]:
        raise RuleError(
            f"{key} = {value!r}는 엔진이 모르는 규칙이다 (아는 것: {sorted(KNOWN[key])})"
        )
    return value


def parse_rules(data: dict[str, Any]) -> RuleSet:
    """TOML을 읽은 dict에서."""
    try:
        layers = int(data["layers"])
        remove: dict[Side, tuple[int, int]] = {}
        for side in SIDES:
            lo, hi = (int(v) for v in data["remove"][side])
            if not 1 <= lo <= hi < layers:
                raise RuleError(
                    f"remove.{side}는 1 ≤ 처음 ≤ 끝 < 층 수({layers})여야 한다: {[lo, hi]}"
                )
            remove[side] = (lo, hi)
        rules = RuleSet(
            name=str(data["name"]),
            version=int(data["version"]),
            layers=layers,
            remove=remove,
            attempt_limit=int(data["attempts"]["limit"]),
            abandoned=_known("abandoned", str(data["attempts"]["abandoned"])),
            where=_known("where", str(data["place"]["where"])),
            collapse=_known("collapse", str(data["end"]["collapse"])),
            no_candidate=_known("no_candidate", str(data["end"]["no_candidate"])),
            time_limit_s=float(data["end"]["time_limit_s"]),
        )
    except (KeyError, TypeError) as error:
        raise RuleError(f"규칙 묶음에 빠지거나 틀린 값이 있다: {error}") from error
    if rules.attempt_limit < 1:
        raise RuleError("attempts.limit는 1 이상이다")
    if rules.time_limit_s != 0:
        raise RuleError("차례의 시간 제한은 아직 엔진에 없다 (time_limit_s = 0)")
    return rules


def load_rules(path: Path) -> RuleSet:
    """규칙 묶음 파일에서."""
    return parse_rules(tomllib.loads(path.read_text(encoding="utf-8")))


@dataclass
class Turn:
    """한 차례의 시도 기록 (0004의 2)."""

    side: Side
    touched: list[tuple[int, int]] = field(default_factory=list)
    """건드린 블록의 자리 (층, 자리), 건드린 차례대로"""
    extracted: tuple[int, int] | None = None
    """뺀 블록의 자리"""


@dataclass(frozen=True)
class Loss:
    """판정: 진 쪽과 까닭."""

    loser: Side
    reason: LossReason


class RuleEngine:
    """규칙 묶음 하나로 판정한다."""

    def __init__(self, rules: RuleSet) -> None:
        self.rules = rules

    def removable(self, side: Side, tower: TowerState) -> list[tuple[int, int]]:
        """뺄 수 있는 블록: 그 쪽이 뺄 수 있는 층의 자리에 있는 블록. 탑 위에 올려놓은 블록은 자리가 없어 들지 않는다."""
        lo, hi = self.rules.remove[side]
        return sorted(key for key in tower.slot_keys() if lo <= key[0] <= hi)

    def candidates(
        self,
        turn: Turn,
        tower: TowerState,
        reachable: Collection[tuple[int, int]] | None = None,
    ) -> list[tuple[int, int]]:
        """이번 차례에 건드릴 수 있는 블록: 뺄 수 있는 블록 가운데 이번 차례에 건드리지 않은 것. 시도가 다 찼거나 이미
        뺐으면 없다. reachable을 주면(로봇: 자세 표에 밀고 잡는 자세가 있는 자리) 그 안에서만."""
        if turn.extracted is not None or self.attempts_left(turn) == 0:
            return []
        out = [k for k in self.removable(turn.side, tower) if k not in turn.touched]
        if reachable is not None:
            out = [k for k in out if k in reachable]
        return out

    def attempts_left(self, turn: Turn) -> int:
        """이번 차례에 더 건드려 볼 수 있는 블록 수."""
        return max(0, self.rules.attempt_limit - len(turn.touched))

    def last_attempt(self, turn: Turn) -> bool:
        """다음에 건드리는 블록이 꼭 빼야 하는 블록인지 (남은 시도가 하나)."""
        return self.attempts_left(turn) == 1

    def touch(self, turn: Turn, key: tuple[int, int], tower: TowerState) -> bool:
        """블록을 건드린다 (손가락이 끝면에 닿은 때, 0003의 2). 그 블록을 꼭 빼야 하면 참이다."""
        if key not in self.candidates(turn, tower):
            raise RuleViolation(f"{key}는 이번 차례에 건드릴 수 없다")
        must = self.last_attempt(turn)
        turn.touched.append(key)
        return must

    def may_abandon(self, turn: Turn) -> bool:
        """지금 건드린 블록을 그만둘 수 있는지: 꼭 빼야 하는 블록이 아니면 된다 (그만둔 블록은 밀린 채로 둔다)."""
        return (
            bool(turn.touched)
            and turn.extracted is None
            and len(turn.touched) < self.rules.attempt_limit
        )

    def extract(self, turn: Turn) -> None:
        """지금 건드린 블록을 뺐다."""
        if not turn.touched or turn.extracted is not None:
            raise RuleViolation("뺄 블록을 건드리지 않았거나 이미 뺐다")
        turn.extracted = turn.touched[-1]

    def stuck_without_candidates(
        self,
        turn: Turn,
        tower: TowerState,
        reachable: Collection[tuple[int, int]] | None = None,
    ) -> Loss | None:
        """블록을 아직 빼지 않았는데 더 건드릴 블록이 없으면 진다 (0004의 2, 5). 로봇이 뺄 수 있는 블록은 있는데 빼는
        자세가 있는 블록이 하나도 없으면 no_reach다."""
        if turn.extracted is not None or self.candidates(turn, tower, reachable):
            return None
        if self.attempts_left(turn) == 0:
            return None  # 꼭 빼야 할 블록을 미는 중이다
        if reachable is not None and self.candidates(turn, tower):
            return Loss(turn.side, "no_reach")
        return Loss(turn.side, "no_candidate")

    def lose(self, turn: Turn, reason: LossReason) -> Loss:
        """그 일로 진다: 늘 그때 차례인 쪽이다 (0004의 5)."""
        return Loss(turn.side, reason)
