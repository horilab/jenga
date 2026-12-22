"""리허설에 일부러 넣는 고장 (갈래 007, 2026-12-22): 실물 판을 끝냈거나 끝낼 수 있던 것들. 그래도 판이 끝까지 가는지 본다.

--faults 에 쉼표로 적는다. `이름:번호`는 그 번호째에 한 번 난다 (1부터).

| 이름 | 고장 | 실물에서 |
|---|---|---|
| `wake` | 일어나기가 한 번 거절된다 (서보 답이 깨짐) | 12-22 22:56 판이 여기서 끝났다 |
| `look:N` | N번째 보기를 인식이 못 한다 | 12-12 판 (카메라·인식 오류) |
| `blind` | 인식이 블록을 하나도 못 본다 (탑이 하얗게 날아감) | 12-12·13 판의 둘레 04 ~ 07 |
| `ghost` | 보기마다 탑 속에 없는 블록을 하나 읽는다 | 12-22 22:20 판 |
| `frames:N` | N번째로 찍는 장이 오지 않는다 | 카메라 파이의 끊김 |
| `move:N` | N번째 움직임의 길이 막힌다 | 거의 모든 판 |
| `refuse:N` | N번째 움직임이 거절된다 | |
| `drop:N` | N번째로 문 것이 문 채가 아니라고 나온다 | 12-13·12-22 판이 여기서 끝났다 |
| `slow` | 고장이 아니라, 사진마다 실물만큼 걸리게 한다 (LOOK_S, SHOT_S) | 한 판의 시간을 잴 때 |
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from horilab_msgs import Pose
from horilab_robot import Blocked, Grip, Gripped, GuardedLine, Line, PathTo, Refused, Wake
from jenga_msgs import Block, Look, Seen
from jenga_skills import LookFailed

BROKEN = "상태를 읽지 못했다: j1: 서보 1: 응답이 깨졌다"
LOOK_S = 3.3
"""보기 한 번 (장과 인식): 12-13·12-22 실물 판의 가운데 값"""
SHOT_S = 1.0
"""깊이·표식 장 한 번. 어림이다: 실물에서 잰 적이 없다 (장은 1초에 5장이고 한 번에 2장 남짓 받는다)"""


class Faults:
    def __init__(self, text: str, say: Callable[[str], None]) -> None:
        self.at: dict[str, set[int]] = {}
        for part in filter(None, text.split(",")):
            name, _, n = part.partition(":")
            self.at.setdefault(name, set()).add(int(n or 0))
        self.n: Counter[str] = Counter()
        self.say = say

    def due(self, name: str) -> bool:
        """그 고장이 날 차례인지."""
        self.n[name] += 1
        now = self.n[name] in self.at.get(name, ())
        if now:
            self.say(f"[고장 넣음] {name}:{self.n[name]}")
        return now

    def robot(self, answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def respond(q: Any) -> Any:
            if isinstance(q, Wake) and "wake" in self.at:
                self.at.pop("wake")
                self.say("[고장 넣음] wake")
                raise Refused(q, "bad_state", BROKEN)
            if isinstance(q, PathTo | Line | GuardedLine):
                blocked, refused = self.due("move"), self.due("refuse")
                if blocked:
                    raise Blocked(q, "일부러 막음")
                if refused:
                    raise Refused(q, "failed", "일부러 거절함")
            reply = answer(q)
            if isinstance(q, Grip) and q.action in ("close", "expand") and self.due("drop"):
                assert isinstance(reply, Gripped)
                return reply.model_copy(update={"holding": False})
            return reply

        return respond

    def look(self, answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def respond(q: Any) -> Any:
            if not isinstance(q, Look):
                return answer(q)
            if "slow" in self.at:
                time.sleep(LOOK_S)
            if self.due("look"):
                raise LookFailed("일부러 못 봄")
            seen = answer(q)
            assert isinstance(seen, Seen)
            blocks = [] if "blind" in self.at else list(seen.blocks)
            if "ghost" in self.at and blocks:
                T = blocks[len(blocks) // 2].pose.to_matrix()
                T[:3, 3] += T[:3, 1] * 9e-3 + [0.0, 0.0, 5e-3]
                blocks.append(Block(pose=Pose.from_matrix(T), confidence=0.2))
            return seen.model_copy(update={"blocks": blocks})

        return respond

    def shots(self, take: Callable[[int, str], Any]) -> Callable[[int, str], Any]:
        def shoot(count: int, tag: str) -> Any:
            if "slow" in self.at:
                time.sleep(SHOT_S)
            if self.due("frames"):
                raise RuntimeError(f"장이 오지 않았다: {tag} (일부러)")
            return take(count, tag)

        return shoot
