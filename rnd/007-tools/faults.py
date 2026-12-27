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
| `drop:N` | N번째로 문 도구를 못 물었다고 나온다 (손가락에는 걸려 있다) | 12-22 판이 여기서 도구를 떨어뜨렸다 |
| `slip:N` | 약하게 물고 당기는 걸음 가운데 N번째에서 블록이 손가락을 빠진다 (--light) | 해 본 적 없다 |
| `miss:N` | N번째 건네받기에서 사람이 도구를 끼우지 않고 누른다 | |
| `slow` | 고장이 아니라, 사진마다 실물만큼 걸리게 한다 (LOOK_S, SHOT_S) | 한 판의 시간을 잴 때 |
| `hands:S` | 고장이 아니라, 사람이 도구를 끼우는 데 S초 걸리게 한다 (`push_tower.pretend`) | 12-27 판의 첫 도구는 16초 |
| `stop:N` | N번째 움직임 앞에서 끄기 신호를 받는다 | 늦어서 그만하는 판 |
| `last:N` | N번째 움직임 앞에서 "하던 블록까지만"을 받는다 | 늦어서 그만하는 판 |
| `pause:N` | N번째 움직임 앞에서 곁(Claude)이 끼어든다 (`desk`) | 사진이 이상할 때 |
| `die:N`, `dying:N` | N번째 움직임 앞에서, 또는 도는 동안 프로그램이 죽는다 | 코드의 실수 |
| `press:N`, `pressing:N` | N번째 움직임 앞에서, 또는 도는 동안 사람이 멈춤(게임패드 B)을 누른다 | |
| `trip:N`, `tripping:N` | N번째 움직임 앞에서, 또는 도는 동안 서보 하나가 과부하가 되어 보호 정지가 난다 | |
| `fall:N` | N번째 움직임 앞에서 문 블록 위의 층들이 무너진다 (`fall@뺐다:2`: 둘째로 뺀 때) | 12-23 두 판 |

뒤의 일곱은 번호 대신 `이름@글:번호`로도 쓴다: 판이 그 글이 든 말을 그 번호째 할 때다 (번호가 없으면 첫 번째, 빈칸은 _로 쓴다).
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from horilab_msgs import Pose
from horilab_robot import Blocked, GuardedLine, Line, PathTo, Refused, Wake
from jenga_msgs import Block, Look, Seen
from jenga_skills import LookFailed

BROKEN = "상태를 읽지 못했다: j1: 서보 1: 응답이 깨졌다"
LOOK_S = 3.3
"""보기 한 번 (장과 인식): 12-13·12-22 실물 판의 가운데 값"""
SHOT_S = 1.0
"""깊이·표식 장 한 번. 어림이다: 실물에서 잰 적이 없다 (장은 1초에 5장이고 한 번에 2장 남짓 받는다)"""
ENDS = ("stop", "last", "pause", "die", "press", "trip", "fall")
"""움직임 앞에서 나는 것"""
MIDST = {"dying": "die", "pressing": "press", "tripping": "trip"}
"""움직임이 도는 동안 나는 것 → 하는 일"""
MIDST_S = 0.05
"""움직임을 보내고 이만큼 뒤 [s] (리허설은 빨리 돌아 움직임 하나가 몇 백 ms다)"""


class Faults:
    def __init__(self, text: str, say: Callable[[str], None]) -> None:
        self.at: dict[str, set[int]] = {}
        self.when: dict[tuple[str, str], int] = {}
        """(고장, 글) → 그 글이 든 말의 몇 번째에"""
        for part in filter(None, text.split(",")):
            name, _, n = part.partition(":")
            name, _, words = name.partition("@")
            if words:
                self.when[(name, words.replace("_", " "))] = int(n or 1)
            else:
                self.at.setdefault(name, set()).add(int(n or 0))
        self.n: Counter[str] = Counter()
        self.say = say
        self.do: dict[str, Callable[[], None]] = {}
        """ENDS의 일을 하는 것 (프로그램과 그 바깥을 아는 쪽이 넣는다)"""

    def said(self, text: str) -> None:
        """판이 말했다."""
        for (name, words), k in self.when.items():
            if words in text:
                self.n[f"{name}@{words}"] += 1
                if self.n[f"{name}@{words}"] == k:
                    self.say(f"[고장 넣음] {name}: {text!r}")
                    self.do[name]()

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
                for name in ENDS:
                    if self.due(name):
                        self.do[name]()
                for name, act in MIDST.items():
                    if self.due(name):
                        threading.Timer(MIDST_S, self.do[act]).start()
                blocked, refused = self.due("move"), self.due("refuse")
                if blocked:
                    raise Blocked(q, "일부러 막음")
                if refused:
                    raise Refused(q, "failed", "일부러 거절함")
            return answer(q)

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
