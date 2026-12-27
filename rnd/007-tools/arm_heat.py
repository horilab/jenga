"""팔의 열 (갈래 007, 2026-12-28): 12-27 밤 판은 과열로 끝났다.

도구를 주고받는 자리에서 사람을 기다린 22분이 J3이 받은 열의 77 %였다. 그 자리의 J3 부하는 낮 판(run4)에 4.8 %, 밤 판(run5b)에 14.4 %였다.
목표도 읽은 각도 0.02° 안에서 같았다. 중력 쪽으로 가다 서면 마찰이 무게를 받쳐 주고(4.8), 지나쳤다가 되밀려 서면 서보가 마찰까지 이기고 버틴다
(14.4). 열은 부하의 제곱이라 아홉 배다. 45 °C에서 기다리기 시작해 100초 만에 보호 정지가 났고(50 °C), 그 뒤에도 힘을 준 채 서서 64 °C까지 올랐다.
사람도 곁(Claude)도 그것을 몰랐다.

- `ease`: 기다리기 앞에, 무게를 버티는 관절(J2, J3)을 조금 움직여 부하가 준 쪽에 다시 선다. 어느 쪽이 중력 쪽인지는 셈하지 않고 재서 안다.
- `Watch`: 기다리는 동안 온도가 단계를 넘거나 보호 정지가 나면 바로 말한다.
- 일 사이에 뜨거우면 쉬러 가서 식히는 것은 `horilab_robot.heat_gate`다 (`push_tower.Play.cool`).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

HEAVY = (1, 2)
"""무게를 버티는 관절 (J2, J3)"""
NUDGE_DEG = 0.6
"""다시 설 때 움직이는 양: 끝점으로 2 ~ 3 mm다"""
TIRED_PERCENT = 7.0
"""부하가 이보다 작으면 그대로 둔다. 이만큼으로 오래 서면 바탕보다 9 °C쯤 위에서 멈춘다 (horibot 0032의 열 모형)"""
EASED = 0.7
"""부하가 이 몫 밑으로 줄어야 나아진 것으로 본다"""
TELL_C = (42.0, 45.0, 48.0)
"""이 온도를 넘을 때마다 한 번 말한다. 45가 컨트롤러의 알림 기준, 50이 보호 정지다"""

Load = Callable[[], Sequence[float] | None]
"""선 팔의 관절마다의 부하 [%]. 못 읽으면 None이다"""


@dataclass(frozen=True)
class Eased:
    """다시 서기 앞뒤의 부하 [%]."""

    before: tuple[float, ...]
    after: tuple[float, ...]

    def __str__(self) -> str:
        parts = (f"J{j + 1} {self.before[j]:+.1f} → {self.after[j]:+.1f} %" for j in HEAVY)
        return ", ".join(parts)


def ease(q_deg: Sequence[float], load: Load, go: Callable[[list[float]], None]) -> Eased | None:
    """무게를 버티는 관절을 차례로 이쪽저쪽 조금 움직여 부하가 준 쪽에 둔다. 두 쪽 다 나아지지 않으면 제자리로 온다. 이미 덜 힘들게 서 있거나 부하를
    못 읽으면 움직이지 않는다 (None)."""
    q = list(q_deg)
    first = load()
    if first is None or all(abs(first[j]) < TIRED_PERCENT for j in HEAVY):
        return None
    now = first
    for j in HEAVY:
        if abs(now[j]) < TIRED_PERCENT:
            continue
        for side in (1, -1):
            there = [v + side * NUDGE_DEG if k == j else v for k, v in enumerate(q)]
            go(there)
            got = load()
            if got is None:
                return Eased(tuple(first), tuple(now))
            if abs(got[j]) <= EASED * abs(now[j]):
                q, now = there, got
                break
        else:
            go(q)
            now = load() or now
    return Eased(tuple(first), tuple(now))


class Watch:
    """팔이 서서 사람을 기다리는 동안 곁에서 보는 눈. 움직이게 하지는 않는다: 사람이 팔에 손을 대고 있을 수 있다."""

    def __init__(
        self,
        read: Callable[[], tuple[tuple[int, float], str]],
        say: Callable[[str], None],
        every_s: float = 5.0,
    ) -> None:
        self.read, self.say, self.every_s = read, say, every_s
        """read: ((가장 뜨거운 관절 번호, 그 온도), 보호 정지의 까닭이나 빈 글)"""
        self.told = 0.0
        self.stopped = ""
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def look(self) -> None:
        (joint, c), stopped = self.read()
        level = max((t for t in TELL_C if c >= t), default=0.0)
        if level > self.told:
            self.say(f"팔이 뜨거워진다: J{joint} {c:.0f}°C (45 °C에서 알리고 50 °C면 보호 정지다)")
            self.told = level
        elif c < TELL_C[0] - 1.0:
            self.told = 0.0
        if stopped and not self.stopped:
            self.say(f"보호 정지가 났다: {stopped}. 사람이 풀 때까지 팔은 힘을 준 채 서 있다")
        self.stopped = stopped

    def __enter__(self) -> Watch:
        self._done.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._done.wait(self.every_s):
            try:
                self.look()
            except Exception as error:  # 보는 눈이 죽어도 판은 간다
                self.say(f"팔의 온도를 못 읽었다: {type(error).__name__} {error}")
                return
