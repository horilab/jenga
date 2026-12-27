"""당기기의 값 망이 보는 칸과 고르는 손짓 (갈래 008).

트윈의 연습(`pull_learn.py`)과 실물 판 프로그램의 당기기가 이 한 벌을 같이 쓴다. 따로 적으면 한쪽이 달라져도 모른 채 견주게 된다 (12-27에 두 코드가
다섯 곳 달랐다). 물리도 카메라도 모르고, 읽은 값을 받아 할 움직임만 낸다.

    pull = Pull(layer, side, bitten, above, flex)      # 막 물었다
    pull.saw(None, rise, tilt)                         # 오므린 뒤 처음 본 것
    while not done:
        act = policy.pick(pull.cells(), pull.mask(), rng)
        order = pull.order(act)                        # 이대로 움직이고
        pull.saw(faces, rise, tilt)                    # 다시 본 것을 넣는다
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

ACTS = (
    "곧게",
    "맞추고",
    "낮추며",
    "높이며",
    "흔들며",
    "도로 넣고 낮추기",
    "도로 넣고 높이기",
    "끝까지 한 번에",
    "놓기",
    "각 되돌리기",
    "끝을 들며",
    "끝을 숙이며",
    "도로 넣고 각 되돌리기",
)
STRAIGHT, LEVEL, LOWER, HIGHER, SHAKE, BACK_LOW, BACK_HIGH, REST, LET_GO = range(9)
SQUARE, NOSE_UP, NOSE_DOWN, BACK_SQUARE = range(9, 13)
FACES: tuple[str, ...] = ("+1 out", "+1 mid", "-1 out", "-1 mid")
"""따라온 양을 읽는 면 (갈래 007 `tower_grip.FACES`): 바로 위(+1)·아래(-1)층의 끝면 가운데 당기는 쪽(out) 블록과 가운데(mid) 블록. 반대쪽 끝은
안 보이고, 두 층 떨어진 층은 실물 장에서 거의 안 읽혔다"""
CELLS = (
    "sent",
    "left",
    "rise",
    "nudge",
    "tries",
    "run",
    *(f"now {n}" for n in FACES),
    *(f"saw {n}" for n in FACES),
    *(f"sum {n}" for n in FACES),
    "layer",
    "side",
    "bitten",
    "above",
    "flex",
    "saw flex",
    "stops",
    "tilt",
    "rolled",
)
"""값 망이 보는 칸 [mm]: 당긴 길이, 남은 길이, 블록의 나온 끝이 뜬 양, 손을 높인 양(낮추면 음수), 도로 넣은 횟수, 이번 걸음, 면마다 이번에 따라온
양·읽혔는지·도로 넣은 뒤로 따라온 합, 층, 자리(손 쪽 가장자리 -1, 가운데 0, 먼 가장자리 +1), 물 때 나와 있던 양, 밀며 위층이 간 양과 끝의 휨, 선 횟수, 블록의
나온 끝이 물기 전보다 들린 각과 손을 돌려 든 각 [°]. 면마다의 양에는 손이 셈한 만큼 가지 못한 양이 같이 들어 있다: 당기는 힘을 눈으로 재는 셈이다"""
FROM_PUSH = ("above", "flex", "saw flex")
"""밀 때 본 칸. 앞 판에서 밀어 둔 블록을 빼면 비어 있다 (위층이 간 양 0, 휨은 안 읽힘)"""
LENGTH_MM, FREE_MM = 75.0, 70.0
"""블록의 길이와, 처음 자리에서 이만큼 나오면 탑에서 다 빠진 것으로 본다"""
STOPS_MM, LAST_STOP_MM, HALF_WAY_MM = (3.0, 4.0, 4.0, 4.0), 5.0, 25.0
"""서서 보는 걸음 (갈래 007 `tower_grip`의 같은 이름): 탑 안에 남은 길이가 HALF_WAY_MM보다 짧으면 두 걸음에 다 뺀다"""
CLEAR_RUN_MM = 6.5
"""이보다 긴 걸음은 면이 간 양이 안 읽힌다 (홈 무늬가 되풀이된다)"""
BACK_FROM_MM, TRIES_MOST = 9.0, 3
"""이만큼까지 뺀 것은 도로 넣을 수 있다, 세 번까지"""
DEEPEST_MM, HIGHEST_MM = 3.0, 2.0
"""처음 문 데서 손을 낮추고 높이는 끝"""
STEP_MM, SHAKE_MM = 0.5, 2.0
RISE_MOST_MM, LOW_MM = 1.5, 0.2
"""뜬 만큼 맞추는 한 번의 끝과, 낮출 때 더 낮추는 양 (갈래 007과 같다)"""
NOSE_DEG, SQUARE_MOST_DEG, ROLLED_MOST_DEG = 0.5, 2.0, 4.0
"""손을 돌려 끝을 들거나 숙이는 한 번의 각, 한 번에 되돌리는 각의 끝, 손을 돌린 합의 끝 [°]"""


def next_step(sent: float, total: float) -> float:
    """sent mm를 당긴 데서 다음에 설 데까지 [mm]. total은 처음 문 자리에서 다 나올 때까지다."""
    left = total - sent
    if left + LENGTH_MM - FREE_MM > HALF_WAY_MM:
        gone = 0.0
        for step in STOPS_MM:
            gone += step
            if gone > sent + 0.5:
                return gone - sent
        return LAST_STOP_MM
    return left if left <= HALF_WAY_MM / 2 else left / 2


@dataclass(frozen=True)
class Order:
    """손짓 하나가 시키는 움직임. 적힌 차례로 한다: 도로 넣고, 손을 돌리고, 제자리에서 높이고, 당긴다."""

    let_go: bool = False
    """풀어 놓고 물러난다"""
    back: bool = False
    """처음 문 자리로 도로 넣는다"""
    roll: float = 0.0
    """손을 다가가는 축 둘레로 돌려 블록의 나온 끝을 드는 각 [°] (음수면 숙인다)"""
    lift: float = 0.0
    """제자리에서 손을 높이는 양 [mm]"""
    run: float = 0.0
    """당길 길이 [mm]. 0이면 당기지 않고 다시 본다"""
    climb: float = 0.0
    """당기는 동안 손을 높이는 양 [mm]"""
    shake: float = 0.0
    """당기는 동안 옆으로 오른쪽, 왼쪽, 가운데로 흔드는 양 [mm]"""


class Pull:
    """문 블록 하나를 당기는 동안 본 것과 시킨 것."""

    def __init__(self, layer: int, side: float, bitten: float, above: float, flex: float) -> None:
        """bitten은 물 때 처음 자리에서 나와 있던 양, above와 flex는 밀기의 마지막에 위층이 간 양과 끝의 휨 [mm] (휨이 안 읽혔으면 nan)."""
        self.layer, self.side, self.bitten = layer, side, bitten
        self.above, self.flex = above, flex
        self.total = max(FREE_MM - bitten + 1.0, STOPS_MM[0])
        """처음 문 자리에서 다 나올 때까지 당길 길이 [mm]"""
        self.sent, self.nudge, self.rolled = 0.0, 0.0, 0.0
        self.tries, self.stops, self.run = 0, 0, 0.0
        self.rise, self.tilt = 0.0, 0.0
        self.got: dict[str, float] = {}
        self.sum = dict.fromkeys(FACES, 0.0)

    def saw(self, faces: Mapping[str, float] | None, rise: float, tilt: float) -> None:
        """선 자리에서 본 것: 면마다 이번 걸음에 따라온 양(안 읽힌 면은 없다. 당기지 않았으면 None), 블록의 나온 끝이 물기 전보다 뜬 양과 들린 각."""
        self.rise, self.tilt = rise, tilt
        if faces is None:
            return
        self.got = {n: v for n, v in faces.items() if n in self.sum}
        for name, went in self.got.items():
            self.sum[name] += went

    def cells(self) -> NDArray[np.float32]:
        flex = not math.isnan(self.flex)
        return np.array(
            [
                self.sent,
                self.total - self.sent,
                self.rise,
                self.nudge,
                self.tries,
                self.run,
                *(self.got.get(n, 0.0) for n in FACES),
                *(float(n in self.got) for n in FACES),
                *(self.sum[n] for n in FACES),
                self.layer,
                self.side,
                self.bitten,
                self.above,
                self.flex if flex else 0.0,
                float(flex),
                self.stops,
                self.tilt,
                self.rolled,
            ],
            np.float32,
        )

    def mask(self) -> NDArray[np.bool_]:
        """할 수 있는 손짓."""
        m = np.ones(len(ACTS), dtype=np.bool_)
        m[LOWER] = self.nudge - STEP_MM >= -DEEPEST_MM - 1e-9
        m[HIGHER] = self.nudge + STEP_MM <= HIGHEST_MM + 1e-9
        back = 0.0 < self.sent <= BACK_FROM_MM and self.tries < TRIES_MOST
        m[BACK_LOW], m[BACK_HIGH] = back and m[LOWER], back and m[HIGHER]
        m[BACK_SQUARE] = back
        m[SQUARE] = abs(self.square()) > NOSE_DEG / 5
        m[NOSE_UP] = self.rolled + NOSE_DEG <= ROLLED_MOST_DEG + 1e-9
        m[NOSE_DOWN] = self.rolled - NOSE_DEG >= -ROLLED_MOST_DEG - 1e-9
        m[REST] = self.total - self.sent > next_step(self.sent, self.total) + STEP_MM
        return m

    def square(self) -> float:
        """읽은 만큼 각을 되돌리려면 손을 돌릴 각 [°]."""
        back = float(np.clip(-self.tilt, -SQUARE_MOST_DEG, SQUARE_MOST_DEG))
        return float(np.clip(self.rolled + back, -ROLLED_MOST_DEG, ROLLED_MOST_DEG)) - self.rolled

    def within(self, dz: float) -> float:
        """손이 견디는 데까지만 높이거나 낮춘다."""
        return float(np.clip(self.nudge + dz, -DEEPEST_MM, HIGHEST_MM)) - self.nudge

    def order(self, act: int) -> Order:
        """고른 손짓이 시키는 움직임. 다 한 것으로 치고 적어 둔다."""
        self.stops += 1
        if act == LET_GO:
            return Order(let_go=True)
        if act == SQUARE:
            o = Order(roll=self.square())
        elif act in (BACK_LOW, BACK_HIGH, BACK_SQUARE):
            low = -max(STEP_MM, min(self.rise, RISE_MOST_MM) + LOW_MM)
            if act == BACK_SQUARE:
                o = Order(back=True, roll=self.square())
            else:
                o = Order(back=True, lift=self.within(low if act == BACK_LOW else STEP_MM))
            self.sent, self.run, self.tries = 0.0, 0.0, self.tries + 1
            self.got, self.sum = {}, dict.fromkeys(FACES, 0.0)
        else:
            dz = {
                LEVEL: -float(np.clip(self.rise, -RISE_MOST_MM, RISE_MOST_MM)),
                LOWER: -STEP_MM,
                HIGHER: STEP_MM,
            }.get(act, 0.0)
            dz, first = self.within(dz), self.sent == 0.0
            run = self.total - self.sent if act == REST else next_step(self.sent, self.total)
            run = run if run > STEP_MM else STOPS_MM[0]  # 셈한 만큼 당겼는데 덜 나왔다
            o = Order(
                roll={NOSE_UP: NOSE_DEG, NOSE_DOWN: -NOSE_DEG}.get(act, 0.0),
                lift=dz if first else 0.0,  # 당기기 전에는 제자리에서 맞춘다
                run=run,
                climb=0.0 if first else dz,
                shake=SHAKE_MM if act == SHAKE else 0.0,
            )
            self.run, self.got = run, {}
        self.sent += o.run
        self.nudge += o.lift + o.climb
        self.rolled += o.roll
        return o
