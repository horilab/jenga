"""문 블록을 빼기 전에, 조금 당겼다 도로 넣기를 손을 바꿔 가며 해 보는 연습 (갈래 008).

12-27까지 실물 당기기의 기록은 한 가지 차례뿐이다 (3 mm, 7 mm, 위층이 따라오면 도로 넣고 0.5 mm 낮추기: 물기 셋, 걸음 스물 남짓). 한 가지로만
움직인 기록으로는 손을 다르게 썼을 때 탑이 어떻게 답하는지 배울 수 없고, 트윈이 그것을 맞게 그리는지도 볼 수 없다. 사용자 (12-28): "지금 로봇
움직임이 너무 제한적인 몇개밖에 없네? 이러면 너가 실물테스트에서 여러가지 동작을 해볼수도 있잖아".

판 프로그램(갈래 007 `tower_grip.pull_out`)이 블록을 문 뒤에 이것이 먼저 손을 부린다 (`push_tower.py --practice N`):

- 해 보는 것 하나(`Hand`)는 손의 높이, 나온 끝을 들거나 숙인 각, 당기며 오르내리는 양, 옆으로 흔드는 양, 당기는 길이다. 하나만 바꾼 작은 것부터
  하고, 그 뒤에 큰 것과 둘을 겹친 것을 한다 (`plan`). 당기는 길이는 `RUN_MM`까지다: 나가는 길과 돌아오는 길을 둘 다 서서 읽으려면 한 걸음이
  짧아야 한다 (12-27 밤 실물: 7 mm를 도로 넣을 때는 위층이 돌아왔는지가 한 번도 안 읽혔다).
- 아무것도 안 바꾼 손(바탕)을 처음, 가운데, 끝에 되풀이한다: 같은 손짓이 얼마나 흩어지는지 알아야 다른 손이 정말 달랐는지 가린다.
- 걸음마다 판 프로그램이 면마다 따라온 양, 블록이 뜬 양과 각을 읽어 준다. 여기서는 위층이 아래층보다 더 따라온 양(`Tried.lead`)과, 아래층이 같이 간
  것처럼 읽힌 양(`Tried.short`: 팔이 셈한 만큼 못 간 길이라, 당기는 힘을 눈으로 잰 것이다)을 본다.
- 마치면 위층이 가장 덜 따라온 손으로 돌아가 판 프로그램의 당기기에 넘긴다 (`Order.hand_back`). 바탕보다 바탕의 흩어짐 넘게 낫지 않으면 바탕이다.
- 그만두는 때: 위층이 제자리로 안 돌아와 벗어난 양이 `DRIFT_MOST_MM`을 넘을 때, 둘레가 `BLIND_MOST`번 내리 안 읽힐 때 (돌아왔는지 모른 채 더 하지
  않는다), 판 프로그램이 그만하라고 할 때 (팔이 뜨겁다), 지킴이에 섰을 때 (`Practice.held_up`: 블록을 놓지 않고, 방금 움직임을 되돌린 뒤 그만둔다.
  도로 넣다가 섰으면 억지로 넣지 않고 그 자리에서 넘긴다). 손이 블록을 놓치면 판 프로그램이 그 자리에서 끝낸다.
- 한 판에서 블록 하나는 한 번만 해 본다: 놓치거나 걸려 다시 문 블록은 바로 당긴다. 탑 안에 남은 길이가 짧은 블록도 하지 않는다.

기록은 판 폴더의 `tool/pulls.jsonl`에 걸음마다 한 줄이다 (`mode: "practice"`, 몇 번째 `trial`, 어느 길 `part`, 그 손 `hand`). 물리도 카메라도
모른다: 같은 것을 트윈의 손에 물려도 된다.

    python pull_practice.py plan --trials 12 --seed 7        # 해 볼 차례
    python pull_practice.py table <pulls.jsonl>...           # 실물 판이나 리허설의 연습을 표로 (--json이면 줄마다 JSON)
"""

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from pull_cells import (
    DEEPEST_MM,
    FACES,
    HALF_WAY_MM,
    HIGHEST_MM,
    LENGTH_MM,
    ROLLED_MOST_DEG,
    STOPS_MM,
    Order,
    Pull,
)

RUN_MM = STOPS_MM[0]
"""한 번에 당기는 길이: 판 프로그램이 처음 서는 걸음과 같다"""
DRIFT_MOST_MM = 2.0
"""위층이 제자리에서 이보다 벗어나 있으면 연습을 그만둔다 (정한 값: 블록 폭 25 mm의 열둘에 하나라 탑이 서는 데는 넉넉하고, 한 걸음(`RUN_MM`)을 다
끌려갔다가 반도 못 돌아온 것보다는 크다)"""
BLIND_MOST = 2
"""둘레가 이만큼 내리 안 읽히면 그만둔다"""


@dataclass(frozen=True)
class Hand:
    """한 번 해 보는 손. 처음 문 손에서 바꾼 것만 적는다."""

    high: float = 0.0
    """손을 높인 양 [mm] (낮추면 음수)"""
    nose: float = 0.0
    """손을 돌려 블록의 나온 끝을 든 각 [°] (숙이면 음수)"""
    climb: float = 0.0
    """당기는 동안 더 높이는 양 [mm] (낮추면 음수). 도로 넣으며 되돌린다"""
    shake: float = 0.0
    """당기는 동안 옆으로 오른쪽, 왼쪽, 가운데로 흔드는 양 [mm]"""
    run: float = RUN_MM
    """당기는 길이 [mm]"""

    @property
    def plain(self) -> bool:
        """높이와 각만 바꾼 손: 판 프로그램의 당기기가 그대로 이어받을 수 있다."""
        return self.climb == 0.0 and self.shake == 0.0 and self.run == RUN_MM

    def name(self) -> str:
        told = [
            f"높이 {self.high:+.1f}" if self.high else "",
            f"끝 {self.nose:+.1f}°" if self.nose else "",
            f"오르며 {self.climb:+.1f}" if self.climb else "",
            f"흔들며 {self.shake:.1f}" if self.shake else "",
            f"{self.run:.0f} mm만" if self.run != RUN_MM else "",
        ]
        return ", ".join(t for t in told if t) or "바탕"


BASE = Hand()
SMALL = (
    Hand(high=-0.5),
    Hand(high=0.5),
    Hand(nose=0.5),
    Hand(nose=-0.5),
    Hand(climb=0.5),
    Hand(climb=-0.5),
    Hand(run=2.0),
)
"""하나만 조금 바꾼 손: 먼저 한다"""
LARGE = (
    Hand(high=-1.0),
    Hand(high=1.0),
    Hand(nose=1.0),
    Hand(nose=-1.0),
    Hand(shake=1.0),
    Hand(high=-0.5, nose=0.5),
    Hand(high=-0.5, nose=-0.5),
    Hand(high=0.5, nose=0.5),
    Hand(high=0.5, nose=-0.5),
)
"""더 크게 바꾼 손, 옆으로 흔들기, 둘을 겹친 손: 작은 것들이 탈 없이 끝난 뒤에 한다"""
MOST_TRIALS = 3 + len(SMALL) + len(LARGE)


def plan(trials: int, rng: np.random.Generator) -> list[Hand]:
    """trials번 해 볼 손의 차례: 바탕, 작은 것들, 바탕, 큰 것들, 바탕. 묶음 안의 차례는 블록마다 섞는다: 늘 같은 차례면 "뒤에 한 것일수록 탑이 풀려
    있다"와 손의 차이를 가를 수 없다. 해 볼 것은 `MOST_TRIALS`까지다."""
    if trials <= 0:
        return []
    small = [SMALL[i] for i in rng.permutation(len(SMALL))]
    large = [LARGE[i] for i in rng.permutation(len(LARGE))]
    if trials <= 2:
        return [BASE, *small][:trials]
    bases = 3 if trials >= 5 else 2
    others = [*small, *large][: trials - bases]
    if bases == 2:
        return [BASE, *others, BASE]
    cut = len(small) if len(others) > len(small) else (len(others) + 1) // 2
    return [BASE, *others[:cut], BASE, *others[cut:], BASE]


def middle(values: Sequence[float]) -> float:
    """가운데 값. 짝수 개면 가운데 둘 가운데 작은 쪽이다 (갈래 007 `tower_grip.middle`: 한 블록만 얹혀 온 것은 위층이 끌려온 것이 아니다)."""
    return sorted(values)[(len(values) - 1) // 2]


def lead_of(faces: Mapping[str, float]) -> float | None:
    """읽힌 면에서, 위층이 아래층보다 더 따라온 양 [mm] (`pull_cells.Following.judge`와 같은 셈). 위층이 안 읽혔으면 None이다."""
    upper = [v for name, v in faces.items() if name[0] == "+"]
    if not upper:
        return None
    return middle(upper) - (short_of(faces) or 0.0)


def short_of(faces: Mapping[str, float]) -> float | None:
    """읽힌 면에서, 아래층이 같이 간 것처럼 읽힌 양 [mm]: 팔이 셈한 만큼 못 간 길이다. 아래층이 안 읽혔으면 None이다."""
    lower = [v for name, v in faces.items() if name[0] == "-"]
    return float(np.median(lower)) if lower else None


@dataclass
class Tried:
    """해 본 것 하나."""

    hand: Hand
    out: dict[str, float] = field(default_factory=dict)
    """나가는 길에 면마다 따라온 양 [mm] (안 읽힌 면은 없다)"""
    back: dict[str, float] = field(default_factory=dict)
    """돌아오는 길에 면마다 간 양 [mm] (돌아갔으면 음수)"""
    rise: float = 0.0
    """나간 자리에서 블록의 나온 끝이 뜬 양 [mm]"""
    tilt: float = 0.0
    """나간 자리에서 블록의 나온 끝이 들린 각 [°]"""
    tripped: bool = False
    """나가거나 돌아오다 지킴이에 섰다"""

    @property
    def lead(self) -> float | None:
        return lead_of(self.out)

    @property
    def short(self) -> float | None:
        return short_of(self.out)


PARTS = {"set": "맞춤", "out": "나감", "back": "돌아옴", "undo": "되돌림", "chosen": "고른 손으로"}
"""시키는 움직임의 길 (기록 줄의 `part`)"""


class Practice:
    """문 블록 하나의 연습 (갈래 007 `tower_grip.Puller`의 자리). 판 프로그램이 `saw`로 본 것을 넣고 `next`로 다음 움직임을 받는다."""

    def __init__(
        self,
        total: float,
        hands: Sequence[Hand],
        ok: Callable[[], bool] = lambda: True,
        why: str = "",
    ) -> None:
        """total은 처음 문 자리에서 블록이 다 나올 때까지 [mm], ok는 더 해도 되는지 (판 프로그램: 팔이 식어 있는가). why를 주면 해 보지 않고
        바로 넘긴다 (그 까닭)."""
        self.total = total
        self.hands = list(hands)
        self.ok = ok
        self.tried: list[Tried] = []
        self.high, self.nose = 0.0, 0.0
        """지금 손의 높이와 각"""
        self.before = (0.0, 0.0)
        """손을 마지막으로 옮기기 전의 높이와 각: 옮기다 지킴이에 서면 거기로 돌아간다"""
        self.trips: list[dict[str, Any]] = []
        """지킴이에 선 것들: 몇 번째의 어느 길에서, 손이 어디에 섰는지"""
        self.undo = False
        """지킴이에 선 움직임을 되돌릴 차례다"""
        self.as_is = False
        """도로 넣거나 되돌리다가 섰다: 더 움직이지 않고 손과 블록을 그 자리에 둔 채 넘긴다"""
        self.net: dict[str, float] = {}
        """연습을 시작한 뒤로 면마다 간 합 [mm]"""
        self.blind = 0
        """둘레가 내리 안 읽힌 횟수"""
        self.why = why
        """연습을 마친 까닭"""
        self.chosen: Hand | None = None
        self.told = ""
        """당기기에 넘길 손과, 그것을 고른 까닭"""
        self.part = ""
        """방금 시킨 것 (`PARTS`. 지킴이에 선 뒤에는 "held"). 시작하기 전과 넘긴 뒤에는 빈 글이다: 판 프로그램이 이것으로 연습 중인지를 안다"""

    def saw(self, faces: Mapping[str, float] | None, rise: float, tilt: float) -> None:
        if self.part not in ("out", "back") or not self.tried:
            return
        got = {n: float(v) for n, v in (faces or {}).items() if n in FACES}
        for name, went in got.items():
            self.net[name] = self.net.get(name, 0.0) + went
        now = self.tried[-1]
        if self.part == "out":
            now.out, now.rise, now.tilt = got, rise, tilt
        else:
            now.back = got
            seen = lead_of(now.out) is not None or lead_of(got) is not None
            self.blind = 0 if seen else self.blind + 1

    def held_up(self, reached: float) -> bool:
        """판 프로그램이 지킴이에 섰다 (블록은 쥐고 있다). reached는 처음 문 자리에서 손이 선 데까지 [mm]다. 블록을 놓지 말라고 답한다 (참).

        걸린 손을 더 밀어붙이지 않는다: 손을 옮기거나 당기다가 섰으면 그 움직임을 되돌리고 (처음 문 자리로, 그 앞의 손으로) 연습을 그만둔다.
        도로 넣거나 되돌리다가 섰으면 더 움직이지 않고 그 자리에서 당기기에 넘긴다. 판 프로그램은 선 움직임이 바꾸려던 손의 높이와 각을 없던
        것으로 한다 (갈래 007 `tower_grip.pull_out`): 여기서도 그렇게 센다. 걸림은 늘 있는 일이라 (사용자 12-24) 어느 손의 어느 길에서
        그랬는지를 남긴다 (`trips`)."""
        was, self.part = self.part, "held"
        trial = len(self.tried) + (was == "set")
        self.trips.append({"trial": trial, "part": was, "reached": round(reached, 2)})
        if was in ("set", "chosen"):
            self.high, self.nose = self.before
        if was in ("out", "back") and self.tried:
            self.tried[-1].tripped = True
        self.why = self.why or f"연습 {trial}의 {PARTS.get(was, was)}에서 지킴이에 섰다"
        self.undo = was in ("set", "out")
        self.as_is = not self.undo
        return True

    def drift(self) -> float | None:
        """위층이 아래층에 견줘 제자리에서 벗어나 있는 양 [mm]. 위층을 읽은 적이 없으면 None이다."""
        return lead_of(self.net)

    def stop(self) -> str:
        """연습을 그만둘 까닭. 더 해도 되면 빈 글이다."""
        if len(self.tried) >= len(self.hands):
            return "다 해 봤다"
        if self.blind >= BLIND_MOST:
            return f"둘레가 {self.blind}번 내리 안 읽혔다"
        drift = self.drift()
        if drift is not None and abs(drift) > DRIFT_MOST_MM:
            return f"위층이 제자리에서 {drift:+.1f} mm 벗어나 있다"
        return "" if self.ok() else "그만하라고 했다 (팔이 뜨겁다)"

    def choose(self) -> tuple[Hand, str]:
        """당기기에 넘길 손과 그 까닭: 높이와 각만 바꾼 손 가운데 위층이 가장 덜 따라온 것. 바탕보다 바탕의 흩어짐 넘게 낫지 않으면 바탕이다."""
        leads: dict[tuple[float, float], list[float]] = {}
        for t in self.tried:
            if t.hand.plain and t.lead is not None and not t.tripped:
                leads.setdefault((t.hand.high, t.hand.nose), []).append(t.lead)
        base = leads.pop((0.0, 0.0), [])
        if len(base) < 2:
            return BASE, f"바탕을 {len(base)}번만 읽었다: 흩어짐을 몰라 바탕으로 간다"
        if not leads:
            return BASE, "바탕과 견줄 손을 읽지 못했다"
        spread = max(base) - min(base)
        (high, nose), best = min(leads.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
        gain = sum(base) / len(base) - sum(best) / len(best)
        hand = Hand(high=high, nose=nose)
        if gain <= spread:
            told = f"가장 나은 손({hand.name()})이 바탕보다 {gain:+.2f} mm 덜 따라왔다"
            return BASE, f"{told}: 바탕의 흩어짐 {spread:.2f} mm 안이라 바탕으로 간다"
        return hand, f"위층이 바탕보다 {gain:.2f} mm 덜 따라왔다 (바탕의 흩어짐 {spread:.2f} mm)"

    def order(self, part: str, trial: int, hand: Hand, o: Order) -> tuple[str, Order]:
        more = (
            ("mode", "practice"),
            ("trial", trial),
            ("part", part),
            ("hand", asdict(hand)),
            ("tag", f"연습{trial:02d}-{part}"),  # 그 자리에서 찍는 장의 꼬리표
        )
        self.part = part
        return f"연습 {trial} {PARTS[part]} ({hand.name()})", replace(o, more=more)

    def to(self, hand: Hand) -> Order | None:
        """손을 그 높이와 각으로 옮기는 움직임. 이미 거기면 None이다."""
        lift, roll = hand.high - self.high, hand.nose - self.nose
        if abs(lift) < 1e-9 and abs(roll) < 1e-9:
            return None
        self.before = (self.high, self.nose)
        self.high, self.nose = hand.high, hand.nose
        return Order(roll=roll, lift=lift)

    def next(self) -> tuple[str, Order]:
        if self.undo:  # 지킴이에 선 움직임을 되돌린다: 처음 문 자리로, 그 움직임 앞의 손으로
            self.undo = False
            trial = self.trips[-1]["trial"]
            hand = self.hands[trial - 1] if 0 < trial <= len(self.hands) else BASE
            return self.order("undo", trial, hand, Order(back=True))
        if self.part == "out":  # 나갔으면 늘 도로 넣고, 당기며 오르내린 것도 되돌린다
            hand = self.tried[-1].hand
            back = Order(run=-hand.run, climb=-hand.climb)
            return self.order("back", len(self.tried), hand, back)
        self.why = self.why or self.stop()
        if self.why:
            return self.finish()
        hand = self.hands[len(self.tried)]
        if (move := self.to(hand)) is not None:
            return self.order("set", len(self.tried) + 1, hand, move)
        self.tried.append(Tried(hand))
        out = Order(run=hand.run, climb=hand.climb, shake=hand.shake)
        return self.order("out", len(self.tried), hand, out)

    def finish(self) -> tuple[str, Order]:
        """고른 손으로 돌아간 뒤에 판 프로그램의 당기기에 넘긴다."""
        if self.as_is:
            self.chosen = Hand(high=self.high, nose=self.nose)
            self.told = "도로 넣다 지킴이에 서서 손과 블록을 그 자리에 둔 채 넘긴다"
        elif self.chosen is None:
            self.chosen, self.told = self.choose()
        if (move := self.to(self.chosen)) is not None:
            return self.order("chosen", len(self.tried), self.chosen, move)
        self.part = ""
        drift = self.drift()
        more = (
            ("mode", "practice"),
            ("part", "handed"),
            ("tried", len(self.tried)),
            ("why", self.why),
            ("hand", asdict(self.chosen)),
            ("told", self.told),
            ("drift", None if drift is None else round(drift, 3)),
            ("trips", list(self.trips)),
        )
        name = f"연습 끝 ({self.why}): {self.chosen.name()}으로 당긴다 ({self.told})"
        return name, Order(hand_back=True, more=more)


Make = Callable[[int, int, float], Practice]


def practice(trials: int, seed: int = 0, ok: Callable[[], bool] = lambda: True) -> Make:
    """물 때마다 (층, 칸, 물 때 나와 있던 양 [mm])에서 `Practice`를 만드는 것. 해 볼 차례는 블록마다, 씨앗(판)마다 다르게 섞는다. 블록 하나는
    한 번만 해 본다: 놓치거나 걸려 다시 문 블록은 바로 넘긴다 (한 블록에서 연습이 되풀이되면 그 차례가 끝나지 않고 팔만 뜨거워진다). 탑 안에
    남은 길이가 `HALF_WAY_MM`보다 짧은 블록도 하지 않는다: 규칙도 거기서는 서서 보지 않고 두 걸음에 뺀다."""
    done: set[tuple[int, int]] = set()
    for hand in (*SMALL, *LARGE):  # 손이 견디는 데(`pull_cells`)를 넘는 것을 적어 두지 않았는가
        assert (
            -DEEPEST_MM <= hand.high + min(hand.climb, 0.0)
            and hand.high + max(hand.climb, 0.0) <= HIGHEST_MM
        )
        assert abs(hand.nose) <= ROLLED_MOST_DEG

    def make(layer: int, index: int, bitten: float) -> Practice:
        total = Pull(layer, 0.0, bitten, 0.0, math.nan).total
        if (layer, index) in done:
            return Practice(total, [], ok, "이 블록은 앞에서 해 봤다")
        left = LENGTH_MM - bitten
        if left < HALF_WAY_MM:
            return Practice(total, [], ok, f"탑 안에 남은 길이가 짧다 ({left:.0f} mm)")
        done.add((layer, index))
        rng = np.random.default_rng([seed, layer, index + 1])
        return Practice(total, plan(trials, rng), ok)

    return make


# ---- 기록을 표로 ----

Row = Mapping[str, Any]


def trials_of(rows: Iterable[Row]) -> list[dict[str, Any]]:
    """당기기 기록의 줄들에서 해 본 것마다 한 줄: 블록, 번호, 손, 나가는 길과 돌아오는 길에 읽힌 것. 지킴이에 섰으면 어느 길에서 (`tripped`), 그러다
    블록을 놓쳤거나 두었으면 그것도 (`ended`) 적는다. 연습을 마친 줄(`handed`)은 고른 손과 까닭이다 (trial이 None)."""
    out: list[dict[str, Any]] = []
    grip = -1

    def trial_of(r: Row, block: dict[str, Any]) -> dict[str, Any]:
        """그 줄이 말하는 번호의 줄 (없으면 새로 만든다: 손을 옮기거나 당기다 선 것은 나간 줄이 없다)."""
        last = out[-1] if out else None
        if last is not None and last["grip"] == grip and last["trial"] == r.get("trial"):
            return last
        hand = r.get("hand") or asdict(BASE)
        out.append({**block, "trial": r.get("trial"), "hand": hand, "name": Hand(**hand).name()})
        return out[-1]

    for r in rows:
        what = r.get("what")
        if what == "grip":
            grip += 1
        if r.get("mode") != "practice":
            continue
        block = {"grip": grip, "layer": r.get("layer"), "index": r.get("index")}
        part = r.get("part")
        if part == "handed":
            kept = ("tried", "why", "hand", "told", "drift", "trips")
            out.append({**block, "trial": None, **{k: r.get(k) for k in kept}})
            continue
        if what == "tripped":
            trial_of(r, block).update(tripped=part, reached=r.get("reached"))
            continue
        if what == "end":
            trial_of(r, block).update(ended=r.get("end"), part=part, reached=r.get("reached"))
            continue
        if part == "out":
            out.append(
                {**block, "trial": r["trial"], "hand": r["hand"], "name": Hand(**r["hand"]).name()}
            )
        if part not in ("out", "back") or not out or out[-1].get("trial") != r["trial"]:
            continue
        faces = r.get("faces") or {}
        lead, short = lead_of(faces), short_of(faces)
        out[-1] |= {
            f"{part}_run": r.get("run"),
            f"{part}_lead": None if lead is None else round(lead, 3),
            f"{part}_short": None if short is None else round(short, 3),
            f"{part}_faces": faces,
            f"{part}_raised": r.get("raised"),
        }
        if part == "out":
            out[-1] |= {
                "rise": r.get("rise"),
                "tilt": r.get("tilt"),
                "low": r.get("low"),
                "rolled": r.get("rolled_all"),
                "t": r.get("t"),
            }
    return out


def table(files: Sequence[str | Path]) -> list[dict[str, Any]]:
    """기록 파일들의 연습을 한 표로 (파일 이름을 같이 적는다)."""
    got: list[dict[str, Any]] = []
    for file in files:
        lines = Path(file).read_text(encoding="utf-8").splitlines()
        for t in trials_of(json.loads(s) for s in lines if s.strip()):
            got.append({"file": str(file), **t})
    return got


def shown(v: Any, width: int = 6) -> str:
    return f"{'-':>{width}}" if v is None else f"{v:>+{width}.2f}"


def show(rows: Sequence[Mapping[str, Any]]) -> None:
    block = None
    for r in rows:
        key = (r["file"], r["grip"])
        if key != block:
            block = key
            print(f"\n{r['file']}: {r['layer']}층 {r['index']:+d} (물기 {r['grip'] + 1})")
            print(
                "  번호  나감: 팔  위층-아래층  아래층   뜬 양    각 | 돌아옴: 위층-아래층  아래층 | 손"
            )
        if r["trial"] is None:
            hand = Hand(**r["hand"]).name()
            print(
                f"  → {r['tried']}번 해 보고 마침 ({r['why']}). 고른 손: {hand}. {r['told']}. 남은 벗어남 {shown(r['drift'])} mm"
            )
            continue
        marks = ""
        if r.get("tripped"):
            where = PARTS.get(str(r["tripped"]), str(r["tripped"]))
            marks += f"  ← {where}에서 지킴이에 섰다 ({shown(r.get('reached'), 0)} mm)"
        if r.get("ended"):
            what = {"missed": "놓쳤다", "stuck": "걸려서 두었다"}.get(r["ended"], r["ended"])
            part = str(r.get("part"))
            marks += f"  ← {PARTS.get(part, part)}에서 {what}"
        print(
            f"  {r['trial']:>4}  {shown(r.get('out_run'), 8)}  {shown(r.get('out_lead'), 11)}  {shown(r.get('out_short'))}"
            f"  {shown(r.get('rise'))}  {shown(r.get('tilt'))} | {shown(r.get('back_lead'), 19)}  {shown(r.get('back_short'))} | {r['name']}{marks}"
        )


def main(argv: list[str] | None = None) -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="what", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--block", default="7/0", help="층/칸")
    t = sub.add_parser("table")
    t.add_argument("pulls", nargs="+")
    t.add_argument("--json", action="store_true")
    o = a.parse_args(argv)
    if o.what == "plan":
        layer, index = (int(v) for v in o.block.split("/"))
        hands = practice(o.trials, o.seed)(layer, index, 40.0).hands
        for k, hand in enumerate(hands, start=1):
            print(f"{k:>3}  {hand.name()}")
        return
    rows = table(o.pulls)
    if o.json:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        return
    show(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
