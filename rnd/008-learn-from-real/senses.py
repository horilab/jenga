"""빼기 환경(`extract.py`)의 참값을 로봇이 읽는 숫자로 바꾸고, 읽은 걸음들에서 정책에 넣을 칸을 만든다 (갈래 008).

읽는 숫자는 실물 걸음 기록(갈래 007의 `PushStep`: sent, at, flex, block, above, beside, below)과 같은 뜻이고, 당기기 단계에는 문
뒤의 것(끝이 들린 양, 손가락 폭, 낮추거나 높인 양)이 더해진다. 잡음의 크기는 12-23 실물 밀기 여섯의 걸음에서 어림한 것이다
(`push_env.Noise`와 같은 값). 당기기 단계의 읽기는 실물에서 걸음마다 읽어 본 적이 없어 밀기 단계와 같다고 두었다 (확인 필요).

`features`는 물리의 판에도 실물 걸음 기록에도 같은 것을 쓴다. `QPolicy`는 배운 값 망(`extract_fit.py`가 쓴 npz)을 numpy로만 돌린다:
다른 PC에는 torch가 없다.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import eye_layers
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

PUSHING, PULLING, LOOKING = 0, 1, 2
"""단계: 밀기, 당기기, 그 사이에 돌림판을 90° 돌려 옆에서 보는 걸음"""
START_MM = 3.0
READ = (
    "phase",
    "sent",
    "at",
    "flex",
    "block",
    "above",
    "beside",
    "below",
    "end_up",
    "width",
    "nudge",
)
"""걸음마다 읽는 것. sent는 보낸 양(밀기는 믿는 끝면에서의 깊이라 −3에서 시작한다, 당기기는 문 자리에서), at은 팔 셈으로 간 양,
flex는 도구의 휨, block·above·beside·below는 카메라가 본 블록·위층·옆 블록·아래층이 간 양, end_up은 나오는 끝이 들린 양,
width는 손가락 폭, nudge는 당기며 낮추거나 높인 양의 합이다. 안 읽힌 것은 nan이다"""
TOUCH_MM = 0.15
TAP_MM = 2
"""톡 쳐 보기: 닿은 뒤 이만큼(걸음, mm) 더 밀어 보고 물러난다"""


def try_key(file: Path, i: int) -> str:
    """기록에 있는 시도 하나의 열쇠: 조각 파일과 그 안의 번째. PC마다 폴더의 앞이 달라 뒤의 두 폴더만 쓴다."""
    return f"{file.parent.parent.name}/{file.parent.name}/{file.name}#{i}"


def tapped(reads: Any) -> bool:
    """톡이 끝났나 (트윈의 `extract.py`와 실물 판 프로그램의 `real_judge.tap_judge`가 같이 쓴다): 닿은 뒤 `TAP_MM`걸음을 더
    갔거나(닿았는지는 정책이 보는 것과 같이 휨 읽기로 가른다, `TOUCH_MM`), 휨 없이도 블록이 `TAP_MM` mm 넘게 간 것이 보였다
    (헐거운 블록은 밀려도 도구가 휘지 않는다: 휨만 기다리면 끝없이 밀어 넣는다)."""
    a = np.asarray(reads, dtype=np.float64)
    push = a[a[:, READ.index("phase")] == PUSHING]
    hit = np.flatnonzero(np.nan_to_num(push[:, READ.index("flex")], nan=0.0) > TOUCH_MM)
    if len(hit) and len(push) - 1 - int(hit[0]) >= TAP_MM:
        return True
    return bool(np.nan_to_num(push[-1, READ.index("block")], nan=0.0) >= TAP_MM)


@dataclass(frozen=True)
class Noise:
    """읽기의 잡음 [mm]. 12-23 실물 밀기 여섯에서 어림했다: 끌려가지 않은 셋의 위층 읽기는 표준편차 1.9 ~ 4.3(−10 ~ +7), 옆 블록
    0.15 ~ 0.2, 바로 아래층 0.8 ~ 2.2(−6 ~ +3), 블록 0.3 ~ 0.8."""

    at: float = 0.3
    flex: float = 0.04
    block: float = 0.45
    block_bias: float = 0.5
    block_lost: float = 0.05
    above: float = 1.6
    above_bias: float = 1.6
    above_wild: float = 0.06
    beside: float = 0.2
    beside_bias: float = 0.15
    below: float = 1.3
    below_wild: float = 0.05
    end_up: float = 0.15
    """끝이 들린 양: 가까이서 본 끝면의 위아래 자리 (확인 필요: 재지 않았다)"""
    width: float = 0.1
    flex_free: float = 0.03
    """닿기 전 휨 읽기의 잡음"""
    flex_spike: tuple[float, float] = (0.02, 0.12)
    """닿은 뒤 휨이 걸음마다 튀는 크기(지수 분포의 평균)를 시도마다 여기서 뽑는다. 실물의 헐거운 블록 셋은 닿은 뒤 휨이 0.04 ~ 0.16 mm
    둘레에서 걸음마다 0.08 ~ 0.19 mm씩 흔들렸고(0.3 ~ 0.5 mm까지 튄다), 물리의 헐거운 블록은 0.06 mm에서 0.005 mm만 흔들린다"""
    real: float = 0.5
    """읽기의 흔들림을 식이 아니라 실물 걸음 기록의 토막(`arm_traces.json`의 reads)에서 가져오는 시도의 몫"""
    side: float = 0.3
    """돌림판을 90° 돌려 옆에서 본 읽기(블록·위층·옆 블록·아래층이 간 양)의 잡음: 미는 쪽이 화면의 가로가 되어 깊이가 아니라
    가로 자리로 읽는다 (확인 필요: 실물에서 재지 않았다. 옆 블록의 가로 읽기 0.15 ~ 0.2보다 조금 크게 두었다)"""
    pull_step: float = 0.0
    """실물 눈(`Senses`의 eyes="real")이 당긴 걸음 하나에서 위아래 층이 따라온 양을 읽는 잡음 (확인 필요: 실물에서 걸음마다
    읽어 본 적이 없어 아직 넣지 않았다. 다음 실물 판의 `tool/pulls.jsonl`로 잰다)"""
    pull_lost: float = 0.0
    """그 눈으로 본 걸음의 장이 안 읽히는 몫 (확인 필요: 위와 같다)"""
    end: float = 0.2
    """끝면이 보이는 위층의 블록 하나를 읽는 걸음마다의 잡음 (`Ends`). 12-23 실물 밀기 여섯의 가만한 끝면 블록에서 밀기 안의
    흔들림이 0.20(아래층, 853 읽기), 0.19(안 끌린 위층, 166 읽기)였다"""
    end_bias: float = 0.2
    """그 블록마다 시도 내내 같은 치우침: 같은 블록들의 밀기 안 평균이 표준편차 0.20, 0.16으로 흩어졌다"""
    end_wrong: float = 0.04
    """블록이 통째로 틀리게 읽히는 몫: 위쪽 끝면 블록 23개(블록·밀기) 가운데 하나가 -21 mm로 읽혔다 (11층 밀기의 13층).
    확인 필요: 한 번 본 것이다"""
    end_wrong_mm: tuple[float, float] = (8.0, 25.0)
    end_wrong_step: float = 3.0
    """틀리게 읽힌 블록이 벗어난 크기의 범위(부호는 반반)와 걸음마다의 흔들림 (그 블록은 -22.7 ~ -8.3 mm, 표준편차 3.1이었다)"""
    end_dim: float = 0.17
    """밀다가 읽기가 끊기는 블록의 몫: 그 23개 가운데 넷이 어느 걸음부터 안 읽혔다 (셋은 위층이 끌려간 7층 밀기에서).
    확인 필요: 끌려가서 끊긴 것인지 가려서 끊긴 것인지 모른다"""
    end_dim_from: tuple[int, int] = (3, 21)
    end_dim_lost: float = 0.8
    """끊기기 시작하는 걸음의 범위와, 그 뒤 걸음이 안 읽히는 몫 (실물: 5걸음째부터 10걸음 가운데 8, 12걸음째부터 3걸음 모두)"""


CLEAR_RUN_MM = 6.5
"""실물 판 프로그램이 당기며 보는 눈의 한계 (갈래 007 `tower_grip.CLEAR_RUN_MM`과 같은 값): 끝면의 홈 무늬가 4 ~ 5.5 mm마다
되풀이되어, 이보다 긴 걸음은 위아래 층이 얼마나 따라왔는지 가를 수 없다"""


@cache
def real_reads(
    path: Path = Path(__file__).parent / "arm_traces.json",
) -> list[dict[str, list[float]]]:
    """12-23 실물 밀기 여섯의 걸음에서 뽑은 읽기의 흔들림: 닿은 뒤 휨이 둘레 다섯 걸음의 가운데 값에서 벗어난 양(flex)과,
    깨끗이 밀린 셋에서 카메라가 읽은 위층·옆 블록·아래층(그 블록들은 가만히 있었다고 본다)."""
    return json.loads(path.read_text(encoding="utf-8"))["reads"]


def _along(src: Sequence[float], first: int, steps: int) -> F:
    """토막을 first째부터 steps걸음만큼. 토막이 끝나면 되짚어 간다."""
    a = np.asarray(src, dtype=np.float64)
    span = max(1, 2 * (len(a) - 1))
    j = (first + np.arange(steps)) % span
    return a[np.where(j < len(a), j, span - j)]


ORDER: list[tuple[int, int]] = [(layer, i) for layer in range(1, 14) for i in (-1, 0, 1)]
"""탑의 블록 자리 (층, 자리)의 차례: 빼기 환경의 기록이 블록 자세를 이 차례로 적는다 (`extract.ORDER`가 이것이다)"""


class Ends:
    """끝면이 보이는 위층의 블록들을 읽는 눈 (시도 하나 동안): 위층이 간 양을 실물 판의 믿을 읽기와 같은 셈으로 낸다.

    손목 카메라는 미는 쪽으로 보고, 무늬가 있어야 깊이를 읽는다. 미는 층과 홀짝이 같은 위층은 블록의 끝면(줄무늬)이 보여 블록마다
    간 양이 ±0.5 mm 안으로 읽히고, 다른 층은 긴 옆면(민무늬)이 층을 가려 -9 ~ +7 mm로 튄다 (12-23 실물 밀기 여섯). 판의 눈이
    내던 위층 값(위층 모두에서 가장 큰 것)은 그 튐이 섞여 값 망이 쓰지 못했다 (log 12-25 밤: 위층 읽기에 +20 mm를 줘도 그대로
    밀었다). 여기서는 끝면 층의 블록마다 참값에 실물만큼의 틀림을 넣고, 판 기록을 읽는 것과 같은 함수(`eye_layers.above`)로
    층들을 합친다: 서로 맞게 읽힌 블록이 둘 넘는 끝면 위층 가운데 가장 많이 간 층의 값이다. 끝면 위층이 없거나(13층 탑의
    12층 밀기) 그런 층이 없으면 못 읽는다 (nan).

    order는 블록의 차례(`extract.ORDER`), there는 그 차례로 탑에 있는 블록, layer는 미는 층이다."""

    def __init__(
        self,
        rng: np.random.Generator,
        order: Sequence[tuple[int, int]],
        there: Sequence[bool],
        layer: int,
        noise: Noise = Noise(),
    ) -> None:
        self.rng, self.noise, self.layer = rng, noise, layer
        on = np.asarray(there, dtype=np.bool_)
        self.below = [j for j, (k, _) in enumerate(order) if on[j] and k < layer]
        """미는 층보다 아래층의 블록들: 판의 눈은 팔 셈의 틀림을 빼려고 이 블록들의 가운데 값에 견준다 (갈래 007
        `tower_feel.advances`)"""
        self.at = [
            j for j, (k, _) in enumerate(order) if on[j] and k > layer and (k - layer) % 2 == 0
        ]
        self.names = [f"{order[j][0]}/{order[j][1]:+d}" for j in self.at]
        n = len(self.at)
        self.bias = rng.normal(0.0, noise.end_bias, n)
        wrong = rng.random(n) < noise.end_wrong
        self.off = np.where(
            wrong, rng.choice((-1.0, 1.0), n) * rng.uniform(*noise.end_wrong_mm, n), 0.0
        )
        self.shake = np.where(wrong, noise.end_wrong_step, noise.end)
        dim = rng.random(n) < noise.end_dim
        self.dim_from = np.where(dim, rng.integers(*noise.end_dim_from, n), np.iinfo(np.int64).max)
        """블록마다 읽기가 끊기기 시작하는 걸음 (안 끊기는 블록은 끝없이 뒤다)"""
        self.seen = 0
        """지금까지 읽은 걸음 수: 걸음을 하나씩 읽어도 끊기는 걸음이 이어진다"""

    def read(self, gone: F) -> F:
        """블록마다 미는 쪽으로 간 양의 참값 (걸음, 블록) [mm, 없는 블록은 nan] → 걸음마다 읽은 위층의 간 양 (걸음,)."""
        a = np.atleast_2d(np.asarray(gone, dtype=np.float64))
        steps, n = len(a), len(self.at)
        out = np.full(steps, np.nan)
        if not n:
            return out
        base = np.median(a[:, self.below], axis=1) if self.below else np.zeros(steps)
        read = a[:, self.at] - base[:, None] + self.bias + self.off
        read += self.rng.normal(0.0, 1.0, (steps, n)) * self.shake
        k = self.seen + np.arange(steps)[:, None]
        lost = (k >= self.dim_from) & (self.rng.random((steps, n)) < self.noise.end_dim_lost)
        self.seen += steps
        for t in range(steps):
            faces = {
                name: None if lost[t, j] else float(read[t, j]) for j, name in enumerate(self.names)
            }
            out[t] = eye_layers.above(faces, self.layer, "end", eye_layers.AGREE_MM)
        return out


def seen_above(faces: Mapping[Any, float | None] | None, layer: int) -> float:
    """블록마다 읽은 간 양에서, 미는 층(layer) 위의 끝면이 보이는 층만으로 낸 믿을 읽기 [mm]. 읽을 것이 없으면 nan.

    faces는 판 프로그램이 걸음마다 읽은 것이다 (걸음 기록 `tool/steps.jsonl`의 faces나 `tower_feel.Advances.mm`: 이름은 "층/자리"나
    (층, 자리)). 트윈의 `Ends.read`와 같은 셈이다 (`eye_layers.above`): 서로 맞는 블록이 둘 넘게 읽힌 층만 쓴다."""
    if not faces:
        return float("nan")
    named = {k if isinstance(k, str) else f"{k[0]}/{k[1]:+d}": v for k, v in faces.items()}
    return float(eye_layers.above(named, layer, "end", eye_layers.AGREE_MM))


class Senses:
    """시도 하나 동안의 읽기. 시도마다 한 번 뽑는 치우침(카메라가 처음 본 자리의 틀림)과 걸음마다의 잡음을 섞는다."""

    def __init__(
        self,
        rng: np.random.Generator,
        noise: Noise = Noise(),
        eyes: str = "twin",
        ends: Ends | None = None,
        blind: bool = False,
    ) -> None:
        self.rng, self.noise = rng, noise
        self.eyes = eyes
        self.blind = blind
        """도구의 표식이 안 읽히는 시도다: 휨이 끝까지 빈다. 12-27 실물 판에서 두 번째로 문 도구가 그랬다 (12-23과 합쳐 밀기와 톡 21번 가운데 7번).
        다른 읽기는 한 숫자도 달라지지 않는다"""
        self.ends = ends
        """위층이 간 양을 끝면이 보이는 층만으로 읽는 눈. 없으면 판의 눈이 내던 값(위층 모두에서 가장 큰 것)의 틀림으로 읽는다.
        이 눈으로 읽을 때는 `read`에 블록마다의 간 양을 같이 준다. 제 난수를 따로 가져 다른 읽기의 난수 차례를 건드리지 않는다"""
        """당기기 단계를 읽는 눈: "twin"은 밀기와 같이 값을 그대로 읽고, "real"은 실물 판 프로그램처럼 걸음마다 따라온 양만
        읽는다 (`_as_real`)"""
        self.own = rng.spawn(1)[0] if eyes == "real" else rng
        """실물 눈의 잡음을 뽑는 난수: 따로 두어 다른 읽기의 난수 차례를 건드리지 않는다"""
        self.tail: list[tuple[float, float, float]] = []
        """밀기 걸음에서 읽은 (위층, 아래층, 옆 블록)의 끝 셋"""
        self.level: dict[str, float] = {}
        """당기는 동안 믿는 위층·아래층·옆 블록이 간 양: 밀기 끝에 읽은 값에서 시작해 걸음마다 따라온 양을 더해 간다"""
        self.before = (0.0, 0.0, 0.0)
        """앞 당기기 줄의 (보낸 양, 위층 참값, 아래층 참값)"""
        self.bias = {
            "block": float(rng.normal(0.0, noise.block_bias)),
            "above": float(rng.normal(0.0, noise.above_bias)),
            "beside": float(rng.normal(0.0, noise.beside_bias)),
        }
        self.spike = float(rng.uniform(*noise.flex_spike))
        self.real: dict[str, tuple[list[float], int, float]] = {}
        """실물 토막을 쓰는 시도에서 칸마다 (토막, 시작 걸음, 곱하는 값)"""
        if rng.random() < noise.real:
            book = real_reads()
            clean = [b for b in book if b["clean"]]
            for key in ("flex", "above", "beside", "below"):
                src = (book if key == "flex" else clean)[
                    int(rng.integers(len(book if key == "flex" else clean)))
                ][key]
                scale = float(rng.uniform(0.6, 1.4))
                if key != "flex":
                    scale *= float(rng.choice((-1.0, 1.0)))
                self.real[key] = (src, int(rng.integers(max(1, len(src) // 2))), scale)
        self.seen, self.seen_on = 0, 0
        """지금까지 읽은 걸음 수와 그 가운데 닿아 있던 걸음 수: 걸음을 하나씩 읽을 때 토막의 다음 자리로 간다"""

    def read(self, rows: F, cols: Sequence[str], gone: F | None = None) -> F:
        """참값의 줄들 (걸음, 칸) → 읽기 (걸음, len(READ)). cols는 참값 칸의 이름이다 (`extract.COLS`). gone은 그 걸음들에서 블록마다
        미는 쪽으로 간 양 (걸음, 블록)이고, 끝면 층만 읽는 눈(`ends`)이 있을 때만 쓴다."""
        if self.ends is not None and gone is None:
            raise ValueError("끝면 층만 읽는 눈에는 블록마다의 간 양이 있어야 한다")
        a = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        c, n, rng, steps = list(cols).index, self.noise, self.rng, len(a)
        pull = a[:, c("phase")] == PULLING
        out = np.zeros((steps, len(READ)))
        r = READ.index
        out[:, r("phase")] = a[:, c("phase")]
        out[:, r("sent")] = np.where(pull, a[:, c("sent")], a[:, c("sent")] - START_MM)
        out[:, r("at")] = np.where(pull, a[:, c("went")], a[:, c("went")] - START_MM) + rng.normal(
            0.0, n.at, steps
        )
        # 휨: 닿기 전에는 읽기 잡음뿐이고, 닿은 뒤에는 걸음마다 튄다 (실물 토막의 그 걸음 값이나, 위로 치우친 지수 분포)
        true = a[:, c("flex")]
        on = true > 0.02
        k = np.cumsum(on) - 1
        if "flex" in self.real:
            src, first, scale = self.real["flex"]
            jump = _along(src, first + self.seen_on, int(on.sum()) + 1)[np.maximum(k, 0)] * scale
        else:
            jump = rng.exponential(self.spike, steps) - 0.3 * self.spike
        self.seen_on += int(on.sum())
        flex = true + rng.normal(0.0, n.flex_free, steps) + np.where(on, jump, 0.0)
        out[:, r("flex")] = np.where(pull, 0.0, flex)
        out[:, r("block")] = a[:, c("block")] + self.bias["block"] + rng.normal(0.0, n.block, steps)
        out[rng.random(steps) < n.block_lost, r("block")] = np.nan
        out[:, r("above")] = a[:, c("above")] + self.bias["above"] + rng.normal(0.0, n.above, steps)
        wild = rng.random(steps) < n.above_wild
        out[wild, r("above")] = a[wild, c("above")] + rng.uniform(-10.0, 6.0, int(wild.sum()))
        out[:, r("beside")] = (
            a[:, c("beside")] + self.bias["beside"] + rng.normal(0.0, n.beside, steps)
        )
        out[:, r("below")] = a[:, c("below")] + rng.normal(0.0, n.below, steps)
        wild = rng.random(steps) < n.below_wild
        out[wild, r("below")] = a[wild, c("below")] + rng.uniform(-6.0, 4.0, int(wild.sum()))
        for key in ("above", "beside", "below"):
            if key in self.real:
                # 실물 토막: 깨끗이 밀린 판에서 카메라가 읽은 값 그대로가 그 걸음의 틀림이다
                src, first, scale = self.real[key]
                out[:, r(key)] = a[:, c(key)] + _along(src, first + self.seen, steps) * scale
        self.seen += steps
        if self.ends is not None:
            # 위의 위층 읽기(식이든 실물 토막이든 판의 눈이 내던 값의 틀림이다)를 끝면 층만 읽은 값으로 바꾼다
            out[:, r("above")] = self.ends.read(np.asarray(gone))
        look = a[:, c("phase")] == LOOKING
        if look.any():
            # 옆에서 본 걸음: 도구는 물러나 있고, 간 양들은 가로 자리로 읽어 치우침과 튀는 값이 없다
            out[look, r("flex")] = 0.0
            for key in ("block", "above", "beside", "below"):
                out[look, r(key)] = a[look, c(key)] + rng.normal(0.0, n.side, int(look.sum()))
        out[:, r("end_up")] = a[:, c("end_up")] + rng.normal(0.0, n.end_up, steps)
        out[:, r("width")] = np.where(pull, a[:, c("width")] + rng.normal(0.0, n.width, steps), 0.0)
        out[:, r("nudge")] = a[:, c("nudge")]
        if self.blind:
            out[a[:, c("phase")] == PUSHING, r("flex")] = np.nan
        if self.eyes == "real":
            self._as_real(a, cols, out)
        return out

    def _as_real(self, a: F, cols: Sequence[str], out: F) -> None:
        """당기기 줄들을 실물 판 프로그램의 눈으로 바꾼다 (갈래 007 `tower_grip.Around.step`이 읽는 것이고, 실물 걸음을 옮기는
        `real_judge.pull_part`와 같은 짜임이다).

        - 위층과 아래층: 밀기 끝에 읽은 값(끝 세 걸음의 가운데)에서 시작해, 걸음마다 앞 장과 견줘 따라온 양을 더해 간다. 걸음이
          `CLEAR_RUN_MM`보다 길거나 그 장이 안 읽히면 그대로 둔다: 그 사이에 끌려온 것은 모른다.
        - 블록이 간 양과 옆 블록은 당기는 동안 재지 않는다: 블록은 빈 칸, 옆 블록은 밀기 끝의 값 그대로다.
        - 옆에서 본 걸음은 그대로 둔다 (실물 판 프로그램에는 그 걸음이 없다).
        """
        c, r, n = list(cols).index, READ.index, self.noise
        for i in range(len(a)):
            phase = a[i, c("phase")]
            if phase == PUSHING:
                read = (out[i, r("above")], out[i, r("below")], out[i, r("beside")])
                self.tail = [*self.tail[-2:], read]
                continue
            if phase != PULLING:
                continue
            sent, above, below = (float(a[i, c(k)]) for k in ("sent", "above", "below"))
            if not self.level:
                seen = np.array(self.tail, dtype=np.float64).reshape(-1, 3)
                self.level = {
                    k: _mid(seen[:, j]) for j, k in enumerate(("above", "below", "beside"))
                }
            elif sent - self.before[0] <= CLEAR_RUN_MM and self.own.random() >= n.pull_lost:
                self.level["above"] += above - self.before[1] + self.own.normal(0.0, n.pull_step)
                self.level["below"] += below - self.before[2] + self.own.normal(0.0, n.pull_step)
            self.before = (sent, above, below)
            out[i, r("block")] = np.nan
            for k in ("above", "below", "beside"):
                out[i, r(k)] = self.level[k]


def _slope(x: F, y: F) -> float:
    ok = ~np.isnan(y)
    if ok.sum() < 3 or np.ptp(x[ok]) < 1.0:
        return 0.0
    xs, ys = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    return float(np.clip((xs @ ys) / max(float(xs @ xs), 1e-9), -2.0, 2.0))


def _mid(v: F, default: float = 0.0) -> float:
    ok = v[~np.isnan(v)]
    return float(np.median(ok)) if len(ok) else default


EYE_CELLS = (
    "flex_unread",
    "above_unread",
    "touched",
    "gone",
    "above_slope",
    "beside_slope",
    "below_slope",
)
"""휨 없이 카메라만으로 낸 칸들 (`eye_cells`)"""
SIZE = 44 + len(EYE_CELLS)
LOOK = tuple(range(23, 29))
"""칸 가운데 돌림판을 돌려 옆에서 본 것의 자리 (12-24 저녁에 넣었다: 그 전의 망은 이 여섯 칸 없이 38칸을 받는다)"""
EYE = tuple(range(44, SIZE))
"""`EYE_CELLS`의 자리 (12-27에 넣었다: 그 전의 망은 이 칸 없이 44칸을 받는다)"""
SEEN_MM = 1.0
"""카메라로 본 블록이 이만큼 넘게 간 것이 두 걸음 이어지면(가운데 값) 닿은 것이다. 블록 읽기의 흔들림은 0.3 ~ 0.8 mm다"""


def eye_cells(push: F) -> list[float]:
    """밀기의 읽기들 → 휨을 쓰지 않는 칸들 (`EYE_CELLS`의 차례).

    앞의 칸들은 닿은 자리와 민 양을 휨으로만 안다: 휨이 안 읽히면 끝까지 "아직 안 닿았다"이고 기울기도 모두 0이다. 12-27 실물 판은
    그래서 위층이 블록과 1:1로 27 mm를 끌려가는데도 계속 밀어 탑을 무너뜨렸다. 여기서는 카메라가 본 블록으로 닿은 걸음을 찾고, 민 양은
    팔이 그 뒤로 간 양으로 센다 (블록은 나올수록 덜 읽힌다). 휨과 위층을 못 읽은 몫도 따로 둔다: 0과 "못 읽음"은 다르다."""
    r = READ.index
    at, block, above = push[:, r("at")], push[:, r("block")], push[:, r("above")]
    first = -1
    for i in range(len(push)):
        two = block[i : i + 2]
        two = two[~np.isnan(two)]
        if len(two) and float(np.median(two)) > SEEN_MM and not np.isnan(block[i]):
            first = i
            break
    gone = np.zeros(len(push))
    if first >= 0:
        gone[first:] = np.maximum(at[first:] - (at[first] - block[first]), 0.0)
    near = gone >= gone[-1] - 10.0
    return [
        float(np.isnan(push[-4:, r("flex")]).mean()),
        float(np.isnan(above[-3:]).mean()),
        1.0 if first >= 0 else 0.0,
        float(gone[-1]) / 40.0,
        _slope(gone[near], above[near]),
        _slope(gone[near], push[near, r("beside")]),
        _slope(gone[near], push[near, r("below")]),
    ]


def features(reads: F, layer: int, place: int) -> NDArray[np.float32]:
    """지금까지 읽은 걸음들 (걸음, len(READ)) → 정책에 넣는 칸. 밀기 단계의 칸은 `push_env.features`와 같은 뜻이다."""
    a = np.asarray(reads, dtype=np.float64)
    r = READ.index
    pulling, looking = a[:, r("phase")] == PULLING, a[:, r("phase")] == LOOKING
    push, look, pull = a[~pulling & ~looking], a[looking], a[pulling]
    at, flex = push[:, r("at")], np.nan_to_num(push[:, r("flex")], nan=0.0)
    hit = np.flatnonzero(flex > TOUCH_MM)
    first = int(hit[0]) if len(hit) else -1
    if first >= 0:
        touch_at = float(at[first] - flex[first])
        gone = np.where(np.arange(len(push)) >= first, at - flex - touch_at, 0.0)
    else:
        gone = np.zeros(len(push))
    near = gone >= gone[-1] - 10.0
    block = push[:, r("block")]

    def last(part: F, col: str, n: int = 3) -> float:
        return _mid(part[-n:, r(col)])

    def now(part: F, col: str) -> float:
        v = part[-1, r(col)]
        return 0.0 if np.isnan(v) else float(v)

    def first3(col: str) -> float:
        return _mid(push[:3, r(col)])

    out = [
        1.0 if len(pull) else 0.0,
        push[-1, r("sent")] / 40.0,
        len(push) / 40.0,
        flex[-1],
        flex[-2] if len(push) > 1 else 0.0,
        float(flex[-4:].mean()),
        float(flex.max()),
        float(flex[first:].mean()) if first >= 0 else 0.0,
        1.0 if first >= 0 else 0.0,
        gone[-1] / 40.0,
        (gone[-1] if np.isnan(block[-1]) else block[-1]) / 40.0,
        now(push, "above") / 5.0,
        last(push, "above") / 5.0,
        first3("above") / 5.0,
        _slope(gone[near], push[near, r("above")]),
        now(push, "beside") / 5.0,
        (last(push, "beside") - first3("beside")) / 5.0,
        _slope(gone[near], push[near, r("beside")]),
        last(push, "below") / 5.0,
        _slope(gone[near], push[near, r("below")]),
        (last(push, "end_up") - first3("end_up")),
        layer / 13.0,
        1.0 if place == 0 else 0.0,
    ]
    # 돌림판을 돌려 옆에서 본 것 (보지 않았으면 0)
    if len(look):
        side = np.nan_to_num(look[-1], nan=0.0)
        out += [
            1.0,
            float(side[r("block")]) / 40.0,
            float(side[r("above")]) / 5.0,
            float(side[r("beside")]) / 5.0,
            float(side[r("below")]) / 5.0,
            float(side[r("end_up")]),
        ]
    else:
        out += [0.0] * 6
    seen = eye_cells(push)
    if not len(pull):
        return np.asarray(out + [0.0] * (SIZE - len(EYE) - len(out)) + seen, dtype=np.float32)
    sent = pull[:, r("sent")]
    close = sent >= sent[-1] - 10.0
    held = last(push, "block")
    """물기 앞에 블록이 나와 있던 양"""

    def since(col: str) -> float:
        return last(pull, col) - last(push, col)

    out += [
        sent[-1] / 70.0,
        len(pull) / 25.0,
        (last(pull, "block", 1) - held) / 70.0
        if not np.isnan(pull[-1, r("block")])
        else sent[-1] / 70.0,
        held / 40.0,
        since("above") / 5.0,
        (now(pull, "above") - last(push, "above")) / 5.0,
        _slope(sent[close], pull[close, r("above")]),
        since("beside") / 5.0,
        _slope(sent[close], pull[close, r("beside")]),
        since("below") / 5.0,
        float(pull[0, r("end_up")]) - last(push, "end_up"),
        last(pull, "end_up") - float(pull[0, r("end_up")]),
        _slope(sent[close], pull[close, r("end_up")]),
        float(pull[0, r("width")]) - 16.6,
        float(pull[-1, r("nudge")]) / 2.0,
        *seen,
    ]
    assert len(out) == SIZE, len(out)
    return np.asarray(out, dtype=np.float32)


@dataclass(frozen=True)
class Reward:
    """시도 하나의 점수 (`push_env.Reward`와 같은 값에, 물고 당기는 끝들을 더했다)."""

    out: float = 1.0
    fell: float = -5.0
    stop: float = -0.2
    """그만두거나, 놓거나, 손 자리가 없거나, 놓치면 다른 블록을 다시 해야 한다"""
    dropped: float = 0.3
    """밀려서 탑 밖으로 떨어진 블록: 빠지긴 했지만 손에 없어 탑 위에 놓으려면 책상에서 다시 집어야 한다"""
    look: float = -0.005
    drag_per_mm: float = 0.1
    drag_most: float = 1.5
    """위 블록들이 끌려간 양(가운데 값)의 벌"""

    def end(self, result: str, drag_mm: float) -> float:
        if result in ("fell", "broken"):
            return self.fell
        base = {"out": self.out, "dropped": self.dropped}.get(result, self.stop)
        return base - min(self.drag_per_mm * max(drag_mm, 0.0), self.drag_most)


CLIP = 5.0
"""값 망에 넣는 칸은 평균에서 표준편차의 이 배까지만 (튄 읽기 하나가 값을 흔들지 않게)"""


class QPolicy:
    """배운 값 망으로 손짓을 고른다: 고를 수 있는 것 가운데 값이 가장 큰 것. 망 여럿이면 값의 평균에서 흩어짐의 몇 배를 뺀다."""

    def __init__(self, path: str | Path, eps: float = 0.0, doubt: float | None = None) -> None:
        z = np.load(path)
        self.nets = int(z["nets"])
        self.layers = int(z["layers"])
        self.w = [[z[f"w{k}_{i}"] for i in range(self.layers)] for k in range(self.nets)]
        self.b = [[z[f"b{k}_{i}"] for i in range(self.layers)] for k in range(self.nets)]
        self.mean, self.scale = z["mean"], z["scale"]
        self.clip = float(z["clip"]) if "clip" in z else np.inf
        self.ends = bool(z["ends"]) if "ends" in z else False
        """위층 칸을 끝면이 보이는 층만의 읽기로 배웠는가 (`Ends`, `extract_fit.py fit --ends`): 쓰는 쪽이 같은 읽기를 넣어야 한다"""
        self.base = str(z["base"]) if "base" in z else ""
        """규칙에서 벗어날 이득을 배운 망이면 그 규칙 (`pull_cells.chosen`)"""
        self.bite = str(z["bite"]) if "bite" in z else ""
        """그 이득을 잰 물기의 무는 법 (`pull_ways.squaring`의 `@` 뒤): 쓰는 쪽도 그렇게 문다"""
        self.margin = float(z["margin"]) if "margin" in z else 0.0
        many = len(self.b[0][-1])
        self.tried = z["tried"].astype(np.bool_) if "tried" in z else np.ones(many, np.bool_)
        """그 이득을 배울 때 갈라 본 손짓들: 나머지의 이득은 모른다"""
        if doubt is None:
            doubt = float(z["doubt"]) if "doubt" in z else 0.0
        self.eps, self.doubt = eps, doubt

    def values(self, x: NDArray[np.float32]) -> F:
        """손짓마다의 값 (망, 손짓)."""
        v = np.asarray(x, dtype=np.float64)
        if v.shape[-1] == SIZE and len(self.mean) < SIZE:
            # 앞서 배운 망은 뒤에 넣은 칸을 모른다: 휨 없이 낸 칸(12-27), 그 앞의 망은 옆에서 본 칸(12-24)도. 그 칸을 빼고 넣는다
            late = EYE if len(self.mean) == SIZE - len(EYE) else (*LOOK, *EYE)
            v = np.delete(v, late, axis=-1)
        h0 = np.clip((v - self.mean) / self.scale, -self.clip, self.clip)
        out = []
        for w, b in zip(self.w, self.b, strict=True):
            h = h0
            for i, (wi, bi) in enumerate(zip(w, b, strict=True)):
                h = h @ wi.T + bi
                if i < len(w) - 1:
                    h = np.maximum(h, 0.0)
            out.append(h)
        return np.stack(out)

    def pick(
        self, x: NDArray[np.float32], mask: NDArray[np.bool_], rng: np.random.Generator
    ) -> int:
        if self.eps > 0.0 and rng.random() < self.eps:
            return int(rng.choice(np.flatnonzero(mask)))
        q = self.values(x)
        score = q.mean(axis=0) - self.doubt * q.std(axis=0)
        score[~mask] = -np.inf
        return int(np.argmax(score))
