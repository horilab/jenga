"""탑에서 도구로 밀며 보고 판단하기 (갈래 007, 2026-12-22): 손목 D405 깊이로 블록마다 앞면이 미는 쪽으로 간 양을 재고, 그
양과 도구의 휨으로 걸음마다 이어 밀지 그칠지 고른다.

도구로 밀 때 카메라는 미는 쪽을 거의 따라 보므로(도구 축과 17°쯤), 블록이 밀리거나 끌려가면 그 앞면의 깊이가 바뀐다.
12-13에 한 것처럼 다른 때 찍은 장의 화면 자리를 견주지 않는다: 한 장 안에서 아래층에 견준 차로 읽는다 (원칙 3).

- 블록마다 미는 쪽(d)을 마주 보는 면을 격자로 찍어, 그 화소의 깊이를 셀 좌표로 옮기고, 면에서 d 쪽으로 벗어난 양의 가운데
  값을 낸다 (`face_offsets`). 면이 d와 직각이라 면의 어느 점에서 재도 같은 값이다.
- 밀기 앞 장과 지금 장의 차가 블록이 d 쪽으로 간 양이다. 팔 셈의 틀림(카메라 자리)은 모든 블록에 같이 들어가므로 미는
  층보다 아래층들의 가운데 값을 뺀다 (`advances`).
- 가리거나 깊이가 없는 블록은 내지 않는다 (MIN_POINTS).
- 12-13 실물 기록으로 본 틀림: 탑을 건드리지 않은 두 장(팔은 다시 섰다, 면까지 250 ~ 400 mm, 45° 비스듬)에서 블록마다
  간 양이 대부분 0.5 mm 안, 가장 큼 1.6 mm. 톡 친 앞뒤 장에서는 움직인 블록이 2 ~ 4.5 mm로 나왔다. 도구로 밀 때는
  170 ~ 220 mm에서 17° 비스듬히 본다.

판단(`Judge`): 멈추는 까닭은 다 밀었음, 빡빡함(도구가 휜다), 블록이 미끄러지지 않고 위층이나 바로 아래층이나 옆 블록을 업고
같이 감, 탑이 통째로 밀림, 닿지 않음, 안 보임이다. 이웃이 조금 끌려오다 떨어지는 것은 그치는 까닭이 아니다 (사용자: 이웃 끌림은
재미이고 지는 건 무너질 때다). 업고 가면 더 밀어도 블록이 나오지 않고, 끌려간 층이 그리퍼를 막아 다른 블록도 못 뺀다 (12-22 표식
없는 리허설). 문턱은 12-23 실물에서 민 여섯 번의 걸음(`push_steps.json`)으로 정했다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]

GRID_MM = 1.0
"""면을 찍는 격자"""
EDGE_MM = 2.5
"""면 둘레에서 이만큼 안쪽만 (모서리의 섞인 깊이를 뺀다)"""
MIN_POINTS = 40
"""한 블록 면에서 읽힌 점의 하한 (끝면 25 × 18 mm에서 안쪽 20 × 13 = 260점)"""
BEFORE_MM = -12.0
AFTER_MM = 45.0
"""면에서 벗어난 양을 받는 폭: 앞쪽(도구 끝)은 좁게, 뒤쪽은 다 밀린 38 mm까지"""
FAR_PERCENT = 85.0
FACE_COS = 0.5
"""시선과 면이 이보다 비스듬하면 읽지 않는다"""


@dataclass(frozen=True)
class FaceOffset:
    """블록 하나의 앞면: 믿는 자세의 면에서 d 쪽으로 벗어난 양 [mm]과 읽힌 점 수."""

    mm: float
    """가운데 값"""
    far_mm: float
    """먼 쪽 FAR_PERCENT번째 값: 밀려 들어간 블록은 굴 옆벽에 가려 일부 시선만 끝면에 닿으므로 이것으로 본다"""
    points: int
    share: float
    """찍은 점 가운데 읽힌 몫"""


def face_offsets(
    depth_m: NDArray[np.float32],
    K: F,
    T_cam: F,
    blocks: Mapping[tuple[int, int], F],
    half_m: F,
    d: F,
) -> dict[tuple[int, int], FaceOffset]:
    """depth_m: 깊이 [m] (0은 없음), T_cam: 카메라 → 셀, blocks: (층, 자리) → 블록 자세, half_m: 블록 반 크기 (길이, 폭,
    두께), d: 미는 쪽 (셀, 단위, 수평)."""
    h, w = depth_m.shape
    T_inv = np.linalg.inv(T_cam)
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, d)
    out: dict[tuple[int, int], FaceOffset] = {}
    foremost: dict[int, float] = {}
    for (layer, _), T in blocks.items():
        foremost[layer] = min(foremost.get(layer, np.inf), float(T[:3, 3] @ d))
    for key, T in blocks.items():
        # d를 마주 보는 면의 반두께(d 쪽)와 반폭 (옆 쪽): 블록 축이 d와 나란하면 끝면, 아니면 긴 옆면
        ends = abs(float(T[:3, 0] @ d)) > 0.7
        if not ends and float(T[:3, 3] @ d) > foremost[key[0]] + 5e-3:
            continue  # 긴 옆면은 그 층에서 맨 앞 블록만 보인다
        deep, wide = (half_m[0], half_m[1]) if ends else (half_m[1], half_m[0])
        center = T[:3, 3] - d * deep
        a = np.arange(-(wide * 1e3 - EDGE_MM), wide * 1e3 - EDGE_MM + 0.01, GRID_MM) * 1e-3
        b = (
            np.arange(-(half_m[2] * 1e3 - EDGE_MM), half_m[2] * 1e3 - EDGE_MM + 0.01, GRID_MM)
            * 1e-3
        )
        aa, bb = np.meshgrid(a, b)
        pts = center + aa.reshape(-1, 1) * side + bb.reshape(-1, 1) * up
        ray = center - T_cam[:3, 3]
        if float(ray @ d) / float(np.linalg.norm(ray)) < FACE_COS:
            continue
        cam = pts @ T_inv[:3, :3].T + T_inv[:3, 3]
        front = cam[:, 2] > 0.05
        if not front.any():
            continue
        uv = cam[front] @ K.T
        u = np.rint(uv[:, 0] / uv[:, 2]).astype(int)
        v = np.rint(uv[:, 1] / uv[:, 2]).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        if int(ok.sum()) < MIN_POINTS:
            continue
        u, v = u[ok], v[ok]
        z = depth_m[v, u].astype(np.float64)
        got = z > 0.0
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], axis=1)
        seen = rays[got] * z[got, None]
        cell = seen @ T_cam[:3, :3].T + T_cam[:3, 3]
        r = (cell - center) @ d * 1e3
        near = (r > BEFORE_MM) & (r < AFTER_MM)
        n = int(near.sum())
        if n < MIN_POINTS:
            continue
        mm, far = np.percentile(r[near], [50.0, FAR_PERCENT])
        out[key] = FaceOffset(float(mm), float(far), n, n / len(pts))
    return out


@dataclass(frozen=True)
class Advances:
    """밀기 앞 장에 견주어 블록마다 d 쪽으로 간 양 [mm]."""

    base_mm: float | None
    """아래층들의 가운데 값 (팔 셈의 틀림, 뺀 값). 아래층이 안 보이면 없다"""
    mm: dict[tuple[int, int], float]
    """(층, 자리) → 아래층에 견주어 간 양. 아래층이 안 보이면 비었다"""
    pushed_mm: float | None = None
    """미는 블록이 간 양 (먼 쪽 값으로 잰 것)"""

    def layer(self, layer: int) -> float | None:
        """층의 가운데 값."""
        vals = [v for (k, _), v in self.mm.items() if k == layer]
        return float(np.median(vals)) if vals else None


def advances(
    before: Mapping[tuple[int, int], FaceOffset],
    now: Mapping[tuple[int, int], FaceOffset],
    layer: int,
    index: int,
) -> Advances:
    """layer층 블록을 미는 동안: 두 장에 다 보인 블록마다 간 양에서 그 아래층 블록들의 가운데 값을 뺀다."""
    moved = {k: now[k].mm - before[k].mm for k in now if k in before}
    below = [v for (k, _), v in moved.items() if k < layer]
    if not below:
        return Advances(None, {})
    base = float(np.median(below))
    key = (layer, index)
    pushed = now[key].far_mm - before[key].far_mm - base if key in moved else None
    return Advances(base, {k: v - base for k, v in moved.items()}, pushed)


MOVED_MM = 1.0
"""믿는 자리를 고칠 만큼 간 것: 끝면이 보이는 층. 가만한 층에서 이만큼 읽힌 것은 2 % 안쪽이다 (리허설의 밀기 130번)"""
SIDE_MOVED_MM = 3.0
"""긴 옆면만 보이는 층. 무늬가 없어 가만한 층도 33 ~ 45 %가 1 mm 넘게 읽힌다 (가장 크게 +2.5, -9.6 mm)"""


def filled(new: Advances, old: Advances | None) -> Advances:
    """새로 읽은 것에, 이번에 안 읽힌 블록만 앞에서 읽은 것을 더한다."""
    if old is None or not old.mm:
        return new
    if not new.mm:
        return old
    pushed = old.pushed_mm if new.pushed_mm is None else new.pushed_mm
    return Advances(new.base_mm, {**old.mm, **new.mm}, pushed)


def rode_mm(adv: Advances | None, pushed: int, layer: int, index: int | None = None) -> float:
    """pushed층을 미는 동안 layer층(의 index 블록)이 d 쪽으로 끌려간 양 [mm]: 믿는 탑을 이만큼 옮긴다.

    끝면이 보이는 층(pushed와 홀짝이 같다)은 잰 대로 믿는다. 긴 옆면만 보이는 층은 끝면이 보이는 가까운 위층과 같이 갔다고
    보고, 제 값은 크게 갔을 때만 쓴다. 미는 쪽과 거꾸로 간 값은 버린다: 밀어서 그럴 수 없다."""
    if adv is None or layer < pushed - 1:
        return 0.0
    ends = (layer - pushed) % 2 == 0
    own = adv.layer(layer)
    if ends and index is not None:
        own = adv.mm.get((layer, index), own if layer != pushed else None)
    if ends and own is not None:
        return own if own >= MOVED_MM else 0.0
    if not ends and own is not None and own >= SIDE_MOVED_MM:
        return own
    if layer <= pushed:
        return 0.0
    read = {k for k, _ in adv.mm if k > pushed and (k - pushed) % 2 == 0}
    if not read:
        return 0.0
    mm = adv.layer(min(read, key=lambda k: abs(k - layer)))
    return mm if mm is not None and mm >= MOVED_MM else 0.0


# ---- 걸음마다의 판단 ----

CLOSE_MM = 3.0
"""가까이서 잰 끝면의 이만큼 앞까지는 한 걸음에 간다 (잰 자리의 틀림보다 크게)"""
STEP_MM = 1.0
"""닿고 떨어지는 동안의 걸음"""
SLIDING_MM = 6.0
SLIDE_STEP_MM = 4.0
"""블록이 SLIDING_MM 미끄러져 나갔고 위층이 가만하면 걸음을 이만큼 넓힌다. 위층이 STILL_MM 가면 다시 STEP_MM다"""
STILL_MM = 1.0

GONE_FACES, GONE_STEPS = 3, 2
"""위층의 면이 GONE_FACES개 넘게 읽히다가 GONE_STEPS걸음 잇달아 하나 아래로 떨어지면 위층이 제자리에 없는 것이다. 실물 밀기 21번(12-23, 12-27)
가운데 탑이 무너진 하나에서만 났다"""


def gone(seen: Sequence[int]) -> bool:
    """걸음마다 읽힌 위층 면의 수에서, 위층이 제자리에서 사라졌다 (무너졌거나 크게 기울었다)."""
    last = seen[-GONE_STEPS:]
    return len(last) == GONE_STEPS and max(last) <= 1 and max(seen) >= GONE_FACES


Verdict = Literal["go", "out", "tight", "dragged", "slid", "missed", "blind"]
"""go: 이어 민다. out: 다 밀었다. tight: 빡빡하다 (도구가 휜다). dragged: 위층이나 바로 아래층이나 옆 블록을 업고 간다. slid: 탑이 통째로 밀린다. missed: 믿는 끝면을 지나도 닿지 않는다. blind: 휨도 깊이도 잇달아 읽히지 않는다"""


@dataclass(frozen=True)
class PushStep:
    """밀기 걸음 하나에서 읽은 것."""

    at_mm: float
    """도구 끝이 믿는 끝면에서 들어간 깊이 (명령: 도구가 휘지 않았을 때의 끝, 앞이면 음수)"""
    flex_mm: float | None = None
    """표식으로 읽은 휨"""
    block_mm: float | None = None
    """밀리는 블록이 아래층에 견주어 간 양 (깊이)"""
    above_mm: float | None = None
    """위층들이 간 양 가운데 가장 큰 것 (층의 가운데 값)"""
    beside_mm: float | None = None
    """같은 층 이웃이 간 양 가운데 가장 큰 것"""
    base_mm: float | None = None
    """아래층들이 팔 셈에 견주어 간 양"""
    below_mm: float | None = None
    """바로 아래층이 다른 아래층들에 견주어 간 양 (층의 가운데 값)"""
    faces: Mapping[tuple[int, int], float] | None = field(default=None, compare=False, repr=False)
    """블록마다 아래층에 견주어 간 양 (`Advances.mm` 그대로). 판정(`Judge`)은 쓰지 않는다: 위층을 끝면이 보이는 층만으로 읽게 배운
    값 망(갈래 008 `real_judge.py`)이 여기서 제 읽기를 낸다. 걸음끼리 견줄 때는 보지 않는다"""

    def numbers(self) -> dict[str, float | None]:
        """걸음 기록에 적는 이 걸음의 숫자들 (블록마다의 읽기는 판 프로그램이 따로 적는다)."""
        return {
            k: None if v is None else round(v, 3) for k, v in asdict(self).items() if k != "faces"
        }


@dataclass(frozen=True)
class PushLimits:
    goal_mm: float
    """블록 끝면이 믿는 자리에서 가야 하는 양"""
    touch_mm: float = 0.15
    """휨이 이만큼 넘으면 닿았다"""
    moved_mm: float = 0.8
    """블록이 깊이로 이만큼 넘게 가면 닿았다 (휨이 읽히는데 거의 없으면 두 걸음 잇달아: 아주 헐거운 블록이다)"""
    tight_mm: float = 0.7
    """휨이 이만큼 넘는 것이 tight_steps걸음 잇달면 그 블록이 위층을 받치고 있는 것이다. 12-23 실물에서 잘 빠진 셋(9·11·12층)은 가장 큰 휨이
    0.22 ~ 0.53이었고, 위층을 5 ~ 7 mm 끌고 간 둘(7·8층)은 닿자마자 0.8 ~ 1.5였다"""
    tight_steps: int = 2
    drag_mm: float = 10.0
    """위층이 모두 합쳐 이만큼 가면 그친다 (조금씩 자주 끌려오는 것). 위층은 한 장에 10 mm까지도 틀려 읽혀 요즘 세 걸음의 가운데 값으로 본다"""
    beside_mm: float = 1.5
    """같은 층 옆 블록이 이만큼 넘게 갔고, 요즘 블록이 나아간 양의 beside_share 넘게 같이 오면 끌고 가는 것이다 (끝면끼리라 0.3 mm 안으로
    읽힌다). 12-23 실물 10층은 17 mm부터 옆 블록이 같이 왔고, 23 mm까지 미니 위층도 7 mm 가 있었다"""
    beside_share: float = 0.5
    ride_mm: float = 8.0
    """블록이 가장 가까운 이만큼을 나아가는 동안의 걸음들로, 위층이나 바로 아래층이 가만한지 같이 가는지 본다"""
    ride_noise_mm: float = 0.9
    """층 하나를 읽은 값이 걸음마다 흔들리는 양: 미는 쪽에서 무늬 없는 긴 옆면만 보이는 층은 이만큼 흔들린다 (12-05 실물 장)"""
    ride_odds: float = 4.0
    """같이 간다가 가만하다보다 이만큼(로그 가능도) 더 그럴듯하면 미끄러지지 않고 업고 가는 것이다. 처음에만 붙어 있다 떨어지는 블록은 아니다.
    한 걸음의 차로만 보면 흔들림 0.9 mm에서 가만한 탑을 열에 하나는 그쳤다"""
    ride_steps: int = 2
    """업고 가는 것이 이만큼 잇달아 보이면 그친다 (한 장이 틀린 것으로 그치지 않게)"""
    slide_mm: float = 5.0
    """아래층이 팔 셈에 견주어 이만큼 가면 탑이 통째로 밀린 것으로 본다 (팔 셈의 틀림 1 ~ 2 mm보다 크게)"""
    miss_mm: float = 12.0
    """믿는 끝면을 이만큼 지나도 닿지 않으면 그친다 (12-09: 9층 끝면이 셈보다 6 ~ 8 mm 멀었다)"""
    blind_steps: int = 3


@dataclass
class Judge:
    """밀기 하나의 걸음들을 받아 판단한다."""

    limits: PushLimits
    steps: list[PushStep] = field(default_factory=list)
    touch_mm: float | None = None
    """닿은 때 블록 끝면의 자리 (믿는 끝면에서): 믿는 자리가 얼마나 틀렸나"""
    touched_at: int = 0
    """닿았다고 본 걸음의 번호"""
    heavy: int = 0
    """tight_mm 넘게 휜 것이 잇달아 읽힌 걸음 수"""
    riding: int = 0
    """업고 가는 것이 잇달아 보인 걸음 수"""
    pulling: int = 0
    """옆 블록이 같이 오는 것이 잇달아 보인 걸음 수"""
    sure: bool = False
    """그치는 까닭이 잘 읽히는 것(휨, 옆 블록의 끝면)이다: 곁에 묻지 않는다"""

    def block_at(self, st: PushStep) -> float | None:
        """블록 끝면이 믿는 자리에서 있는 곳 [mm]: 표식이 읽히면 끝 깊이에서 휨을 뺀 것, 아니면 닿은 자리 + 깊이로 잰
        양. 닿기 전이면 None이다."""
        if self.touch_mm is None:
            return None
        if st.flex_mm is not None:
            return st.at_mm - max(st.flex_mm, 0.0)
        if st.block_mm is not None:
            return self.touch_mm + st.block_mm
        return None

    def add(self, st: PushStep) -> Verdict:
        lim = self.limits
        self.steps.append(st)
        k = len(self.steps) - 1
        if self.touch_mm is None:
            if st.flex_mm is not None and st.flex_mm > lim.touch_mm:
                self.touch_mm, self.touched_at = st.at_mm - st.flex_mm, k
            elif st.block_mm is not None and st.block_mm > lim.moved_mm:
                last = self.steps[k - 1].block_mm if k else None
                if st.flex_mm is None or (last is not None and last > lim.moved_mm):
                    self.touch_mm, self.touched_at = st.at_mm - st.block_mm, k
        elif k - self.touched_at <= 2 and self.untouched(st):
            self.touch_mm = None  # 한 걸음만 넘은 흔들림이었다
        recent = self.steps[-lim.blind_steps :]
        if len(recent) == lim.blind_steps and all(
            s.flex_mm is None and s.block_mm is None for s in recent
        ):
            return "blind"
        if self.touch_mm is None:
            return "missed" if st.at_mm >= lim.miss_mm else "go"
        where = self.block_at(st)
        if where is not None and where >= lim.goal_mm - 1e-6:
            return "out"
        if st.flex_mm is not None:
            self.heavy = self.heavy + 1 if st.flex_mm >= lim.tight_mm else 0
        self.pulling = self.pulling + 1 if self.pulls_neighbour() else 0
        self.sure = self.heavy >= lim.tight_steps or self.pulling >= lim.ride_steps
        if self.sure:
            return "tight" if self.heavy >= lim.tight_steps else "dragged"
        self.riding = self.riding + 1 if self.rides() else 0
        if self.riding >= lim.ride_steps:
            return "dragged"
        above = [s.above_mm for s in self.steps[-3:] if s.above_mm is not None]
        if above and float(np.median(above)) >= lim.drag_mm:
            return "dragged"
        if st.base_mm is not None and st.base_mm >= lim.slide_mm:
            return "slid"
        return "go"

    def untouched(self, st: PushStep) -> bool:
        """이 걸음에서는 닿은 것으로 보이지 않는다 (휨도 깊이도 읽히지 않으면 모른다)."""
        lim = self.limits
        still = st.block_mm is None or st.block_mm < lim.moved_mm
        if st.flex_mm is None:
            return st.block_mm is not None and still
        return st.flex_mm < lim.touch_mm / 2 and still

    def gone(self, a: PushStep, b: PushStep) -> float | None:
        """두 걸음 사이에 블록이 간 양: 두 걸음에서 같은 것(표식이나 깊이)으로 잰다."""
        if a.flex_mm is not None and b.flex_mm is not None and self.touch_mm is not None:
            start = max(a.at_mm - max(a.flex_mm, 0.0), self.touch_mm)
            return b.at_mm - max(b.flex_mm, 0.0) - start
        if a.block_mm is not None and b.block_mm is not None:
            return b.block_mm - a.block_mm
        return None

    def pulls_neighbour(self) -> bool:
        """같은 층 옆 블록이 지금 블록과 같이 가고 있다: 조금 끌려오다 선 것은 아니다."""
        lim, now = self.limits, self.steps[-1]
        if now.beside_mm is None or now.beside_mm < lim.beside_mm:
            return False
        for a in reversed(self.steps[:-1]):
            gone = self.gone(a, now)
            if gone is not None and gone >= STEP_MM and a.beside_mm is not None:
                return now.beside_mm - a.beside_mm >= lim.beside_share * gone
        return False

    def rides(self) -> bool:
        """블록이 가까운 걸음들에서 나아가는 동안 위층이나 바로 아래층이 같이 갔다."""
        lim, now = self.limits, self.steps[-1]
        above: list[tuple[float, float]] = []
        below: list[tuple[float, float]] = []
        """(블록이 이 걸음부터 지금까지 간 양의 음수, 층이 간 양)"""
        for a in reversed(self.steps):
            gone = self.gone(a, now)
            if gone is None:
                continue
            for mm, out in ((a.above_mm, above), (a.below_mm, below)):
                if mm is not None:
                    out.append((-gone, mm))
            if gone > lim.ride_mm:
                break
        return any(self.together(rows) > lim.ride_odds for rows in (above, below))

    def together(self, rows: list[tuple[float, float]]) -> float:
        """(블록이 간 양, 층이 간 양)들이 '가만하다'보다 '블록과 같이 간다'에 얼마나 더 맞나 (로그 가능도의 차)."""
        if len(rows) < 3:
            return 0.0
        block, layer = np.array(rows).T
        still, along = float(np.var(layer)), float(np.var(layer - block))
        return (still - along) * len(rows) / (2.0 * self.limits.ride_noise_mm**2)

    def next_mm(self, at_mm: float) -> float:
        """도구 끝이 at_mm에 있을 때 다음 걸음의 폭."""
        if not self.steps:
            return max(-CLOSE_MM - at_mm, STEP_MM)
        if not self.sliding(SLIDING_MM):
            return STEP_MM
        where = self.block_at(self.steps[-1])
        assert where is not None
        return min(SLIDE_STEP_MM, max(self.limits.goal_mm - where, STEP_MM))

    def sliding(self, mm: float) -> bool:
        """블록이 믿는 자리에서 mm 넘게 나아갔고, 빡빡하지 않으며, 위층이 가만하다: 걸음을 넓혀도 된다."""
        st = self.steps[-1] if self.steps else None
        where = self.block_at(st) if st is not None else None
        return (
            st is not None
            and where is not None
            and where >= mm
            and (st.flex_mm is None or st.flex_mm < self.limits.tight_mm)
            and st.above_mm is not None
            and st.above_mm < STILL_MM
        )


def step_of(
    at_mm: float, flex_mm: float | None, layer: int, index: int, adv: Advances | None
) -> PushStep:
    """읽은 것을 걸음 하나로 묶는다."""
    if adv is None or not adv.mm:
        return PushStep(at_mm, flex_mm)
    above = [adv.layer(k) for k in sorted({k for k, _ in adv.mm if k > layer})]
    beside = [v for (k, i), v in adv.mm.items() if k == layer and i != index]
    return PushStep(
        at_mm=at_mm,
        flex_mm=flex_mm,
        block_mm=adv.pushed_mm,
        above_mm=max((v for v in above if v is not None), default=None),
        beside_mm=max(beside, default=None),
        base_mm=adv.base_mm,
        below_mm=adv.layer(layer - 1),
        faces=dict(adv.mm),
    )
