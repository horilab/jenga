"""사람이 둔 수를 깊이로 읽기 (갈래 007, 2026-12-23): 사람이 탑에서 뺀 자리와, 탑 위에 새로 놓은 블록.

- 빈자리 (`ends`, `read`): 끝면의 칸마다, 블록이 없다면 카메라에서 나간 줄이 구멍의 바닥·천장·옆 블록 가운데 어디에 닿아 얼마나 더 깊이
  읽힐지를 셈한다. 잰 깊이가 그 깊이의 몇 배인지와, 그 깊이를 따라 같이 커지는지를 본다: 0이면 블록이 있고 1이면 없다. 층이 통째로 밀려 있어도
  되게, 같은 층에서 있는 블록의 끝면을 0으로 둔다.
- 새 블록 (`laid`): 새 층 윗면 높이로 읽힌 칸에서 아는 블록을 빼고, 남은 칸에 블록 윗면(75 × 25 mm)을 맞춘다.
- 자리와 자세는 모두 그 장에서 푼 탑에 견준 것이다: 팔이 서는 자리는 자세마다 몇 mm씩 틀린다.

실물 사진으로 잰 것은 log.md의 "사람 차례"에 있다. 빈자리는 옆에서 낮게 봐야 갈린다 (`side_camera`): 둘레 보기는 탑보다 180 mm 위라, 아래층의
구멍은 3 ~ 4 mm만 깊어 보인다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from numpy.typing import NDArray

F = NDArray[np.float64]
Key = tuple[int, int]
HALF_MM, WIDTH_MM, LAYER_MM = td.HALF_MM, td.WIDTH_MM, td.LAYER_MM

CELL_MM = 2.0
IN_FROM_MM = 25.0
"""면에서 이만큼은 앞에 카메라가 있어야 그 면을 본다"""
SLANT_DEG = 65.0
"""끝면을 이보다 비스듬히 옆에서 보면 쓰지 않는다 (12-05 실물 사진의 헛읽기는 거의 80° 가까운 것이었다)"""
EDGE_MM, SEAM_MM = 3.0, 2.0
"""끝면의 옆 모서리와 층 사이 틈에서 이만큼은 읽지 않는다: 깊이가 번진다"""
LEAST_MM = 3.0
"""블록이 없으면 이보다 깊어 보일 칸만 쓴다"""
FRONT_MM = -3.0
"""끝면보다 이만큼 앞에 읽힌 칸은 다른 것(위에서 나온 블록)이 가린 것이다"""
LAYER_OFF_MM = 5.0
"""한 층이 그 면의 다른 층들과 이보다 더 어긋나 읽히면 그만큼만 믿는다"""
MIN_CELLS = 12
SURE_MM = 4.5
"""구멍이 이만큼은 깊어 보일 끝면만 믿는다: 덜하면 깊이의 틀림(1 mm쯤)과 가리지 못한다"""
THERE, EMPTY, TOO_DEEP = 0.4, 0.6, 1.7
"""있음과 빈자리의 문턱: 12-05 실물 사진의 빈자리 59개는 0.65 ~ 1.14였고, 있는 블록 279개는 0.29를 넘지 않았다"""

SIDES_DEG = (135.0, 315.0, 225.0)
"""옆에서 보는 쪽 (탑 x에서 잰 각): 모서리에서 두 면을 같이 본다. 모든 자리가 두 쪽 가운데 하나에는 보인다"""
Spot = tuple[float, float, float]
"""옆에서 볼 자리 [mm]: 탑 가운데에서 카메라까지, 카메라의 높이, 바라보는 곳의 높이"""
SIDE_SPOTS: tuple[Spot, ...] = (
    (240.0, 300.0, 150.0),
    (240.0, 260.0, 130.0),
    (200.0, 300.0, 130.0),
    (200.0, 260.0, 130.0),
)
"""앞엣것부터 팔이 설 수 있는 것을 고른다. 가까우면 아래층을 더 가파르게 내려다봐 구멍이 얕아 보인다 (1층이 240 mm에서 5.0, 200 mm에서
4.3 mm). 낮으면 위에 블록이 쌓였을 때 윗면이 안 보여 층을 셀 높이를 모른다. 탑이 놓이는 세 곳에서 135°와 315°는 늘 첫 자리에 설 수 있었다
(시뮬레이션 컨트롤러의 길 보기, 2026-12-23)"""
SIDE_J6_DEG = (0.0, 90.0, -90.0, 150.0)
"""카메라는 그대로 두고 손가락만 돌려 보는 각"""


def side_camera(
    x_mm: float, y_mm: float, yaw_deg: float, side_deg: float, spot: Spot, roll_deg: float
) -> F:
    """탑(x_mm, y_mm, yaw_deg)을 옆에서 낮게 보는 카메라 자세 (셀 [m]): z가 보는 쪽이고, 돌리지 않으면 y가 아래다."""
    from_mm, high_mm, aim_mm = spot
    a = math.radians(side_deg + yaw_deg)
    tower = np.array([x_mm, y_mm, aim_mm])
    at = np.array([x_mm + from_mm * math.cos(a), y_mm + from_mm * math.sin(a), high_mm])
    ahead = (tower - at) / np.linalg.norm(tower - at)
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = c * right + s * down, c * down - s * right, ahead
    T[:3, 3] = at * 1e-3
    return T


def stands(
    ik: Callable[[F, list[float] | None], list[list[float]]],
    camera: Callable[[float], F],
    to_tcp: F,
) -> Iterator[list[float]]:
    """손목 카메라를 그 자리에 세우는 관절 각들 (J6은 0°). 카메라는 J6 앞 링크에 달려 다섯 관절로만 움직인다: 자리와 보는 쪽을 정하면 광축으로
    도는 각은 팔이 정하므로, 그 각을 바꿔 가며 J6이 0°로 나오는 풀이를 찾는다. J6이 다른 풀이는 카메라가 엉뚱한 데 선다 (12-23 리허설:
    107 mm 옆). ik(끝점, 가까울 관절 각)은 풀이들, camera(각)은 그만큼 돌린 카메라 자세, to_tcp는 J6이 0°일 때 카메라에서 본 끝점이다."""
    found: list[list[float]] = []
    for start in (0.0, 120.0, 240.0):
        for q in ik(camera(start) @ to_tcp, None):
            roll = start
            for _ in range(8):
                off = (q[5] + 180.0) % 360.0 - 180.0
                if abs(off) < 0.3:
                    break
                roll -= off  # 카메라 축과 J6 축은 20°만 벌어져 있어, J6은 화면이 도는 만큼 돈다
                near = ik(camera(roll) @ to_tcp, [*q[:5], 0.0])
                if not near:
                    break
                q = near[0]
            else:
                continue
            if abs((q[5] + 180.0) % 360.0 - 180.0) >= 0.3 or any(
                max(abs(a - b) for a, b in zip(q[:5], other[:5], strict=True)) < 2.0
                for other in found
            ):
                continue
            found.append(q)
            yield [*q[:5], 0.0]


@dataclass(frozen=True)
class End:
    """한 장에 보인 끝면 하나."""

    layer: int
    index: int
    face: tuple[int, int]
    """탑 좌표에서 그 면이 보는 쪽: (축, 부호)"""
    empty: float
    """0이면 블록이 있고 1이면 없다"""
    cells: int
    """읽은 칸 수"""
    deep_mm: float
    """블록이 없으면 이만큼 깊어 보인다 (칸들의 평균): 클수록 믿을 만하다"""


@dataclass
class _Patch:
    """끝면 하나의 칸들."""

    deep: F
    """끝면이 있을 자리에서 안으로 들어간 깊이 [mm]"""
    if_empty: F
    """블록이 없으면 읽힐 깊이 [mm]"""

    @property
    def middle(self) -> float:
        """가린 칸을 뺀 깊이의 가운데 값 (거의 다 가렸으면 nan)."""
        near = self.deep[self.deep > 2.5 * FRONT_MM]
        return float(np.median(near)) if len(near) >= MIN_CELLS // 2 else math.nan


def ends(
    points: F, eye_mm: F, place: td.Place, layers: int = 13, gone: Collection[Key] = ()
) -> list[End]:
    """이 장에 보인 끝면마다 블록이 있는지. gone: 비어 있는 줄 아는 자리 (층의 어긋남을 셈할 때 뺀다)."""
    p = td.in_tower(points, place)
    eye = td.in_tower(eye_mm[None], place)[0]
    low = place.top_mm - layers * LAYER_MM
    found: list[End] = []
    for axis in (0, 1):
        for sign in (1, -1):
            patches = _patches(p, eye, low, axis, sign, layers)
            middles = {
                k: m
                for k, patch in patches.items()
                if k not in gone and not math.isnan(m := patch.middle)
            }
            if len(middles) < 3:
                continue
            face = float(np.median(list(middles.values())))
            for (layer, index), patch in patches.items():
                own = sorted(m for k, m in middles.items() if k[0] == layer)
                if not own:
                    continue
                # 셋이면 가운데 값, 둘이면 얕은 쪽이 그 층의 끝면이다: 하나가 빠졌어도 남은 블록의 것이다
                zero = own[(len(own) - 1) // 2]
                zero = min(max(zero, face - LAYER_OFF_MM), face + LAYER_OFF_MM)
                deep = patch.deep - zero
                use = (patch.if_empty >= LEAST_MM) & (deep > FRONT_MM)
                if int(use.sum()) < MIN_CELLS:
                    continue
                share = _weighted_median(
                    np.clip(deep[use], FRONT_MM, 40.0) / patch.if_empty[use],
                    np.minimum(patch.if_empty[use], 25.0),
                )
                seen = deep > FRONT_MM
                empty = (share + _slope(patch.if_empty[seen], deep[seen])) / 2
                mean = float(patch.if_empty[use].mean())
                found.append(End(layer, index, (axis, sign), empty, int(use.sum()), mean))
    return found


def _patches(p: F, eye: F, low: float, axis: int, sign: int, layers: int) -> dict[Key, _Patch]:
    """탑의 한 면에 보인 끝면마다의 칸들. p와 eye는 탑 좌표 [mm], low는 이 장에서 책상이 읽힌 높이."""
    out = sign * float(eye[axis]) - HALF_MM
    """면에서 카메라까지"""
    if out < IN_FROM_MM:
        return {}
    flip = 1.0 if axis == 0 else -1.0  # 층의 옆(`across`): 홀수 층은 +y, 짝수 층은 -x
    ahead = sign * p[:, axis] - HALF_MM
    onto = eye + (p - eye) * (-out / np.minimum(ahead - out, -1e-6))[:, None]
    across, up = flip * onto[:, 1 - axis], onto[:, 2] - low
    keep = (ahead < out - 1.0) & (np.abs(across) < HALF_MM) & (np.abs(ahead) < 60.0)
    keep &= (up > 0.0) & (up < layers * LAYER_MM)
    across, up, deep = across[keep], up[keep], -ahead[keep]
    side, high = flip * float(eye[1 - axis]), float(eye[2]) - low
    found: dict[Key, _Patch] = {}
    for layer in range(1 if axis == 0 else 2, layers + 1, 2):
        floor = (layer - 1) * LAYER_MM
        row = (up > floor + SEAM_MM) & (up < floor + LAYER_MM - SEAM_MM)
        for index in (-1, 0, 1):
            middle = index * WIDTH_MM
            if math.degrees(math.atan2(abs(middle - side), out)) > SLANT_DEG:
                continue
            own = row & (np.abs(across - middle) < WIDTH_MM / 2 - EDGE_MM)
            if int(own.sum()) < MIN_CELLS:
                continue
            a, z = across[own] - middle, up[own] - floor
            # 줄이 구멍 안으로 1 mm 들어갈 때 옆으로, 위로 가는 양
            da, dz = (a + middle - side) / out, (z + floor - high) / out
            room = np.minimum(
                np.where(dz < 0.0, z, LAYER_MM - z) / np.maximum(np.abs(dz), 1e-6),
                np.where(da > 0.0, WIDTH_MM / 2 - a, WIDTH_MM / 2 + a)
                / np.maximum(np.abs(da), 1e-6),
            )
            room = np.minimum(room, 2 * HALF_MM)
            pick = _cell_medians(a, z, deep[own])
            found[(layer, index)] = _Patch(deep[own][pick], room[pick])
    return found


def _cell_medians(a: F, z: F, value: F) -> NDArray[np.int64]:
    """칸(CELL_MM 네모)마다 value가 가운데인 점의 번호."""
    cell = np.floor(a / CELL_MM).astype(np.int64) * 1000 + np.floor(z / CELL_MM).astype(np.int64)
    order = np.lexsort((value, cell))
    _, start, count = np.unique(cell[order], return_index=True, return_counts=True)
    return order[start + count // 2]


def _weighted_median(values: F, weights: F) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2.0)])


def _slope(if_empty: F, deep: F) -> float:
    """깊이가 '블록이 없으면 읽힐 깊이'를 따라 커지는 정도 (튀는 칸은 덜 믿는다). 끝면의 자리를 틀리게 알아도 바뀌지 않는다."""
    x, y = np.minimum(if_empty, 25.0), np.clip(deep, FRONT_MM, 30.0)
    w = np.ones(len(x))
    slope = 0.0
    for _ in range(4):
        dx, dy = x - np.average(x, weights=w), y - np.average(y, weights=w)
        slope = float((w * dx * dy).sum() / max((w * dx * dx).sum(), 1e-6))
        w = 1.0 / np.maximum(1.0, np.abs(dy - slope * dx))
    return slope


def read(found: Iterable[End]) -> dict[Key, bool | None]:
    """본 자리마다 블록이 있는지 (참 있다, 거짓 비었다, None 모른다). 여러 장에서 봤으면 구멍이 가장 깊어 보일 장을 따르고, 다른 장이 또렷이 반대로
    말하면 모른다고 한다."""
    seen: dict[Key, list[End]] = {}
    for end in found:
        if end.deep_mm >= SURE_MM:
            seen.setdefault((end.layer, end.index), []).append(end)
    out: dict[Key, bool | None] = {}
    for key, views in seen.items():
        says = [_says(e) for e in sorted(views, key=lambda e: -e.deep_mm)]
        first = says[0]
        out[key] = None if first is None or (not first) in says[1:] else first
    return out


def _says(end: End) -> bool | None:
    if abs(end.empty) < THERE:
        return True
    return False if EMPTY <= end.empty <= TOO_DEEP else None


# ---- 탑 위에 새로 놓인 블록 ----
GRID_MM = 1.5
AROUND_MM = 84.0
ON_MM = 5.0
"""새 층 윗면의 높이에서 이 안이면 그 층의 블록이다"""
KNOWN_MM = 3.0
"""아는 블록의 둘레를 이만큼 넓혀 뺀다"""
SHARE = 0.35
"""윗면의 이만큼은 이어져 보여야 블록으로 본다"""
SLIDE_MM = 20.0
"""먼저 길이 방향으로 이만큼 밀어 본다: 깊이가 빈 띠에 갈린 블록은 보인 조각의 가운데가 블록의 가운데에서 멀다"""
FITS = ((8.0, 2.0), (2.0, 1.0), (1.0, 0.5))
"""맞추며 찾는 폭과 걸음 [mm, °]: 넓게, 그다음 좁게"""
LIKELY = 0.33
"""덮은 칸의 값이 윗면의 이만큼은 돼야 블록이다 (12-05 실물 사진: 블록 열셋은 0.56 ~ 1.0, 블록 옆에 번진 깊이는 0.24까지)"""
MOST_NEW = 4
"""한 층에서 새 블록을 이만큼까지 찾는다"""
UNREAD = 0.5
"""안 읽힌 칸을 덮으면 뚫려 보이는 칸을 덮은 것의 이만큼으로 친다 (12-05 실물 사진: 블록 윗면도 셋에 하나까지 안 읽혔다)"""


UNSEEN, ON, THROUGH, OVER, HIDDEN = range(5)
"""새 층의 높이에서 칸마다 본 것: 깊이가 안 읽힘, 블록 윗면이 있음, 그 자리를 지나 더 아래가 보임, 모르는 것이 그 앞을 가림, 아는 위층 블록이 가림"""


@dataclass(frozen=True)
class Top:
    """탑 위 블록의 자리: 탑에 견준 것."""

    level: int
    """처음 탑의 맨 위에서 몇째 층인가 (1부터)"""
    x_mm: float
    y_mm: float
    yaw_deg: float
    """길이 방향"""

    def covers(self, x: F, y: F, grow_mm: float = 0.0) -> NDArray[np.bool_]:
        return _inside(self.x_mm, self.y_mm, math.radians(self.yaw_deg), x, y, grow_mm)


def _inside(
    x0: float, y0: float, yaw: float, x: F, y: F, grow_mm: float = 0.0
) -> NDArray[np.bool_]:
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = x - x0, y - y0
    along, aside = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
    return (along < HALF_MM + grow_mm) & (aside < WIDTH_MM / 2 + grow_mm)


def laid(points: F, eye_mm: F, place: td.Place, known: Sequence[Top]) -> list[Top]:
    """탑 위에서 known이 아닌 블록들. 아는 블록의 맨 위층과 그 위층까지 본다."""
    p = td.in_tower(points, place)
    eye = td.in_tower(eye_mm[None], place)[0]
    p = p[p[:, 2] < eye[2] - 1.0]
    n = int(2 * AROUND_MM / GRID_MM)
    grid = (np.arange(n, dtype=np.float64) + 0.5) * GRID_MM - AROUND_MM
    x, y = np.meshgrid(grid, grid, indexing="ij")
    found: list[Top] = []
    for level in range(1, max((t.level for t in known), default=0) + 2):
        seen = _seen_at(p, eye, place.top_mm + level * LAYER_MM, n, level, known)
        on = seen == ON
        worth = np.select([on, seen == THROUGH, seen == OVER, seen == UNSEEN], [1, -1, -1, -UNREAD])
        taken = [t for t in known if t.level == level]
        for _ in range(MOST_NEW):
            for top in taken:  # 한자리에 두 블록은 없고, 갈려 보인 나머지 조각도 새 블록이 아니다
                around = top.covers(x, y, KNOWN_MM)
                on[around], worth[around] = False, 0.0
            for top in taken:
                worth[top.covers(x, y, -KNOWN_MM)] = -1.0
            _, parts, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8))
            cells = stats[1:, cv2.CC_STAT_AREA]
            if not len(cells) or cells.max() * GRID_MM**2 < SHARE * 2 * HALF_MM * WIDTH_MM:
                break
            top, score = _fit_top(level, parts == 1 + int(np.argmax(cells)), worth, x, y)
            taken.append(top)
            if score * GRID_MM**2 > LIKELY * 2 * HALF_MM * WIDTH_MM:
                found.append(top)
    return found


def _seen_at(p: F, eye: F, z: float, n: int, level: int, known: Sequence[Top]) -> NDArray[np.int64]:
    """높이 z의 판을 칸으로 나눠, 카메라에서 나간 줄이 그 칸을 지나며 무엇을 봤는지 센다 (가장 많은 것)."""
    dz = p[:, 2] - z
    at = eye[:2] + (p[:, :2] - eye[:2]) * ((eye[2] - z) / (eye[2] - p[:, 2]))[:, None]
    what = np.select([dz <= -ON_MM, dz < ON_MM], [THROUGH, ON], OVER)
    for top in known:
        if top.level > level:
            what[(dz >= ON_MM) & top.covers(p[:, 0], p[:, 1], 2 * KNOWN_MM)] = HIDDEN
    cell = np.floor((at + AROUND_MM) / GRID_MM).astype(np.int64)
    inside = ((cell >= 0) & (cell < n)).all(axis=1)
    index = (cell[inside, 0] * n + cell[inside, 1]) * 5 + what[inside]
    count = np.bincount(index, minlength=n * n * 5).reshape(n, n, 5)
    return np.where(count.sum(axis=2) == 0, UNSEEN, count.argmax(axis=2))


def _fit_top(level: int, own: Any, worth: F, x: F, y: F) -> tuple[Top, float]:
    """이어진 칸(own)에 블록 윗면을 맞춘다: 덮은 칸의 값(worth)을 더한 것이 가장 큰 자리."""
    spots = np.stack([x[own], y[own]], axis=1).astype(np.float32)
    (cx, cy), (w, h), turn = cv2.minAreaRect(spots)

    def score(at: tuple[float, float, float, float]) -> float:
        return float(worth[_inside(*at[:3], x, y)].sum()) - 0.02 * at[3]

    first = math.radians(turn if w >= h else turn + 90.0)
    slid = [
        (float(cx) + d * math.cos(a), float(cy) + d * math.sin(a), a, abs(d) + more)
        for a, more in ((first, 0.0), (first + math.pi / 2, 1.0))
        for d in np.arange(-SLIDE_MM, SLIDE_MM + 1.0, 2.5)
    ]
    best = max(slid, key=score)[:3]
    for span, step in FITS:
        steps = np.arange(-span, span + step / 2, step)
        around = [
            (best[0] + dx, best[1] + dy, best[2] + math.radians(da), abs(dx) + abs(dy) + abs(da))
            for dx in steps
            for dy in steps
            for da in steps
        ]
        best = max(around, key=score)[:3]
    yaw = (math.degrees(best[2]) + 90.0) % 180.0 - 90.0
    return Top(level, best[0], best[1], yaw), score((*best, 0.0))


# ---- 사람이 둔 수 ----
TOLD = 6
"""모르는 자리는 이만큼만 말한다"""


@dataclass
class Turned:
    """사람 차례 뒤 탑이 달라진 것."""

    gone: list[Key] = field(default_factory=list)
    """있던 블록이 없는 자리"""
    laid: list[Top] = field(default_factory=list)
    """탑 위의 새 블록"""
    unread: list[Key] = field(default_factory=list)
    """있는지 모르는 자리"""
    lost: bool = False
    """탑이 안 보인다: 무너졌을 수 있다"""

    @property
    def clear(self) -> bool:
        """하나를 빼서 위에 놓았다."""
        return not self.lost and len(self.gone) == 1 and len(self.laid) == 1

    @property
    def even(self) -> bool:
        """뺀 만큼 놓았다."""
        return not self.lost and len(self.gone) == len(self.laid) > 0

    @property
    def same(self) -> bool:
        """바뀐 것이 안 보인다."""
        return not (self.lost or self.gone or self.laid)

    def told(self) -> str:
        if self.lost:
            return "탑이 안 보인다"
        gone = ", ".join(f"{k}층 {i:+d}" for k, i in self.gone) or "없음"
        unread = ", ".join(f"{k}층 {i:+d}" for k, i in self.unread[:TOLD])
        if len(self.unread) > TOLD:
            unread += f" 등 {len(self.unread)}곳"
        tops = ", ".join(
            f"새 {t.level}층째 ({t.x_mm:.0f}, {t.y_mm:.0f}) mm {t.yaw_deg:.0f}°" for t in self.laid
        )
        return f"뺀 자리 {gone}, 위에 새 블록 {tops or '없음'}" + (
            f", 모르는 자리 {unread}" if unread else ""
        )


def turned(
    believed: Collection[Key],
    found: Iterable[End],
    out: Collection[Key],
    new: Sequence[Top],
) -> Turned:
    """믿던 자리(believed)와 본 끝면에서 사람이 둔 수. out: 나와 있는 블록의 자리 (뒤에서 보면 빈자리처럼 깊다)."""
    says = read(found)
    gone = sorted(k for k in believed if says.get(k) is False and k not in out)
    unread = sorted(k for k in believed if says.get(k) is None and k not in out)
    return Turned(gone, list(new), unread)
