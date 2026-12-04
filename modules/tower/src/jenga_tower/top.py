"""탑 위에 놓을 자리 고르기 (0004의 4, 0003의 3): 탑 위가 제각각이 되어도 눕혀 놓을 평평한 자리를 찾는다.

- 후보는 처음 탑의 자리 약속을 위로 늘인 층(층 수 + 1부터)의 자리다. 블록은 그 층의 길이 방향으로 눕히고, sign 쪽으로
  overhang만큼 밀어 놓는다 (로봇은 문 끝이 탑 밖으로 나오게 놓는다. 사람 흉내는 0으로 쓴다).
- 된다: 받치는 면(위를 보는 면이 놓을 층 높이에서 support 안에 있는 블록)과 닿는 곳들을 감싼 다각형 안에 무게 중심이
  margin 넘게 들어와 있고, 그 가운데 가장 높은 면에 얹은 블록과 그 위의 기둥(위에서 내려놓으므로)이 본 블록(자리의
  블록과 탑 위 블록, 세운 것과 비스듬한 것 포함)과 겹치지 않는다.
- 낮은 층부터, 같은 층은 무게 중심이 더 깊이 들어온 것부터 낸다. 탑이 버티는지(위층 무게로 무너질지)는 보지 않는다.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from jenga_msgs import Block, TowerState
from jenga_tower.geometry import TowerGeometry, Z
from jenga_tower.params import JengaParams

SHRINK = 0.5e-3
"""겹침을 볼 때 블록을 이만큼 줄인다: 맞닿은 블록은 겹친 것이 아니다."""
COLUMN = 1.0
"""놓을 블록 위로 비어 있어야 하는 높이 [m]: 위에서 내려놓으므로 그 위에 얹힌 블록이 없어야 한다."""
FLAT_FACE = math.cos(math.radians(10.0))
"""블록 축 하나가 위에서 이 각 안이면 그 면이 위를 본다."""
ORDER = ((0, 1), (0, -1), (-1, 1), (-1, -1), (1, 1), (1, -1))
"""같은 층, 같은 깊이에서 고르는 (자리, sign) 차례."""


@dataclass(frozen=True)
class TopSpot:
    """탑 위에 놓을 자리."""

    layer: int
    index: int
    sign: int
    """블록을 밀어 놓은 쪽: 층의 길이 방향 × sign"""
    T_block: NDArray[np.float64]
    """놓을 블록의 자세: x가 sign 쪽(문 끝 쪽)이다"""
    margin: float
    """무게 중심이 받치는 곳 안으로 들어온 깊이 [m]"""


@dataclass(frozen=True)
class Box3:
    """블록 하나의 상자."""

    T: NDArray[np.float64]
    half: NDArray[np.float64]
    """상자 축마다의 반길이 [m]"""


def box_of(T: NDArray[np.float64], params: JengaParams) -> Box3:
    b = params.block
    return Box3(T=T, half=np.array([b.length / 2, b.width / 2, b.thickness / 2]))


def overlap(a: Box3, b: Box3, shrink: float = SHRINK) -> bool:
    """두 상자가 겹친다 (분리축 검사). 각 상자를 shrink만큼 줄여 본다."""
    ha, hb = a.half - shrink, b.half - shrink
    d = b.T[:3, 3] - a.T[:3, 3]
    Ra, Rb = a.T[:3, :3], b.T[:3, :3]
    if np.any(np.abs(d) > np.abs(Ra) @ ha + np.abs(Rb) @ hb):
        return False  # 셀 축으로 갈린다 (흔한 경우를 먼저 본다)
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            n = np.cross(Ra[:, i], Rb[:, j])
            if np.linalg.norm(n) > 1e-9:
                axes.append(n / np.linalg.norm(n))
    for n in axes:
        ra = float(np.abs(Ra.T @ n) @ ha)
        rb = float(np.abs(Rb.T @ n) @ hb)
        if abs(float(d @ n)) > ra + rb:
            return False
    return True


def top_face(box: Box3) -> tuple[float, NDArray[np.float64]] | None:
    """위를 보는 면의 (높이, 위에서 본 네 꼭짓점). 위를 보는 면이 없으면(비스듬하면) None."""
    R = box.T[:3, :3]
    k = int(np.argmax(np.abs(R[2, :])))
    if abs(R[2, k]) < FLAT_FACE:
        return None
    up = R[:, k] * math.copysign(1.0, R[2, k])
    i, j = (m for m in range(3) if m != k)
    centre = box.T[:3, 3] + up * box.half[k]
    corners = np.array(
        [
            centre + R[:, i] * box.half[i] * si + R[:, j] * box.half[j] * sj
            for si, sj in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )
    return float(centre[2]), corners[:, :2]


def _ccw(poly: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y = poly[:, 0], poly[:, 1]
    area = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if area >= 0.0 else poly[::-1]


def clip(subject: NDArray[np.float64], window: NDArray[np.float64]) -> NDArray[np.float64]:
    """볼록 다각형 둘의 겹친 곳 (Sutherland–Hodgman). 없으면 빈 배열이다."""
    out = _ccw(subject)
    win = _ccw(window)
    for k in range(len(win)):
        a, b = win[k], win[(k + 1) % len(win)]
        edge = b - a

        def inside(
            p: NDArray[np.float64], a: NDArray[np.float64] = a, edge: NDArray[np.float64] = edge
        ) -> float:
            return float(edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0]))

        points: list[NDArray[np.float64]] = []
        for m in range(len(out)):
            p, q = out[m], out[(m + 1) % len(out)]
            fp, fq = inside(p), inside(q)
            if fp >= 0.0:
                points.append(p)
            if (fp >= 0.0) != (fq >= 0.0):
                points.append(p + (q - p) * (fp / (fp - fq)))
        if not points:
            return np.zeros((0, 2))
        out = np.array(points)
    return out


def hull(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """볼록 껍질 (반시계)."""
    pts = sorted({(round(float(p[0]), 9), round(float(p[1]), 9)) for p in points})
    if len(pts) < 3:
        return np.array(pts)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def depth_inside(poly: NDArray[np.float64], point: NDArray[np.float64]) -> float:
    """점이 볼록 다각형(반시계) 안으로 들어온 깊이: 가장 가까운 변까지의 거리. 밖이면 음수다."""
    if len(poly) < 3:
        return -math.inf
    depth = math.inf
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length < 1e-12:
            continue
        depth = min(
            depth, float(edge[0] * (point[1] - a[1]) - edge[1] * (point[0] - a[0])) / length
        )
    return depth


def footprint(box: Box3) -> NDArray[np.float64]:
    """눕힌 블록을 위에서 본 네 꼭짓점."""
    face = top_face(box)
    if face is None:
        raise ValueError("눕힌 블록이 아니다")
    return face[1]


Face = tuple[float, NDArray[np.float64]]
"""위를 보는 면: (높이, 위에서 본 네 꼭짓점)."""


def support(cand: Box3, tops: Sequence[Face], params: JengaParams) -> tuple[float, float] | None:
    """눕힌 블록 cand(높이는 놓으려는 층)를 받치는 곳: (얹히는 밑면 높이 [m], 무게 중심이 받치는 곳 안으로 들어온 깊이
    [m]). tops는 블록들의 위를 보는 면이다. 놓으려는 높이에서 support 안에 위를 보는 면이 없으면 None이다. 블록은 그
    가운데 가장 높은 면에 얹힌다."""
    under = footprint(cand)
    nominal = float(cand.T[2, 3]) - cand.half[2]
    lo, hi = under.min(axis=0), under.max(axis=0)
    faces: list[Face] = []
    for top in tops:
        if abs(top[0] - nominal) > params.top.support:
            continue
        if np.any(top[1].min(axis=0) >= hi) or np.any(top[1].max(axis=0) <= lo):
            continue
        inter = clip(under, top[1])
        if len(inter):
            faces.append((top[0], inter))
    if not faces:
        return None
    bottom = max(h for h, _ in faces)
    points = [p for h, inter in faces if bottom - h <= params.top.support for p in inter]
    return bottom, depth_inside(hull(np.array(points)), cand.T[:2, 3])


def boxes_of(state: TowerState, params: JengaParams) -> list[Box3]:
    """탑의 블록 상자: 자리의 블록과 탑 위의 블록."""
    return [box_of(b.pose.to_matrix(), params) for b in [*state.slots, *state.top]]


def spot_block(
    geom: TowerGeometry, layer: int, index: int, sign: int, overhang: float
) -> NDArray[np.float64]:
    """후보 자리에 놓을 블록의 자세: x가 sign 쪽이다."""
    T = geom.T_cell_slot(layer, index, protrusion=sign * overhang)
    if sign < 0:
        T[:3, 0] = -T[:3, 0]
        T[:3, 1] = np.cross(Z, T[:3, 0])
    return T


def top_spots(
    geom: TowerGeometry,
    params: JengaParams,
    state: TowerState,
    *,
    overhang: float,
    allowed: Callable[[int, int, int], bool] | None = None,
    extra: Sequence[Block] = (),
    max_layer: int | None = None,
) -> Iterator[TopSpot]:
    """놓을 수 있는 자리: 낮은 층부터, 같은 층은 무게 중심이 더 깊이 든 것부터 하나씩 낸다 (쓰는 만큼만 셈한다).
    allowed(층, 자리, sign)로 거른다 (로봇은 자세 표에 놓는 자세가 있는 자리만). extra는 상태에 없는 블록이다.
    max_layer가 없으면 로봇이 놓는 가장 높은 층(`[top] max_layer`)까지 본다."""
    boxes = boxes_of(state, params) + [box_of(b.pose.to_matrix(), params) for b in extra]
    tops = [face for face in map(top_face, boxes) if face is not None]
    last = params.top.max_layer if max_layer is None else max_layer
    for layer in range(geom.layers + 1, last + 1):
        found: list[tuple[float, int, TopSpot]] = []
        for rank, (index, sign) in enumerate(ORDER):
            if allowed is not None and not allowed(layer, index, sign):
                continue
            T = spot_block(geom, layer, index, sign, overhang)
            held = support(box_of(T, params), tops, params)
            if held is None or held[1] < params.top.margin:
                continue
            bottom, depth = held
            T[2, 3] = bottom + params.block.thickness / 2
            column = T.copy()
            column[2, 3] = bottom + COLUMN / 2
            space = Box3(T=column, half=np.array([*box_of(T, params).half[:2], COLUMN / 2]))
            if any(overlap(space, box) for box in boxes):
                continue
            found.append((-depth, rank, TopSpot(layer, index, sign, T, depth)))
        yield from (spot for _, _, spot in sorted(found, key=lambda f: (f[0], f[1])))
