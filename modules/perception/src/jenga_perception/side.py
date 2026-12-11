"""옆 보기 읽기 (2026-12-11, Fable 검토 `build/review-2026-12-11/review.md`의 3.2·3.3): 탑을 옆에서 본 장 하나에서 층
띠를 장으로 찾아 트윈의 층에 짝짓고, 두 장 사이에서 층마다 움직임을 장 안의 기준(먼 배경, 안 건드린 층)에 대어 잰다.

트윈과 팔 셈 카메라 자리는 어림으로만 쓴다: 장을 바로 세울 방향, 층을 셀 차례, 블록을 띠에 짝짓는 데. 자세마다 5 ~ 10
mm 틀려도 띠는 장에서 찾는다. 층 높이의 반보다 덜 틀리면 가까운 층으로 짝지어지고, 그 반을 넘어도 줄무늬 띠(끝면 층)와
민무늬 띠(긴 옆면 층)가 번갈아 짝수·홀수를 가른다.

- `read_side`: 장 하나 → 바로 세운 장, 층 띠(층 번호, 끝면 층인가, 보이는 블록, 잴 열), 층 높이 [화소].
- `side_moves`: 앞 장의 `Side`와 뒤 장 → 층 띠마다 가로 옮김과 먼 배경의 옮김 [화소, mm]. 빼기(배경 대비, 아래층 대비)는
  부르는 쪽이 한다: 무엇을 기준으로 삼을지는 손짓마다 다르다 (톡 자세에서는 보이는 층이 다섯뿐이다).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from horilab_vision.bands import (
    Upright,
    Window,
    comb,
    edge_near,
    patch_shift,
    profile,
    row_edges,
    shift_1d,
    strip_windows,
    stripe_energy,
    textured_box,
    upright,
)
from horilab_vision.render import CLASSES, Block, render
from horilab_vision.render import Camera as RenderCamera
from jenga_msgs import BlockMove, TwinFix

DARK = 50
"""이 밝기 아래의 넓은 덩어리는 그리퍼(검은 출력물)나 장 밖이다: 카메라와 같이 움직여 띠 옮김에서 뺀다"""


EDGE = 12
"""돌린 장의 가장자리에서 이 화소 안은 쓰지 않는다 (장 밖이 섞여 가짜 경계가 선다: 12-11 톡 장의 맨 위 줄)"""


def outside(up: Upright, shape: tuple[int, ...]) -> np.ndarray:
    """돌린 장에서 원래 장 밖이거나 가장자리 EDGE 화소 안인 곳."""
    inside = up.warp(np.ones(shape[:2], np.uint8), nearest=True)
    inside = cv2.erode(inside, np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8), borderValue=0)
    return inside == 0


def dark_mask(gray: np.ndarray) -> np.ndarray:
    """그리퍼와 장 밖: DARK 아래 화소에서 가는 것(끝면의 칠한 줄, 틈의 그림자)을 열기로 지우고, 그리퍼의 나사 같은 구멍을
    닫기로 메운 뒤, 가장자리가 띠 옮김에 서 있는 기준으로 끼지 않게 넓힌다."""
    m = (gray < DARK).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    return cv2.dilate(m, np.ones((31, 31), np.uint8)) > 0


@dataclass(frozen=True)
class Band:
    """장에서 찾은 층 띠 하나 (돌린 장의 화소)."""

    layer: int
    """층 (1부터, 트윈 블록 높이로 센다)"""
    ends: bool
    """끝면들이 보이는 층인가 (아니면 그 층 바깥 블록의 긴 옆면 하나가 보인다)"""
    blocks: tuple[int, ...]
    """보이는 블록 번호 (장면 id, 돌린 장의 왼쪽부터)"""
    block_x: tuple[tuple[float, float], ...]
    """보이는 블록마다 그린 트윈의 가로 범위 (돌린 장): 창을 블록에 짝짓는 데 쓴다"""
    y0: float
    """띠 위 경계"""
    y1: float
    """띠 아래 경계"""
    x0: int
    """잴 열의 시작 (탑 가로 범위에서 어두운 곳을 뺀 가장 긴 구간)"""
    x1: int
    stripes: float
    """줄무늬 세기 (띠의 |∂I/∂u| 평균)"""


@dataclass(frozen=True)
class Side:
    """옆 보기 장 하나를 읽은 것."""

    up: Upright
    gray: np.ndarray
    """바로 세운 장 (회색)"""
    dark: np.ndarray
    """어두운 화소 (그리퍼, 장 밖)"""
    bands: tuple[Band, ...]
    pitch_px: float
    """장에서 잰 층 높이 [화소]"""
    pitch_mm: float
    """트윈의 층 높이 [mm]"""
    shift_v_px: float
    """그린 트윈 대비 장의 층 띠 자리 차 [화소] (+면 장의 띠가 아래, 층 차례를 맞춘 뒤)"""
    tower_x: tuple[int, int]
    """그린 트윈의 탑 가로 범위 (돌린 장)"""
    tower: np.ndarray
    """그린 트윈의 탑 화소를 층 높이만큼 넓힌 것 (돌린 장): 먼 배경 조각은 이 밖에서 고른다"""
    score: float
    """띠 경계 빗 맞춤 세기 (경계 자리 세기 ÷ 줄 평균 세기)"""
    chroma: np.ndarray | None = None
    """빨강 − 파랑 (돌린 장, 색 장을 받았을 때만): 블록(누르스름)과 벽(푸르스름)의 경계가 회색보다 또렷하다. 블록 끝 찾기에
    쓴다 (12-11 실물: 회색으로는 끝 모따기의 그림자 줄을 끝으로 잡아 4.5 mm 안쪽이 나왔다)"""
    zmap: np.ndarray | None = None
    """그린 트윈의 화소마다 카메라 z [m] (돌린 장, 블록이 없으면 inf): 자리마다 눈금을 바로잡는 데 쓴다"""
    zc: float = 0.0
    """층 띠 화소의 그린 z 가운데 값 [m]: 장에서 잰 층 높이 눈금이 이 거리의 것이다"""
    scale_ratio: float = 1.0
    """장에서 잰 눈금 ÷ 그린 트윈 거리(zc)로 셈한 눈금: 12-11 톡 장에서 0.99 ~ 1.02였고, 층 경계를 잘못 잡은 장은 0.91 ·
    1.06이었다"""

    @property
    def px_per_mm(self) -> float:
        """층 띠 가운데 거리(zc)의 눈금 [화소/mm] (장에서 잰 층 높이 ÷ 트윈 층 높이)."""
        return self.pitch_px / self.pitch_mm

    def ppm_at(self, x: float, y: float) -> float:
        """돌린 장의 (x, y) 자리의 눈금 [화소/mm]: 장에서 잰 눈금에 그린 트윈의 거리 비(zc ÷ 그 자리 z)를 곱한다. 카메라가
        탑 옆면을 비스듬히 보면 장의 왼쪽과 오른쪽은 거리가 달라 같은 1 mm가 다른 화소 수다 (C7 가짜 리허설: 한 눈금으로
        바꾸면 카메라가 10 mm 갈 때 과녁 띠가 기준 층보다 0.7 mm 더 간 것으로 읽혀 거짓 닿음이 났다)."""
        if self.zmap is None or self.zc <= 0:
            return self.px_per_mm
        h, w = self.zmap.shape
        z = float(self.zmap[min(max(int(y), 0), h - 1), min(max(int(x), 0), w - 1)])
        return self.px_per_mm * self.zc / z if np.isfinite(z) and z > 0 else self.px_per_mm

    def band(self, layer: int) -> Band | None:
        return next((b for b in self.bands if b.layer == layer), None)


def _project(T_cam: np.ndarray, K: np.ndarray, X: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(T_cam)
    pc = np.asarray(X, float).reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]
    uv = pc @ np.asarray(K, float).T
    return uv[:, :2] / uv[:, 2:3]


def _layers(blocks: Sequence[tuple[int, np.ndarray]]) -> tuple[dict[int, int], float]:
    """블록 번호 → 층 (1부터)과 층 높이 [m] (이웃 층 가운데 높이 차의 가운데 값)."""
    zs = np.array([T[2, 3] for _, T in blocks], float)
    levels = np.sort(zs)
    gaps = np.diff(levels)
    steps = gaps[gaps > 0.005]
    pitch = float(np.median(steps)) if len(steps) else 0.018
    base = float(levels[0])
    return {i: round((T[2, 3] - base) / pitch) + 1 for i, T in blocks}, pitch


def _ends(e: dict) -> bool:
    """그린 트윈에서 그 층의 끝면 화소가 긴 옆면 화소보다 많은가."""
    return e["end_px"] > e["side_px"]


def _longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    best, start, out = 0, None, None
    for x, ok in enumerate([*list(mask), False]):
        if ok and start is None:
            start = x
        elif not ok and start is not None:
            if x - start > best:
                best, out = x - start, (start, x)
            start = None
    return out


def read_side(
    gray: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    blocks: Sequence[tuple[int, np.ndarray]],
    half: np.ndarray,
    min_score: float = 1.3,
    debug: dict | None = None,
    color: np.ndarray | None = None,
) -> Side | None:
    """옆 보기 장 하나를 읽는다. blocks는 장면 블록 (번호, 자세 4 × 4 [m]), half는 블록 반 크기 [m], T_cam은 팔 셈 카메라
    자세 (카메라 → 셀). 층 띠를 둘 넘게 찾지 못하거나 빗 맞춤이 min_score 아래면 None."""
    if not blocks:
        return None
    ids_of = [i for i, _ in blocks]
    layer_of, pitch_m = _layers(blocks)
    T_list = [np.asarray(T, float) for _, T in blocks]
    centers = np.array([T[:3, 3] for T in T_list])
    c = centers.mean(axis=0)
    uv = _project(T_cam, K, np.stack([c, c + np.array([0.0, 0.0, 0.01])]))
    if not np.isfinite(uv).all() or np.linalg.norm(uv[1] - uv[0]) < 1.0:
        return None  # 탑을 위나 아래에서 똑바로 본다: 옆 보기가 아니다
    up = upright(gray.shape, uv[1] - uv[0])
    g = up.warp(gray)
    drawn = render(
        [Block(T[:3, 3], T[:3, :3]) for T in T_list],
        np.asarray(half, float),
        RenderCamera(T_cam, K),
        gray.shape[:2],
    )
    ids = up.warp(drawn.ids.astype(np.float32), nearest=True).astype(np.int32)
    dark = dark_mask(g) | outside(up, gray.shape)

    # 그린 트윈: 층마다 띠 줄, 끝면 층인가, 보이는 블록 (돌린 장의 왼쪽부터)
    expect: dict[int, dict] = {}
    xs_all: list[int] = []
    for k, face in enumerate(drawn.faces, start=1):
        cls = CLASSES[face["cls"]]
        if cls == "top":
            continue
        ys, xs = np.nonzero(ids == k)
        if len(xs) < 200:
            continue
        index = face["block"]
        layer = layer_of[ids_of[index]]
        e = expect.setdefault(layer, {"y0": [], "y1": [], "end_px": 0, "side_px": 0, "blocks": []})
        e["y0"].append(float(np.percentile(ys, 2)))
        e["y1"].append(float(np.percentile(ys, 98)))
        e["end_px" if cls == "end" else "side_px"] += len(xs)
        e["blocks"].append(
            (
                float(xs.mean()),
                ids_of[index],
                len(xs),
                cls,
                float(np.percentile(xs, 2)),
                float(np.percentile(xs, 98)),
            )
        )
        xs_all += [int(np.percentile(xs, 1)), int(np.percentile(xs, 99))]
    if len(expect) < 2:
        return None
    tx0, tx1 = min(xs_all), max(xs_all)
    layers = sorted(expect)
    ey0 = {L: float(np.median(expect[L]["y0"])) for L in layers}
    ey1 = {L: float(np.median(expect[L]["y1"])) for L in layers}
    pitch_guess = float(np.median([ey1[L] - ey0[L] for L in layers]))
    margin = round(pitch_guess * 0.8)
    x0, x1 = max(0, tx0 - margin), min(g.shape[1], tx1 + margin)
    valid = ~dark
    edges = row_edges(g, x0, x1, valid)
    lo = int(max(0, min(ey0.values()) - pitch_guess))
    hi = int(min(g.shape[0], max(ey1.values()) + pitch_guess))
    fit = comb(edges, pitch_guess, lo, hi)
    if len(fit.lines) < 3 or fit.score < min_score:
        return None

    # 층 차례: 그린 경계(층 L의 위 = 층 L+1의 아래)와 장의 빗을 견준다. 가까운 짝의 차의 가운데 값을 출발로, 한 층
    # 위·아래로도 짝지어 줄무늬 띠가 끝면 층에 오는 짝을 고른다.
    bounds = {L: ey0[L] for L in layers}  # 층 L의 위 경계 (돌린 장 줄)
    lines = np.asarray(fit.lines)
    energy = stripe_energy(g, x0, x1, valid)
    gaps = [(a, b) for a, b in itertools.pairwise(lines)]
    gap_energy = [
        float(energy[int(a + 0.2 * (b - a)) : int(b - 0.2 * (b - a)) + 1].mean()) for a, b in gaps
    ]
    d0 = float(np.median([lines[np.argmin(np.abs(lines - y))] - y for y in bounds.values()]))
    if debug is not None:
        debug["expect"] = {
            L: (round(ey0[L]), round(ey1[L]), "E" if _ends(expect[L]) else "L") for L in layers
        }
        debug["lines"] = [round(y) for y in lines]
        debug["d0"] = round(d0, 1)
    best: tuple[float, float, list[tuple[int, float, float, float]]] | None = None
    centers = {L: (ey0[L] + ey1[L]) / 2 for L in layers}
    for d in (d0 - fit.pitch, d0, d0 + fit.pitch):
        assigned = []
        for (a, b), en in zip(gaps, gap_energy, strict=False):
            mid = (a + b) / 2 - d
            L = min(layers, key=lambda k: abs(centers[k] - mid))
            if abs(centers[L] - mid) < 0.5 * fit.pitch:
                assigned.append((L, a, b, en))
        if len(assigned) < 2:
            continue
        ends_e = [en for L, *_, en in assigned if _ends(expect[L])]
        long_e = [en for L, *_, en in assigned if not _ends(expect[L])]
        agree = (np.mean(ends_e) - np.mean(long_e)) if ends_e and long_e else 0.0
        key = agree - abs(d) / (10 * fit.pitch)
        if debug is not None:
            debug.setdefault("candidates", []).append(
                (
                    round(d, 1),
                    round(float(agree), 2),
                    [(L, round(a), round(b), round(en, 1)) for L, a, b, en in assigned],
                )
            )
        if best is None or key > best[0]:
            best = (key, d, assigned)
    if best is None:
        return None
    _, shift_v, assigned = best

    bands = []
    for L, a, b, en in assigned:
        e = expect[L]
        rows = slice(int(a + 0.25 * (b - a)), int(b - 0.25 * (b - a)) + 1)
        ok = ~dark[rows, x0:x1].any(axis=0)
        run = _longest_run(ok)
        if run is None or run[1] - run[0] < pitch_guess:
            continue
        ends = _ends(e)
        seen = sorted(t for t in e["blocks"] if (t[3] == "end") == ends)
        chosen = list({t[1]: t for t in seen}.values()) if ends else [max(seen, key=lambda t: t[2])]
        bands.append(
            Band(
                L,
                ends,
                tuple(t[1] for t in chosen),
                tuple((t[4], t[5]) for t in chosen),
                float(a),
                float(b),
                x0 + run[0],
                x0 + run[1],
                en,
            )
        )
    if len(bands) < 2:
        return None
    grow = round(fit.pitch) | 1
    tower = cv2.dilate((ids > 0).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
    chroma = None
    if color is not None and color.ndim == 3:
        c32 = color.astype(np.float32)
        chroma = up.warp(c32[..., 2] - c32[..., 0])
    zmap, zc = None, 0.0
    if drawn.depth is not None:
        # 그린 트윈의 거리: 화소마다 눈금의 비를 내는 데만 쓴다 (팔 셈 카메라가 몇 mm 틀려도 비는 거의 같다)
        zmap = cv2.warpAffine(
            drawn.depth.astype(np.float32),
            up.M,
            up.size,
            flags=cv2.INTER_NEAREST,
            borderValue=float("inf"),
        )
        in_bands = np.zeros(zmap.shape, bool)
        for b in bands:
            in_bands[int(b.y0) : int(b.y1) + 1, b.x0 : b.x1] = True
        z = zmap[in_bands & np.isfinite(zmap)]
        zc = float(np.median(z)) if z.size else 0.0
    ratio = fit.pitch / (pitch_m * 1000.0) / (float(K[0, 0]) / (zc * 1000.0)) if zc > 0 else 1.0
    return Side(
        up,
        g,
        dark,
        tuple(sorted(bands, key=lambda b: -b.layer)),
        fit.pitch,
        pitch_m * 1000.0,
        shift_v,
        (tx0, tx1),
        tower,
        fit.score,
        chroma,
        zmap,
        zc,
        ratio,
    )


TRUST = 0.8
"""창의 정규화 상관이 이것 넘어야 그 창의 옮김을 믿는다 (12-11 톡 장: 같은 꼴로 옮겨진 띠는 0.9 넘게)"""
PROFILE_TRUST = 0.7
"""띠 전체 기울기 줄 상관이 이것 넘어야 믿는다 (12-11 톡 장: 민무늬 긴 옆면 과녁이 끝 가장자리로 0.71 ~ 1.0, 블록이 따로
움직여 꼴이 바뀐 띠는 0.4 ~ 0.6)"""


SCALE_OK = 0.05
"""층 띠 높이 고침을 내는 눈금 비의 범위 (1 ± 이것): 벗어나면 층 경계를 잘못 잡은 장으로 보고 높이를 고치지 않는다 (12-11
톡 장: 비가 0.91 · 1.06인 장 셋이 높이 고침도 다른 장과 2 ~ 4 mm 달랐다)"""


def side_fix(side: Side) -> TwinFix | None:
    """층 띠로 맞춘 트윈 높이 고침 (`TwinFix`, source bands): 장의 층 띠가 그린 트윈보다 아래에 보이면(+) 실제 탑이 카메라에
    대해 그만큼 낮다. 카메라와 손가락이 같은 팔에 있으니 트윈을 그만큼 내리면 손가락이 과녁 층 가운데로 간다. 높이(셀 z)만
    잡힌다. 잡아 준 점 수는 층 띠 화소 수다. 눈금 비가 1 ± SCALE_OK 밖이면 None."""
    if abs(side.scale_ratio - 1.0) > SCALE_OK:
        return None
    dz = -side.shift_v_px / side.px_per_mm
    pixels = int(sum((b.y1 - b.y0) * (b.x1 - b.x0) for b in side.bands))
    return TwinFix(
        shift_mm=[0.0, 0.0, float(dz)],
        normals=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        rms_mm=0.0,
        points=max(0, pixels),
        source="bands",
    )


@dataclass(frozen=True)
class BandMove:
    """층 띠 하나의 앞 장 대비 옮김 (돌린 장의 +u 쪽이 +). 띠를 블록 폭쯤의 창으로 나눠 창마다 맞추고, 믿을 창의 가운데
    값을 띠의 값으로 낸다. 층 안의 블록이 따로 움직이면 창마다 갈린다 (spread_px)."""

    layer: int
    ends: bool
    blocks: tuple[int, ...]
    du_px: float
    """믿을 창들 가로 옮김의 가운데 값 (믿을 창이 없으면 nan)"""
    score: float
    """믿을 창들 상관의 가운데 값 (믿을 창이 없으면 모든 창의 가장 큰 값)"""
    spread_px: float
    """믿을 창들 가로 옮김의 흩어짐 (가장 큰 값 − 가장 작은 값)"""
    windows: tuple[Window, ...]
    du_mm: float = float("nan")
    """du_px를 자리마다 눈금(`Side.ppm_at`)으로 바꾼 것 [mm]: 창이면 창 가운데의 눈금, 기울기 줄이면 기울기 세기로 가중한
    눈금"""
    spread_mm: float = 0.0
    source: str = "windows"
    """windows: 믿을 창의 가운데 값. profile: 믿을 창이 없어(민무늬 긴 옆면) 띠 전체의 가로 기울기 줄을 견준 값 (블록 끝
    가장자리가 잡는다)"""


@dataclass(frozen=True)
class SideMoves:
    """앞 장 대비 뒤 장의 옮김."""

    bands: tuple[BandMove, ...]
    background: tuple[float, float, float] | None
    """먼 배경 조각의 (du, dv, 상관) [화소] (돌린 장): 카메라가 돈 만큼이다. 못 찾았으면 None"""
    px_per_mm: float

    def band(self, layer: int) -> BandMove | None:
        return next((b for b in self.bands if b.layer == layer), None)

    def mm(self, du_px: float) -> float:
        return du_px / self.px_per_mm


def side_moves(before: Side, after_gray: np.ndarray, max_mm: float = 15.0) -> SideMoves:
    """앞 장을 읽은 before와 같은 자세의 뒤 장으로 층 띠마다 가로 옮김을 잰다. 띠는 위아래 경계에서 띠 높이의 25 %씩
    물러난 줄을 쓰고(층이 세로로 조금 움직여도 같은 줄), 열은 두 장 다 어둡지 않은 곳이다. 먼 배경은 탑 가로 범위에서
    층 높이 넘게 떨어진, 어둡지 않은 곳에서 무늬가 가장 많은 조각이다."""
    after = before.up.warp(after_gray)
    dark_after = dark_mask(after) | outside(before.up, after_gray.shape)
    max_shift = round(max_mm * before.px_per_mm)
    width = round(1.2 * before.pitch_px)
    ends = {e.layer: e for e in face_ends(before)}
    moves = []
    for b in before.bands:
        y0, y1 = int(b.y0 + 0.2 * (b.y1 - b.y0)), int(b.y1 - 0.2 * (b.y1 - b.y0)) + 1
        wins = strip_windows(
            before.gray,
            after,
            y0,
            y1,
            b.x0,
            b.x1,
            width,
            max_shift,
            round(before.pitch_px / 4),
            valid=~before.dark,
        )
        tracked = _track_end(before, after, dark_after, b, ends.get(b.layer), y0, y1, max_shift)
        if tracked is not None:
            du, du_mm, strength = tracked
            moves.append(
                BandMove(
                    b.layer, b.ends, b.blocks, du, strength, 0.0, tuple(wins), du_mm, 0.0, "end"
                )
            )
            continue
        good = [w for w in wins if w.score >= TRUST]
        if good:
            dus = np.array([w.du for w in good])
            mms = np.array([w.du / before.ppm_at((w.x0 + w.x1) / 2, (y0 + y1) / 2) for w in good])
            du, spread = float(np.median(dus)), float(dus.max() - dus.min())
            score = float(np.median([w.score for w in good]))
            moves.append(
                BandMove(
                    b.layer,
                    b.ends,
                    b.blocks,
                    du,
                    score,
                    spread,
                    tuple(wins),
                    float(np.median(mms)),
                    float(mms.max() - mms.min()),
                )
            )
            continue
        ok = ~(
            before.dark[y0:y1, b.x0 : b.x1].any(axis=0) | dark_after[y0:y1, b.x0 : b.x1].any(axis=0)
        )
        run = _longest_run(ok)
        du, score, du_mm = float("nan"), max((w.score for w in wins), default=-1.0), float("nan")
        if run is not None and run[1] - run[0] >= 0.5 * before.pitch_px:
            xa, xb = b.x0 + run[0], b.x0 + run[1]
            reach = min(max_shift, (xb - xa) // 2)
            pb = profile(before.gray, y0, y1, xa, xb)
            d, s = shift_1d(pb, profile(after, y0, y1, xa, xb), reach)
            if s >= PROFILE_TRUST:
                # 기울기 줄 견주기는 센 가장자리(블록 끝)가 끈다: 그 자리들의 눈금을 기울기 세기로 가중한다
                weight = np.abs(pb) + 1e-6
                ppm = np.array([before.ppm_at(x, (y0 + y1) / 2) for x in range(xa, xb)])
                du, score, du_mm = d, s, d / float((weight * ppm).sum() / weight.sum())
        moves.append(
            BandMove(b.layer, b.ends, b.blocks, du, score, 0.0, tuple(wins), du_mm, 0.0, "profile")
        )
    allowed = ~(before.dark | dark_after | before.tower)
    size = (round(before.pitch_px * 1.2), round(before.pitch_px * 0.8))
    box = textured_box(before.gray, allowed, size)
    bg = patch_shift(before.gray, after, box, max_shift) if box is not None else None
    return SideMoves(tuple(moves), bg, before.px_per_mm)


EDGE_MIN = 5.0
"""끝 가장자리 따라가기: 앞 장의 끝 가장자리 세기가 그 띠 기울기의 가운데 값의 이 배 넘어야 참 가장자리로 본다 (C7: 끝이 장
밖인 보기에서 잡음 꼭대기를 따라가다 아무것도 안 움직였는데 10.6 mm로 읽음)"""
END_MATCH = 0.85
"""끝 가장자리 따라가기: 앞 장 끝 둘레(±1.5 mm)의 가로 기울기 꼴이 뒤 장에서 이만큼 넘게 닮아야 같은 끝으로 본다 (가장 센
가장자리를 고르면 찾는 폭 안의 다른 가장자리로 건너뛰었다: C7 가짜 리허설, 트윈이 21 mm 옮겨짐)"""


def _track_end(
    before: Side,
    after: np.ndarray,
    dark_after: np.ndarray,
    band: Band,
    ends: FaceEnds | None,
    y0: int,
    y1: int,
    max_shift: int,
) -> tuple[float, float, float] | None:
    """긴 옆면 층의 보이는 끝 가장자리를 앞뒤 장에서 따라가 그 옮김 (화소, mm, 앞 장 가장자리 세기)을 낸다. 민무늬 긴
    옆면은 끝 가장자리만 움직임을 알려 주고, 밀려 나가면 가렸던 다른 끝이 드러나 띠 전체 견주기의 상관이 떨어진다
    (C7 가짜 리허설). 두 끝이 다 보이면 둘의 가운데 값이다. 닮은 자리를 못 찾으면 None."""
    if band.ends or ends is None:
        return None
    gb = cv2.Sobel(
        cv2.GaussianBlur(before.gray.astype(np.float32), (0, 0), 1.5), cv2.CV_32F, 1, 0, ksize=3
    )
    ga = cv2.Sobel(
        cv2.GaussianBlur(after.astype(np.float32), (0, 0), 1.5), cv2.CV_32F, 1, 0, ksize=3
    )
    pb, pa = gb[y0:y1].mean(axis=0), ga[y0:y1].mean(axis=0)
    ok_a = ~dark_after[y0:y1].any(axis=0)
    out = []
    half = max(6, round(1.5 * before.px_per_mm))
    usable = ~before.dark[y0:y1].any(axis=0)
    noise = float(np.median(np.abs(pb[usable]))) if usable.any() else float(np.median(np.abs(pb)))
    for u0 in (ends.left, ends.right):
        if u0 is None:
            continue
        k0 = round(u0)
        if not half <= k0 < len(pb) - half:
            continue
        tpl = pb[k0 - half : k0 + half + 1]
        strength = abs(float(pb[k0]))
        if strength < EDGE_MIN * noise:
            continue  # 끝이 장 밖이거나 가려 잡음 꼭대기를 잡았다: 잡음 꼴은 장마다 달라 아무 데나 닮는다
        tn = float(np.linalg.norm(tpl - tpl.mean()))
        if tn <= 1e-6:
            continue
        best: list[tuple[float, int]] = []
        for shift in range(-max_shift, max_shift + 1):
            c = k0 + shift
            if not half <= c < len(pa) - half or not ok_a[c - half : c + half + 1].all():
                continue
            seg = pa[c - half : c + half + 1]
            sn = float(np.linalg.norm(seg - seg.mean()))
            if sn > 1e-6:
                best.append((float((tpl - tpl.mean()) @ (seg - seg.mean())) / (tn * sn), shift))
        if not best:
            continue
        top = max(score for score, _ in best)
        if top < END_MATCH:
            continue
        # 닮음이 거의 같은 자리가 여럿이면(다른 끝, 틈) 앞 장 자리에서 가까운 것
        shift = min((sh for score, sh in best if score >= top - 0.02), key=abs)
        scores = {sh: score for score, sh in best}
        sub = 0.0
        if shift - 1 in scores and shift + 1 in scores:
            cm, c0, cp = scores[shift - 1], scores[shift], scores[shift + 1]
            d = cm - 2 * c0 + cp
            if d < 0:
                sub = float(0.5 * (cm - cp) / d)
        du = shift + sub
        out.append((du, du / before.ppm_at(u0, (y0 + y1) / 2), strength))
    if not out:
        return None
    du = float(np.median([o[0] for o in out]))
    du_mm = float(np.median([o[1] for o in out]))
    return du, du_mm, max(o[2] for o in out)


@dataclass(frozen=True)
class FaceEnds:
    """긴 옆면 층 띠에서 보이는 블록의 두 끝 가장자리 (돌린 장의 u, 못 찾거나 그리퍼에 가렸으면 None)와 세기."""

    block: int
    layer: int
    left: float | None
    right: float | None
    left_strength: float
    right_strength: float


def face_ends(side: Side, search_mm: float = 12.0) -> list[FaceEnds]:
    """긴 옆면 층마다 그 블록의 왼·오른 끝 가장자리를 그린 트윈의 끝 ±search_mm 안에서 찾는다 (팔 셈 카메라가 자세마다
    5 ~ 10 mm 틀린다). 찾을 창에 어두운 화소(그리퍼)가 5 % 넘게 들면 그 끝은 가린 것으로 보고 None이다: 그리퍼 톡 자세에서는
    손가락 쪽 끝이 그리퍼 몸통 뒤에 있어, 그리퍼 가장자리를 블록 끝으로 잘못 잡는다 (12-11 실물 장)."""
    out = []
    search = round(search_mm * side.px_per_mm)
    for b in side.bands:
        if b.ends or not b.block_x:
            continue
        y0, y1 = int(b.y0 + 0.2 * (b.y1 - b.y0)), int(b.y1 - 0.2 * (b.y1 - b.y0)) + 1
        x_lo, x_hi = b.block_x[0]
        ends: list[tuple[float | None, float]] = []
        for guess in (x_lo, x_hi):
            xa, xb = max(0, int(guess - search)), min(side.gray.shape[1], int(guess + search) + 1)
            if xb <= xa or side.dark[y0:y1, xa:xb].mean() > 0.05:
                ends.append((None, 0.0))
                continue
            image = side.chroma if side.chroma is not None else side.gray
            found = edge_near(image, y0, y1, guess, search, ~side.dark)
            ends.append((found[0], found[1]) if found else (None, 0.0))
        out.append(FaceEnds(b.blocks[0], b.layer, ends[0][0], ends[1][0], ends[0][1], ends[1][1]))
    return out


def block_moves(before: Side, moves: SideMoves) -> list[BlockMove]:
    """층 띠 옮김을 블록마다로 (`BlockMove`, 원래 장의 가로·세로 mm). 긴 옆면 층은 보이는 블록 하나가 띠 값을 갖는다.
    끝면 층은 블록마다 그린 가로 범위에 가운데가 든 믿을 창의 가운데 값을, 그런 창이 없으면 띠 값을 갖는다. 띠 값을 모르면
    그 층 블록은 빠진다 (모름은 0이 아니다)."""
    out = []
    for b in moves.bands:
        if not np.isfinite(b.du_px):
            continue
        band = before.band(b.layer)
        ranges = band.block_x if band is not None else ()
        good = [w for w in b.windows if w.score >= TRUST]
        yc = 0.0 if band is None else (band.y0 + band.y1) / 2
        for k, block in enumerate(b.blocks):
            mine = [
                w
                for w in good
                if k < len(ranges) and ranges[k][0] <= (w.x0 + w.x1) / 2 <= ranges[k][1]
            ]
            if b.ends and mine:
                mms = np.array([w.du / before.ppm_at((w.x0 + w.x1) / 2, yc) for w in mine])
                du_mm, spread_mm = float(np.median(mms)), float(mms.max() - mms.min())
                pixels = sum((w.x1 - w.x0) for w in mine) * round(0.6 * before.pitch_px)
            else:
                du_mm, spread_mm = b.du_mm, b.spread_mm
                pixels = int((band.x1 - band.x0) * 0.6 * before.pitch_px) if band is not None else 0
            if not np.isfinite(du_mm):
                continue
            u, v = before.up.vector_back([du_mm, 0.0])[0]
            out.append(
                BlockMove(
                    block=block,
                    u_mm=float(u),
                    v_mm=float(v),
                    spread_mm=max(0.0, spread_mm),
                    pixels=pixels,
                )
            )
    return out


@dataclass(frozen=True)
class BlockRead:
    """장 하나에서 읽은 블록 자리: 그린 트윈 대비 돌린 장의 가로(탑 옆면을 따라) 차 [mm]. 카메라 자리의 오차는 아직 안 뺐다."""

    block: int
    layer: int
    du_mm: float
    how: str
    """ends: 긴 옆면 두 끝의 가운데, end: 긴 옆면 한 끝 (블록 길이는 트윈대로), edge: 끝면 층의 탑 바깥 가장자리 (그
    가장자리의 블록), layer: 끝면 층의 가운데 블록 (그 층 두 가장자리의 가운데 값)"""


OUTER_EDGE = 6.0
"""탑 바깥 가장자리: 벽 쪽에서 안으로 훑어 띠 기울기가 그 띠 가운데 값의 이 배를 처음 넘는 자리"""


def outer_edge(
    image: np.ndarray, dark: np.ndarray, y0: int, y1: int, x_from: float, x_to: float
) -> float | None:
    """띠(y0 ~ y1 줄)에서 x_from(벽 쪽)부터 x_to(탑 안쪽)로 훑어 처음 나오는 센 세로 가장자리 (버금 화소). 끝면 층은
    칠한 줄의 가장자리가 탑 윤곽보다 세서, 가장 센 가장자리를 고르면 줄무늬를 잡는다 (12-11 장 9629). 훑는 길에 어두운
    화소(그리퍼, 장 밖)가 들면 None."""
    w = image.shape[1]
    a, b = round(min(x_from, x_to)), round(max(x_from, x_to))
    a, b = max(1, a), min(w - 1, b)
    if b - a < 5:
        return None
    if dark[y0:y1, a:b].any():
        return None
    gx = np.abs(
        cv2.Sobel(
            cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.5), cv2.CV_32F, 1, 0, ksize=3
        )
    )[y0:y1]
    p = gx.mean(axis=0)
    level = OUTER_EDGE * float(np.median(p))
    xs = range(a, b) if x_from <= x_to else range(b - 1, a - 1, -1)
    for x in xs:
        if p[x] > level:
            k = x
            while 0 < k < w - 1 and p[k + (1 if x_from <= x_to else -1)] > p[k]:
                k += 1 if x_from <= x_to else -1
            sub = 0.0
            if 0 < k < w - 1:
                d = p[k - 1] - 2 * p[k] + p[k + 1]
                if d < 0:
                    sub = float(0.5 * (p[k - 1] - p[k + 1]) / d)
            return k + sub
    return None


def read_blocks(side: Side, search_mm: float = 20.0) -> list[BlockRead]:
    """옆 보기 장 하나에서 블록마다 가로 차를 읽는다 (Fable 검토 3.2의 탑 맞추기 첫걸음). 긴 옆면 층은 그 블록의 보이는 끝
    가장자리로, 끝면 층은 띠의 바깥 가장자리(탑과 벽의 경계)로 잰다. 찾는 폭은 그린 트윈의 끝 ±search_mm다 (12-11 탑은
    8 ~ 12층이 12 ~ 17 mm 옮겨졌다)."""
    out: list[BlockRead] = []
    image = side.chroma if side.chroma is not None else side.gray
    search = round(search_mm * side.px_per_mm)
    for e in face_ends(side, search_mm):
        b = side.band(e.layer)
        if b is None:
            continue
        x_lo, x_hi = b.block_x[0]
        yc = (b.y0 + b.y1) / 2
        diffs = [
            (u - x) / side.ppm_at(u, yc)
            for u, x in ((e.left, x_lo), (e.right, x_hi))
            if u is not None
        ]
        if diffs:
            out.append(
                BlockRead(
                    e.block, e.layer, float(np.mean(diffs)), "ends" if len(diffs) == 2 else "end"
                )
            )
    for b in side.bands:
        if not b.ends or not b.block_x:
            continue
        y0, y1 = int(b.y0 + 0.2 * (b.y1 - b.y0)), int(b.y1 - 0.2 * (b.y1 - b.y0)) + 1
        yc = (b.y0 + b.y1) / 2
        lo = min(x for x, _ in b.block_x)
        hi = max(x for _, x in b.block_x)
        found = {}
        for side_name, guess, inward in (("left", lo, 1), ("right", hi, -1)):
            u = outer_edge(
                image, side.dark, y0, y1, guess - inward * search, guess + inward * search
            )
            if u is not None:
                found[side_name] = (u - guess) / side.ppm_at(u, yc)
        if not found:
            continue
        ordered = sorted(zip(b.block_x, b.blocks, strict=False), key=lambda t: t[0][0])
        mean = float(np.mean(list(found.values())))
        for k, (_, block) in enumerate(ordered):
            if k == 0 and "left" in found:
                out.append(BlockRead(block, b.layer, found["left"], "edge"))
            elif k == len(ordered) - 1 and "right" in found:
                out.append(BlockRead(block, b.layer, found["right"], "edge"))
            else:
                out.append(BlockRead(block, b.layer, mean, "layer"))
    return out


def read_direction(side: Side, T_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """돌린 장의 가로(+u)가 셀에서 가리키는 수평 단위 벡터: `BlockRead.du_mm`을 셀의 옮김으로 바꾸는 쪽이다."""
    d = side.up.vector_back([1.0, 0.0])[0]
    ray = np.array([d[0] / K[0, 0], d[1] / K[1, 1], 0.0])
    world = np.asarray(T_cam, float)[:3, :3] @ ray
    world[2] = 0.0
    n = float(np.linalg.norm(world))
    return world / n if n > 0 else world


@dataclass(frozen=True)
class Offset:
    """블록 하나의 셀 수평 옮김 [mm] (그린 트윈 대비)과 잡힌 쪽."""

    xy: np.ndarray
    """(x, y) [mm]"""
    held: tuple[np.ndarray, ...]
    """잡힌 쪽 (셀 수평 단위 벡터): 없으면 읽은 것이 없고, 하나면 그 쪽 성분만 믿는다"""
    views: int


ANCHOR_LAYERS = 3
"""기준 층: 탑 맨 아래 이만큼의 층은 안 옮겨졌다고 본다 (로봇은 아래 세 층을 빼지 않는다: 2026-11-29 사용자 결정)"""
HUBER_MM = 1.5
"""한꺼번에 풀기에서 남은 차가 이것 넘는 읽기는 무게를 줄인다 (잘못 잡은 가장자리)"""


def tower_offsets(views: list[tuple[np.ndarray, list[BlockRead]]]) -> dict[int, Offset]:
    """여러 옆 보기의 블록 읽기를 한꺼번에 풀어 블록마다 셀의 수평 옮김을 낸다 (Fable 검토 3.3의 블록마다 트윈 첫걸음).
    views는 보기마다 (`read_direction`의 가로 단위 벡터 d, 그 장의 `BlockRead`). 읽기 하나는 d · (블록 옮김) + (그 보기의
    카메라 자리 오차의 d 쪽 성분)이다. 맨 아래 ANCHOR_LAYERS층은 옮김 0으로 묶고, 모든 블록에 옮김 0 쪽으로 아주 약한 무게를
    두어 안 잡힌 쪽은 0에 남긴다. 위·아래 보기는 같이 보인 층으로 이어진다 (보기마다 그 장의 아래 층을 기준으로 빼면 위쪽
    보기에서 옮겨진 층이 기준에 섞였다: B 가짜 장 확인). 남은 차가 HUBER_MM 넘는 읽기는 무게를 줄여 두 번 다시 푼다."""
    blocks = sorted({r.block for _, reads in views for r in reads})
    if not blocks:
        return {}
    col = {b: 2 * k for k, b in enumerate(blocks)}
    nb, nv = len(blocks), len(views)
    layer_of = {r.block: r.layer for _, reads in views for r in reads}
    lowest = min(layer_of.values())
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    base_w: list[float] = []
    for v, (d, reads) in enumerate(views):
        for r in reads:
            row = np.zeros(2 * nb + nv)
            row[col[r.block] : col[r.block] + 2] = np.asarray(d, float)[:2]
            row[2 * nb + v] = 1.0
            rows.append(row)
            rhs.append(r.du_mm)
            base_w.append(0.5 if r.how == "layer" else 1.0)
    n_reads = len(rows)
    for b in blocks:
        anchored = layer_of[b] < lowest + ANCHOR_LAYERS
        for k in range(2):
            row = np.zeros(2 * nb + nv)
            row[col[b] + k] = 1.0
            rows.append(row)
            rhs.append(0.0)
            base_w.append(10.0 if anchored else 0.05)
    A, y, w0 = np.array(rows), np.array(rhs), np.array(base_w)
    w = w0.copy()
    sol = np.zeros(A.shape[1])
    for _ in range(3):
        sw = np.sqrt(w)[:, None]
        sol, *_ = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)
        res = np.abs(A @ sol - y)
        w = w0.copy()
        big = res[:n_reads] > HUBER_MM
        w[:n_reads][big] *= HUBER_MM / res[:n_reads][big]
    out: dict[int, Offset] = {}
    for b in blocks:
        info = np.zeros((2, 2))
        count = 0
        for i in range(n_reads):
            dv = A[i, col[b] : col[b] + 2]
            if np.any(dv):
                info += w[i] * np.outer(dv, dv)
                count += 1
        vals, vecs = np.linalg.eigh(info)
        held = tuple(np.array([vecs[0, k], vecs[1, k], 0.0]) for k in range(2) if vals[k] > 0.5)
        xy = sol[col[b] : col[b] + 2]
        out[b] = Offset(np.array([xy[0], xy[1]]), held, count)
    return out
