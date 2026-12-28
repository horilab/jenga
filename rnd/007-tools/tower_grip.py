"""블록을 보며 물고, 보며 빼기 (갈래 007, 2026-12-24).

12-23 저녁 실물에서 문 블록 셋 가운데 둘은 빼다가 탑이 무너졌다. 그 판의 영상을 재어 보니 셋이 이렇게 갈린다.

| | 오므릴 때 블록이 들린 양 | 처음 2 ~ 3 mm를 당길 때 위층이 (아래층보다 더) 따라온 몫 | 끝 |
|---|---|---|---|
| 12층 | 0.2 mm | 14 % | 빼서 놓음 |
| 11층 | 위 손가락이 끌려 나온 위 블록 밑에 끼었다 | 100 % | 무너짐 |
| 9층 | 1.6 mm (손이 2.6 mm 높았다) | 51 % (팔이 간 만큼 다) | 무너짐 |

앞에서 재는 것(`tower_aim`)은 탑 면만 보고, 손을 대는 높이는 팔 셈에 맡겼다: 재는 자리에서 무는 자리까지 100 mm를 가며 팔이 벗어나는 만큼이
그대로 남았고, 빼는 동안은 아무것도 보지 않았다. 여기서는 무는 자리에 서서 블록의 옆면을 읽어 손을 맞춘 뒤 오므리고, 조금씩 빼면서 장마다
위아래층의 끝면이 따라오는지와 블록이 뜨는지를 재어, 따라오면 도로 넣고 낮춰서 다시 뺀다 (`pull_out`).

- 좌표: 도구 끝점의 좌표다. x는 손가락이 벌어지는 쪽(위아래), y는 블록의 길이를 따라 탑 쪽, z는 도구가 나아가는 쪽이다.
- `read_side`: 장에서 블록 옆면의 위아래 모서리 짝을 찾아 자리와 기울기를 낸다. 두 모서리의 사이가 블록 두께라 거리도 나온다. 그 거리에서 깊이는
  읽히지 않아(92 mm보다 가깝다) 적외선 장만 쓴다. 손가락의 모서리는 까만 것(손가락)이 바깥에 있어 가른다.
- `shifted`: 앞 장에서 오린 끝면을 뒤 장에서 찾아, 탑이 가만히 있었다면 보였을 자리와 견준다. 오므리는 동안의 움직임을 이렇게 잰다.
- 당기는 동안은 문 뒤의 첫 장에서 얼마나 벗어나 있는지를 장마다 곧바로 읽는다 (`tower_follow.Follow`): 걸음을 더하면 도로 넣을 때처럼 긴 걸음에서
  틀린 것이 끝까지 남는다.
- `nip`: 탑 속에서는 약하게 문다 (켰을 때만). 컨트롤러의 잡기는 힘이 하나(10 N쯤)라, 폭을 조금씩 좁히다 손가락이 목표를 못 따라오는 데서 그친다.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from tower_follow import Follow, Off  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

from horilab_msgs import Pose, Steps, Wait, Waited, ask
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Moved,
    Named,
    PathTo,
    ReadState,
    RobotState,
    Stopped,
)
from jenga_skills import TOWER, grab_start
from jenga_skills.pull import Pull, grab_tool
from jenga_tower import JengaParams, TowerGeometry, moved, push_frame

F = NDArray[np.float64]
Key = tuple[int, int]
MM = 1e-3
THICK_MM = 18.17
"""블록의 두께 (12-22 실물 탑의 높이로 잰 값)"""

FROM_PX = 370
"""이 줄보다 왼쪽은 그리퍼 몸통의 그림자가 진다 (1280 × 720 장에서)"""
UNTIL_PX = 560
"""옆 블록이 없어도 이 줄까지만 본다"""
NARROW_PX = ((350, 392), (330, 372), (310, 352))
"""넓게 안 읽힐 때 다시 볼 좁은 띠들. 손이 믿는 것보다 탑 쪽으로 4 mm만 깊이 서도 옆 블록이 더 왼쪽부터 가려, 물 블록의 옆면이 FROM_PX 왼쪽에만
보인다 (12-24 리허설: 물기 셋 가운데 하나가 그래서 안 보고 물었고, 하나는 탑이 무너졌다). 실물 장 10장에서 띠마다 높이가 0.25 mm 안이다. 더 왼쪽은
그림자에 모서리가 묻힌다"""
SAME_MM = 0.4
"""좁은 띠 둘이 이 안에서 같은 높이를 내야 믿는다: 끌려 나온 위 블록에 가린 실물 장은 띠마다 1.1 mm까지 다르다"""
LEAST_PX, ROLL_PX, WIDE_PX = 36, 46, 60
"""옆 블록까지 앞의 것만큼은 보여야 읽고, 둘째 것만큼 보여야 기울기를, 셋째 것만큼 보여야 돈 각까지 믿는다: 실물 장 10장을 좁혀 보니 30 ~ 50줄로는 높이만
0.35 mm 안이고 돈 각은 15°까지 틀렸다. 기울기는 장 27장을 46줄로 좁혀 읽어도 넓게 읽은 것과 0.2° 안이다 (흩어짐 0.05°)"""
UP_PX = 50
"""믿는 자리에서 위아래로 이만큼 안에서 찾는다 (6.7 mm)"""
SLOPE = 0.10
"""믿는 기울기에서 이만큼 안에서 찾는다"""
WIDE = 0.14
"""믿는 거리에서 이만큼 달라도 찾는다 (두 모서리 사이의 몫)"""
TAPER = 0.08
"""두 모서리의 기울기 차이: 블록이 돌아 있으면 한쪽이 더 멀다"""
CAP = 6.0
"""이보다 센 모서리는 같은 세기로 친다"""
FINGER_SHARE = 0.4
"""벌린 손가락에 닿아 보이는 모서리는 손가락의 것일 수 있어 이만큼만 친다"""
OUT_SHARE = 0.5
"""모서리 둘레에 줄이 여럿이면, 가장 센 것의 이 몫을 넘는 것 가운데 가장 바깥 것이 블록의 끝이다 (안쪽은 비쳐 빛나는 띠)"""


AROUND_PX = 9
"""모서리의 세기를 견줄 위아래 둘레"""


@dataclass(frozen=True)
class Side:
    """손가락 사이로 보이는 블록의 옆면 (도구 좌표)."""

    x_mm: float
    """도구 축 자리(y = 0)에서 두께 가운데의 높이"""
    roll_deg: float
    """길이축이 도구 y에서 x 쪽으로 기운 각"""
    turn_deg: float
    """길이축이 도구 y에서 z 쪽으로 돈 각"""
    z_mm: float
    """도구 축 자리에서 옆면까지 (도구 끝점보다 뒤면 음수)"""
    score: float
    """모서리 짝이 얼마나 뚜렷한가"""
    used: float
    """직선에 맞은 세로줄의 몫 (두 모서리 가운데 나쁜 쪽)"""
    spread_px: float
    """직선에서 흔들린 양 (나쁜 쪽)"""
    lines: tuple[tuple[float, float, float, float], tuple[float, float, float, float]]
    """장에서 두 모서리의 양 끝 (u, v, u, v)"""
    end_mm: float | None = None
    """도구 축 자리에서 길이축을 따라 먼 끝까지 (먼 끝이 보이는 장에서만)"""
    level_only: bool = False
    """높이만 읽었다: 기울기도 잰 것이 아니라 믿는 값이다 (`trusted`)"""


def steep(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """줄마다 위아래로 밝기가 바뀌는 세기 (화소마다)."""
    g = cv2.GaussianBlur(image.astype(np.float32), (7, 1), 2.0)
    g = cv2.GaussianBlur(g, (1, 3), 0.8)
    d = np.zeros_like(g)
    d[1:-1] = np.abs(g[2:] - g[:-2]) / 2
    return np.asarray(d, np.float32)


def edges_of(K: F, E: F, B: F, u: F) -> tuple[F, F]:
    """도구 좌표에서 믿는 블록(B, mm)의 카메라 쪽 옆면이 장의 세로줄 u에서 지날 위아래 줄. E는 도구 ← 카메라 (mm)."""
    inv = np.linalg.inv(E)
    out = B[:3, 1] * (1.0 if B[:3, 1] @ (E[:3, 3] - B[:3, 3]) > 0 else -1.0)
    rows = []
    for up in (1.0, -1.0):
        middle = B[:3, 3] + out * 12.5 + B[:3, 2] * up * THICK_MM / 2
        ends = np.array([middle + B[:3, 0] * k for k in (-37.5, 37.5)])
        cam = ends @ inv[:3, :3].T + inv[:3, 3]
        uv = cam @ K.T
        x, y = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
        rows.append(y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (u - x[0]))
    top, bottom = sorted(rows, key=lambda v: float(v.mean()))
    return top, bottom


@dataclass(frozen=True)
class _Face:
    """장에서 뽑아 둔 것."""

    steep: NDArray[np.float32]
    sharp: NDArray[np.float32]
    """모서리다운 정도 (0 ~ 1): 둘레의 가장 센 줄에 견준다. 빛나는 띠가 서서히 밝아지는 곳은 모서리가 아니다"""
    above: NDArray[np.bool_]
    """그 줄 바로 위가 손가락처럼 까맣다"""
    below: NDArray[np.bool_]


def _face(image: NDArray[np.uint8], dark: float) -> _Face:
    soft = cv2.blur(image.astype(np.float32), (5, 3))
    above, below = np.zeros(soft.shape, bool), np.zeros(soft.shape, bool)
    above[4:] = soft[:-4] < dark
    below[:-4] = soft[4:] < dark
    G = steep(image)
    most = cv2.dilate(G, np.ones((2 * AROUND_PX + 1, 1), np.uint8))
    sharp = np.minimum(G / CAP * 1.6, 1.0) * np.minimum(G / np.maximum(OUT_SHARE * most, 1.0), 1.0)
    return _Face(G, sharp, above, below)


def _coarse(
    face: _Face, u: F, top: F, bottom: F, opened: bool
) -> tuple[float, tuple[float, float], tuple[float, float]] | None:
    """모서리 짝의 어림: (점수, 위 (가운데 줄, 기울기), 아래 (가운데 줄, 기울기))."""
    h = face.steep.shape[0]
    um, ui = float(u.mean()), np.rint(u).astype(int)
    a0, b0 = float(np.interp(um, u, top)), float(np.interp(um, u, bottom))
    s0 = float((top[-1] - top[0] + bottom[-1] - bottom[0]) / 2 / (u[-1] - u[0]))
    wide0 = b0 - a0
    slopes = s0 + np.arange(-SLOPE - TAPER, SLOPE + TAPER + 1e-6, 0.01)
    lo = max(int(a0 - UP_PX - WIDE * wide0) - 2, 1)
    hi = min(int(b0 + UP_PX + WIDE * wide0) + 3, h - 1)
    rows = np.arange(lo, hi)
    if len(rows) < wide0:
        return None
    # 기울기 × 줄마다 그 직선을 따라 고른 값
    at = np.clip(
        np.rint(rows[None, :, None] + slopes[:, None, None] * (u - um)[None, None]), 0, h - 1
    ).astype(np.int32)
    strong = cv2.GaussianBlur(face.sharp, (1, 5), 1.2) * 1.6
    weak = FINGER_SHARE if opened else 1.0
    lines = []
    for dark in (face.above, face.below):
        lines.append(np.where(dark, strong * weak, strong)[at, ui].mean(-1))
    inside = np.cumsum(np.minimum(face.steep / CAP, 1.0), axis=0)[at, ui].mean(-1)
    n = len(rows)
    base = np.arange(int(a0 - UP_PX) - lo, int(a0 + UP_PX) - lo + 1)
    base = base[(base >= 0) & (base < n)]
    ks = np.flatnonzero(np.abs(slopes - s0) <= SLOPE + 1e-6)
    best: tuple[float, tuple[float, float], tuple[float, float]] | None = None
    for wide in np.arange(round(wide0 * (1 - WIDE)), round(wide0 * (1 + WIDE)) + 1):
        i = base[base + wide < n]
        if not len(i):
            continue
        j = i + int(wide)
        edge = round(0.1 * wide)
        for dq in range(-round(TAPER / 0.01), round(TAPER / 0.01) + 1, 2):
            k, m = ks, ks + dq
            ok = (m >= 0) & (m < len(slopes))
            k, m = k[ok], m[ok]
            e1, e2 = lines[0][np.ix_(k, i)], lines[1][np.ix_(m, j)]
            within = (inside[np.ix_(m, j - edge)] - inside[np.ix_(k, i + edge)]) / (wide - 2 * edge)
            score = np.minimum(e1, e2) * 0.5 + (e1 + e2) * 0.25 - 1.5 * within
            p, q = np.unravel_index(int(np.argmax(score)), score.shape)
            if best is None or float(score[p, q]) > best[0]:
                first = (float(rows[i[q]]), float(slopes[k[p]]))
                second = (float(rows[j[q]]), float(slopes[m[p]]))
                best = (float(score[p, q]), first, second)
    return best


def _closer(
    face: _Face, line: tuple[float, float], u: F, out: int, opened: bool
) -> tuple[float, float]:
    """어림한 직선 둘레에서 모서리가 가장 뚜렷한 직선 (가운데 줄, 기울기)."""
    h = face.steep.shape[0]
    um = float(u.mean())
    dark = face.above if out < 0 else face.below
    lo, hi = max(int(line[0]) - 24, 0), min(int(line[0]) + 25, h)
    band = cv2.GaussianBlur(face.sharp[lo:hi], (1, 3), 0.8)
    if opened:
        band = np.where(dark[lo:hi], band * FINGER_SHARE, band)
    rows = line[0] + np.arange(-7.0, 7.01, 0.5)
    slopes = line[1] + np.arange(-0.07, 0.0701, 0.005)
    v = rows[:, None, None] + slopes[None, :, None] * (u - um)[None, None]
    at = np.clip(np.rint(v).astype(int) - lo, 0, hi - lo - 1)
    score = band[at, np.rint(u).astype(int)].mean(-1)
    a, b = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(rows[a]), float(slopes[b])


def _straight(points: F, um: float) -> tuple[float, float, float, NDArray[np.bool_]] | None:
    """세기로 무게를 둔 직선: (가운데 줄, 기울기, 흔들림, 맞은 점)."""
    keep = np.ones(len(points), bool)
    fit = np.zeros(2)
    apart = np.zeros(len(points))
    for _ in range(8):
        if keep.sum() < 12:
            return None
        p = points[keep]
        fit = np.polyfit(p[:, 0] - um, p[:, 1], 1, w=np.sqrt(p[:, 2]))
        apart = points[:, 1] - np.polyval(fit, points[:, 0] - um)
        spread = 1.48 * float(np.median(np.abs(apart[keep])))
        keep = np.abs(apart) < max(2.5 * spread, 0.35)
    return float(fit[1]), float(fit[0]), float(np.std(apart[keep])), keep


def _fine(
    face: _Face, line: tuple[float, float], u: F, out: int, opened: bool
) -> tuple[float, float, float, float] | None:
    """어림한 직선 둘레에서 세로줄마다 모서리의 줄을 화소 아래까지 읽어 직선으로: (가운데 줄, 기울기, 흔들림, 맞은 몫). out: 블록의
    바깥이 위(-1)인가 아래(+1)인가."""
    um = float(u.mean())
    dark = face.above if out < 0 else face.below
    G = face.steep
    v = line[0] + line[1] * (u - um)
    got: tuple[float, float, float, float] | None = None
    for half in (7, 4, 3):
        rows: list[tuple[float, float, float, bool]] = []
        for x, y in zip(np.rint(u).astype(int), v, strict=True):
            r = round(float(y))
            if not half + 1 < r < G.shape[0] - half - 2:
                continue
            a = np.arange(r - half, r + half + 1)
            w = G[a, x]
            most = max(OUT_SHARE * float(w[1:-1].max()), 2.0)
            peak = [
                k for k in range(1, len(a) - 1) if w[k] >= max(w[k - 1], w[k + 1]) and w[k] >= most
            ]
            if not peak:
                continue
            free = [k for k in peak if not dark[a[k], x]] if opened else peak
            pick = free or peak
            k = pick[0] if out < 0 else pick[-1]
            bend = w[k - 1] - 2 * w[k] + w[k + 1]
            sub = 0.5 * (w[k - 1] - w[k + 1]) / bend if abs(bend) > 1e-6 else 0.0
            rows.append((float(x), float(a[k] + sub), min(float(w[k]), 20.0), bool(free)))
        clear = [r[:3] for r in rows if r[3]]
        across = clear[-1][0] - clear[0][0] if clear else 0.0
        use = (
            clear if len(clear) >= 20 and across >= 0.45 * (u[-1] - u[0]) else [r[:3] for r in rows]
        )
        if len(use) < 15:
            return None
        points = np.array(use)
        fit = _straight(points, um)
        if fit is None:
            return None
        row, slope, spread, keep = fit
        got = (row, slope, spread, float(keep.sum()) / len(u))
        v = row + slope * (u - um)
    return got


def read_side(
    image: NDArray[np.uint8],
    K: F,
    eye: F,
    block: F,
    until_px: float,
    opened: bool,
    from_px: int = FROM_PX,
) -> Side | None:
    """손가락 사이 블록의 옆면을 세로줄 from_px ~ until_px에서 읽는다. eye는 도구 ← 카메라, block은 도구에서 본 믿는 블록 자세 [m], until_px는
    옆 블록이 시작되는 줄, opened는 손가락이 아직 벌어져 있는지다. 못 읽으면 None이다."""
    until = min(until_px, UNTIL_PX)
    if until - from_px < LEAST_PX:
        return None
    E, B = eye.copy(), block.copy()
    E[:3, 3] /= MM
    B[:3, 3] /= MM
    u = np.arange(from_px, int(until) + 1).astype(float)
    top, bottom = edges_of(K, E, B, u)
    if not (np.isfinite(top).all() and np.isfinite(bottom).all()) or bottom.min() - top.min() < 60:
        return None
    middle = image[
        int(np.clip((top.mean() * 2 + bottom.mean()) / 3, 0, image.shape[0] - 2)) : int(
            np.clip((top.mean() + bottom.mean() * 2) / 3, 2, image.shape[0])
        ),
        from_px : int(until),
    ]
    if not middle.size:
        return None
    black = float(np.percentile(image, 2))
    face = _face(image, black + 0.35 * (float(np.median(middle)) - black))
    rough = _coarse(face, u[::3], top[::3], bottom[::3], opened)
    if rough is None:
        return None
    score, first, second = rough
    shift = float(u.mean() - u[::3].mean())
    lines = []
    for (row, slope), out in ((first, -1), (second, 1)):
        near = _closer(face, (row + slope * shift, slope), u, out, opened)
        fine = _fine(face, near, u, out, opened)
        if fine is None:
            return None
        lines.append(fine)
    return _placed(K, E, lines, float(u.mean()), np.array([u[0], u[-1]]), score)


def _seen(K: F, E: F, u: F, va: F, vb: F) -> F:
    """장의 두 모서리 (줄 va, vb)가 세로줄 u에서 이루는 옆면의 가운데 (도구 좌표, mm): 두께가 정해져 있어 벌어진 만큼이 거리다."""
    far = K[0, 0] * THICK_MM / (vb - va)
    seen = np.stack(
        [(u - K[0, 2]) / K[0, 0] * far, ((va + vb) / 2 - K[1, 2]) / K[1, 1] * far, far], axis=1
    )
    return seen @ E[:3, :3].T + E[:3, 3]


def _placed(
    K: F,
    E: F,
    lines: Sequence[tuple[float, float, float, float]],
    um: float,
    ends: F,
    score: float,
) -> Side | None:
    """두 모서리의 직선 (가운데 줄, 기울기, 흔들림, 맞은 몫)에서 옆면을 셈한다."""
    va, vb = (row + slope * (ends - um) for row, slope, _, _ in lines)
    if (vb - va).min() < 30:
        return None
    P = _seen(K, E, ends, va, vb)
    d = P[1] - P[0]
    if abs(d[1]) < 3.0:
        return None
    if d[1] < 0:
        d = -d
    return Side(
        x_mm=float(P[0, 0] - d[0] / d[1] * P[0, 1]),
        roll_deg=math.degrees(math.atan2(d[0], d[1])),
        turn_deg=math.degrees(math.atan2(d[2], d[1])),
        z_mm=float(P[0, 2] - d[2] / d[1] * P[0, 1]),
        score=score,
        used=min(line[3] for line in lines),
        spread_px=max(line[2] for line in lines),
        lines=(
            (float(ends[0]), float(va[0]), float(ends[1]), float(va[1])),
            (float(ends[0]), float(vb[0]), float(ends[1]), float(vb[1])),
        ),
    )


# ---- 둘레 블록이 따라오나 ----

# ---- 다 빼낸 블록의 옆면 전체 ----

END_STEP_PX = 60
"""모서리를 이만큼씩 바깥으로 따라간다"""
END_LAST_PX = 980
END_INSET_PX, END_BEFORE_PX = 14, 10
"""옆면의 안쪽만 본다: 위아래 모서리에서, 먼 끝에서"""
END_TIMES, END_LEAST = 6.0, 1.0
"""먼 끝으로 치는 세로 모서리의 세기: 옆면 안쪽의 흔들림의 몇 배, 그리고 적어도 (밝기/화소)"""
WHOLE_FROM_PX = (460.0, 560.0)
WHOLE_PX, WHOLE_TURN_DEG, WHOLE_X_MM = 2.0, 16.0, 1.2
"""한 토막으로 읽은 것에서 이보다 벗어나거나 흔들리면 쓰지 않는다. 실물 네 장에서 돈 각이 7°까지 달랐다 (토막 쪽이 틀렸다)"""


def whole_side(image: NDArray[np.uint8], K: F, eye: F, side: Side) -> Side | None:
    """다 빼낸 블록의 옆면을 손가락 앞의 한 토막(side)에서 먼 끝까지 따라가며 다시 읽는다. eye는 도구 ← 카메라다. 토막은 30 mm 남짓이라
    돈 각이 몇 도씩 흔들리고, 길이 쪽 자리는 먼 끝을 봐야만 안다. 먼 끝이 안 보이면 None이다."""
    E = eye.copy()
    E[:3, 3] /= MM
    (u0, a0, u1, a1), (_, b0, _, b1) = side.lines
    um = (u0 + u1) / 2
    pair = [((a0 + a1) / 2, (a1 - a0) / (u1 - u0)), ((b0 + b1) / 2, (b1 - b0) / (u1 - u0))]
    middle = image[max(int((a0 + b0) / 2) - 15, 0) : int((a0 + b0) / 2) + 15, int(u0) : int(u1)]
    if not middle.size:
        return None
    black = float(np.percentile(image, 2))
    face = _face(image, black + 0.35 * (float(np.median(middle)) - black))
    soft = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.2)
    G = np.zeros_like(soft)
    G[:, 1:-1] = (soft[:, 2:] - soft[:, :-2]) / 2
    h, w = image.shape[:2]

    def upright(us: F) -> F:
        """세로줄마다 옆면 안쪽에서 옆으로 밝기가 바뀌는 세기: 먼 끝은 두 모서리에 곧게 서 있다."""
        out = np.zeros(len(us))
        lean = -(pair[0][1] + pair[1][1]) / 2
        for k, x in enumerate(us):
            top, bottom = (row + slope * (x - um) for row, slope in pair)
            v = np.arange(top + END_INSET_PX, bottom - END_INSET_PX)
            at = x + lean * (v - (top + bottom) / 2)
            ok = (v >= 0) & (v <= h - 1) & (at >= 0) & (at <= w - 1)
            if ok.sum() < 20:
                break
            rows, cols = np.rint(v[ok]).astype(int), np.rint(at[ok]).astype(int)
            out[k] = abs(float(np.median(G[rows, cols])))
        return out

    noise = float(np.percentile(upright(np.arange(u0 + 40, u1 - 4)), 95))
    least = max(END_TIMES * noise, END_LEAST)

    def end_in(first: float, last: float) -> float | None:
        us = np.arange(first, last)
        s = upright(us)
        for k in range(1, len(us) - 1):
            if s[k] >= max(s[k - 1], s[k + 1]) and s[k] > least:
                bend = s[k - 1] - 2 * s[k] + s[k + 1]
                return float(us[k] + (0.5 * (s[k - 1] - s[k + 1]) / bend if bend < 0 else 0.0))
        return None

    last, end = u1, None
    fits: list[tuple[float, float, float, float]] = []
    while end is None and last < min(END_LAST_PX, w - 8):
        end = end_in(last - 2, last + END_STEP_PX + 4)
        last = last + END_STEP_PX if end is None else end - END_BEFORE_PX
        u = np.arange(FROM_PX, int(last) + 1).astype(float)
        m = float(u.mean())
        fits = []
        for (row, slope), out in zip(pair, (-1, 1), strict=True):
            fit = _fine(face, (row + slope * (m - um), slope), u, out, False)
            if fit is None:
                return None
            fits.append(fit)
        pair, um = [(fit[0], fit[1]) for fit in fits], m
    if end is None:
        return None
    end = end_in(end - 8, end + 9) or end
    whole = _placed(K, E, fits, um, np.array([FROM_PX, last]), side.score)
    if whole is None:
        return None
    if (
        whole.used < SURE_USED
        or whole.spread_px > WHOLE_PX
        or abs(whole.turn_deg - side.turn_deg) > WHOLE_TURN_DEG
        or abs(whole.x_mm - side.x_mm) > WHOLE_X_MM
    ):
        return None
    va, vb = (np.array([row + slope * (end - um)]) for row, slope in pair)
    at = _seen(K, E, np.array([end]), va, vb)[0]
    along = np.array(
        [math.tan(math.radians(whole.roll_deg)), 1.0, math.tan(math.radians(whole.turn_deg))]
    )
    along /= np.linalg.norm(along)
    return replace(whole, end_mm=float((at - (whole.x_mm, 0.0, whole.z_mm)) @ along))


FACE_FROM_PX = 450
"""손가락 끝이 440번째 세로줄까지 온다: 그 오른쪽에서만 둘레 블록을 견준다"""
FACE_LEAST_PX = 60
"""면이 가로세로로 이만큼은 보여야 견준다"""
FACE_INSET_PX = 5
UP = np.array([0.0, 0.0, 1.0])
MARGIN_PX = 9.0
"""탑이 가만히 있을 때와 팔을 다 따라올 때의 자리 둘레로 이만큼 더 찾는다"""


@dataclass(frozen=True)
class Shift:
    """둘레 블록 하나가 두 장 사이에 움직인 양 [mm]."""

    along_mm: float
    """당기는 쪽으로"""
    up_mm: float
    score: float
    """두 장의 무늬가 맞은 정도 (1이 똑같다)"""


def _project(K: F, eye: F, points: F) -> F:
    """셀의 점들 (n × 3, m)이 장에서 보일 자리 (n × 2). eye는 셀 ← 카메라."""
    cam = (points - eye[:3, 3]) @ eye[:3, :3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:]


def near_face(T: F, half: F, eye: F) -> F | None:
    """블록의 네 옆면 가운데 카메라를 가장 바로 보는 면의 네 꼭짓점 (4 × 3, m)."""
    best: tuple[float, F] | None = None
    for axis, other in ((0, 1), (1, 0)):
        for s in (1.0, -1.0):
            n = T[:3, axis] * s
            c = T[:3, 3] + n * half[axis]
            sight = eye[:3, 3] - c
            facing = float(n @ sight) / float(np.linalg.norm(sight))
            if facing > 0.3 and (best is None or facing > best[0]):
                a, b = T[:3, other] * half[other], T[:3, 2] * half[2]
                best = (facing, np.array([c + a + b, c + a - b, c - a - b, c - a + b]))
    return None if best is None else best[1]


def shifted(
    before: NDArray[np.uint8],
    after: NDArray[np.uint8],
    K: F,
    eyes: tuple[F, F],
    T: F,
    half: F,
    d: F,
    most_mm: float,
) -> Shift | None:
    """앞 장(before)의 블록 T(셀, m)가 뒤 장(after)에서 얼마나 움직여 있나. eyes는 두 장의 셀 ← 카메라, d는 당기는 쪽(단위), most_mm는 블록이
    팔을 다 따라왔을 때 갔을 길이다. 그 면이 장에 덜 보이거나 뒤 장에 없으면 None이다."""
    face = near_face(T, half, eyes[0])
    if face is None:
        return None
    if ((face - eyes[0][:3, 3]) @ eyes[0][:3, 2]).min() < 0.02:
        return None
    h, w = before.shape
    uv = _project(K, eyes[0], face)
    lo = np.maximum(np.ceil(uv.min(axis=0)) + FACE_INSET_PX, (FACE_FROM_PX, 2)).astype(int)
    hi = np.minimum(np.floor(uv.max(axis=0)) - FACE_INSET_PX, (w - 3, h - 3)).astype(int)
    if (hi - lo).min() < FACE_LEAST_PX:
        return None
    middle = (lo + hi) / 2.0
    n = np.cross(face[1] - face[0], face[2] - face[1])
    ray = eyes[0][:3, :3] @ np.linalg.solve(K, np.array([middle[0], middle[1], 1.0]))
    at = eyes[0][:3, 3] + ray * float((face[0] - eyes[0][:3, 3]) @ n) / float(ray @ n)
    ways = np.array([at, at + d * MM, at + UP * MM, at + d * most_mm * MM])
    still, along, rise, follow = _project(K, eyes[1], ways)
    along, rise = along - still, rise - still
    ends = np.array([still, follow]) - middle
    a = np.floor(np.maximum(lo + ends.min(axis=0) - MARGIN_PX, 0)).astype(int)
    b = np.ceil(np.minimum(hi + ends.max(axis=0) + MARGIN_PX, (w, h))).astype(int)
    patch = before[lo[1] : hi[1], lo[0] : hi[0]]
    window = after[a[1] : b[1], a[0] : b[0]]
    if window.shape[0] < patch.shape[0] + 3 or window.shape[1] < patch.shape[1] + 3:
        return None
    match = np.asarray(cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED), float)
    _, score, _, (px, py) = cv2.minMaxLoc(match)

    def finer(values: F) -> float:
        bend = values[0] - 2 * values[1] + values[2]
        return 0.5 * float(values[0] - values[2]) / float(bend) if abs(bend) > 1e-9 else 0.0

    u, v = float(px), float(py)
    if 0 < px < match.shape[1] - 1:
        u += finer(match[py, px - 1 : px + 2])
    if 0 < py < match.shape[0] - 1:
        v += finer(match[py - 1 : py + 2, px])
    found = np.array([a[0] + u - lo[0], a[1] + v - lo[1]]) + middle - still
    went = np.linalg.solve(np.stack([along, rise], axis=1), found)
    return Shift(float(went[0]), float(went[1]), float(score))


# ---- 선 채 찍은 장 ----


@dataclass(frozen=True)
class Frame:
    """선 채 찍은 장과 그때의 카메라, 도구 끝점 (셀, 믿는 탑의 좌표로 옮긴 것, m)."""

    image: NDArray[np.uint8]
    K: F
    eye: F
    tcp: F

    def until(self, block: F, others: Mapping[Key, F], half: F) -> float:
        """물 블록의 옆면을 다른 블록이 가리기 시작하는 세로줄."""
        u = np.arange(FROM_PX, UNTIL_PX + EDGE_PX[1] + 1)
        E, B = self.eye.copy(), block.copy()
        E[:3, 3] /= MM
        B[:3, 3] /= MM
        top, bottom = edges_of(self.K, E, B, u.astype(float))
        if not (np.isfinite(top).all() and np.isfinite(bottom).all()):
            return FROM_PX
        rows = np.arange(self.image.shape[0])[:, None]
        strip = (rows > top - EDGE_PX[0]) & (rows < bottom + EDGE_PX[0])
        mask = np.zeros(self.image.shape, np.uint8)
        corners = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * half
        for T in others.values():
            points = corners @ T[:3, :3].T + T[:3, 3]
            if ((points - self.eye[:3, 3]) @ self.eye[:3, 2]).min() < 0.02:
                continue
            around = cv2.convexHull(_project(self.K, self.eye, points).astype(np.float32))
            cv2.fillConvexPoly(mask, np.rint(around).astype(np.int32), (1,))
        hidden = (mask[:, u].astype(bool) & strip).any(axis=0)
        if not hidden.any():
            return float(UNTIL_PX)
        first = int(u[hidden][0])
        return min(first - float(np.clip(first - FROM_PX - WIDE_PX, *EDGE_PX)), float(UNTIL_PX))

    def side(self, block: F, others: Mapping[Key, F], half: F, opened: bool) -> Side | None:
        """믿는 자리가 block인 블록의 옆면. 못 믿을 만큼 흐리거나 벗어나 읽히면 None이다."""
        tool = np.linalg.inv(self.tcp)
        there = tool @ block
        if there[1, 3] < 0.0:
            return None  # 카메라가 탑의 바깥쪽에 있다: 옆면이 그리퍼 몸통에 가린다
        until, eye = self.until(block, others, half), tool @ self.eye
        side = read_side(self.image, self.K, eye, there, until, opened)
        side = None if side is None else trusted(side, there, until, opened)
        return side or self.narrow(eye, there, opened)

    def narrow(self, eye: F, there: F, opened: bool) -> Side | None:
        """넓게 안 읽힌 옆면을 왼쪽의 좁은 띠들로 본다: 이웃한 두 띠가 같은 높이를 내면 그 높이만 쓴다 (`trusted`)."""
        read = [
            read_side(self.image, self.K, eye, there, until, opened, start)
            for start, until in NARROW_PX
        ]
        clear = [None if s is None else trusted(s, there, NARROW_PX[0][1], opened) for s in read]
        for a, b in itertools.pairwise(reversed(clear)):
            if a is not None and b is not None and abs(a.x_mm - b.x_mm) <= SAME_MM:
                return a
        return None

    def whole(self, block: F, strip: Side) -> Side:
        """탑에서 다 나온 블록의 옆면을 먼 끝까지 (`whole_side`). 어느 토막에서 따라가기 시작하느냐에 따라 뒤의 선을 물기도 해서, 몇 가지로 해 보고
        가장 곧게 맞은 것을 쓴다. 다 안 되면 토막(strip) 그대로다."""
        tool = np.linalg.inv(self.tcp)
        eye, there = tool @ self.eye, tool @ block
        starts = [strip]
        for until in WHOLE_FROM_PX:
            side = read_side(self.image, self.K, eye, there, until, False)
            if side is not None:
                starts.append(side)
        found = [
            w
            for s in starts
            if (w := whole_side(self.image, self.K, eye, s)) is not None
            and abs(w.turn_deg - turned(there)) <= SURE_TURN_DEG
        ]
        return max(found, key=lambda w: (round(w.used, 1), -w.spread_px), default=strip)


EDGE_PX = (6, 20)
"""옆 블록의 모서리에서 이만큼 앞까지만 본다: 넓게 보이면 더 멀찍이. 옆 블록은 믿는 자리에서 4 mm(30줄)까지 끌려 나와 있었다 (12-23)"""
SURE_USED, SURE_PX = 0.6, 0.6
SURE_MM, SURE_ROLL_DEG, SURE_TURN_DEG = 8.0, 8.0, 32.0
"""이 안으로 읽힌 옆면만 쓴다. 12-23 실물 장 11장 가운데 10장이 이 안이고, 나머지 하나는 손가락과 위 블록에 가려 틀리게 읽힌 것이다"""


def turned(believed: F) -> float:
    """도구에서 본 블록의 길이축이 도구 y에서 z 쪽으로 돈 각 [°]."""
    axis = believed[:3, 0] * math.copysign(1.0, float(believed[1, 0]))
    return math.degrees(math.atan2(float(axis[2]), float(axis[1])))


def supposed(believed: F, opened: bool) -> tuple[float, float, float]:
    """보지 않고 두는 옆면: (도구 축 자리의 높이 [mm], 기울기, 돈 각 [°]). 벌린 채면 믿는 블록(도구에서 본 것) 그대로, 오므렸으면 손가락에 맞춰진 것이다."""
    turn = turned(believed)
    if not opened:
        return NEUTRAL_MM, settled_roll(turn), turn
    axis = believed[:3, 0] / believed[1, 0]
    x = float(believed[0, 3] - axis[0] * believed[1, 3]) / MM
    return x, math.degrees(math.atan(float(axis[0]))), turn


def trusted(side: Side, believed: F, until_px: float, opened: bool) -> Side | None:
    """읽은 옆면에서 믿을 만한 것만: 좁게 보였으면 높이와 기울기만, 더 좁으면 높이만 쓴다. believed는 도구에서 본 믿는 블록이다."""
    _, roll, turn = supposed(believed, opened)
    if until_px - FROM_PX < WIDE_PX:
        side = replace(side, turn_deg=turn)
    if until_px - FROM_PX < ROLL_PX:
        side = replace(side, roll_deg=roll, level_only=True)
    return side if sure(side, believed) else None


def sure(side: Side, believed: F) -> bool:
    """읽은 옆면을 믿을 만한가. believed는 도구에서 본 믿는 블록이다."""
    turn = turned(believed)
    return (
        side.used >= SURE_USED
        and side.spread_px <= SURE_PX
        and abs(side.x_mm) <= SURE_MM
        and abs(side.roll_deg) <= SURE_ROLL_DEG
        and abs(side.turn_deg - turn) <= SURE_TURN_DEG
    )


class Eyes(Protocol):
    """무는 동안 보고 묻는 길 (`push_tower.ToolArm`)."""

    def frame(self, tag: str, us: float | None = None, rest: bool = False) -> Frame | None:
        """팔이 선 뒤 한 장 (us는 노출 µs). rest면 선 뒤에도 조금 더 기다린다: 실물 팔은 선 뒤 1초쯤 2 mm까지 더 움직인다"""
        ...

    def show(self, tag: str, picture: NDArray[np.uint8]) -> None: ...

    def note(self, text: str) -> None: ...

    def pulled(self, row: dict[str, Any]) -> None:
        """당기기의 숫자 기록 한 줄 (`pull_out`이 문 때, 걸음마다, 낮출 때, 끝에 낸다): 판 폴더에 바로 쓴다. 글 기록에 없는 손을 낮춘
        양과 문 폭이 여기에 있다 (갈래 008이 학습 기록으로 옮긴다)"""
        ...

    def choose(self, what: str, words: dict[str, str], default: str) -> tuple[str, float]:
        """곁에 묻는다: (답, 같이 온 값 하나)"""
        ...


# ---- 손 안의 블록 ----

NEUTRAL_MM = 1.4
"""오므린 손가락 사이에서 블록 두께의 가운데가 오는 자리 (도구 x). 12-23 실물에서 세 블록을 물어 1.2 ~ 1.5 mm였고, 손을 위아래로 뒤집어
물어도 같았다: 두 손가락이 똑같이 움직이지 않는다"""
ROLL_DEG = (-2.4, 3.4)
"""오므린 손가락에 물린 블록의 기울기: 돌아 문 각의 cos과 sin에 하나씩 곱해 더한다 (같은 세 블록에 0.7° 안으로 맞춘 것)"""


END_FAR_MM = 12.0
"""길이 쪽으로 믿는 데서 이보다 멀면 먼 끝을 잘못 본 것이다"""


def settled_roll(turn_deg: float) -> float:
    """길이축이 turn_deg 돌아 물린 블록이 오므린 손가락에서 기우는 각 [°]."""
    a = math.radians(turn_deg)
    return ROLL_DEG[0] * math.cos(a) + ROLL_DEG[1] * math.sin(a)


def in_hand(side: Side | None, believed: F, half: F) -> F:
    """문 블록의 자세 (도구 좌표, m): 읽은 옆면에서 셈한다. 길이 쪽 자리는 먼 끝이 보였으면 거기서, 아니면 믿는 자세(believed)의 것이고,
    못 읽었으면 (None) 높이와 기울기만 오므린 손가락의 것으로 둔다."""
    way = math.copysign(1.0, float(believed[1, 0]))
    x, roll, turn = supposed(believed, opened=False)
    if side is not None:
        x, roll, turn = side.x_mm, side.roll_deg, side.turn_deg
    along = np.array([math.tan(math.radians(roll)), 1.0, math.tan(math.radians(turn))])
    along /= np.linalg.norm(along)
    thick = np.array([1.0, 0.0, 0.0]) - along * along[0]
    thick *= math.copysign(1.0, float(believed[0, 2])) / float(np.linalg.norm(thick))
    B = np.eye(4)
    B[:3, 0], B[:3, 2] = along * way, thick
    B[:3, 1] = np.cross(B[:3, 2], B[:3, 0])
    if side is None:
        # 도구 축 자리(y = 0)에서 두께의 가운데가 x에 온다
        at = believed[:3, 3].copy()
        at[0] = x * MM + along[0] / along[1] * at[1]
        B[:3, 3] = at
        return B
    out = B[:3, 1] * (1.0 if B[2, 1] < 0.0 else -1.0)  # 카메라(도구 뒤)를 보는 옆면의 바깥쪽
    face = np.array([x, 0.0, side.z_mm]) * MM
    middle = face - out * half[1]
    far = float((believed[:3, 3] - middle) @ along)
    if side.end_mm is not None and abs(side.end_mm * MM - half[0] - far) < END_FAR_MM * MM:
        far = side.end_mm * MM - half[0]
    B[:3, 3] = middle + along * far
    return B


# ---- 둘레를 보며 당기기 ----

CLEAR_RUN_MM = 6.5
"""끝면의 홈 무늬가 4 ~ 5.5 mm마다 되풀이되어, 이보다 긴 걸음은 얼마나 따라왔는지 가를 수 없다"""
FACE_SCORE = 0.9
"""끝면이 이만큼은 맞아야 그 움직임을 쓴다: 12-23 실물 영상에서 가려진 면은 0.8 밑이었다"""


FACES: tuple[str, ...] = ("+1 out", "+1 mid", "-1 out", "-1 mid")
"""따라온 양을 하나하나 남기는 면 (갈래 008 `pull_cells.FACES`와 같은 이름): 바로 위(+1)·아래(-1)층의 끝면 가운데 당기는 쪽(out) 블록과 가운데(mid)
블록. 두 층 떨어진 층은 실물 장에서 거의 안 읽혔고, 읽힌 것도 대개 가려진 블록의 헛것이었다"""
HALF_WIDE_MM = 12.5


def face_names(at: Mapping[Key, F], layer: int, out: F) -> dict[Key, str]:
    """둘레 블록마다 `FACES`의 이름 (없는 블록은 남기지 않는 면이다). out은 당기는 쪽 (셀)."""
    names: dict[Key, str] = {}
    middle = np.mean([T[:3, 3] for T in at.values()], axis=0) if at else np.zeros(3)
    for key, T in at.items():
        n, along = key[0] - layer, float((T[:3, 3] - middle) @ out) / MM
        if abs(n) == 1 and along > -HALF_WIDE_MM:
            names[key] = f"{n:+d} {'out' if along > HALF_WIDE_MM else 'mid'}"
    return names


def middle(values: Sequence[float]) -> float | None:
    """가운데 값. 짝수 개면 가운데 둘 가운데 작은 쪽이다."""
    return sorted(values)[(len(values) - 1) // 2] if values else None


@dataclass(frozen=True)
class Step:
    """두 장 사이에 일어난 일 [mm]."""

    run: float
    """팔이 당기는 쪽으로 간 길이"""
    upper: float | None
    """위층이 따라온 길이: 잘 읽힌 끝면들의 가운데 값, 둘뿐이면 덜 온 쪽 (한 블록만 얹혀 온 것은 위층이 끌려온 것이 아니다)"""
    lower: float | None
    """아래층이 따라온 길이: 톱니의 놀음만큼 팔이 덜 갔으면 여기에도 나온다"""
    most: float
    """위층에서 가장 많이 따라온 블록"""
    seen: int
    """잘 읽힌 위층 끝면의 수"""
    raised: float
    """손이 탑에 견주어 올라간 양"""
    faces: dict[str, float] = field(default_factory=dict)
    """읽힌 면마다(`FACES`) 당기는 쪽으로 따라온 길이"""

    @property
    def lead(self) -> float:
        """위층이 아래층보다 더 따라온 길이."""
        return 0.0 if self.upper is None else self.upper - (self.lower or 0.0)


@dataclass
class Around:
    """당기는 블록의 위아래 두 층: 장마다 움직인 만큼 옮겨 둔다."""

    layer: int
    at: dict[Key, F]
    half: F
    out: F
    """당기는 쪽 (단위, 셀)"""
    names: dict[Key, str] = field(default_factory=dict)
    """`FACES`의 이름: 처음 견줄 때 정해 둔다 (움직인 뒤에도 같은 블록이다)"""
    trail: Follow | None = None
    """문 뒤의 첫 장부터 바로 위아래층을 따라가는 눈 (`start`)"""
    offs: dict[Key, Off] = field(default_factory=dict)
    """블록마다 마지막으로 읽힌, 그 장에서 벗어난 양"""
    begun_mm: float = 0.0
    """그 장에서 손의 높이 (셀)"""
    up_mm: float = 0.0
    """그 뒤로 손이 탑에 견주어 올라간 양"""

    def start(self, frame: Frame) -> None:
        """이제부터는 이 장에서 얼마나 벗어나 있는지를 읽는다."""
        self.trail = Follow(self.at, self.layer, self.half, self.out)
        self.trail.start(frame)
        self.offs = {k: Off(0.0, 0.0, 1.0) for k in self.trail.faces}
        self.begun_mm, self.up_mm = float(frame.tcp[2, 3]) / MM, 0.0

    def step(self, before: Frame, after: Frame) -> Step:
        """앞 장(before)에 선 뒤로 일어난 일."""
        self.names = self.names or face_names(self.at, self.layer, self.out)
        if self.trail is not None and self.trail.faces:
            return self._followed(self.trail, before, after)
        return self._compared(before, after)

    def _followed(self, trail: Follow, before: Frame, after: Frame) -> Step:
        """첫 장에서 벗어난 양의 차로 낸다: 앞에서 안 읽힌 블록은 마지막으로 읽힌 때부터의 것이다."""
        v = (after.tcp[:3, 3] - before.tcp[:3, 3]) / MM
        now = trail.read(after)
        went = {k: off.out_mm - self.offs[k].out_mm for k, off in now.items()}
        for key, mm in went.items():
            self.at[key][:3, 3] += trail.faces[key].along * mm * MM
        self.offs |= now
        lows = [off.up_mm for k, off in now.items() if k[0] < self.layer]
        was, high = self.up_mm, float(after.tcp[2, 3]) / MM - self.begun_mm
        # 아래층이 안 읽혔으면 앞에서 읽은 팔의 틀림이 그대로라고 본다
        self.up_mm = high - float(np.median(lows)) if lows else self.up_mm + float(v[2])
        above = [mm for k, mm in went.items() if k[0] > self.layer]
        below = [mm for k, mm in went.items() if k[0] < self.layer]
        return Step(
            run=float(v @ self.out),
            upper=middle(above),
            lower=float(np.median(below)) if below else None,
            most=max(above, default=0.0),
            seen=len(above),
            raised=self.up_mm - was,
            faces={self.names[k]: round(mm, 3) for k, mm in went.items() if k in self.names},
        )

    def _compared(self, before: Frame, after: Frame) -> Step:
        """두 장을 바로 견준다."""
        v = after.tcp[:3, 3] - before.tcp[:3, 3]
        level = np.array([v[0], v[1], 0.0])
        length = float(np.linalg.norm(level))
        run = float(level @ self.out) / MM
        d = level / length if length > 0.5 * MM else self.out
        way = math.copysign(1.0, float(d @ self.out))
        most = length / MM if length > 0.5 * MM else 0.0
        found: dict[Key, Shift] = {}
        if most > CLEAR_RUN_MM:
            return Step(run, None, None, 0.0, 0, 0.0)
        for key, T in self.at.items():
            s = shifted(
                before.image, after.image, before.K, (before.eye, after.eye), T, self.half, d, most
            )
            if s is None or s.score < FACE_SCORE:
                continue
            found[key] = s
            T[:3, 3] += d * s.along_mm * MM
        above = [s.along_mm * way for k, s in found.items() if k[0] > self.layer]
        below = [s.along_mm * way for k, s in found.items() if k[0] < self.layer]
        ups = [s.up_mm for k, s in found.items() if k[0] == self.layer - 1]
        ups = ups or [s.up_mm for k, s in found.items() if k[0] < self.layer]
        return Step(
            run=run,
            upper=middle(above),
            lower=float(np.median(below)) if below else None,
            most=max(above, default=0.0),
            seen=len(above),
            raised=float(v[2]) / MM - (float(np.median(ups)) if ups else 0.0),
            faces={
                self.names[k]: round(s.along_mm * way, 3)
                for k, s in found.items()
                if k in self.names
            },
        )


FOLLOW_SHARE = 0.35
"""한 걸음에 위층이 아래층보다 이 몫 넘게 더 따라오면 끌려오는 것이다. 12-23 실물 세 번의 첫 걸음: 무너진 둘은 51, 100 %, 성공은 14 %"""
FOLLOW_MM = 0.8
"""따라온 합이 이만큼은 되어야 한다 (재는 흔들림)"""
WITH_SHARE, WITH_RUN_MM = 0.85, 2.0
"""위층이 팔이 간 길이의 이 몫 넘게 따라오면 아래층이 어떻게 읽히든 끌려오는 것이다 (걸음이 뒤의 것보다 짧으면 톱니의 놀음일 수 있어 보지 않는다).
아래층은 손에 가려 같이 간 것처럼 읽히기도 한다. 12-23 실물 세 번: 무너진 둘은 95 ~ 115 %, 성공은 66 %"""
ONE_MM = 2.0
"""위층에서 한 블록만 따라온 것은 젠가에서 흔한 일이다 (사용자, 12-23). 이만큼 따라오면 낮춰서 다시 빼 보되, 그래도 따라오면 그냥 뺀다"""


@dataclass
class Following:
    """위층이 따라온 합 [mm]: 도로 넣으면 그만큼 준다."""

    all: float = 0.0
    one: float = 0.0

    def add(self, step: Step) -> str:
        """이번 걸음까지 보고: "all" (위층이 끌려온다), "one" (한 블록만), ""."""
        self.all += step.lead
        self.one += step.most - (step.lower or 0.0) if step.seen else 0.0
        if step.run <= 0.0:
            return ""
        if step.lead >= FOLLOW_SHARE * step.run and self.all >= FOLLOW_MM:
            return "all"
        if step.run >= WITH_RUN_MM and (step.upper or 0.0) >= WITH_SHARE * step.run:
            return "all"
        most = step.most - (step.lower or 0.0)
        return "one" if most >= FOLLOW_SHARE * step.run and self.one >= ONE_MM else ""


LOW_MM = 0.2
"""오므린 자리보다 이만큼 낮게 문다: 블록을 들면 위층이 블록에 얹혀 따라오지만, 누르면 아래층이 받친다"""
CLOSE_MM, CLOSE_DEG = 0.4, 1.5
"""손이 이 안으로 맞으면 오므린다"""
MOST_MM, MOST_DEG = 6.0, 8.0
"""이보다 많이 고쳐야 하면 곁에 묻는다"""
ROUNDS = 3
OTHER_US = (20000.0, 5000.0)
"""옆면이 안 읽히면 더 찍어 볼 노출"""
STEP_OUT_MM = 4.0
"""그래도 안 읽히면 탑 바깥으로 이만큼 물러나 다시 본다: 손이 탑 쪽으로 깊이 서면 옆 블록이 물 블록을 가린다"""
RISE_MM = 0.4
"""블록이 이만큼 뜨면 손을 그만큼 낮춘다"""
DOWN_MM = 0.5
"""위층이 따라오는데 뜬 것이 안 보이면 이만큼 낮춘다"""
DEEPEST_MM = 3.0
"""오므린 자리에서 낮추는 양의 끝. 너무 누르면 블록의 안쪽 끝이 들려 위층을 민다"""
SQUARE_FROM_DEG, SQUARE_MOST_DEG = 0.2, 2.0
"""손가락은 블록을 제 각도로 돌려 문다: 돈 각이 앞의 것을 넘게 읽히면 손을 그만큼 되돌린다, 한 번에 뒤의 것까지. 12-27 실물에서 나온 끝이 1.2° 숙은 채
당겨 위층이 딸려 왔다 (맞춘 뒤 남은 차 0.7°는 `CLOSE_DEG` 안이라 그대로 물었다). 앞의 것은 옆면을 읽는 흔들림(0.1°)의 두 배"""
OWN_DEG = (4.0, 35.0)
"""블록이 탑의 축에서 이 사이로 돌아 있으면 블록의 길이 방향으로 당긴다: 그 쪽이 옆 블록과 위층을 가장 덜 쓸고 간다. 12-23 실물 9층은 21° 돌아
있었는데 탑의 축으로 당겼다"""
RETRIES = 3
STOPS_MM = (3.0, 4.0, 4.0, 4.0, 5.0)
"""당기다 서서 보는 걸음 (`CLEAR_RUN_MM`보다 짧게)"""
HALF_WAY_MM = 25.0
"""탑 안에 남은 길이가 이보다 짧으면 위층에서 얹힌 것은 바깥 블록 하나뿐이다: 그 뒤로는 두 걸음에 다 뺀다"""
BACK_FROM_MM = 9.0
"""이만큼까지 뺀 것은 도로 넣고 다시 뺀다: 위층이 블록과 같이 제자리로 돌아간다"""


def next_stop(at: float, total: float, inside: float) -> float:
    """at mm를 당긴 곳에서 다음에 설 곳 [mm]. inside는 당기기 전에 탑 안에 있던 길이다."""
    if inside - at > HALF_WAY_MM:
        gone = 0.0
        for step in STOPS_MM:
            gone += step
            if gone > at + 0.5:
                return min(gone, total)
        return min(at + STOPS_MM[-1], total)
    left = total - at
    return total if left <= HALF_WAY_MM / 2 else at + left / 2


TOUCH_MM, CREEP_MM = 18.9, 0.1
"""약하게 물 때 한 번에 오므리는 폭과, 그 뒤 한 번에 좁히는 양. 12-27 실물에서 손가락은 폭 18.3쯤에서 블록에 닿았다"""
PUSH_MM = 0.3
"""손가락이 목표보다 이만큼 덜 오므라졌으면 3 N쯤으로 누르는 것이다 (확인 필요: 12-27 꽉 문 기록에서 셈한 어림이고, 마찰 때문에 ±1.3 N쯤 모른다).
빈손일 때는 목표에서 0.12 mm 안에 섰다"""
LEAST_MM = 16.8
"""목표가 여기까지 와도 안 걸리면 손가락 사이에 블록이 없는 것이다. 꽉 물면 16.2 ~ 16.5에서 선다"""
STUCK_MM = 1.0
"""컨트롤러는 폭이 목표에서 이보다 멀리 막히면 옮기기를 "길이 막혔다"로 끝낸다 (horibot robot.toml의 grasp_tolerance_mm)"""
LOST_MM = 0.15
"""약하게 문 뒤에 목표와의 차가 이보다 작아졌으면 블록이 빠진 것이다"""
SETTLE_S, SETTLED_MM, SETTLES = 0.1, 0.06, 6
"""폭을 옮긴 뒤 이만큼 쉬고 다시 읽어, 앞의 것과 이 안으로 같으면 다 선 것이다 (많아야 뒤의 수만큼)"""


def settled(to_mm: float) -> Steps[float]:
    """손가락을 to_mm까지 옮기고, 다 선 폭 [mm]을 낸다: 끝났다는 답은 목표를 다 쓴 때의 폭이라 손가락은 아직 가는 중이다."""
    move = Grip(action="move", width_mm=to_mm)
    width = (yield from ask(move, Gripped)).width_mm
    for _ in range(SETTLES):
        yield from ask(Wait(seconds=SETTLE_S), Waited)
        before, width = width, (yield from ask(move, Gripped)).width_mm
        if abs(width - before) < SETTLED_MM:
            break
    return width


def nip() -> Steps[tuple[float | None, list[tuple[float, float]]]]:
    """블록을 약하게 문다: 조금씩 오므리다 손가락이 목표를 `PUSH_MM` 못 따라오면 그 목표에 둔다. 문 폭 [mm](안 걸렸으면 None)과 걸음마다의
    (목표, 선 폭)을 낸다. 블록보다 두꺼운 것이 끼어 막힌 것도 안 걸린 것이다: 약하게 물 자리가 아니다."""
    to, felt = TOUCH_MM, list[tuple[float, float]]()
    while to > LEAST_MM - CREEP_MM / 2:
        try:
            width = yield from settled(to)
        except Stopped as error:
            if error.cause != "stop" or "길이 막혀" not in (error.detail or ""):
                raise
            return None, [*felt, (to, to + STUCK_MM)]
        felt.append((to, round(width, 3)))
        if width - to >= PUSH_MM:
            return width, felt
        to = round(to - CREEP_MM, 3)
    return None, felt


def nipped(gripper: Any) -> bool:
    """약하게 물고 있다 (gripper: 버스 상태의 그리퍼). 컨트롤러는 쥔 것이 없다고 안다. 프로그램이 죽었다 다시 떠도 알아보게, 기억이 아니라 손가락의
    목표와 폭으로 안다: 이 사이의 폭을 목표로 두는 일은 이것뿐이다 (물기 앞 30, 도구를 벌려 물기 20, 오므리기 0)."""
    if gripper is None or gripper.held is not None:
        return False
    if not LEAST_MM - CREEP_MM / 2 <= gripper.target_mm <= TOUCH_MM:
        return False
    return gripper.width_mm - gripper.target_mm >= LOST_MM


def lightly(answer: Callable[[Any], Any], holds: Callable[[], bool]) -> Callable[[Any], Any]:
    """약하게 문 것(holds)도 쥔 것으로 답하고, 풀라고 하면 폭을 벌려 놓는 로봇: 컨트롤러는 제가 잡은 것만 쥔 것으로 치고 그것만 풀어 준다."""

    def respond(q: Any) -> Any:
        if isinstance(q, Grip) and q.action == "release" and holds():
            q = Grip(action="move", width_mm=q.width_mm)
        r = answer(q)
        if isinstance(r, RobotState) and not r.holding and holds():
            return r.model_copy(update={"holding": True})
        return r

    return respond


def about_z(angle: float) -> F:
    """도구 축 둘레로 angle [rad] 도는 3 × 3."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lifting(tcp: F, out: F) -> float:
    """옆면의 기울기(`Side.roll_deg`)가 커지면 블록의 나온 끝이 들리는가 (1), 숙는가 (-1): 도구 x가 위인가, 도구 y가 나온 쪽인가에 달렸다."""
    return math.copysign(1.0, float(tcp[2, 0])) * math.copysign(1.0, float(tcp[:3, 1] @ out))


@dataclass
class Grasp:
    """블록 하나를 물어 빼는 동안의 것."""

    eyes: Eyes
    key: Key
    block: F
    """믿는 블록 (셀, m)"""
    others: dict[Key, F]
    half: F
    around: Around
    last: Frame | None = None
    was: Side | None = None
    """오므리기 전에 읽은 옆면"""
    rise: float = 0.0
    """블록이 탑에 놓여 있던 높이에서 뜬 양 [mm]"""
    following: Following = field(default_factory=Following)
    low: float = 0.0
    """오므린 자리에서 낮춘 양 [mm] (올렸으면 음수)"""
    held: F | None = None
    """문 블록 (도구 좌표, m)"""
    turned: float | None = None
    """오므리며 블록의 나온 끝이 손 안에서 들린 각 [°] (숙었으면 음수). 잰 적이 없으면 없다"""
    rolled: float = 0.0
    """오므린 뒤 손을 돌려 나온 끝을 든 각 [°] (숙였으면 음수)"""

    @property
    def tilt(self) -> float | None:
        """문 블록의 나온 끝이 물기 전보다 들린 각 [°]: 손 안에서 돈 것과 손을 돌린 것의 합. 팔이 휘어 돈 만큼은 여기에 없다 (실물 다섯 번에서 0.3°까지)."""
        return None if self.turned is None else self.turned + self.rolled

    def feel(self, side: Side | None, tcp: F) -> None:
        """오므린 뒤에 읽은 옆면으로 블록이 손 안에서 돈 각을 고친다. 높이만 읽은 옆면의 기울기는 잰 것이 아니라 쓰지 않는다."""
        if side is None or self.was is None or side.level_only or self.was.level_only:
            return
        self.turned = (side.roll_deg - self.was.roll_deg) * lifting(tcp, self.around.out)

    def side_in(self, frame: Frame) -> Side | None:
        """문 블록의 옆면을 그 장에서 읽는다 (더 찍지 않는다). 손과 같이 가므로 자리는 손 안의 것이고, 둘레는 따라온 만큼 옮겨 둔 것이다."""
        if self.held is None:
            return None
        layer = self.key[0]
        others = {k: T for k, T in self.others.items() if k[0] == layer}
        others |= {k: T for k, T in self.around.at.items() if abs(k[0] - layer) == 1}
        return frame.side(frame.tcp @ self.held, others, self.half, opened=False)

    def read(self, tag: str, opened: bool, out: bool = False) -> Side | None:
        """옆면을 읽는다. 안 읽히면 노출을 바꿔 더 찍는다. out은 블록이 탑에서 다 나와 있어 먼 끝까지 보이는지다."""
        for k, us in enumerate((None, *OTHER_US)):
            frame = self.eyes.frame(tag, us, rest=k == 0)
            if frame is None:
                continue
            if k == 0 or self.last is None:
                self.last = frame
            side = frame.side(self.block, self.others, self.half, opened)
            if side is not None and out:
                side = frame.whole(self.block, side)
            self.eyes.show(f"{tag}{'' if us is None else f'-{us / 1e3:.0f}ms'}", drawn(frame, side))
            if side is not None:
                return side
        return None

    def look(self, tag: str, lowered: float = 0.0) -> Step | None:
        """한 장 더 찍어 앞 장과 견준다. lowered는 처음 당기기 전에 내리기만 한 양 [mm]이다: 그 반도 안 내려갔으면 블록은 아래층에 얹혀
        있고, 오므리며 뜬 줄 알았던 것이 틀렸다. 당긴 뒤에는 이렇게 보지 않는다: 팔이 당기는 만큼 떠오른다 (12-23 실물에서 5 mm에 1.4 mm)."""
        after = self.eyes.frame(tag)
        before, self.last = self.last, after or self.last
        if after is None or before is None:
            return None
        step = self.around.step(before, after)
        self.rise += step.raised
        if lowered >= DOWN_MM and step.raised > -lowered / 2:
            self.rise = min(self.rise, 0.0)
        self.feel(self.side_in(after), after.tcp)
        return step

    def lower(self, mm: float) -> float:
        """손을 mm 낮춘다 (다음 움직임부터). 정말 낮추는 양 [mm]을 낸다."""
        before, self.low = self.low, min(self.low + mm, DEEPEST_MM)
        return self.low - before


def drawn(frame: Frame, side: Side | None) -> NDArray[np.uint8]:
    """읽은 옆면을 장에 그린 그림."""
    picture = np.asarray(cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR), np.uint8)
    if side is None:
        cv2.putText(
            picture, "side: not read", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2
        )
        return picture
    for a, b, c, d in side.lines:
        cv2.line(picture, (round(a), round(b)), (round(c), round(d)), (0, 255, 0), 1, cv2.LINE_AA)
    told = f"x {side.x_mm:+.2f} mm  roll {side.roll_deg:+.1f}  turn {side.turn_deg:+.1f}  used {side.used:.2f}"
    if side.end_mm is not None:
        (_, _, u, top), (_, _, _, bottom) = side.lines
        x = round(u) + END_BEFORE_PX
        cv2.line(picture, (x, round(top)), (x, round(bottom)), (0, 255, 0), 1, cv2.LINE_AA)
        told += f"  end {side.end_mm:.1f} mm"
    cv2.putText(picture, told, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return picture


def square_up(
    g: Grasp, T: F, fingers: list[Contact], approach: Pose, speed: float
) -> Steps[F | None]:
    """무는 자리에 선 채 블록의 옆면을 읽어 손의 높이와 기울기를 맞춘다: 맞춘 명령 자세. 곁이 이 블록을 두라고 하면 None이다."""
    up = math.copysign(1.0, float(T[2, 0]))
    want = NEUTRAL_MM + LOW_MM * up
    name = f"{g.key[0]}층 {g.key[1]:+d}"
    for k in range(ROUNDS + 1):
        side = g.was = g.read(f"{g.key[0]:02d}{g.key[1]:+d}-앞{k + 1}", opened=True)
        if side is None and k == 0:
            side = g.was = yield from step_out(g, T, fingers, approach, speed)
            if side is not None:
                T = moved(T, g.around.out * STEP_OUT_MM * MM)
        if side is None:
            words = {
                "go": "셈한 자리에서 그대로 문다",
                "nudge": "위로 옮겨 문다 [mm] (아래는 음수)",
                "leave": "이 블록은 두고 물러난다",
            }
            # 카메라가 바깥쪽이면 위층이 끌려오는 것도 안 보인다: 그대로 빼다 탑이 무너졌다 (12-24 리허설 e2)
            hidden = (np.linalg.inv(T) @ g.block)[1, 3] < 0.0
            why = (
                "카메라가 탑 바깥쪽이라 물 블록이 안 보인다"
                if hidden
                else "물 블록의 옆면이 안 읽힌다"
            )
            word, value = g.eyes.choose(f"{name}: {why}", words, "leave" if hidden else "go")
            if word == "leave":
                return None
            x, roll, turn = supposed(np.linalg.inv(T) @ g.block, opened=True)
            dx = x - want + (value * up if word == "nudge" else 0.0)
            roll = settled_roll(turn) - roll
        else:
            dx, roll = side.x_mm - want, settled_roll(side.turn_deg) - side.roll_deg
            told = (
                f"손이 {dx * up:+.1f} mm 낮고 {roll:+.1f}° 기울어 있다"
                if k == 0
                else (f"{k}번 맞춘 뒤 {dx * up:+.1f} mm, {roll:+.1f}°")
            )
            g.eyes.note(f"{name}: 옆면을 읽었다: {told}")
            if abs(dx) > MOST_MM or abs(roll) > MOST_DEG:
                words = {"take": "읽은 만큼 맞춘다", "go": "그대로 문다", "leave": "두고 물러난다"}
                word, _ = g.eyes.choose(f"{name}: 손이 너무 벗어나 읽힌다", words, "go")
                if word == "leave":
                    return None
                if word == "go":
                    return T
            dx = 0.0 if abs(dx) <= CLOSE_MM else dx
            roll = 0.0 if abs(roll) <= CLOSE_DEG else roll
        if k == ROUNDS or (dx == 0.0 and roll == 0.0):
            return T
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
        fix = np.array([[c, -s, 0, dx * MM], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        to = T @ fix
        try:
            pose = Pose.from_matrix(to)
            yield from ask(
                Line(to=pose, speed_mm_s=speed, allowed=fingers, exit_to=approach), Moved
            )
        except Blocked as error:
            g.eyes.note(f"{name}: 맞추는 길이 막힘: 선 자리에서 문다 ({error})")
            return T
        T = to
        if side is None:
            return T
    return T


def step_out(
    g: Grasp, T: F, fingers: list[Contact], approach: Pose, speed: float
) -> Steps[Side | None]:
    """무는 자리(T)에서 탑 바깥으로 STEP_OUT_MM 물러나 옆면을 다시 읽는다. 거기서도 안 읽히면 돌아온다."""
    hidden = (np.linalg.inv(T) @ g.block)[1, 3] < 0.0
    if hidden or g.last is None:
        return None  # 카메라가 탑 바깥쪽이거나, 장이 오지 않는다
    name = f"{g.key[0]}층 {g.key[1]:+d}"
    for to in (moved(T, g.around.out * STEP_OUT_MM * MM), T):
        there = Line(to=Pose.from_matrix(to), speed_mm_s=speed, allowed=fingers, exit_to=approach)
        try:
            yield from ask(there, Moved)
        except Blocked as error:
            g.eyes.note(f"{name}: 물러나 볼 길이 막힘 ({error})")
            return None
        if to is not T:
            side = g.read(f"{g.key[0]:02d}{g.key[1]:+d}-물러나", opened=True)
            told = "안 읽힌다" if side is None else "읽힌다"
            g.eyes.note(f"{name}: 옆면이 가려 {STEP_OUT_MM:.0f} mm 물러나 보니 {told}")
            if side is not None:
                return side
    return None


@dataclass(eq=False)
class Taken(Pull):
    """`pull_out`의 답."""

    left: bool = False
    """두고 물러났다: 위층이 끌려왔거나 곁이 두라고 했다. 더 안쪽을 물어도 같다"""


class Order(Protocol):
    """손짓 하나가 시키는 움직임 (갈래 008 `pull_cells.Order`). 적힌 차례로 한다: 도로 넣고, 손을 돌리고, 제자리에서 높이고, 당긴다. run이 음수면
    그만큼 도로 넣는다 (도로 넣은 횟수로 세지 않는다: 연습 `pull_practice`). hand_back이면 고르기를 여기서 마치고 손을 그 높이와 각에, 블록을
    그 자리에 둔 채 아래의 규칙에 넘긴다. more는 그 움직임의 기록 줄에 같이 적을 (이름, 값)들이다."""

    @property
    def let_go(self) -> bool: ...
    @property
    def back(self) -> bool: ...
    @property
    def roll(self) -> float: ...
    @property
    def lift(self) -> float: ...
    @property
    def run(self) -> float: ...
    @property
    def climb(self) -> float: ...
    @property
    def shake(self) -> float: ...
    @property
    def hand_back(self) -> bool: ...
    @property
    def more(self) -> Sequence[tuple[str, Any]]: ...


class Puller(Protocol):
    """문 블록 하나를 어떻게 당길지 고르는 쪽 (갈래 008 `real_pull.Puller`: 트윈에서 배운 값 망, `pull_practice.Practice`: 빼기 전의 연습).

    `held_up(reached) -> bool`을 더 두면 지킴이에 섰을 때 (블록은 쥐고 있다) 그것을 부른다: reached는 처음 문 자리에서 손이 선 데까지 [mm]다.
    참이면 블록을 놓지 않고 `next`로 다음 움직임을 묻는다. 없거나 거짓이면 전처럼 그 자리에 풀어 놓고 물러난다."""

    @property
    def total(self) -> float:
        """처음 문 자리에서 블록이 탑을 다 빠져나올 때까지 당길 길이 [mm]"""
        ...

    def saw(self, faces: Mapping[str, float] | None, rise: float, tilt: float) -> None:
        """선 자리에서 본 것: 면마다 따라온 양 (`FACES`. 당기지 않았으면 None), 블록의 나온 끝이 뜬 양 [mm]과 들린 각 [°]."""
        ...

    def next(self) -> tuple[str, Order]:
        """고른 손짓의 이름과 시키는 움직임."""
        ...


def place_of(block: F, others: Mapping[Key, F], approach: F) -> float:
    """물 블록의 자리: 손 쪽 가장자리 -1, 가운데 0, 먼 가장자리 +1."""
    middle = np.mean([block[:3, 3], *(T[:3, 3] for T in others.values())], axis=0)
    off = float((block[:3, 3] - middle) @ approach) / MM
    return 0.0 if abs(off) < HALF_WIDE_MM else math.copysign(1.0, off)


def own_way(block: F, out: F) -> F:
    """당길 쪽 (수평 단위 벡터): block은 문 블록의 자세(셀), out은 탑의 축에서 나온 쪽이다."""
    axis = block[:3, 0] * math.copysign(1.0, float(block[:3, 0] @ out)) * (1.0, 1.0, 0.0)
    axis = axis / np.linalg.norm(axis)
    turned = math.degrees(math.acos(float(np.clip(axis @ out, -1.0, 1.0))))
    return axis if OWN_DEG[0] < turned < OWN_DEG[1] else out


def pull_out(
    params: JengaParams,
    geom: TowerGeometry,
    key: Key,
    sign: int,
    eta: int,
    T_block: F,
    name: str,
    neighbours: list[str],
    others: Mapping[Key, F],
    inside_mm: float,
    eyes: Eyes,
    puller: Callable[[Key, float, float], Puller] | None = None,
    light: bool = False,
) -> Steps[Taken]:
    """sign 쪽으로 나온 블록(믿는 자세 T_block, 장면의 name)을 보며 물어 뺀다 (`jenga_skills.pull_out`과 같은 길). neighbours는 빼는 동안 쥔
    블록이 닿아도 되는 블록의 장면 이름, others는 믿는 탑의 다른 블록들, inside_mm는 탑 안에 있는 길이다. 위층이 끌려와 도로 놓았으면
    "stuck"이다. puller는 문 뒤에 어떻게 당길지 고르는 쪽을 만드는 것이다 (블록, 자리, 나와 있던 양 [mm]). 없으면 여기 적힌 규칙대로 당긴다.
    light면 탑 속에서는 약하게 물고 (`nip`), 다 나온 뒤에 꽉 문다."""
    e = params.extract
    layer, index = key
    out = push_frame(geom, layer, sign, T_block)[:3, 0]
    speed, open_mm = e.speed / MM, e.open / MM
    fingers = [Contact(part="fingers", other=name)]
    held = [Contact(part="held", other=n) for n in neighbours]
    b = params.block
    half = np.array([b.length, b.width, b.thickness]) / 2
    near = {k: T.copy() for k, T in others.items() if abs(k[0] - layer) <= 1}
    ring = {k: T.copy() for k, T in others.items() if 1 <= abs(k[0] - layer) <= 2}
    g = Grasp(eyes, key, T_block, near, half, Around(layer, ring, half, out))
    where = f"{layer}층 {index:+d}"
    at, tries, enough = 0.0, 0, False

    def tell(what: str, step: Step | None = None, **more: Any) -> None:
        """숫자 기록 한 줄: 지금까지 당긴 양, 뜬 양, 낮춘 양과, 장을 견줬으면 그 걸음에 일어난 일 (`Step`. 못 견줬으면 빈 채로)."""
        seen = asdict(Step(0.0, None, None, 0.0, 0, 0.0)) if step is None else asdict(step)
        if step is None:
            seen = dict.fromkeys(seen)
        eyes.pulled(
            {
                "what": what,
                "layer": layer,
                "index": index,
                "at": at,
                "tries": tries,
                **seen,
                "rise": g.rise,
                "low": g.low,
                "tilt": g.tilt,
                "rolled_all": g.rolled,
                **more,
            }
        )

    start = yield from ask(PathTo(to=Named(name=grab_start(layer, index, sign, eta))), Moved)
    tool_x = None if start.tcp is None else start.tcp.to_matrix()[:3, 0]
    T = grab_tool(params, geom, layer, sign, eta, T_block, tool_x)
    approach = Pose.from_matrix(moved(T, -T[:3, 2] * e.approach))
    yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
    yield from ask(Line(to=approach, allowed=fingers, exit_to=approach), Moved)
    into = Line(to=Pose.from_matrix(T), speed_mm_s=speed, allowed=fingers, exit_to=approach)
    yield from ask(into, Moved)

    squared = yield from square_up(g, T, fingers, approach, speed)
    relation = np.linalg.inv(T_block) @ T
    if squared is None:
        tell("end", end="left", gripped=False)
        yield from ask(
            Line(to=approach, speed_mm_s=speed, allowed=fingers, exit_to=approach), Moved
        )
        return Taken("stuck", relation, left=True)
    T = squared
    soft, felt = (yield from nip()) if light else (None, None)
    if felt is not None and soft is None:
        why = "두꺼운 것이 끼었다" if felt[-1][1] - felt[-1][0] >= STUCK_MM else "안 걸린다"
        eyes.note(f"{where}: {felt[-1][0]:.1f} mm까지 조금씩 오므려 보니 {why}: 꽉 오므린다")
    got = Gripped(holding=True, width_mm=soft or 0.0)
    if soft is None:
        got = yield from ask(Grip(action="close", width_mm=0.0), Gripped)
    elif felt is not None:
        eyes.note(
            f"{where}: 약하게 물었다: 목표 {felt[-1][0]:.1f} mm에서 손가락이 {soft:.2f} mm에 섰다 ({len(felt)}번에 나눠)"
        )
    if not got.holding:
        tell("end", end="missed", gripped=False, felt=felt)
        yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
        yield from ask(
            Line(to=approach, speed_mm_s=speed, allowed=fingers, exit_to=approach), Moved
        )
        return Taken("missed", relation)

    before, was = g.last, g.was
    side = g.read(f"{layer:02d}{index:+d}-뒤", opened=False)
    g.held = B = in_hand(side, np.linalg.inv(T) @ T_block, half)
    g.feel(side, T)
    relation = np.linalg.inv(B)
    box = Box(pose=Pose.from_matrix(T @ B), size_mm=[2 * v / MM for v in half])
    yield from ask(Attach(name=name, box=box, mass_g=params.block.mass * 1e3), Done)
    if before is not None and g.last is not None and before is not g.last:
        moved_up = g.around.step(before, g.last).raised
        if side is not None and was is not None:
            up = math.copysign(1.0, float(T[2, 0]))
            g.rise = (side.x_mm - was.x_mm) * up + moved_up
            told = "기운 것은 안 읽혔다" if g.tilt is None else f"나온 끝이 {g.tilt:+.1f}° 들렸다"
            eyes.note(f"{where}: 오므리며 블록이 {g.rise:+.1f} mm 떴고 {told}")

    total = e.pull / MM
    way = own_way(T @ B, out) if side is not None else out
    g.around.out = way
    if way is not out:
        eyes.note(
            f"{where}: 블록이 {math.degrees(math.acos(float(way @ out))):.0f}° 돌아 있어 그 길이 방향으로 당긴다"
        )
    if g.last is not None and g.last is not before:
        g.around.start(g.last)
    turned = math.degrees(math.acos(float(np.clip(way @ out, -1.0, 1.0))))
    tell(
        "grip",
        width_mm=got.width_mm,
        felt=felt,
        inside_mm=inside_mm,
        total_mm=total,
        turned_deg=turned,
    )
    from_end = float(half[0] + (T_block[:3, 3] - T[:3, 3]) @ out) / MM
    """문 자리에서 블록의 나온 끝까지 [mm]"""

    def hand(to_mm: float, aside: float = 0.0) -> F:
        """처음 문 자리에서 to_mm 당기고 aside만큼 옆으로 간 손: 낮추고 돌린 것까지."""
        turn = np.eye(4)
        turn[:3, :3] = about_z(-lifting(T, out) * math.radians(g.rolled))
        v = way * to_mm + np.cross(UP, way) * aside - UP * g.low
        return moved(T @ turn, v * MM)

    def go(to_mm: float, aside: float = 0.0) -> GuardedLine:
        return GuardedLine(
            to=Pose.from_matrix(hand(to_mm, aside)),
            speed_mm_s=speed,
            load_change_percent=e.guard_load_change_percent,
            allowed=held,
            exit_to=Pose.from_matrix(moved(hand(total), UP * g.low * MM)),
        )

    def let_go(tcp: Pose, holding: bool) -> Steps[None]:
        """그 자리에 풀어 놓고 들어온 쪽으로 물러난다."""
        yield from ask(Grip(action="release" if holding else "move", width_mm=open_mm), Gripped)
        yield from ask(Detach(name=name, group=TOWER), Done)
        back = Pose.from_matrix(moved(tcp.to_matrix(), -T[:3, 2] * e.approach))
        yield from ask(Line(to=back, speed_mm_s=speed, allowed=fingers, exit_to=back), Moved)

    def move(to: float, aside: float = 0.0) -> Steps[tuple[Guarded, bool, float]]:
        """거기까지 간다: (답, 블록을 쥐고 있는가, 처음 문 자리에서 손이 실제로 간 길이 [mm])."""
        moved_to = yield from ask(go(to, aside), Guarded)
        state = yield from ask(ReadState(), RobotState)
        reached = float((moved_to.tcp.to_matrix()[:3, 3] - T[:3, 3]) @ way) / MM
        return moved_to, state.holding, reached

    def give_up(
        moved_to: Guarded, holding: bool, reached: float, to: float, **more: Any
    ) -> Steps[Taken]:
        """지킴이에 섰거나 블록을 놓쳤다: 그 자리에 풀어 놓고 물러난다."""
        end = "stuck" if holding else "missed"
        tell("end", end=end, tripped=moved_to.tripped, reached=reached, to=to, **more)
        yield from let_go(moved_to.tcp, holding)
        return Taken(end, relation)

    def reach(to: float, aside: float = 0.0, **more: Any) -> Steps[Taken | None]:
        """거기까지 간다. 지킴이에 섰거나 블록을 놓쳤으면 풀어 놓고 물러난 답이다."""
        moved_to, holding, reached = yield from move(to, aside)
        if not moved_to.tripped and holding:
            return None
        return (yield from give_up(moved_to, holding, reached, to, **more))

    def leave(**more: Any) -> Steps[Taken]:
        """그 자리에 풀어 놓고 물러난다."""
        tell("end", end="left", **more)
        state = yield from ask(ReadState(), RobotState)
        assert state.tcp is not None
        yield from let_go(state.tcp, state.holding)
        return Taken("stuck", relation, left=True)

    def square() -> Steps[None]:
        """오므리며 (또 도로 넣으며) 돌아간 블록을 읽은 만큼 되돌린다: 숙은 끝은 위층을 민다."""
        if g.tilt is None or abs(g.tilt) <= SQUARE_FROM_DEG:
            return
        was_at, by = g.tilt, float(np.clip(-g.tilt, -SQUARE_MOST_DEG, SQUARE_MOST_DEG))
        g.rolled += by
        yield from ask(go(at), Guarded)
        tell("square", g.look(f"{layer:02d}{index:+d}-돌림{tries}"), rolled=by)
        eyes.note(
            f"{where}: 나온 끝이 {was_at:+.1f}° 들려 있어 손을 {by:+.1f}° 돌렸다: 이제 {g.tilt:+.1f}°"
        )

    handed = False
    """고르는 쪽이 도중에 규칙에 넘겼다 (`Order.hand_back`)"""

    def by_orders(p: Puller) -> Steps[Taken | None]:
        """고르는 쪽(p)이 시키는 대로, 블록이 탑을 다 빠져나오거나 규칙에 넘길 때까지. 도중에 끝났으면 그 답이다."""
        nonlocal at, tries, handed
        keep: Callable[[float], bool] | None = getattr(p, "held_up", None)

        def end_up() -> tuple[float, float]:
            """블록의 나온 끝이 뜬 양 [mm]과 들린 각 [°] (각을 못 읽었으면 손을 돌린 만큼만 안다)."""
            tilt = g.rolled if g.tilt is None else g.tilt
            return g.rise + from_end * math.sin(math.radians(tilt)), tilt

        def there(to: float, aside: float, **told: Any) -> Steps[Taken | bool]:
            """거기까지 간다: 갔으면 참이다. 지킴이에 섰는데 블록은 쥐고 있고 고르는 쪽이 놓지 말라고 하면(`held_up`) 거짓이다: 그때 at은 손이 선
            자리다. 그 밖에 섰거나 놓쳤으면 풀어 놓고 물러난 답이다."""
            nonlocal at
            got, holding, reached = yield from move(to, aside)
            if not got.tripped and holding:
                return True
            if not (holding and keep is not None and keep(reached)):
                return (yield from give_up(got, holding, reached, to, **told))
            at = reached
            # 이 줄의 낮춘 양과 돌린 각은 가려던 값이다
            tell("tripped", to=to, reached=reached, load=got.load_change_percent, **told)
            return False

        def carry(act: str, o: Order, more: dict[str, Any]) -> Steps[Taken | bool]:
            """움직임 하나를 적힌 차례로 한다 (도로 넣고, 돌리고, 높이고, 당긴다). 답은 `there`와 같다."""
            nonlocal at, tries
            tries += int(o.back)
            if o.back:
                if (went := (yield from there(0.0, 0.0, act=act, **more))) is not True:
                    return went
                at = 0.0
            for roll, lift in ((o.roll, 0.0), (0.0, o.lift)):
                g.rolled, g.low = g.rolled + roll, g.low - lift
                if not (roll or lift):
                    continue
                if (went := (yield from there(at, 0.0, act=act, **more))) is not True:
                    return went
            asides = (o.shake, -o.shake, 0.0) if o.shake else (0.0,)
            begun, g.low = at, g.low - o.climb
            for k, aside in enumerate(asides if o.run else (), start=1):
                to = begun + o.run * k / len(asides)
                if (went := (yield from there(to, aside, act=act, **more))) is not True:
                    return went
                at = to
            return True

        p.saw(None, *end_up())
        while at < p.total - 0.1:
            act, o = p.next()
            more = dict(o.more)
            if o.hand_back:
                # 규칙은 블록이 있는 그 자리에서 이어 당긴다. 해 보느라 도로 넣은 것은 규칙의 다시 하기로 세지 않는다
                handed, tries = True, 0
                tell("handed", act=act, **more)
                eyes.note(
                    f"{where}: {act} ({at:.1f} mm에서, 낮춘 양 {g.low:+.1f} mm, 돌린 각 {g.rolled:+.1f}°)"
                )
                return None
            if o.let_go:
                eyes.note(f"{where}: {act}: 풀어 놓고 물러난다")
                return (yield from leave(act=act, **more))
            rolled, low = g.rolled, g.low
            went = yield from carry(act, o, more)
            if went is False:
                # 지킴이에 섰고 고르는 쪽이 쥔 채 이어 가겠다고 했다: 그 움직임이 바꾸려던 손의 높이와 각은 없던 것으로 한다 (손은 가다
                # 만 데 있다: 다음 움직임이 그 앞의 손으로 데려간다)
                g.rolled, g.low = rolled, low
                eyes.note(
                    f"{where}: {act}: 지킴이에 섰다 ({at:.1f} mm에서). 쥔 채 다음 움직임을 묻는다"
                )
                continue
            if went is not True:
                return went
            # 장의 꼬리표: 고르는 쪽이 이름을 주면 그것으로 (같은 자리에 여러 번 서는 연습은 자리만으로는 못 가른다)
            tag = more.get("tag") or f"{'당김' if o.run else '맞춤'}{at:02.0f}"
            step = g.look(f"{layer:02d}{index:+d}-{tag}")
            faces = {} if step is None else step.faces
            p.saw(faces if o.run else None, *end_up())
            tell("step" if o.run else "back" if o.back else "square", step, act=act, **more)
            came = " ".join(f"{k} {v:+.1f}" for k, v in faces.items()) or "없음"
            rise, tilt = end_up()
            eyes.note(
                f"{where}: {act} → {at:.0f} mm (낮춘 양 {g.low:+.1f}, 돌린 각 {g.rolled:+.1f}°): 따라온 면 {came},"
                f" 나온 끝이 뜬 양 {rise:+.1f} mm, 들린 각 {tilt:+.1f}°"
            )
        return (yield from reach(total)) if at < total - 0.1 else None

    if puller is not None:
        p = puller(key, place_of(T_block, others, T[:3, 2]), b.length / MM - inside_mm)
        if (lost := (yield from by_orders(p))) is not None:
            return lost
        if not handed:
            at = total
        # 넘겨받았으면 손의 높이와 각은 고르는 쪽이 둔 대로다: 여기서 되돌리지 않는다 (위층이 따라와 다시 할 때는 아래에서 되돌린다)
    else:
        yield from square()
    while at < total - 0.1:
        if g.rise > RISE_MM:
            lowered = g.lower(min(g.rise, 1.0) + LOW_MM)
            settled = None
            if at == 0.0:  # 당기기 전에 먼저 내려놓는다
                yield from ask(go(0.0), Guarded)
                settled = g.look(f"{layer:02d}{index:+d}-낮춤", lowered if tries == 0 else 0.0)
            if lowered > 0.0 or settled is not None:
                tell("lower", settled, by=lowered, why="rise")
        to = next_stop(at, total, inside_mm)
        try:
            lost = yield from reach(to)
        except Blocked:
            if way is out or at > 0.0:
                raise
            eyes.note(f"{where}: 블록의 길이 방향으로는 길이 막혀 탑의 축으로 당긴다")
            g.around.out = way = out
            continue
        if lost is not None:
            return lost
        at = to
        step = g.look(f"{layer:02d}{index:+d}-당김{at:02.0f}")
        if step is None:
            tell("step", said="")
            continue
        what = g.following.add(step)
        tell("step", step, said=what)
        told = "안 읽힘" if step.upper is None else f"{step.upper:+.1f}"
        eyes.note(
            f"{where}: {at:.0f} mm 당김 (이번 {step.run:.1f}): 위층 {told}, 아래층"
            f" {'안 읽힘' if step.lower is None else f'{step.lower:+.1f}'}, 가장 많이 {step.most:+.1f} mm,"
            f" 뜬 양 {g.rise:+.1f}{' → 끌려온다' if what == 'all' else ' → 한 블록만' if what else ''}"
        )
        if not what or enough or at >= total - 0.1:
            continue
        if tries < RETRIES:
            tries += 1
            risen = g.rise  # 따라온 그때 뜬 양: 도로 넣으면 손도 제 높이로 돌아와 0으로 읽힌다
            if at <= BACK_FROM_MM:
                yield from ask(go(0.0), Guarded)
                at = 0.0
                if (step := g.look(f"{layer:02d}{index:+d}-도로{tries}")) is not None:
                    g.following.add(step)
                tell("back", step)
            lowered = g.lower(max(DOWN_MM, min(risen, 1.5) + LOW_MM))
            yield from ask(go(at), Guarded)
            tell("lower", g.look(f"{layer:02d}{index:+d}-낮춤{tries}"), by=lowered, why=what)
            eyes.note(
                f"{where}: 손을 {g.low:.1f} mm 낮춘 데서 다시 당긴다 ({tries}번째, 뜬 양 {g.rise:+.1f})"
            )
            yield from square()
            g.following = Following()
            continue
        if what == "all":
            words = {"leave": "그 자리에 풀어 놓고 물러난다", "go": "이대로 마저 뺀다"}
            asked = f"{where}: {tries}번 낮춰도 위층이 끌려온다 (이번에 {step.lead:+.1f} mm)"
            word, _ = eyes.choose(asked, words, "leave")
            if word == "leave":
                return (yield from leave())
        enough = True  # 더 묻지도 도로 넣지도 않는다

    if soft is not None:  # 탑에서 다 나왔다: 들고 가는 동안은 꽉 문다
        state = yield from ask(ReadState(), RobotState)
        assert state.tcp is not None
        firm = yield from ask(Grip(action="close", width_mm=0.0), Gripped)
        if not firm.holding:
            tell("end", end="missed", firm_mm=firm.width_mm)
            eyes.note(f"{where}: 다 나온 뒤 꽉 무니 빈손이다 (폭 {firm.width_mm:.1f} mm)")
            yield from let_go(state.tcp, False)
            return Taken("missed", relation)
        eyes.note(f"{where}: 탑에서 나와 꽉 다시 물었다 (폭 {firm.width_mm:.1f} mm)")
    tell("end", end="held")
    # 탑에서 나온 뒤에는 옆면이 먼 끝까지 보인다
    if (side := g.read(f"{layer:02d}{index:+d}-든채", opened=False, out=True)) is not None:
        relation = np.linalg.inv(in_hand(side, B, half))
    return Taken("held", relation)
