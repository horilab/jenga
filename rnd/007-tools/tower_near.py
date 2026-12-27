"""도구로 끝면 앞에 선 채, 그 자리에서 찍은 장으로 도구 끝과 탑이 옆·위로 얼마나 어긋났는지 잰다 (갈래 007, 2026-12-22).

믿는 탑은 멀리서 본 사진으로 맞춘 것이고, 그 자리로 가는 팔도 틀린다. 12-13 실물 장(탑 면에서 85 mm 앞에 선 90여 장)에서
믿는 탑과 화면 속 탑은 옆으로 -y 면에서 -5 ~ +4.5 mm, +x 면에서 -9 ~ -5 mm, 위아래로 -3 ~ +2 mm 달랐다. 도구 끝은 8 mm이고
끝면은 25 × 18 mm라 옆 8.5, 위아래 5 mm를 넘으면 이웃을 민다. 그래서 밀기 직전에 가까이서 직접 잰다 (일하는 원칙 3).

- 탑의 옆: 층마다 미는 쪽을 마주 보는 면이 끝나는 자리 (카메라 쪽 모서리)를 깊이에서 찾는다. 12-13 실물 장에서 탑 윗면(같은
  75 mm, 172 ~ 233 mm 앞)의 두 모서리 사이를 이렇게 재면 75 mm에서 0 ~ 3 mm 넓었다 (모서리 하나에 0.4 mm쯤).
- 탑의 앞뒤: 같은 깊이에서 면이 믿는 자리보다 멀거나 가까운 양. 이만큼 틀리면 블록이 그만큼 덜 나와 그리퍼가 물 틈이 없다.
- 옆과 앞뒤는 홈 있는 끝면이 보이는 층으로 잰다. 긴 옆면은 무늬가 없어 두 눈으로 짝을 못 찾는다: 12-05 실물 장(145 ~ 165 mm 앞)에서
  끝면은 가운데 값에서 -2 ~ +1 mm였지만 옆면은 3 ~ 4.5 mm 멀게, -3 ~ +7 mm로 흩어져 읽혔다. 탑에서 나온 블록의 옆면은 그보다도
  못해 (끝이 -11 ~ +2 mm) 쓰지 않는다.
- 거리: 카메라는 92 mm보다 가까운 것을 못 읽고, 군데군데 92 ~ 95 mm라는 틀린 값을 낸다 (12-05·12-13 실물 장 376장). 그만큼 가까운 층은
  재지 않는다 (CLEAR_MM).
- 되풀이: 12-05 실물 장에서 탑 면 119 mm 앞에 20° 비스듬히 선 51자리 모두 읽혔고, 옆 -10.0 ~ -8.9, 위 1.1 ~ 1.8, 앞뒤 6.4 ~ 7.8 mm
  (10 ~ 90 %)로 고르다. 그 자세의 팔은 그만큼 벗어나 서 있었다.
- 놓을 자리를 받칠 층: 층 하나의 두 모서리(카메라 쪽과 반대쪽)를 다 읽고, 둘 사이가 제 폭이면 그 층만으로 정한다 (`carrier_offset`). 손으로 쌓은
  탑은 층마다 옆으로 다르다. 12-05 실물 장에서 50° 안으로 비스듬히 본 86층은 폭이 73층에서 1.8 mm 안으로 맞았고, 12층은 3.3 ~ 11.8 mm
  달랐다: 거의 모서리 하나를 잘못 읽은 것이고, 폭으로 걸러진다.
- 탑의 위: 층 사이 줄을 왼쪽 눈 그림에서 찾는다. 줄마다 옆으로 평균한 밝기가 위아래로 가장 크게 바뀌는 자리다. 12-13 실물
  장에서 같은 자리의 장끼리 0.3 mm 안으로 되풀이됐다.
- 도구: 목(8 × 8 mm)의 카메라 쪽 옆면을 깊이에서 찾아, 팔 셈의 자리에서 벗어난 양을 낸다. 도구가 손가락에 비스듬히 물리거나
  카메라가 조금 돌아가 있어도 탑과 같은 장에서 재므로 빠진다. 실물 도구로 본 적이 없어, 점이 모자라거나 크게 다르면 쓰지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import cv2
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
Slot = tuple[int, int]

UP = np.array([0.0, 0.0, 1.0])

# ---- 탑의 옆 모서리 (깊이) ----
EDGE_IN_MM, EDGE_OUT_MM = 24.0, 20.0
"""믿는 모서리에서 안쪽·바깥쪽으로 찾는 폭 (안쪽은 블록 하나의 폭 25 mm 안)"""
EDGE_CORE_MM = 13.0
"""믿는 모서리에서 이보다 안쪽이면 늘 면 위라고 본다: 여기서 면의 앞뒤 자리와 읽히는 몫을 잰다"""
SLIDES_MM = (4.0, 8.0, 12.0)
"""옆자리가 빈 모서리 블록(가운데를 뺀 층)은 그 칸에서 면이 안 읽히면 칸을 바깥으로 이만큼씩 옮겨 본다: 탑이 바깥으로 벗어나 있으면 그 칸은
구멍이다. 다른 층에서는 옮기지 않는다: 12-05 실물 장에서 그렇게 새로 읽힌 층은 다른 층과 옆으로 5 ~ 12 mm 다른 것이 많았다"""
WIDTH_MM = 4.0
"""칸을 옮겨 읽은 블록은 두 모서리 사이가 블록 폭과 이만큼 안에서 같아야 쓴다"""
EDGE_STEP_MM = 0.5
ON_FACE_MM = 3.0
"""면에서 이만큼 안이면 면 위의 점이다"""
FACE_OFF_MM = 15.0
"""면이 믿는 자리에서 앞뒤로 이만큼 안이면 그 면이다 (12-05 실물 팔은 7 mm까지 벗어나 섰다)"""
CENTRED_MM = 5.0
"""찾는 폭의 한가운데에서 이보다 벗어나 읽히면, 읽은 자리를 한가운데로 두고 같은 장을 다시 읽는다. 탑이 찾는 폭 밖에 있으면 그 끝의 값이 맞는
값처럼 나온다: 카메라에서 먼 쪽으로 13.6 mm (12-27, 실물 장 35벌과 가짜 탑)"""
SAME_MM = 1.0
"""옮겨 다시 읽은 값이 이만큼 안에서 같으면 처음 읽은 것이 맞았다: 그것을 그대로 쓴다"""
ASIDE_MM = (12.0, -12.0)
"""한가운데에서 옆을 못 읽으면 한가운데를 옆으로 이만큼 옮겨 본다"""
CENTRE_TIMES = 3
CLEAR_MM = 104.0
"""믿는 모서리가 카메라에서 이보다 가까우면 그 층은 재지 않는다: 탑이 믿는 자리보다 LIMIT만큼 가까이 있어도 읽히는 거리"""
FACE_SHARE = 0.35
"""모서리 안쪽에서 면으로 읽힌 몫의 하한: 이보다 적으면 그 층은 쓰지 않는다"""
NEAR_LAYERS = 3
"""미는 층에서 이만큼 안의 층들로 정한다 (손으로 쌓은 탑은 층마다 1 mm쯤 다르다)"""
MIN_LAYERS = 2
SPREAD_MM = 3.0
"""층마다 잰 옆이나 앞뒤가 가운데 값에서 이보다 벗어나면 (벗어난 양의 가운데 값) 쓰지 않는다: 깊이가 군데군데 빈 곳을 모서리로 본
것이다 (12-13 실물 장: 옆 0.2 ~ 2.4, 앞뒤 0.3 ~ 1.3이고 잘못 읽은 한 장은 3.7 mm)"""

# ---- 놓을 자리를 받칠 층 (깊이) ----
NARROW_MM, WIDE_MM = 2.5, 5.0
"""받칠 층의 두 모서리 사이가 믿는 폭보다 이만큼 좁거나 넓은 데까지는 둘 다 바로 읽은 것이다. 넓은 쪽을 더 받는다: 손으로 쌓은 층은 블록 사이가
2 mm쯤까지 벌어져 있고, 모서리도 바깥으로 1 mm씩 넓게 읽힐 때가 있다 (12-23 리허설 w2: 5 mm 넓었다)"""
APART_MM = 5.0
"""모서리를 하나만 믿을 수 있으면, 탑의 다른 층들과 이만큼 안에서 같아야 쓴다"""

# ---- 층 사이 줄 (그림) ----
SEAM_MM = 8.0
SEAM_STEP_MM = 0.25
SEAM_BLUR_MM = 0.6
MIN_COLUMNS = 12
"""줄 하나에서 읽힌 1 mm 세로 줄 수의 하한"""
MIN_SEAMS = 3
SEAM_AGREE_MM = 1.5
"""줄을 다 모은 자리와 줄마다 찾은 자리의 가운데 값이 이보다 다르면 쓰지 않는다"""
SEAM_FROM_MM = (0.0, 8.0, -8.0)
"""믿는 높이에서 이만큼 벗어난 데를 한가운데로 해서도 줄을 찾는다 (합쳐 ± 16 mm)"""
GROOVES = 0.3
"""줄은 18 mm마다 똑같아 보이므로, 찾은 높이에서 홈 있는 끝면과 매끈한 옆면이 제 층에 있는지로 층을 가린다 (`groove_match`). 12-23 실물 장
16개: 맞는 높이면 +0.75 ~ +0.87, 한 층 어긋나면 -0.72 ~ -0.88. 이보다 작으면 무늬를 못 읽은 것이다"""
GROOVE_LAYERS = 4
GROOVE_ROWS_MM = np.arange(-5.0, 5.1, 1.0)
"""층마다 무늬를 보는 줄: 층의 가운데에서 위아래로"""
LIFT_MM = 4.0
"""탑이 믿는 것보다 이만큼 넘게 높거나 낮으면, 옆과 앞뒤를 제 높이의 층에서 다시 잰다"""

# ---- 도구의 목 (깊이) ----
NECK_HALF_MM = 4.0
NECK_FROM_MM, NECK_TO_MM = -38.0, -4.0
"""도구 끝에서 목을 보는 곳 (도구 축으로)"""
NECK_AHEAD_MM = 5.0
"""도구 끝보다 이만큼 앞까지는 도구로 본다 (탑 면은 10 mm 앞이다)"""
NECK_POINTS = 150
NECK_OFF_MM = 6.0
"""도구가 셈한 자리에서 이보다 벗어나 보이면 믿지 않는다"""


@dataclass(frozen=True)
class Carrier:
    """든 블록을 놓을 자리를 받치는 층."""

    blocks: Mapping[Slot, F]
    """믿는 블록 자세"""
    grip: F
    """문 끝이 나갈 쪽 (단위, 수평). 놓은 블록은 이쪽으로 넘어가므로 이쪽 모서리가 자리를 정한다"""
    loose: bool = False
    """먼저 놓은 블록들이라 하나하나 따로 벗어나 있다. 거짓이면 한데 붙은 탑의 층이다"""


@dataclass(frozen=True)
class Near:
    """선 자리에서 본 어긋남 [mm]. 옆은 미는 쪽을 보고 왼쪽(위 × 미는 쪽)이 +, 위가 +. 못 읽은 것은 None이다."""

    side_mm: float | None = None
    """탑이 믿는 자리에서 벗어난 양 (팔 셈의 좌표로)"""
    up_mm: float | None = None
    tool_side_mm: float | None = None
    """도구 끝이 팔 셈의 자리에서 벗어난 양"""
    tool_up_mm: float | None = None
    ahead_mm: float | None = None
    """탑 면이 믿는 자리에서 미는 쪽으로 벗어난 양"""
    layers: int = 0
    """옆 모서리를 읽은 층 수"""
    ends: int = 0
    """그 가운데 홈 있는 끝면이 보인 (믿을 만한) 층 수"""
    seams: int = 0
    """읽은 층 사이 줄 수"""
    tool_here: bool = False
    """도구를 이 장에서 읽었다. 거짓이면 건네받은 자리에서 잰 값(seat)이거나, 그것도 없다"""
    sure_up: bool = False
    """홈의 무늬까지 맞아, 높이를 한 층 잘못 알았을 리 없다"""
    grade: int = 0
    """옆과 앞뒤를 블록을 받칠 층에서 잰 정도: 3은 두 모서리가 제 폭만큼 떨어져 읽힌 것 (따로 놓인 블록들이면 문 끝이 나갈 쪽 모서리), 2는 문
    끝이 나갈 쪽 모서리만, 1은 반대쪽 모서리만이고, 0은 그 층을 못 읽어 탑의 다른 층들로 정한 것이다"""

    def tower(self, now: F) -> F:
        """탑이 벗어난 양 (옆, 위, 앞) [mm]. 못 읽은 것은 지금 옮겨 겨누는 양(now)과 같다고 본다."""
        seen = (self.side_mm, self.up_mm, self.ahead_mm)
        return np.array([n if v is None else v for v, n in zip(seen, now, strict=True)])

    def nudge(self, now: F) -> F:
        """도구를 옮길 양 (옆, 위, 앞) [mm]: 탑이 벗어난 만큼 따라가고, 도구가 벗어난 만큼 되돌린다. 못 읽은 것은 now 그대로다."""
        side = 0.0 if self.side_mm is None else self.tool_side_mm or 0.0
        up = 0.0 if self.up_mm is None else self.tool_up_mm or 0.0
        return self.tower(now) - np.array([side, up, 0.0])


def look(
    depth_m: NDArray[np.float32],
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
    layer: int,
    tip: F | None = None,
    seat: tuple[float, float] | None = None,
    under: Carrier | None = None,
) -> Near:
    """선 자리의 장에서 탑과 도구가 벗어난 양을 읽는다 (`_look`의 값들). 탑이 믿는 자리에서 많이 벗어나 읽히거나 안 읽히면, 찾는 폭을 그리로
    옮겨 같은 장을 다시 읽는다."""
    left = np.cross(UP, d)

    def about(side: float, ahead: float) -> Near:
        """탑이 옆으로 side, 앞으로 ahead [mm] 벗어나 있다고 보고 그 둘레를 읽은 것. 값은 믿는 자리에서 잰 것이다."""
        by = (left * side + d * ahead) * 1e-3
        there = None if under is None else replace(under, blocks=_moved(under.blocks, by))
        near = _level(
            depth_m, image, K, T_cam, _moved(blocks, by), half_m, d, layer, tip, seat, there
        )
        return replace(
            near,
            side_mm=None if near.side_mm is None else near.side_mm + side,
            ahead_mm=None if near.ahead_mm is None else near.ahead_mm + ahead,
        )

    near, at = about(0.0, 0.0), (0.0, 0.0)
    if near.side_mm is None:
        aside = {mm: about(mm, 0.0) for mm in ASIDE_MM}
        mm = max(aside, key=lambda k: (aside[k].side_mm is not None, aside[k].ends, aside[k].seams))
        if aside[mm].side_mm is not None and aside[mm].ends >= MIN_LAYERS:
            near, at = aside[mm], (mm, 0.0)
    for _ in range(CENTRE_TIMES):
        if near.side_mm is None:
            break
        to = (near.side_mm, at[1] if near.ahead_mm is None else near.ahead_mm)
        if max(abs(to[0] - at[0]), abs(to[1] - at[1])) <= CENTRED_MM:
            break
        again = about(*to)
        if again.side_mm is None or (again.grade, again.layers) < (near.grade, MIN_LAYERS):
            break
        ahead = to[1] if again.ahead_mm is None else again.ahead_mm
        if max(abs(again.side_mm - to[0]), abs(ahead - to[1])) <= SAME_MM:
            break
        near, at = again, to
    return near


def _moved(blocks: Mapping[Slot, F], by_m: F) -> Mapping[Slot, F]:
    if not by_m.any():
        return blocks
    out = {k: T.copy() for k, T in blocks.items()}
    for T in out.values():
        T[:3, 3] += by_m
    return out


def _level(
    depth_m: NDArray[np.float32],
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
    layer: int,
    tip: F | None,
    seat: tuple[float, float] | None,
    under: Carrier | None,
) -> Near:
    """`_look`에서 높이가 많이 벗어난 것이 확실하면, 옆과 앞뒤를 제 높이의 층에서 다시 잰다."""
    near = _look(depth_m, image, K, T_cam, blocks, half_m, d, layer, tip, seat, under)
    if near.up_mm is None or not near.sure_up or abs(near.up_mm) <= LIFT_MM:
        return near
    up = near.up_mm
    by = UP * up * 1e-3
    under = None if under is None else replace(under, blocks=_moved(under.blocks, by))
    again = _look(depth_m, image, K, T_cam, _moved(blocks, by), half_m, d, layer, tip, seat, under)
    if again.up_mm is None:
        return replace(again, up_mm=up, seams=near.seams, sure_up=True)
    return replace(again, up_mm=up + again.up_mm)


def _look(
    depth_m: NDArray[np.float32],
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
    layer: int,
    tip: F | None = None,
    seat: tuple[float, float] | None = None,
    under: Carrier | None = None,
) -> Near:
    """depth_m: 깊이 [m] (0은 없음), image: 같은 렌즈의 회색 그림, T_cam: 카메라 → 셀 (팔 셈), blocks: 믿는 블록 자세, d: 미는 쪽
    (단위, 수평), layer: 미는 층, tip: 팔 셈의 도구 끝 자세 (z가 도구 축, x가 세로인 넓은 몸), seat: 건네받은
    자리에서 잰 도구의 벗어남 (`tool_offset`). 여기서 목을 못 읽을 때 쓴다. under: 든 블록을 놓을 때, 그것을 받칠 층. 옆과 앞뒤를 그 층에서
    먼저 재고, 안 읽히면 탑의 다른 층들로 정한다 (끝면이 한 층에서만 읽혀도 그 값을 낸다)."""
    if image.ndim == 3:
        image = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.uint8)
    edges, ahead = edge_offsets(depth_m, K, T_cam, blocks, half_m, d)
    grooved = {k for (k, _), T in blocks.items() if abs(float(T[:3, 0] @ d)) > 0.7}
    side, layers = _settle(edges, layer, grooved, under is not None)
    forward, _ = _settle(ahead, layer, grooved, under is not None)
    grade = 0
    if under is not None:
        # 층 하나로 받칠 층의 읽기를 막지 않는다: 그 층의 믿는 자리가 틀렸을 수 있다 (리허설 w2: 8 mm)
        rest = side if layers >= MIN_LAYERS else None
        carried = carrier_offset(depth_m, K, T_cam, under, half_m, d, rest)
        if carried is not None:
            side, forward, grade = carried
    ends = sum(k in grooved and abs(k - layer) <= NEAR_LAYERS for k in edges)
    up, seams, sure_up = seam_offset(
        depth_m, image, K, T_cam, blocks, half_m, d, layer, side or 0.0, forward or 0.0
    )
    here = tool_offset(depth_m, K, T_cam, tip) if tip is not None else None
    tool = seat if here is None else here
    tool_side = tool_up = None
    if tool is not None and tip is not None:
        # 도구 좌표(x 세로, y 옆) → 미는 쪽에서 본 옆과 위
        side_axis = np.cross(UP, d)
        shift = tip[:3, 0] * tool[0] + tip[:3, 1] * tool[1]
        tool_side, tool_up = float(shift @ side_axis), float(shift @ UP)
    found = here is not None
    return Near(side, up, tool_side, tool_up, forward, layers, ends, seams, found, sure_up, grade)


def _settle(
    found: dict[int, float], layer: int, grooved: set[int], alone: bool = False
) -> tuple[float | None, int]:
    """미는 층 가까이의 층마다 잰 값(found)에서 정한 값과, 거기에 쓴 층 수. 홈 있는 끝면이 보이는 층(grooved)의 값을 믿는다. 그런 층이 하나뿐이면
    긴 옆면이 보이는 층들까지 고르게 읽혔을 때만 그 층의 값이다 (옆면은 앞뒤로 3 mm쯤 멀게 읽힌다). alone이면 그 층만 읽혔어도 낸다."""
    close = {k: v for k, v in found.items() if abs(k - layer) <= NEAR_LAYERS}
    sure = [v for k, v in close.items() if k in grooved]
    if len(sure) >= MIN_LAYERS:
        return _middle(sure), len(sure)
    if sure and alone:
        return sure[0], 1
    middle = _middle(list(close.values()))
    return (sure[0] if sure and middle is not None else middle), len(close)


def _middle(values: list[float]) -> float | None:
    """층마다 잰 값의 가운데 값. 층이 모자라거나 크게 흩어지면 None이다."""
    if len(values) < MIN_LAYERS:
        return None
    middle = float(np.median(values))
    return middle if np.median(np.abs(np.array(values) - middle)) <= SPREAD_MM else None


def _pick(image: NDArray[np.float32], pts: F, K: F, T_inv: F) -> tuple[F, F, NDArray[np.bool_]]:
    """점들(…×3, 셀)이 오는 화소와, 화면 안이고 카메라 앞인지."""
    h, w = image.shape
    cam = pts @ T_inv[:3, :3].T + T_inv[:3, 3]
    z = np.where(cam[..., 2] > 0.05, cam[..., 2], np.inf)
    u = cam[..., 0] / z * K[0, 0] + K[0, 2]
    v = cam[..., 1] / z * K[1, 1] + K[1, 2]
    ok = np.isfinite(z) & (u >= 1) & (u <= w - 2) & (v >= 1) & (v <= h - 2)
    return u, v, ok


def _seen(depth_m: NDArray[np.float32], pts: F, K: F, T_cam: F) -> tuple[F, NDArray[np.bool_]]:
    """점들(…×3, 셀)이 오는 화소에서 깊이로 본 점(셀)과 읽혔는지."""
    u, v, ok = _pick(depth_m, pts, K, np.linalg.inv(T_cam))
    ui = np.where(ok, np.rint(u), 0).astype(int)
    vi = np.where(ok, np.rint(v), 0).astype(int)
    z = np.where(ok, depth_m[vi, ui], 0.0).astype(np.float64)
    rays = np.stack([(ui - K[0, 2]) / K[0, 0], (vi - K[1, 2]) / K[1, 1], np.ones(z.shape)], axis=-1)
    return rays * z[..., None] @ T_cam[:3, :3].T + T_cam[:3, 3], z > 0.0


def _front(blocks: Mapping[Slot, F], half_m: F, d: F, side: F) -> dict[int, list[tuple[F, float]]]:
    """층마다 미는 쪽을 마주 보는 면들: (면 가운데, 옆 반폭). 긴 옆면은 그 층의 맨 앞 블록만."""
    out: dict[int, list[tuple[F, float]]] = {}
    for (k, _), T in blocks.items():
        ends = abs(float(T[:3, 0] @ d)) > 0.7
        deep, wide = (half_m[0], half_m[1]) if ends else (half_m[1], half_m[0])
        out.setdefault(k, []).append((T[:3, 3] - d * deep, float(wide)))
        if not ends and len(out[k]) > 1:
            out[k] = [min(out[k], key=lambda f: float(f[0] @ d))]
    return {k: sorted(v, key=lambda f: float(f[0] @ side)) for k, v in out.items()}


def _where_it_ends(s: F, share: F, core: NDArray[np.bool_]) -> float:
    """안(core)에서 바깥으로 가며 (s가 커지며) 면으로 읽힌 몫이 절반 아래로 줄고 다시 오르지 않는 첫 자리. 끝까지 면이면 마지막 자리다."""
    half = float(np.median(share[core])) / 2
    smooth = np.convolve(np.pad(share, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    out = np.flatnonzero(~core & (smooth < half))
    first = next((i for i in out if (smooth[i:] < half).all()), None)
    if first is None:
        return float(s[-1])
    a, b = smooth[first - 1], smooth[first]
    # 안쪽 바로 옆부터 이미 절반 아래면(구멍) 거기가 끝이다: 이어 그리면 터무니없이 먼 자리가 나온다
    part = (a - half) / (a - b) if a > half > b else 0.0
    return float(s[first - 1] + (s[first] - s[first - 1]) * part)


def _seen_past(eye: F, out: F, into: F, at: float) -> float:
    """모서리를 at보다 바깥으로 읽은 양 [mm]: 카메라(eye, 모서리에서 [m])가 모서리보다 바깥(out)에 있으면 옆면도 보이고, 옆면이 앞면에서
    ON_FACE_MM 뒤로 갈 때까지는 앞면으로 읽힌다."""
    beyond = max(float(eye @ out) * 1e3 - at, 0.0)
    return ON_FACE_MM * beyond / max(-float(eye @ into) * 1e3, 1.0)


def corner_mm(T_cam: F, blocks: Mapping[Slot, F], half_m: F, d: F, layer: int) -> float:
    """미는 층 가까이의, 카메라 쪽 옆 모서리까지의 깊이 [mm] (카메라 축으로). CLEAR_MM보다 가까우면 `edge_offsets`가 재지 않는다."""
    side = np.cross(UP, d)
    out = []
    for k, faces in _front(blocks, half_m, d, side).items():
        if abs(k - layer) <= NEAR_LAYERS:
            corner, _ = _corner(faces, T_cam, side)
            out.append(float((corner - T_cam[:3, 3]) @ T_cam[:3, 2]) * 1e3)
    return min(out, default=math.inf)


def _corner(faces: list[tuple[F, float]], T_cam: F, side: F, far: bool = False) -> tuple[F, float]:
    """한 층의 앞면들에서 카메라 쪽 옆 모서리와, 그쪽 (옆 축의 부호). far면 반대쪽 모서리다."""
    middle = float(np.mean([f[0] @ side for f in faces]))
    toward = 1.0 if (float(T_cam[:3, 3] @ side) > middle) != far else -1.0
    center, wide = faces[-1] if toward > 0 else faces[0]
    return center + side * toward * wide, toward


def _open_beside(faces: list[tuple[F, float]], half_m: F, side: F, d: F, toward: float) -> bool:
    """끝면이 보이는 층에서 모서리 블록의 안쪽 옆자리가 비어 있다: 그 블록을 뺐거나 밀어 두었다."""
    (corner, wide), *rest = faces[::-1] if toward > 0 else faces
    if wide > (half_m[0] + half_m[1]) / 2:
        return False
    beside = [f - corner for f, _ in rest if abs(float((f - corner) @ side)) < 3 * wide]
    return all(abs(float(gap @ d)) * 1e3 > FACE_OFF_MM for gap in beside)


def edge_offsets(
    depth_m: NDArray[np.float32],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
    far: bool = False,
) -> tuple[dict[int, float], dict[int, float]]:
    """층마다 카메라 쪽 옆 모서리(far면 반대쪽 모서리)가 믿는 자리에서 벗어난 옆 [mm]와, 그 면이 벗어난 앞뒤 [mm]. 면이 찾는 폭의 끝까지
    이어지면 그 폭만큼이다: 탑이 그보다도 더 벗어나 있다."""
    side = np.cross(UP, d)
    edges: dict[int, float] = {}
    ahead: dict[int, float] = {}
    rows = np.arange(-5.0, 5.01, 1.0) * 1e-3
    s = np.arange(-EDGE_IN_MM, EDGE_OUT_MM + 0.01, EDGE_STEP_MM)
    for k, faces in _front(blocks, half_m, d, side).items():
        corner, toward = _corner(faces, T_cam, side, far)
        if float((corner - T_cam[:3, 3]) @ T_cam[:3, 2]) < CLEAR_MM * 1e-3:
            continue

        def read(core: NDArray[np.bool_], corner: F = corner, toward: float = toward):
            """core에서 면을 읽어 낸 (면의 앞뒤, 자리마다 면으로 읽힌 몫). 면이 안 읽히면 None이다."""
            r0 = 0.0
            share = np.zeros(len(s))
            for _ in range(2):
                # 처음에는 믿는 면에서, 다음에는 깊이로 읽힌 면에서 찍는다 (비스듬히 보므로 면이 앞뒤로 다르면 옆도 다르다)
                pts = corner + d * r0 * 1e-3 + s[:, None, None] * toward * 1e-3 * side
                pts = pts + rows[None, :, None] * UP
                cell, got = _seen(depth_m, pts, K, T_cam)
                r = (cell - corner) @ d * 1e3
                inside = got & core[:, None] & (np.abs(r - r0) < FACE_OFF_MM)
                if int(inside.sum()) < FACE_SHARE * len(rows) * int(core.sum()):
                    return None
                r0 = float(np.median(r[inside]))
                share = (got & (np.abs(r - r0) < ON_FACE_MM)).mean(axis=1)
            return None if float(np.median(share[core])) < FACE_SHARE else (r0, share)

        slides = SLIDES_MM if _open_beside(faces, half_m, side, d, toward) else ()
        for slide in (0.0, *slides):
            core = (s >= slide - EDGE_IN_MM) & (s <= slide - EDGE_CORE_MM)
            seen = read(core)
            if seen is None:
                continue
            at = _where_it_ends(s, seen[1], core)
            inner = -_where_it_ends(-s[::-1], seen[1][::-1], core[::-1])
            if slide and abs(at - inner - half_m[1] * 2e3) > WIDTH_MM:
                continue
            ahead[k] = seen[0]
            at -= _seen_past(T_cam[:3, 3] - corner, side * toward, d, at)
            edges[k] = float(at * toward)
            break
    return edges, ahead


def carrier_offset(
    depth_m: NDArray[np.float32],
    K: F,
    T_cam: F,
    under: Carrier,
    half_m: F,
    d: F,
    side_mm: float | None,
) -> tuple[float, float, int] | None:
    """든 블록을 받칠 층 하나로 잰 (옆, 앞뒤) [mm]과 그 정도(`Near.grade`). 두 모서리가 제 폭만큼 떨어져 읽혔으면 둘의 가운데다. 하나만 읽혔거나,
    폭이 다르거나, 따로 놓인 블록들이면 문 끝이 나갈 쪽 모서리를 먼저 쓴다. 그때는 탑의 다른 층 둘 넘게에서 잰 옆(side_mm)과 APART_MM
    안이어야 한다. 어느 것이 맞는지 모르면 None이다."""
    side = np.cross(UP, d)
    faces = _front(under.blocks, half_m, d, side)
    out = math.copysign(1.0, float(under.grip @ side))
    seen: dict[int, tuple[float, float]] = {}
    for far in (False, True):
        edges, ahead = edge_offsets(depth_m, K, T_cam, under.blocks, half_m, d, far)
        for k in edges:
            _, toward = _corner(faces[k], T_cam, side, far)
            seen[2 if toward == out else 1] = (edges[k], ahead[k])
    if not under.loose and len(seen) == 2:
        if -NARROW_MM <= (seen[2][0] - seen[1][0]) * out <= WIDE_MM:
            return (seen[1][0] + seen[2][0]) / 2, (seen[1][1] + seen[2][1]) / 2, 3
        if side_mm is None:
            return None
    for grade in (2, 1):
        if grade in seen and (side_mm is None or abs(seen[grade][0] - side_mm) <= APART_MM):
            return (*seen[grade], 3 if under.loose and grade == 2 else grade)
    return None


def seam_offset(
    depth_m: NDArray[np.float32],
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
    layer: int,
    side_mm: float,
    ahead_mm: float,
) -> tuple[float | None, int, bool]:
    """층 사이 줄들이 믿는 높이에서 벗어난 양 [mm]과 읽은 줄 수, 층의 무늬까지 맞는지. 무늬가 어긋난 높이는 내지 않는다."""
    gray = np.asarray(cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.8), np.float32)
    faces = _front(blocks, half_m, d, np.cross(UP, d))
    ends = {k: abs(float(T[:3, 0] @ d)) > 0.7 for (k, _), T in blocks.items()}
    seen = (depth_m, gray, K, T_cam, faces, d, layer, side_mm, ahead_mm)
    near_place: float | None = None
    lines = 0
    for start in SEAM_FROM_MM:
        at, count = _seams(*seen, start)
        lines = max(lines, count)
        if at is None:
            continue
        match = groove_match(*seen, ends, at)
        if match >= GROOVES:
            return at, count, True
        if start == 0.0 and match > -GROOVES:
            near_place = at
    return near_place, lines, False


def groove_match(
    depth_m: NDArray[np.float32],
    gray: NDArray[np.float32],
    K: F,
    T_cam: F,
    faces: Mapping[int, list[tuple[F, float]]],
    d: F,
    layer: int,
    side_mm: float,
    ahead_mm: float,
    ends: Mapping[int, bool],
    up_mm: float,
) -> float:
    """탑이 믿는 것보다 up_mm 높다고 볼 때, 홈 있는 끝면의 층(ends)은 옆으로 가며 밝기가 바뀌고 옆면의 층은 고른가: +1이면 꼭 맞고, -1이면
    거꾸로다. 두 꼴의 층이 다 보이지 않으면 0이다."""
    side = np.cross(UP, d)
    T_inv = np.linalg.inv(T_cam)
    rough: dict[bool, list[float]] = {True: [], False: []}
    for k, fronts in faces.items():
        if abs(k - layer) > GROOVE_LAYERS:
            continue
        lo = min(float(f[0] @ side) - f[1] for f in fronts)
        hi = max(float(f[0] @ side) + f[1] for f in fronts)
        front = float(np.median([f[0] @ d for f in fronts])) + ahead_mm * 1e-3
        s = np.arange(lo + 2e-3, hi - 2e-3, 0.5e-3) + side_mm * 1e-3
        z = float(np.mean([f[0][2] for f in fronts])) + (up_mm + GROOVE_ROWS_MM) * 1e-3
        pts = d * front + s[None, :, None] * side + z[:, None, None] * UP
        cell, got = _seen(depth_m, pts, K, T_cam)
        off = cell @ d - front
        u, v, ok = _pick(depth_m, pts, K, T_inv)
        on, hidden = got & (np.abs(off) < 6e-3), got & (off < -6e-3)
        columns = (on.mean(axis=0) > 0.3) & (hidden.mean(axis=0) < 0.05) & ok.all(axis=0)
        if int(columns.sum()) < 2 * MIN_COLUMNS:
            continue
        light = cv2.remap(gray, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        steps = np.abs(np.diff(light, axis=1))[:, columns[1:] & columns[:-1]]
        rough[ends[k]].append(float(steps.mean()) / max(float(np.median(light[:, columns])), 1.0))
    if not rough[True] or not rough[False]:
        return 0.0
    grooved, smooth = (float(np.median(rough[kind])) for kind in (True, False))
    return (grooved - smooth) / max(grooved + smooth, 1e-6)


def _seams(
    depth_m: NDArray[np.float32],
    gray: NDArray[np.float32],
    K: F,
    T_cam: F,
    faces: Mapping[int, list[tuple[F, float]]],
    d: F,
    layer: int,
    side_mm: float,
    ahead_mm: float,
    start_mm: float,
) -> tuple[float | None, int]:
    """믿는 높이보다 start_mm 높은 데에서 위아래로 SEAM_MM 안의, 층 사이 줄들의 자리와 읽은 줄 수. 깊이가 탑 면인 곳만 본다 (도구와 그리퍼에
    가린 곳을 뺀다)."""
    side = np.cross(UP, d)
    heights = {k: float(np.mean([f[0][2] for f in v])) for k, v in faces.items()}
    T_inv = np.linalg.inv(T_cam)
    offs = start_mm + np.arange(-SEAM_MM, SEAM_MM + 1e-6, SEAM_STEP_MM)
    total = np.zeros(len(offs))
    each: list[float] = []
    for k in sorted(faces):
        if k + 1 not in faces or abs(k + 0.5 - layer) > NEAR_LAYERS + 1:
            continue
        pair = [f for j in (k, k + 1) for f in faces[j]]
        lo = max(min(float(f[0] @ side) - f[1] for f in faces[j]) for j in (k, k + 1))
        hi = min(max(float(f[0] @ side) + f[1] for f in faces[j]) for j in (k, k + 1))
        # 밀려 있는 블록 하나가 앞면의 자리를 끌고 가지 않게 가운데 값으로 한다 (평균이면 12 mm 틀린 곳에서 줄을 찾는다)
        front = float(np.median([f[0] @ d for f in pair])) + ahead_mm * 1e-3
        s = np.arange(lo + 2e-3, hi - 2e-3, 1e-3) + side_mm * 1e-3
        z = (heights[k] + heights[k + 1]) / 2 + offs * 1e-3
        pts = d * front + s[None, :, None] * side + z[:, None, None] * UP
        cell, got = _seen(depth_m, pts, K, T_cam)
        on = got & (np.abs(cell @ d - front) < 5e-3)
        u, v, ok = _pick(depth_m, pts, K, T_inv)
        # 깊이는 군데군데 비므로 세로 줄마다 절반 넘게 탑 면이고 앞을 가린 것이 없으면 쓴다
        hidden = got & (cell @ d < front - 5e-3)
        columns = (on.mean(axis=0) > 0.4) & (hidden.mean(axis=0) < 0.02) & ok.all(axis=0)
        if int(columns.sum()) < MIN_COLUMNS:
            continue
        light = cv2.remap(gray, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        profile = light[:, columns].mean(axis=1)
        g = np.abs(np.gradient(profile, SEAM_STEP_MM)).reshape(-1, 1).astype(np.float32)
        blur = SEAM_BLUR_MM / SEAM_STEP_MM
        g = cv2.GaussianBlur(g, (0, 0), blur, borderType=cv2.BORDER_REPLICATE).ravel()
        g = g / max(float(np.median(profile)), 1.0)
        total += g
        each.append(float(offs[int(np.argmax(g))]))
    if len(each) < MIN_SEAMS:
        return None, len(each)
    i = int(np.argmax(total))
    a, b = max(0, i - 4), min(len(offs), i + 5)
    w = total[a:b] - total[a:b].min()
    at = float((offs[a:b] * w).sum() / w.sum()) if w.sum() > 0 else float(offs[i])
    if abs(at - float(np.median(each))) > SEAM_AGREE_MM or i in (0, len(offs) - 1):
        return None, len(each)
    return at, len(each)


def tool_offset(depth_m: NDArray[np.float32], K: F, T_cam: F, tip: F) -> tuple[float, float] | None:
    """도구 목의 카메라 쪽 옆면으로, 도구가 팔 셈의 자리에서 벗어난 양 [mm] (도구 x, 도구 y). 못 읽으면 None."""
    T_inv = np.linalg.inv(tip)
    camera = T_inv[:3, :3] @ T_cam[:3, 3] + T_inv[:3, 3]
    toward = 1.0 if camera[1] > 0 else -1.0
    x = np.arange(-12.0, 12.01, 0.5)
    z = np.arange(NECK_FROM_MM, NECK_TO_MM + 0.01, 1.0)
    grid = np.stack(np.meshgrid(x, [toward * NECK_HALF_MM], z, indexing="ij"), axis=-1)[:, 0]
    cell, got = _seen(depth_m, grid * 1e-3 @ tip[:3, :3].T + tip[:3, 3], K, T_cam)
    p = ((cell - tip[:3, 3]) @ tip[:3, :3]) * 1e3
    # 목이면 도구 끝보다 앞이고 셈한 옆면 가까이, 아니면 뒤의 탑 면이다
    on = got & (p[..., 2] < NECK_AHEAD_MM) & (np.abs(p[..., 1] - toward * NECK_HALF_MM) < 8.0)
    if int(on.sum()) < NECK_POINTS:
        return None
    behind = got & (p[..., 2] >= NECK_AHEAD_MM)
    mids: list[float] = []
    for j in range(len(z)):
        rows = np.flatnonzero(on[:, j])
        if len(rows) < 6:
            continue
        lo, hi = x[rows[0]], x[rows[-1]]
        # 위아래로 둘 다 뒤의 탑이 보여야 목의 끝을 본 것이고, 두께가 8 mm쯤이어야 한다
        if not (behind[: rows[0], j].any() and behind[rows[-1] + 1 :, j].any()):
            continue
        if abs((hi - lo) - 2 * NECK_HALF_MM) <= 3.0:
            mids.append(float(lo + hi) / 2)
    if len(mids) < 6:
        return None
    dx = float(np.median(mids))
    core = on & (np.abs(grid[..., 0] - dx) < NECK_HALF_MM - 1.0)
    if int(core.sum()) < NECK_POINTS / 2:
        return None
    dy = float(np.median(p[..., 1][core])) - toward * NECK_HALF_MM
    if max(abs(dx), abs(dy)) > NECK_OFF_MM:
        return None
    return dx, dy
