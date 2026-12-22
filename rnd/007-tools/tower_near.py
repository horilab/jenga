"""도구로 끝면 앞에 선 채, 그 자리에서 찍은 장으로 도구 끝과 탑이 옆·위로 얼마나 어긋났는지 잰다 (갈래 007, 2026-12-22).

믿는 탑은 멀리서 본 사진으로 맞춘 것이고, 그 자리로 가는 팔도 틀린다. 12-13 실물 장(탑 면에서 85 mm 앞에 선 90여 장)에서
믿는 탑과 화면 속 탑은 옆으로 -y 면에서 -5 ~ +4.5 mm, +x 면에서 -9 ~ -5 mm, 위아래로 -3 ~ +2 mm 달랐다. 도구 끝은 8 mm이고
끝면은 25 × 18 mm라 옆 8.5, 위아래 5 mm를 넘으면 이웃을 민다. 그래서 밀기 직전에 가까이서 직접 잰다 (일하는 원칙 3).

- 탑의 옆: 층마다 미는 쪽을 마주 보는 면이 끝나는 자리 (카메라 쪽 모서리)를 깊이에서 찾는다. 12-13 실물 장에서 탑 윗면(같은
  75 mm, 172 ~ 233 mm 앞)의 두 모서리 사이를 이렇게 재면 75 mm에서 0 ~ 3 mm 넓었다 (모서리 하나에 0.4 mm쯤).
- 탑의 앞뒤: 같은 깊이에서 면이 믿는 자리보다 멀거나 가까운 양. 이만큼 틀리면 블록이 그만큼 덜 나와 그리퍼가 물 틈이 없다.
- 탑의 위: 층 사이 줄을 왼쪽 눈 그림에서 찾는다. 줄마다 옆으로 평균한 밝기가 위아래로 가장 크게 바뀌는 자리다. 12-13 실물
  장에서 같은 자리의 장끼리 0.3 mm 안으로 되풀이됐다.
- 도구: 목(8 × 8 mm)의 카메라 쪽 옆면을 깊이에서 찾아, 팔 셈의 자리에서 벗어난 양을 낸다. 도구가 손가락에 비스듬히 물리거나
  카메라가 조금 돌아가 있어도 탑과 같은 장에서 재므로 빠진다. 실물 도구로 본 적이 없어, 점이 모자라거나 크게 다르면 쓰지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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
EDGE_STEP_MM = 0.5
ON_FACE_MM = 3.0
"""면에서 이만큼 안이면 면 위의 점이다"""
FACE_SHARE = 0.35
"""모서리 안쪽에서 면으로 읽힌 몫의 하한: 이보다 적으면 그 층은 쓰지 않는다"""
NEAR_LAYERS = 3
"""미는 층에서 이만큼 안의 층들로 정한다 (손으로 쌓은 탑은 층마다 1 mm쯤 다르다)"""
MIN_LAYERS = 2
SPREAD_MM = 3.0
"""층마다 잰 옆이나 앞뒤가 가운데 값에서 이보다 벗어나면 (벗어난 양의 가운데 값) 쓰지 않는다: 깊이가 군데군데 빈 곳을 모서리로 본
것이다 (12-13 실물 장: 옆 0.2 ~ 2.4, 앞뒤 0.3 ~ 1.3이고 잘못 읽은 한 장은 3.7 mm)"""

# ---- 마주 본 블록 하나 (깊이) ----
BLOCK_SEEN_MM = 12.0
"""물 블록의 옆면이 길이로 이만큼은 보여야 잰다: 탑의 옆 블록이 카메라를 가려 나온 길이보다 6 ~ 10 mm 덜 보인다"""
BLOCK_OUT_MM, BLOCK_UP_MM, BLOCK_AHEAD_MM = 15.0, 7.0, 15.0
"""믿는 테두리에서 바깥으로 찾는 폭 (끝 쪽, 위아래)과, 옆면을 찾는 앞뒤"""
HIDES_MM, BEYOND_MM, HIDDEN_SHARE = 10.0, 5.0, 0.3
"""면이 끝난 곳의 바로 바깥 BEYOND_MM에서 이 몫 넘게가 옆면보다 HIDES_MM 넘게 앞에 있으면, 끝난 것이 아니라 가려진 것이다"""
TALL_MM = 4.0
"""읽은 두께가 믿는 두께와 이보다 다르면 위아래 테두리를 잘못 본 것이다 (깊이는 앞의 물체를 0 ~ 3 mm 넓게 읽는다)"""

# ---- 층 사이 줄 (그림) ----
SEAM_MM = 8.0
SEAM_STEP_MM = 0.25
SEAM_BLUR_MM = 0.6
MIN_COLUMNS = 12
"""줄 하나에서 읽힌 1 mm 세로 줄 수의 하한"""
MIN_SEAMS = 3
SEAM_AGREE_MM = 1.5
"""줄을 다 모은 자리와 줄마다 찾은 자리의 가운데 값이 이보다 다르면 쓰지 않는다"""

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
    seams: int = 0
    """읽은 층 사이 줄 수"""
    tool_here: bool = False
    """도구를 이 장에서 읽었다. 거짓이면 건네받은 자리에서 잰 값(seat)이거나, 그것도 없다"""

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
) -> Near:
    """depth_m: 깊이 [m] (0은 없음), image: 같은 렌즈의 회색 그림, T_cam: 카메라 → 셀 (팔 셈), blocks: 믿는 블록 자세, d: 미는 쪽
    (단위, 수평), layer: 미는 층, tip: 팔 셈의 도구 끝 자세 (z가 도구 축, x가 세로인 넓은 몸), seat: 건네받은
    자리에서 잰 도구의 벗어남 (`tool_offset`). 여기서 목을 못 읽을 때 쓴다."""
    if image.ndim == 3:
        image = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.uint8)
    edges, ahead = edge_offsets(depth_m, K, T_cam, blocks, half_m, d)
    close = {k: v for k, v in edges.items() if abs(k - layer) <= NEAR_LAYERS}
    side = _middle(list(close.values()))
    forward = _middle([v for k, v in ahead.items() if abs(k - layer) <= NEAR_LAYERS])
    up, seams = seam_offset(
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
    return Near(side, up, tool_side, tool_up, forward, len(close), seams, here is not None)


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


def _where_it_ends(s: F, share: F, core: NDArray[np.bool_]) -> float | None:
    """안(core)에서 바깥으로 가며 (s가 커지며) 면으로 읽힌 몫이 절반 아래로 줄고 다시 오르지 않는 첫 자리. 없으면 None이다."""
    half = float(np.median(share[core])) / 2
    smooth = np.convolve(np.pad(share, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    out = np.flatnonzero(~core & (smooth < half))
    first = next((i for i in out if (smooth[i:] < half).all()), None)
    if first is None:
        return None
    a, b = smooth[first - 1], smooth[first]
    return float(s[first - 1] + (s[first] - s[first - 1]) * (a - half) / max(a - b, 1e-9))


def _seen_past(eye: F, out: F, into: F, at: float) -> float:
    """모서리를 at보다 바깥으로 읽은 양 [mm]: 카메라(eye, 모서리에서 [m])가 모서리보다 바깥(out)에 있으면 옆면도 보이고, 옆면이 앞면에서
    ON_FACE_MM 뒤로 갈 때까지는 앞면으로 읽힌다."""
    beyond = max(float(eye @ out) * 1e3 - at, 0.0)
    return ON_FACE_MM * beyond / max(-float(eye @ into) * 1e3, 1.0)


def edge_offsets(
    depth_m: NDArray[np.float32],
    K: F,
    T_cam: F,
    blocks: Mapping[Slot, F],
    half_m: F,
    d: F,
) -> tuple[dict[int, float], dict[int, float]]:
    """층마다 카메라 쪽 옆 모서리가 믿는 자리에서 벗어난 옆 [mm]와, 그 면이 벗어난 앞뒤 [mm]."""
    side = np.cross(UP, d)
    edges: dict[int, float] = {}
    ahead: dict[int, float] = {}
    rows = np.arange(-5.0, 5.01, 1.0) * 1e-3
    s = np.arange(-EDGE_IN_MM, EDGE_OUT_MM + 0.01, EDGE_STEP_MM)
    core = s <= -EDGE_CORE_MM
    for k, faces in _front(blocks, half_m, d, side).items():
        middle = float(np.mean([f[0] @ side for f in faces]))
        toward = 1.0 if float(T_cam[:3, 3] @ side) > middle else -1.0
        center, wide = faces[-1] if toward > 0 else faces[0]
        corner = center + side * toward * wide
        r0 = 0.0
        share = np.zeros(len(s))
        for _ in range(2):
            # 처음에는 믿는 면에서, 다음에는 깊이로 읽힌 면에서 찍는다 (비스듬히 보므로 면이 앞뒤로 다르면 옆도 다르다)
            pts = corner + d * r0 * 1e-3 + s[:, None, None] * toward * 1e-3 * side
            pts = pts + rows[None, :, None] * UP
            cell, got = _seen(depth_m, pts, K, T_cam)
            r = (cell - corner) @ d * 1e3
            inside = got & core[:, None] & (np.abs(r - r0) < 12.0)
            if int(inside.sum()) < FACE_SHARE * len(rows) * int(core.sum()):
                break
            r0 = float(np.median(r[inside]))
            on = got & (np.abs(r - r0) < ON_FACE_MM)
            share = on.mean(axis=1)
        else:
            if float(np.median(share[core])) < FACE_SHARE:
                continue
            ahead[k] = r0
            at = _where_it_ends(s, share, core)
            if at is None:
                continue
            at -= _seen_past(T_cam[:3, 3] - corner, side * toward, d, at)
            edges[k] = float(at * toward)
    return edges, ahead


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
) -> tuple[float | None, int]:
    """층 사이 줄들이 믿는 높이에서 벗어난 양 [mm]과 읽은 줄 수. 깊이가 탑 면인 곳만 본다 (도구와 그리퍼에 가린 곳을 뺀다)."""
    side = np.cross(UP, d)
    faces = _front(blocks, half_m, d, side)
    heights = {k: float(np.mean([f[0][2] for f in v])) for k, v in faces.items()}
    gray = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.8)
    T_inv = np.linalg.inv(T_cam)
    offs = np.arange(-SEAM_MM, SEAM_MM + 1e-6, SEAM_STEP_MM)
    total = np.zeros(len(offs))
    each: list[float] = []
    for k in sorted(faces):
        if k + 1 not in faces or abs(k + 0.5 - layer) > NEAR_LAYERS + 1:
            continue
        pair = [f for j in (k, k + 1) for f in faces[j]]
        lo = max(min(float(f[0] @ side) - f[1] for f in faces[j]) for j in (k, k + 1))
        hi = min(max(float(f[0] @ side) + f[1] for f in faces[j]) for j in (k, k + 1))
        front = float(np.mean([f[0] @ d for f in pair])) + ahead_mm * 1e-3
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


@dataclass(frozen=True)
class BlockSeen:
    """마주 본 블록 하나가 믿는 자리에서 벗어난 양 [mm]. 못 읽은 것은 None이다."""

    into: F
    """옆면 안쪽을 보는 단위 벡터 (수평)"""
    ahead_mm: float
    """옆면이 into 쪽으로"""
    along_mm: float | None
    """비어 있는 끝이 바깥쪽으로"""
    up_mm: float | None
    tall_mm: float | None
    """읽은 두께: 믿는 두께에서 TALL_MM 넘게 다르면 위(up_mm)를 쓰지 않는다"""
    turn_deg: float
    """위에서 보아 왼쪽으로 돌아 있는 각"""


def _plane(r: F) -> float | None:
    """믿는 면에서 BLOCK_AHEAD_MM 안에 가장 많이 모인 깊이 [mm]. 없으면 None이다."""
    r = np.sort(r[np.abs(r) < BLOCK_AHEAD_MM])
    if len(r) < 30:
        return None
    count = np.searchsorted(r, r + 2.0, side="right") - np.arange(len(r))
    k = int(count.argmax())
    return float(np.median(r[k : k + count[k]]))


def _longest(good: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """참이 이어진 가장 긴 토막 (둘까지는 거짓이 끼어도 잇는다)."""
    at = np.flatnonzero(good)
    out = np.zeros(len(good), bool)
    if len(at):
        part = max(np.split(at, np.flatnonzero(np.diff(at) > 3) + 1), key=len)
        out[part[0] : part[-1] + 1] = True
    return out


def _hidden(s: F, near: NDArray[np.bool_], at: float) -> bool:
    """s(near의 첫 축)의 at에서 면이 끝난 것이 앞의 것(손가락, 든 블록)에 가려서인가: 그 바로 바깥이 더 가까운 것으로 읽힌다."""
    beyond = (s > at) & (s <= at + BEYOND_MM)
    return bool(beyond.any()) and float(near[beyond].mean()) > HIDDEN_SHARE


def block_offset(
    depth_m: NDArray[np.float32],
    K: F,
    T_cam: F,
    T_block: F,
    half_m: F,
    look: F,
    end: F,
    free_mm: float,
) -> BlockSeen | None:
    """옆에서 마주 본 블록의 긴 옆면과 그 테두리로 블록이 믿는 자리(T_block)에서 벗어난 양을 잰다. look: 카메라가 보는 쪽(도구 축), end: 블록의
    비어 있는 끝 쪽 (단위, 길이 방향), free_mm: 그 끝에서 이만큼은 위아래로 다른 블록이 없다 (탑 밖으로 나온 길이). 옆면이 안 보이면 None이다.

    나온 끝의 뒤와 위아래는 비어 있어, 깊이가 그 면인 곳과 먼 곳의 경계가 블록의 테두리다. 손가락은 앞에 있어 면으로 읽히지 않는다."""
    across = np.cross(UP, end)
    into = across * (1.0 if float(across @ look) > 0 else -1.0)
    u = np.arange(-(free_mm - 3.0), BLOCK_OUT_MM + 0.01, EDGE_STEP_MM)
    v = np.arange(
        -half_m[2] * 1e3 - BLOCK_UP_MM, half_m[2] * 1e3 + BLOCK_UP_MM + 0.01, EDGE_STEP_MM
    )
    corner = T_block[:3, 3] + end * half_m[0] - into * half_m[1]
    middle = np.abs(v) <= 4.0
    r0 = 0.0
    inner = np.zeros(len(u), bool)
    on = np.zeros((len(u), len(v)), bool)
    r = np.zeros((len(u), len(v)))
    for _ in range(2):
        pts = (
            corner + into * r0 * 1e-3 + u[:, None, None] * 1e-3 * end + v[None, :, None] * 1e-3 * UP
        )
        cell, got = _seen(depth_m, pts, K, T_cam)
        r = (cell - corner) @ into * 1e3
        plane = _plane(r[:, middle][got[:, middle]])
        if plane is None:
            return None
        r0 = plane
        on = got & (np.abs(r - r0) < ON_FACE_MM)
        inner = _longest(on[:, middle].mean(axis=1) > FACE_SHARE)
        if float(inner.sum()) * EDGE_STEP_MM < BLOCK_SEEN_MM:
            return None
    # 테두리를 찾을 때 바깥쪽 끝은 비워 둔다: 끝이 어디인지는 아직 모른다
    inner[np.flatnonzero(inner)[-int(4.0 / EDGE_STEP_MM) :]] = False
    core = np.ix_(inner, middle)
    hides = got & (r < r0 - HIDES_MM)
    along = _where_it_ends(u, on[:, middle].mean(axis=1), inner)
    if along is not None and _hidden(u, hides[:, middle], along):
        along = None
    if along is not None:
        along -= _seen_past(T_cam[:3, 3] - corner, end, into, along)
    columns = on[inner]
    share = columns.mean(axis=0)
    top = _where_it_ends(v, share, middle)
    bottom = _where_it_ends(-v[::-1], share[::-1], middle[::-1])
    if top is not None and _hidden(v, hides[inner].T, top):
        top = None
    if bottom is not None and _hidden(-v, hides[inner].T, bottom):
        bottom = None
    up = tall = None
    if top is not None and bottom is not None:
        tall = top + bottom
        if abs(tall - 2e3 * half_m[2]) <= TALL_MM:
            up = (top - bottom) / 2
    near = on[core]
    at = np.broadcast_to(u[inner][:, None], near.shape)[near]
    slope = float(np.polyfit(at, r[core][near], 1)[0])
    side = 1.0 if float(into @ across) > 0 else -1.0
    return BlockSeen(into, r0, along, up, tall, float(np.degrees(np.arctan(slope))) * side)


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
