"""장 하나로 트윈 맞추기 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번과 0006의 1 "보기마다 그 장으로 카메라 고침"):
장면 블록을 다 같이 얼마나 옮기면 잰 깊이와 맞나.

1. 장면 블록을 찍은 때의 카메라 자세로 그려(`horilab_vision.render`) 화소마다 보이는 면을 안다.
2. 잰 깊이가 그린 면에서 match 안이고, 잰 깊이로 셈한 면 방향이 그린 면의 법선과 SAME_FACE 안인 화소만 셀 좌표 점으로
   바꿔, 그 면의 평면까지 거리(점-면)를 잰다. 방향을 보지 않으면 카메라가 10 mm쯤 틀어졌을 때 면 가장자리의 화소가 이웃
   면과 짝지어져 다른 답으로 빠졌다 (12-10 먼 보기 v6, `build/loop-2026-12-11/fix_replay.py`).
3. 블록 전체의 옮김 t(3자유도)를 최소제곱으로 푼다: 면 법선 n마다 n·t = n·p − n·q. 법선이 펼치지 않는 쪽은
   약한 앞 값(PRIOR_POINTS)으로 0에 둔다 (탑 옆면 하나만 보면 그 법선 쪽만 잡힌다). 남은 거리가 가운데 값에서 멀리
   벗어난 점(다른 물건, 깊이 튐)은 빼고 다시 푼다.
4. 옮긴 트윈으로 다시 그려 1 ~ 3을 되풀이한다 (짝이 바뀐다). 출발점 몇 곳(STARTS_MM)에서 해 보고, 짝지은 화소가 가장
   많은 답을 쓴다.

팔 셈 카메라 자세가 e만큼 틀어지면 잰 점은 −e만큼 옮겨 보인다: 트윈을 그만큼 옮기면, 같은 팔 자세 둘레에서 움직이는
손가락에는 그 틀어짐이 같이 들어 맞는다 (12-10 톡 자세에서 카메라와 손가락이 같이 10 mm쯤 비킨 가설). 회전은 풀지 않는다:
1°는 10 cm에서 1.7 mm다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from horilab_vision.render import Block, render
from horilab_vision.render import Camera as RenderCamera
from jenga_msgs import TwinFix

PRIOR_POINTS = 5.0
"""옮김의 약한 앞 값: 쪽마다 옮김 0을 점 다섯어치로 믿는다. 그 쪽을 잡아 주는 점(법선 cos²의 합)이 수백이면 거의 줄지
않고(200이면 2 %), 없으면 0에 둔다. 처음에는 점 수로 나눈 앞 값(20 mm)이라 잡힘 0.06인 쪽이 4 % 줄었다 (12-10 v1)"""
MIN_POINTS = 500
"""맞출 점이 이보다 적으면 맞추지 않는다"""
MAX_POINTS = 20000
"""점이 많으면 고르게 솎는다 (셈 시간)"""
TRIM = 4.0
"""남은 거리가 가운데 값에서 MAD의 이 배 넘게 벗어난 점은 뺀다"""
SAME_FACE = 0.8
"""잰 면 방향과 그린 면 법선의 cos가 이보다 작으면 짝짓지 않는다 (37°)"""
STEP_PX = 4
"""잰 면 방향을 셈할 때 이웃 화소까지 거리"""
JUMP = 0.01
"""이웃 화소와 깊이가 이보다 다르면 면 방향을 셈하지 않는다 (가장자리) [m]"""


def depth_normals(depth: np.ndarray, K: np.ndarray, step: int = STEP_PX) -> np.ndarray:
    """화소마다 잰 면 방향 (카메라 좌표 단위 벡터, 카메라 쪽, (H, W, 3)). 셈할 수 없는 화소는 0 벡터다."""
    h, w = depth.shape
    z = depth.astype(np.float64)
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    P = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    out = np.zeros((h, w, 3))
    c = (slice(step, h - step), slice(step, w - step))
    du = P[step : h - step, 2 * step :] - P[step : h - step, : w - 2 * step]
    dv = P[2 * step :, step : w - step] - P[: h - 2 * step, step : w - step]
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    zs = [
        z[c],
        z[step : h - step, 2 * step :],
        z[step : h - step, : w - 2 * step],
        z[2 * step :, step : w - step],
        z[: h - 2 * step, step : w - step],
    ]
    ok = np.all([v > 0 for v in zs], axis=0) & (norm[..., 0] > 0)
    for v in zs[1:]:
        ok &= np.abs(v - zs[0]) < JUMP
    n = np.where(ok[..., None], n / np.where(norm > 0, norm, 1.0), 0.0)
    n = np.where((n[..., 2:3] > 0), -n, n)  # 카메라 쪽(−z)을 보게
    out[c] = n
    return out


def _plane(block: np.ndarray, half: np.ndarray, axis: int, sign: int) -> tuple[np.ndarray, float]:
    n = block[:3, axis] * sign
    return n, float(n @ (block[:3, 3] + n * half[axis]))


def _solve(n: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.solve(n.T @ n + PRIOR_POINTS * np.eye(3), n.T @ b)


STARTS_MM = (
    (0.0, 0.0, 0.0),
    (10.0, 0.0, 0.0),
    (-10.0, 0.0, 0.0),
    (0.0, 10.0, 0.0),
    (0.0, -10.0, 0.0),
)
"""맞추기 출발점 (셀 옆쪽 ±10 mm): 비스듬히 좁게 보이는 면은 10 mm쯤 틀어지면 0에서 출발해서는 짝을 하나도 못 찾는다
(12-10 먼 보기 v6의 y 쪽). 출발점마다 맞춰 짝지은 화소가 가장 많은 답을 쓴다"""


def twin_fix(
    depth: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    blocks: Sequence[np.ndarray],
    half: np.ndarray,
    match: float,
    iterations: int = 4,
    starts: Sequence[Sequence[float]] = STARTS_MM,
) -> TwinFix | None:
    """깊이 [m] (0은 없음), 렌즈 K, 카메라 자세(카메라 → 셀) T_cam, 장면 블록 자세(4×4, m)로 트윈 옮김. 맞출 점이
    MIN_POINTS보다 적으면 None."""
    half = np.asarray(half, float)
    blocks = [np.asarray(T, float) for T in blocks]
    seen = depth_normals(depth, K) @ T_cam[:3, :3].T  # 잰 면 방향 (셀 좌표)
    best: TwinFix | None = None
    for start in starts:
        fix = _fit(depth, K, T_cam, blocks, half, match, seen, np.asarray(start, float), iterations)
        if fix is not None and (
            best is None
            or fix.points > best.points
            or (fix.points == best.points and fix.rms_mm < best.rms_mm)
        ):
            best = fix
    return best


def _fit(
    depth: np.ndarray,
    K: np.ndarray,
    T_cam: np.ndarray,
    blocks: list[np.ndarray],
    half: np.ndarray,
    match: float,
    seen: np.ndarray,
    shift: np.ndarray,
    iterations: int,
) -> TwinFix | None:
    """출발 옮김 shift [mm]에서 되풀이해 맞춘다."""
    shape = depth.shape[:2]
    used: tuple[np.ndarray, np.ndarray, int] | None = None
    rng = np.random.default_rng(0)
    for _ in range(iterations):
        moved = [_shifted(T, shift) for T in blocks]
        boxes = [Block(T[:3, 3], T[:3, :3]) for T in moved]
        drawn = render(boxes, half, RenderCamera(T_cam, K), shape)
        if drawn.depth is None or not drawn.faces:
            return None
        planes = [
            _plane(blocks[f["block"]], half, f["axis"], f["sign"]) for f in drawn.faces
        ]  # 옮기기 전 면: 옮김 t는 n·t로 푼다
        normals = np.array([p[0] for p in planes])
        offsets = np.array([p[1] for p in planes])
        drawn_n = np.zeros((*shape, 3))
        has = drawn.ids > 0
        drawn_n[has] = normals[drawn.ids[has] - 1]
        same = np.einsum("ijk,ijk->ij", seen, drawn_n) > SAME_FACE
        near = has & (depth > 0) & (np.abs(depth - drawn.depth) < match) & same
        ys, xs = np.nonzero(near)
        support = len(ys)
        if support < MIN_POINTS:
            return None
        if support > MAX_POINTS:
            keep = rng.choice(support, MAX_POINTS, replace=False)
            ys, xs = ys[keep], xs[keep]
        z = depth[ys, xs].astype(np.float64)
        cam = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
        points = cam @ T_cam[:3, :3].T + T_cam[:3, 3]
        face = drawn.ids[ys, xs] - 1
        n = normals[face]
        b = (np.einsum("ij,ij->i", n, points) - offsets[face]) * 1000.0  # [mm]
        shift = _solve(n, b)
        r = b - n @ shift
        mad = float(np.median(np.abs(r - np.median(r)))) + 1e-6
        inlier = np.abs(r - np.median(r)) < TRIM * 1.4826 * mad
        if inlier.sum() >= MIN_POINTS:
            n, b = n[inlier], b[inlier]
            shift = _solve(n, b)
        used = (n, b, support)
    if used is None:
        return None
    n, b, support = used
    rms = float(np.sqrt(np.mean((b - n @ shift) ** 2)))
    spread = n.T @ n / len(b)
    return TwinFix(
        shift_mm=[float(v) for v in shift],
        normals=[[float(v) for v in row] for row in spread],
        rms_mm=rms,
        points=support,
    )


def _shifted(T: np.ndarray, shift_mm: np.ndarray) -> np.ndarray:
    out = T.copy()
    out[:3, 3] = T[:3, 3] + shift_mm / 1000.0
    return out
