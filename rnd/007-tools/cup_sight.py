"""깊은 통 속에 든 도구의 자세 보기 (갈래 007, 2026-12-28 저녁).

12-28 저녁 실물의 통은 도구가 통째로 들어가는 까만 철망 연필꽂이다 (안쪽 반지름 38 mm, 높이 101 mm). 걸쳐 둔 도구의 머리 윗면을 깊이로 찾는
`tool_stand.find`는 여기서 장마다 다른 답을 냈다: 철망과 도구의 옆면이 섞여 깊이의 평면이 흔들린다. 사진의 윤곽은 또렷하다 (까만 통 속의 흰 도구).
그래서 한 장에서 차례로 읽는다.

1. 책상 평면으로 카메라의 기울기와 높이를 바로잡는다 (`level`).
2. 통의 테두리를 고리로 찾는다 (`find_rim`): 통이 어디 있는지, 얼마나 크고 높은지는 정해 두지 않는다.
3. 도구의 꼴(상자 열여섯)을 테두리 안에 겹쳐 그려, 사진의 윤곽과 깊이의 점에 가장 잘 맞는 자세를 찾는다 (`View.tool`). 여러 데서 시작해 같은
   답으로 모이는지로 믿을 만한지를 본다.

오늘 찍은 먼 장 셋(카메라 자리가 80 mm까지 다르다)이 도구 머리의 자리 4 mm, 기울기 1.5° 안에서 같은 답을 냈다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import tool_stand as st  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_depth as td  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

F = NDArray[np.float64]
Points = NDArray[Any]
MM = 1e-3
UP = np.array([0.0, 0.0, 1.0])

DESK_MM = 25.0
"""책상으로 볼 점의 높이 (팔 셈의 카메라 자리에서): 처진 팔은 카메라를 8 mm, 2°까지 틀리게 셈한다"""
DESK_POINTS = 500
DESK_SHARE, DESK_DEG, DESK_OFF_MM = 0.4, 4.0, 14.0
"""책상으로 받는 한계: 평면에 맞은 몫, 기울기, 카메라 밑에서의 높이. 오늘 장들의 처짐은 1.9°, 8 mm까지였다"""
AREA_MM = st.AREA_MM
RIM_Z_MM = (60.0, 150.0)
RIM_R_MM = (34.0, 53.0)
"""테두리의 높이와 반지름이 있을 범위"""
RIM_SHARE = 0.35
"""고리에 점이 찬 몫이 이보다 작으면 테두리가 아니다 (오늘 장 여덟: 0.43 ~ 0.96)"""
RIM_ALIKE = 0.93
"""고리가 찬 몫이 가장 많이 찬 것의 이만큼이면 같게 찬 것으로 본다"""
RIM_NEAR_MM = 45.0
"""앞에서 본 자리가 있으면 거기서 이 안만 찾는다"""
RIM_FAT_MM = (1.0, 7.0)
"""테두리 살의 반지름이 있을 범위"""
CLOSE_MM = 95.0
"""카메라에서 이보다 가까운 점은 버린다: 실물 깊이는 92 mm보다 가까운 것을 못 읽고 그 둘레에 헛점을 낸다"""
FACE_MM = 1.5
WHITE = 95.0
"""어두운 통 속의 흰 도구: 가장 어두운 쪽의 밝기와 이 값의 가운데를 문턱으로 쓴다"""
BLOB_SHARE = 0.06
MESH_MM = 3.5
"""이보다 가는 밝은 무늬는 도구가 아니다: 철망의 구멍으로 비친 바깥의 흰 물건이다 (12-28 실물: 책이 비쳐 윤곽이 두 배로 커졌다)"""
"""윤곽의 덩어리 가운데 가장 큰 것의 이 몫보다 작은 것은 철망의 반짝임으로 본다"""
FAR_PX = 8.0
CROP_PX = 230
"""맞춰 보는 그림의 큰 변이 이보다 크면 줄여서 본다"""
SAME_MM, SAME_DEG = 4.0, 5.0
"""여러 데서 시작한 답이 이 안이면 같은 답이다"""
DEEP_MM = 10.0
"""보는 쪽으로는 이만큼까지 같은 답으로 친다"""
COST = 5.0
"""맞춘 값이 이보다 크면 못 찾은 것이다 (오늘 맞은 장: 1.7, 1.9, 4.8)"""
CLEAR = 3.0
"""맞춘 값이 이보다 작고 같은 답이 거듭 나오면 더 찾지 않는다"""
WIDE = (7.0, 7.0, 6.0, 0.18, 0.18, 0.18)
"""처음에 흩뿌리는 너비 (mm 셋, 라디안 셋)"""
NEAR_WIDE = (
    (5.0, 5.0, 5.0, 0.12, 0.12, 0.12),
    (5.0, 5.0, 5.0, 0.12, 0.12, 0.12),
    (9.0, 9.0, 8.0, 0.22, 0.22, 0.22),
)
"""앞에서 본 자세에서 시작할 때의 너비: 그대로인 것부터, 놓은 뒤 기댄 것까지"""
APART_MM, APART = 1.5, 0.35
"""여러 장을 같이 맞출 때 장마다 테두리의 가운데가 틀릴 수 있는 양과, 그 양의 제곱마다 더하는 값"""
HAND_PX = 452
"""J6가 0° 둘레일 때 모은 손가락이 장의 왼쪽에서 가리는 데까지 (오늘 장에서 손가락 끝의 오른쪽 가장자리가 441 px)"""

_PARTS = st.parts()
_AT = np.array([c for c, _ in _PARTS])
_HALF = np.array([h for _, h in _PARTS])
_CORNERS = np.array(
    [
        [c + h * np.array([a, b, e]) for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]
        for c, h in _PARTS
    ]
)
"""도구를 이루는 상자마다 모서리 여덟 [mm, 도구 좌표]"""
_ENDS = np.array(
    [[x, y, z] for x in (-36.5, 36.5) for y in (-4.0, 4.0) for z in (21.0, 47.0, 74.0)]
    + [[x, y, st.LENGTH_MM] for x in (-4.0, 4.0) for y in (-4.0, 4.0)]
)
"""통의 벽과 바닥에 먼저 닿는 데: 틀의 모서리들과 가는 끝"""
TIP_HIGH_MM = 30.0
"""통 속에 든 도구의 가는 끝은 책상에서 이보다 높지 않다"""
THROUGH = 0.12
"""벽이나 바닥을 뚫고 나간 1 mm마다 더하는 값: 도구는 통 속에 있다"""


class Unseen(Exception):
    """이 장에서는 통이나 도구를 못 읽었다."""


@dataclass(frozen=True)
class Rim:
    """통의 테두리: 도넛 [mm, 책상으로 바로잡은 좌표]."""

    x: float
    y: float
    z: float
    """살 가운데의 높이"""
    r: float
    """살 가운데의 반지름"""
    fat: float
    """살의 반지름"""
    share: float
    """고리에 점이 찬 몫"""

    @property
    def at(self) -> F:
        return np.array([self.x, self.y, self.z])

    @property
    def inner(self) -> float:
        return self.r - self.fat

    @property
    def top(self) -> float:
        return self.z + self.fat

    def told(self) -> list[float]:
        return [round(v, 2) for v in (self.x, self.y, self.z, self.r, self.fat, self.share)]


@dataclass(frozen=True)
class Inside(st.Seen):
    """통 속에서 본 도구. T는 팔 셈의 좌표 그대로다: 손은 그 자리에서 본 것에 견준 만큼만 움직인다."""

    L: F | None = None
    """팔 셈의 좌표 → 책상으로 바로잡은 좌표 (4×4 [m])"""
    rim: Rim | None = None
    cost: float = 0.0
    agree: int = 0
    """같은 답으로 모인 시작점의 수"""

    @property
    def sure(self) -> bool:
        return self.cost < COST and self.agree >= 2

    @property
    def open(self) -> bool:
        return self.sure

    @property
    def flat(self) -> F:
        """책상으로 바로잡은 좌표의 도구 자세."""
        assert self.L is not None
        return self.L @ self.T

    def told(self) -> dict[str, Any]:
        T = self.flat
        assert self.rim is not None
        x, y, z = (T[:3, 3] / MM).tolist()
        tip = T[:3, 3] / MM + T[:3, 2] * st.LENGTH_MM
        return {
            "head_mm": [round(v, 1) for v in (self.T[:3, 3] / MM).tolist()],
            "in_cup_mm": [round(x - self.rim.x, 1), round(y - self.rim.y, 1), round(z, 1)],
            "tip_in_cup_mm": [
                round(float(tip[0]) - self.rim.x, 1),
                round(float(tip[1]) - self.rim.y, 1),
                round(float(tip[2]), 1),
            ],
            "tilt_deg": round(math.degrees(math.acos(min(1.0, max(-1.0, -T[2, 2])))), 1),
            "yaw_deg": round(math.degrees(math.atan2(T[1, 0], T[0, 0])) % 180.0, 1),
            "roll_deg": round(math.degrees(math.asin(min(1.0, max(-1.0, T[2, 0])))), 1),
            "rim": self.rim.told(),
            "cost": round(self.cost, 2),
            "agree": self.agree,
        }


def pose_of(v: F) -> F:
    """맞추는 여섯 수 (머리 윗면 가운데 [mm], 회전 벡터) → 자세 4×4 [m]."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(v[3:]).as_matrix()
    T[:3, 3] = v[:3] * MM
    return T


def six(T: F) -> F:
    return np.r_[T[:3, 3] / MM, Rotation.from_matrix(T[:3, :3]).as_rotvec()]


def level(points: Points, eye: F) -> tuple[F, float]:
    """책상 평면을 읽어, 팔 셈의 좌표를 책상이 높이 0으로 수평인 좌표로 옮기는 4×4 [m]와, 평면에 맞은 몫. 카메라의 x, y는 그대로 둔다. 책상이
    안 보이면 그대로(맞은 몫 0)다."""
    q = points[np.abs(points[:, 2]) < DESK_MM]
    if len(q) < DESK_POINTS:
        return np.eye(4), 0.0
    rng = np.random.default_rng(0)
    q = q[rng.choice(len(q), min(len(q), 20000), replace=False)]
    A = np.c_[q[:, :2], np.ones(len(q))]
    c = np.array([0.0, 0.0, float(np.median(q[:, 2]))])
    for k in range(12):
        off = (q[:, 2] - A @ c) / max(1.0, 8.0 * 0.6**k)
        w = 1.0 / (1.0 + off**2)
        c = np.linalg.lstsq(A * w[:, None], q[:, 2] * w, rcond=None)[0]
    share = float((np.abs(q[:, 2] - A @ c) < 2.0).mean())
    n = np.array([-c[0], -c[1], 1.0])
    n /= np.linalg.norm(n)
    under = float(c[0] * eye[0] + c[1] * eye[1] + c[2])
    lean = math.degrees(math.acos(min(1.0, float(n[2]))))
    if share < DESK_SHARE or lean > DESK_DEG or abs(under) > DESK_OFF_MM:
        return np.eye(4), 0.0  # 책상이 아닌 것을 맞췄다: 팔 셈을 그대로 쓴다
    v = np.cross(n, UP)
    turn = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + turn + turn @ turn / (1.0 + n[2])
    high = (eye[2] - (c[0] * eye[0] + c[1] * eye[1] + c[2])) * n[2]
    L = np.eye(4)
    L[:3, :3] = R
    L[:3, 3] = (np.array([eye[0], eye[1], high]) - R @ eye) * MM
    return L, share


def _moved(points: Points, T: F) -> F:
    return points @ T[:3, :3].T + T[:3, 3] / MM


def find_rim(
    points: Points, near: tuple[float, float] | None = None, like: Rim | None = None
) -> Rim | None:
    """통의 테두리를 찾는다: 높이마다 점을 책상 위에 눌러 그려 고리가 가장 많이 찬 데를 고르고, 거기서 도넛을 맞춘다.
    like: 가리지 않고 본 같은 통의 테두리. 손과 도구가 고리의 한쪽을 가린 장에서는 크기를 이것으로 묶어야 가운데가 맞는다."""
    step = 2.0
    (x0, x1), (y0, y1) = AREA_MM
    if near is not None:
        x0, x1 = near[0] - RIM_NEAR_MM - 60.0, near[0] + RIM_NEAR_MM + 60.0
        y0, y1 = near[1] - RIM_NEAR_MM - 60.0, near[1] + RIM_NEAR_MM + 60.0
    w, h = int((x1 - x0) / step), int((y1 - y0) / step)
    rings = []
    for r in np.arange(RIM_R_MM[0], RIM_R_MM[1], 2.0):
        n = int(r / step) + 2
        k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
        a = np.linspace(0.0, 2 * np.pi, 361)[:-1]
        k[
            np.rint(n + r / step * np.sin(a)).astype(int),
            np.rint(n + r / step * np.cos(a)).astype(int),
        ] = 1.0
        rings.append((float(r), k / k.sum()))
    found: list[tuple[float, float, float, float, float]] = []
    keep = points[
        (points[:, 0] > x0) & (points[:, 0] < x1) & (points[:, 1] > y0) & (points[:, 1] < y1)
    ]
    for z in np.arange(*RIM_Z_MM, 2.0):
        q = keep[np.abs(keep[:, 2] - z) < 2.0]
        if len(q) < 60:
            continue
        i = np.clip(((q[:, 0] - x0) / step).astype(int), 0, w - 1)
        j = np.clip(((q[:, 1] - y0) / step).astype(int), 0, h - 1)
        g = np.zeros((h, w), np.float32)
        g[j, i] = 1.0
        g = cv2.dilate(g, np.ones((3, 3), np.uint8))
        for r, k in rings:
            s = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_CONSTANT)
            m = float(s.max())
            jj, ii = np.unravel_index(int(s.argmax()), s.shape)
            found.append((m, x0 + (int(ii) + 0.5) * step, y0 + (int(jj) + 0.5) * step, r, float(z)))
    most = max((f[0] for f in found), default=0.0)
    if most < RIM_SHARE:
        return None
    # 벽이 막힌 통은 테두리 밑에서도 고리가 찬다: 거의 같게 찬 것들 가운데 맨 위의 것이 테두리다
    high = max(f[4] for f in found if f[0] >= RIM_ALIKE * most)
    share, x, y, r, z = max(f for f in found if f[4] == high)
    far = np.linalg.norm(points[:, :2] - [x, y], axis=1)
    g = points[(np.abs(far - r) < 9.0) & (np.abs(points[:, 2] - z) < 8.0)]
    if len(g) > 4000:
        g = g[np.random.default_rng(0).choice(len(g), 4000, replace=False)]

    def off(v: F) -> F:
        return np.hypot(np.linalg.norm(g[:, :2] - v[:2], axis=1) - v[2], g[:, 2] - v[4]) - v[3]

    # 위에서 본 점은 살의 윗면이고, 가장 많이 모인 높이가 맨 위다: 살 가운데는 그보다 낮다. 이것을 묶지 않으면 두꺼운 도넛의 밑면으로 맞춰
    # 10 mm 높게 읽는다 (12-28 실물: 점은 102 mm에 모였는데 가운데를 109로 냈다)
    n, edge = np.histogram(g[:, 2], bins=np.arange(z - 8.0, z + 9.0, 1.0))
    peak = float(edge[int(np.convolve(n, np.ones(3), "same").argmax())]) + 0.5
    lo = [x - 8, y - 8, r - 6, RIM_FAT_MM[0], peak - RIM_FAT_MM[1] - 2.0]
    hi = [x + 8, y + 8, r + 6, RIM_FAT_MM[1], peak]
    if like is not None:
        lo[2:4], hi[2:4] = [like.r - 0.5, like.fat - 0.5], [like.r + 0.5, like.fat + 0.5]
        r = like.r
    fat = 3.0 if like is None else like.fat
    v = least_squares(
        off, [x, y, r, fat, peak - fat], bounds=(lo, hi), loss="cauchy", f_scale=0.6
    ).x
    return Rim(float(v[0]), float(v[1]), float(v[4]), float(v[2]), float(v[3]), share)


def _skin(v: F, p: Points) -> F:
    """점들이 자세 v인 도구의 겉에서 떨어진 양 [mm]."""
    q = (p - v[:3]) @ Rotation.from_rotvec(v[3:]).as_matrix()
    d = np.abs(q[:, None, :] - _AT[None]) - _HALF[None]
    return (np.linalg.norm(np.maximum(d, 0.0), axis=2) + np.minimum(d.max(axis=2), 0.0)).min(axis=1)


def _slide(v: F, p: Points, times: int) -> F:
    return least_squares(
        _skin,
        v,
        args=(p,),
        loss="cauchy",
        f_scale=1.0,
        max_nfev=times,
        x_scale=[1, 1, 1, 0.03, 0.03, 0.03],
    ).x


def read_rim(
    depth: NDArray[np.float32],
    K: F,
    T_cam: F,
    near: tuple[float, float] | None = None,
    like: Rim | None = None,
) -> tuple[F, float, F, Rim | None]:
    """깊이 장 하나에서 책상과 통의 테두리만 읽는다: (팔 셈 → 바로잡은 좌표, 책상에 맞은 몫, 바로잡은 점들 [mm], 테두리)."""
    raw = td.cell_points(depth, K, T_cam)
    L, desk = level(raw, T_cam[:3, 3] / MM)
    p = _moved(raw, L)
    return L, desk, p, find_rim(p, near, like)


class View:
    """장 하나: 책상으로 바로잡고 통의 테두리를 찾아 둔 것. 못 찾으면 `Unseen`이다."""

    def __init__(
        self,
        image: NDArray[np.uint8],
        depth: NDArray[np.float32],
        K: F,
        T_cam: F,
        near: tuple[float, float] | None = None,
        hide_px: int = 0,
        like: Rim | None = None,
    ) -> None:
        """image: 깊이와 같은 눈(왼쪽)의 장. near: 통이 있던 자리 [mm]. hide_px: 장의 왼쪽에서 손가락이 가리는 데까지. like: 앞에서 본 이
        통의 테두리."""
        self.gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.K, self.T_cam = K, T_cam
        if hide_px:
            depth = depth.copy()
            depth[:, :hide_px] = 0.0
        self.L, self.desk, p, rim = read_rim(depth, K, T_cam, near, like)
        cam = self.L @ T_cam
        self.eye = cam[:3, 3] / MM
        if rim is None:
            raise Unseen("통의 테두리가 안 보인다")
        self.rim = rim
        back = np.linalg.inv(cam)
        self.Rc, self.tc = back[:3, :3], back[:3, 3] / MM
        r = np.linalg.norm(p[:, :2] - rim.at[:2], axis=1)
        far = np.linalg.norm(p - self.eye, axis=1) > CLOSE_MM
        within = (r < rim.inner - 3.5) & (p[:, 2] > 15.0)
        above = (r < rim.r + 20.0) & (p[:, 2] > rim.top + 2.0)
        self.points = p[far & (within | above) & (p[:, 2] < rim.top + 72.0)]
        self._outline(hide_px)

    def px(self, q: Points) -> F:
        """바로잡은 좌표의 점들 [mm] → 장의 화소."""
        c = q @ self.Rc.T + self.tc
        z = np.maximum(c[:, 2], 1.0)
        return np.c_[
            self.K[0, 0] * c[:, 0] / z + self.K[0, 2], self.K[1, 1] * c[:, 1] / z + self.K[1, 2]
        ]

    def ring(self, r: float, z: float, count: int = 120) -> F:
        a = np.linspace(0.0, 2 * np.pi, count + 1)[:-1]
        return self.px(
            np.c_[self.rim.x + r * np.cos(a), self.rim.y + r * np.sin(a), np.full(count, z)]
        )

    def _outline(self, hide_px: int) -> None:
        """테두리 안쪽에서 흰 도구의 윤곽을 딴다."""
        out = self.ring(self.rim.r + 4.0, self.rim.z)
        h, w = self.gray.shape
        x0, y0 = np.maximum(out.min(axis=0) - 20, 0).astype(int)
        x1, y1 = np.minimum(out.max(axis=0) + 20, (w, h)).astype(int)
        if x1 - x0 < 40 or y1 - y0 < 40:
            raise Unseen("통이 장 밖에 있다")
        self.scale = min(1.0, CROP_PX / max(x1 - x0, y1 - y0))
        self.corner = np.array([x0, y0], float)
        away = float(np.linalg.norm(self.eye - self.rim.at))
        hole_px = max(3, round(MESH_MM * float(self.K[0, 0]) / away)) | 1
        crop = cv2.morphologyEx(
            self.gray[y0:y1, x0:x1],
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hole_px, hole_px)),
        )
        if self.scale < 1.0:
            crop = cv2.resize(
                crop, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
            )
        self.crop = crop
        inside = np.zeros(crop.shape, np.uint8)
        hole = (self.ring(self.rim.inner - 0.5, self.rim.z) - self.corner) * self.scale
        cv2.fillPoly(inside, [hole.round().astype(np.int32)], 1)
        hidden = int((hide_px - x0) * self.scale)
        if hidden > 0:
            inside[:, :hidden] = 0
        if int(inside.sum()) < 400:
            raise Unseen("통의 안이 보이지 않는다")
        soft = cv2.medianBlur(crop, 5)
        dark = float(np.percentile(soft[inside > 0], 25))
        self.edge = 0.5 * (dark + max(WHITE, dark + 45.0))
        white = ((soft > self.edge) & (inside > 0)).astype(np.uint8)
        size = 7 if self.scale > 0.75 else 5
        white = cv2.morphologyEx(
            white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        )
        n, label, stats, _ = cv2.connectedComponentsWithStats(white)
        areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.zeros(0)
        big = [k + 1 for k, a in enumerate(areas) if a >= max(60, BLOB_SHARE * areas.max())]
        self.white = np.isin(label, big).astype(np.uint8)
        self.care = inside > 0
        self.count = max(1, int(self.white.sum()))
        self.away = np.minimum(cv2.distanceTransform(1 - self.white, cv2.DIST_L2, 3), FAR_PX)

    def shape(self, v: F) -> NDArray[np.uint8]:
        """자세 v인 도구가 장에서 덮는 곳."""
        q = _CORNERS.reshape(-1, 3) @ Rotation.from_rotvec(v[3:]).as_matrix().T + v[:3]
        u = ((self.px(q) - self.corner) * self.scale).reshape(-1, 8, 2)
        out = np.zeros(self.crop.shape, np.uint8)
        for b in np.clip(u, -4000, 4000).astype(np.float32):
            cv2.fillConvexPoly(out, cv2.convexHull(b).round().astype(np.int32), 1)
        return out

    def cost(self, v: F, p: Points) -> float:
        """자세 v가 사진의 윤곽과 깊이의 점에서 벗어난 정도: 윤곽 밖으로 나간 넓이와 못 덮은 넓이, 점이 겉에서 떨어진 양."""
        m = self.shape(v)
        gap = np.minimum(cv2.distanceTransform(1 - m, cv2.DIST_L2, 3), FAR_PX)
        over = (m > 0) & (self.white == 0) & self.care
        under = (self.white > 0) & (m == 0) & self.care
        off = (self.away[over].sum() + over.sum() + gap[under].sum() + under.sum()) / self.count
        deep = float(np.minimum(np.abs(_skin(v, p)), 4.0).mean()) if len(p) else 4.0
        return 3.0 * float(off) + 0.6 * deep + THROUGH * self.through(v)

    def through(self, v: F) -> float:
        """자세 v가 통 속에 든 도구일 수 없는 정도 [mm]: 벽과 바닥을 뚫고 나간 양의 합(테두리보다 높은 데는 치지 않는다), 가는 끝이 뜬 양,
        축이 테두리의 구멍 밖으로 나간 양."""
        q = _ENDS @ Rotation.from_rotvec(v[3:]).as_matrix().T + v[:3]
        low = q[:, 2] < self.rim.z - self.rim.fat
        out = np.linalg.norm(q[:, :2] - self.rim.at[:2], axis=1) - self.rim.r
        walls = float(np.maximum(out[low], 0.0).sum() + np.maximum(1.0 - q[:, 2], 0.0).sum())
        # 통째로 든 도구다: 가는 끝은 바닥 가까이에 있고, 축은 테두리의 구멍을 지난다
        tip, top = q[-4:].mean(axis=0), v[:3]
        rise = (self.rim.z - tip[2]) / max(1.0, float(top[2] - tip[2]))
        cross = tip[:2] + (top[:2] - tip[:2]) * rise - self.rim.at[:2]
        beside = max(0.0, float(np.linalg.norm(cross)) - self.rim.inner)
        return walls + max(0.0, float(tip[2]) - TIP_HIGH_MM) + 2.0 * beside

    def starts(self, rng: np.random.Generator, count: int = 5) -> list[F]:
        """깊이의 점만으로 맞춰 본 시작 자세들: 넓은 쪽과 기울기를 고루 놓고 미끄러뜨려 잘 맞은 것부터."""
        p, rim = self.points, self.rim
        if len(p) < 150:
            raise Unseen(f"통 속의 깊이가 거의 안 읽혔다 ({len(p)}점)")
        high = p[p[:, 2] > rim.top + 2.0]
        if len(high) < 60:
            high = p[p[:, 2] > np.percentile(p[:, 2], 90)]
        head = np.r_[np.median(high[:, :2], axis=0), np.percentile(high[:, 2], 95)]
        toward = rim.at[:2] - head[:2]
        a0 = math.atan2(toward[1], toward[0])
        few = p[rng.choice(len(p), min(180, len(p)), replace=False)]
        many = p[rng.choice(len(p), min(900, len(p)), replace=False)]
        tried = []
        for yaw in range(0, 180, 20):
            for tilt, turn in ((3, 0.0), (15, 0.0), (25, 0.0), (35, 0.0), (25, 0.7), (25, -0.7)):
                t, a, y = math.radians(tilt), a0 + turn, math.radians(yaw)
                z = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
                x = np.array([math.cos(y), math.sin(y), 0.0])
                x -= z * float(x @ z)
                x /= np.linalg.norm(x)
                R = np.c_[x, np.cross(z, x), z]
                v = _slide(np.r_[head, Rotation.from_matrix(R).as_rotvec()], few, 7)
                tried.append((float(np.minimum(np.abs(_skin(v, few)), 4.0).mean()), v))
        tried.sort(key=lambda e: e[0])
        good = []
        for _, v in tried[:count]:
            v = _slide(v, many, 20)
            good.append((-float((np.abs(_skin(v, many)) < FACE_MM).mean()), v))
        good.sort(key=lambda e: e[0])
        return [v for _, v in good]

    def together(self, p: Points, also: Sequence[View]) -> Callable[[F], float]:
        """여러 장에 같이 맞는 정도. 도구는 통에 견주어 그대로 있다: 다른 장에서는 그 장의 테두리에 맞춰 옮긴 자세로 잰다. 앞의 여섯 수가
        이 장의 자세이고, 뒤로는 다른 장마다 테두리의 가운데가 틀린 양 셋씩이다."""
        rng = np.random.default_rng(1)
        rest = []
        for w in also:
            q = w.points
            q = q[rng.choice(len(q), min(150, len(q)), replace=False)] if len(q) else q
            rest.append((w, w.rim.at - self.rim.at, q))

        def cost(x: F) -> float:
            total = self.cost(x[:6], p)
            for k, (w, way, q) in enumerate(rest):
                d = x[6 + 3 * k : 9 + 3 * k]
                u = np.r_[x[:3] + way + d, x[3:6]]
                total += w.cost(u, q) + APART * float(d @ d) / APART_MM**2
            return total / (1 + len(rest))

        return cost

    def settle(
        self,
        v: F,
        p: Points,
        rng: np.random.Generator,
        wide: Sequence[float],
        times: int = 26,
        also: Sequence[View] = (),
    ) -> tuple[float, F]:
        """자세 v 둘레에 흩뿌려 잘 맞는 것들 쪽으로 좁혀 간다."""
        more = 3 * len(also)
        cost = self.together(p, also)
        mu, sd = np.r_[np.array(v, float)[:6], np.zeros(more)], np.r_[wide, np.full(more, APART_MM)]
        least = np.r_[0.05, 0.05, 0.05, 0.001, 0.001, 0.001, np.full(more, 0.05)]
        best = (cost(mu), mu)
        for _ in range(times):
            X = mu + rng.normal(size=(64, len(mu))) * sd
            X[0] = best[1]
            c = np.array([cost(x) for x in X])
            o = np.argsort(c)[:10]
            if c[o[0]] < best[0]:
                best = (float(c[o[0]]), X[o[0]])
            mu = X[o].mean(axis=0)
            sd = np.maximum(X[o].std(axis=0) * 1.15, least)
        return best[0], best[1][:6]

    def seen(self, v: F, cost: float, agree: int) -> Inside:
        return Inside(
            T=np.linalg.inv(self.L) @ pose_of(v),
            top=len(self.points),
            size_mm=(0.0, 0.0),
            fill=0.0,
            ledges=(0, 0),
            rms_mm=0.0,
            L=self.L,
            rim=self.rim,
            cost=cost,
            agree=agree,
        )

    def moved(self, before: Inside) -> F:
        """앞 장에서 본 도구가 통에 견주어 그대로일 때 이 장에서의 자세 (여섯 수): 통의 테두리가 옮겨 보이는 만큼 옮긴다."""
        assert before.rim is not None
        T = before.flat.copy()
        T[:3, 3] += (self.rim.at - before.rim.at) * MM
        return six(T)

    def tool(
        self, before: Inside | None = None, seed: int = 0, also: Sequence[View] = ()
    ) -> Inside:
        """통 속의 도구. before를 주면 앞에서 본 자세에서도 시작한다. also: 같은 도구를 다른 자리에서 본 장들. 바로 위의 장은 자리를 잘
        말해 주지만 도구를 축 쪽으로 보아 기울기를 덜 말해 주고, 비스듬히 본 장은 그 반대다: 같이 맞춘다."""
        rng = np.random.default_rng(seed)
        p = self.points
        few = p[rng.choice(len(p), min(150, len(p)), replace=False)] if len(p) else p
        found: list[tuple[float, F]] = []

        def agreed() -> int:
            cost, v = min(found, key=lambda b: b[0])
            return sum(self.alike(v, u) for c, u in found if c < cost + 1.0) if cost < CLEAR else 0

        if before is not None:
            v = self.moved(before)
            for wide in NEAR_WIDE:
                found.append(self.settle(v, few, rng, wide, also=also))
                if agreed() >= 2:
                    break
        if not found or agreed() < 2:
            for v in self.starts(rng):
                found.append(self.settle(v, few, rng, WIDE, also=also))
                if agreed() >= 3:
                    break
        cost, v = min(found, key=lambda b: b[0])
        return self.seen(v, cost, sum(self.alike(v, u) for c, u in found if c < cost + 1.0))

    def alike(self, v: F, u: F) -> bool:
        """두 답이 같은 답인가. 한 장으로는 보는 쪽(멀고 가까움)이 옆보다 덜 정해지므로 그쪽은 더 너그럽게 본다."""
        ray = v[:3] - self.eye
        ray /= np.linalg.norm(ray)
        d = u[:3] - v[:3]
        deep = float(d @ ray)
        side = float(np.linalg.norm(d - ray * deep))
        return (
            side <= SAME_MM
            and abs(deep) <= DEEP_MM
            and st.apart(pose_of(v), pose_of(u))[1] <= SAME_DEG
        )


def draw(
    view: View | None,
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    seen: Inside | None,
    aim: F | None = None,
    tcp: F | None = None,
) -> Any:
    """찍은 장에 맞춘 도구(머리는 초록, 나머지는 주황)와 테두리(하늘색), 손가락이 들어갈 자리(빨간 동그라미)와 지금 손가락 끝(파란 십자)을
    그린다. 윤곽으로 읽은 곳은 자주색 줄이다."""
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    out = cv2.convertScaleAbs(out, alpha=1.3)
    back = np.linalg.inv(T_cam)

    def px(points_m: Points) -> F:
        c = points_m @ back[:3, :3].T + back[:3, 3]
        z = np.maximum(c[:, 2], 1e-3)
        return np.c_[K[0, 0] * c[:, 0] / z + K[0, 2], K[1, 1] * c[:, 1] / z + K[1, 2]]

    if view is not None:
        edges, _ = cv2.findContours(view.white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for e in edges:
            at = e.reshape(-1, 2) / view.scale + view.corner
            cv2.polylines(out, [at.round().astype(np.int32)], True, (255, 0, 255), 1, cv2.LINE_AA)
    if seen is not None and seen.rim is not None and seen.L is not None:
        a = np.linspace(0.0, 2 * np.pi, 121)
        for r in (seen.rim.inner, seen.rim.r + seen.rim.fat):
            ring = np.c_[
                seen.rim.x + r * np.cos(a), seen.rim.y + r * np.sin(a), np.full(len(a), seen.rim.z)
            ]
            raw = _moved(ring, np.linalg.inv(seen.L)) * MM
            cv2.polylines(
                out, [px(raw).round().astype(np.int32)], True, (255, 220, 0), 1, cv2.LINE_AA
            )
        for k, corners in enumerate(_CORNERS):
            u = px(corners * MM @ seen.T[:3, :3].T + seen.T[:3, 3]).round().astype(int)
            color = (0, 230, 0) if k < 5 else (0, 165, 255)
            for i in range(8):
                for j in range(i + 1, 8):
                    if bin(i ^ j).count("1") == 1:
                        a0, b0 = np.clip(u[i], -4000, 4000), np.clip(u[j], -4000, 4000)
                        cv2.line(out, a0.tolist(), b0.tolist(), color, 1, cv2.LINE_AA)
    tips = np.array([[0.0, 0.0, st.TIP_PAST_MM * MM]])
    if aim is not None:
        g = px(tips @ aim[:3, :3].T + aim[:3, 3])[0].round().astype(int)
        cv2.circle(out, np.clip(g, -4000, 4000).tolist(), 8, (0, 0, 255), 2, cv2.LINE_AA)
    if tcp is not None:
        g = px(tips @ tcp[:3, :3].T + tcp[:3, 3])[0].round().astype(int)
        cv2.drawMarker(
            out,
            np.clip(g, -4000, 4000).tolist(),
            (255, 120, 0),
            cv2.MARKER_CROSS,
            22,
            2,
            cv2.LINE_AA,
        )
    return out
