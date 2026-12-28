"""통 위에 걸쳐 둔 도구를 스스로 집고 도로 두기 (갈래 007, 2026-12-28).

도구를 쓸 때마다 사람이 끼우고, 잡고, 빼 주어야 했다 (판 프로그램의 잠금 셋). 도구를 연필꽂이 같은 통의 테두리에 걸쳐 두면, 로봇이 깊이 장으로
머리를 찾아 손가락을 홈에 넣어 물고, 쓰고 나서 집은 자리에 도로 둔다. 통의 자리와 도구가 걸린 꼴은 정해 두지 않는다: 그때그때 본 것을 따라간다.

- `find`: 깊이 점들에서 머리 윗면(30 × 25 mm 평면)과 그 양옆으로 나온 턱(윗면에서 21 ~ 25 mm 아래, 끝에서 끝까지 73 mm)을 찾아 도구의 자세를
  낸다. 윗면이 자리와 기울기를, 턱이 넓은 쪽을 정한다.
- `Stand`: 팔을 움직인다. 멀리서 찾고 → 도구 축 위에 서서 다시 재기를 두 번이 맞을 때까지 하고 → 축을 따라 홈에 넣어 벌려 물고 → 축을 따라
  뽑는다. 둘 때는 집은 자세로 되돌아가 손가락을 모은다. 어디서든 안 되면 손을 빼고 거짓을 낸다: 부른 쪽이 사람 손으로 받는다.
- `Rack`: 리허설의 통과 걸친 도구 (참값). 손가락이 홈에 들었는지, 놓은 도구가 걸려 있는지를 꼴로만 따진다 (물리는 흉내 내지 않는다).

실물에서 해 본 적이 없다 (12-28): 통 위의 도구를 찍은 실물 장이 한 장도 없어, 첫 판의 장이 처음 데이터다. 본 것과 한 것은 `stand.jsonl`에,
장마다 찾은 것을 그린 그림은 `stand/`에 남긴다.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import overlay  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_depth as td  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray

from horilab_msgs import Pose
from horilab_robot import (
    Blocked,
    Box,
    Chain,
    Checked,
    Go,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    Named,
    PathTo,
    Refused,
    SceneSet,
    Stopped,
)
from horilab_robot.bus import to_bus_pose
from horilab_runtime import Interrupted
from horilab_vision.depth import median_depth

F = NDArray[np.float64]
Points = NDArray[Any]
"""셈한 값의 줄 (numpy의 @는 타입 검사에서 실수 배열로 좁혀지지 않는다)"""
UP = np.array([0.0, 0.0, 1.0])
MM = 1e-3

# ---- 도구의 꼴 (horibot parts/jenga_tools.py). 좌표 [mm]: 머리 윗면 가운데가 원점, z가 도구 축(머리 → 끝), x가 넓은 쪽 ----
HEAD_MM = (30.0, 25.0, 22.0)
SLOT_MM = (18.0, 14.0, 12.0)
"""손가락이 드는 홈: 길이(x), 폭(y), 깊이. 양 끝은 반지름 7 mm로 둥글다"""
LEDGE_MM = (21.0, 25.0)
"""머리 양옆으로 나온 턱의 윗면이 머리 윗면보다 낮은 양: 높은 턱과 낮은 턱"""
BODY_MM = (73.0, 8.0)
"""힘 재는 틀의 폭(x)과 두께(y)"""
FOOT_MM = 74.0
"""머리 윗면에서 틀의 발 밑까지: 통 테두리에 앉는 면이다"""
LENGTH_MM = 119.0
TCP_IN_MM = 4.5
"""문 손의 끝점이 머리 윗면보다 들어간 깊이 (`push_tower.TCP_BELOW_TOP_MM`): 손가락 어깨가 윗면에 닿는다"""
TIP_PAST_MM = 5.0
"""손가락 끝이 끝점보다 더 나간 길이 (어깨에서 끝까지 9.5 mm)"""

# ---- 찾기 ----
AREA_MM = ((-75.0, 330.0), (-330.0, 40.0))
"""도구를 찾는 책상 위의 네모 (x, y 범위): 사람이 볼 때 책상의 왼쪽 절반이다 (책상은 55 × 34 cm이고 밑동 축이 뒤 가장자리에서 6 cm).
오른쪽에는 탑이 있다"""
BASE_MM = 110.0
"""밑동 축에서 이 안의 점은 보지 않는다: 팔의 몸통과 선반이다"""
LOW_MM, HIGH_MM = 96.0, 270.0
"""머리와 턱이 있을 높이. 이보다 낮은 것(통의 테두리, 책상의 블록)은 보지 않는다"""
RANGE_MM = 125.0
"""카메라에서 이보다 가까운 점은 버린다: 실물 깊이는 92 mm보다 가까운 것을 못 읽고 그 둘레에 헛점을 낸다 (`tool_sight.like_real`)"""
FAR_RANGE_MM = 150.0
"""멀리서 찾을 때는 이만큼: 빈 곳의 헛점 얼룩(95 ~ 140 mm)이 다 빠진다"""
CELL_MM = 3.0
BAND_MM = 10.0
"""맨 위에서 이만큼 아래까지를 머리 윗면 후보로 본다 (20° 기운 윗면까지)"""
PLANES = 3
"""한 띠에서 점이 많은 차례로 이만큼의 평면을 본다: 많이 기운 도구는 머리의 옆면이 윗면보다 점이 많아, 하나만 보면 윗면을 놓친다"""
BANDS = 14
"""띠를 내려 가며 이만큼 본다: 통에 꽂힌 다른 것이나 깊이의 헛점이 도구보다 높이 있을 수 있다"""
PLANE_MM = 1.2
SKIN_MM = 2.5
"""찾은 평면에서 이 안의 점을 윗면으로 친다: 실물 깊이는 평평한 면을 1 mm쯤 울퉁불퉁하게 읽는다 (`tool_sight.like_real`)"""
GRID_MM = 0.5
FILL = 0.4
"""머리 크기의 네모에 점이 찬 몫이 이보다 작으면 머리가 아니다 (홈이 3분의 1을 비운다)"""
INSIDE = 0.75
"""윗면의 점들 가운데 그 네모에 든 몫이 이보다 작으면 머리보다 큰 면이다"""
FAT_MM = 1.5
"""가장자리가 바깥으로 번져 읽히는 양의 한계. 실물 깊이는 앞의 물체를 0 ~ 1 mm 넓게 읽는다 (`tool_sight.like_real`)"""
COS_TILT = math.cos(math.radians(50.0))
"""머리 윗면이 수평에서 이보다 기울어 있으면 보지 않는다. 걸친 도구는 가는 끝이 통의 안벽에 기댈 때까지 기운다: 통이 작을수록 더 기울고,
반지름 32 mm인 통에서 36°쯤이다. 12-28에 35°로 두었을 때는 30°를 넘는 꼴을 못 찾았다"""
SLOT_CORE_MM = 4.5
"""홈이 뚫려 보이는지는 홈 가운데의 이 반 변 네모(홈은 18 × 14 mm)에서 본다: 넓은 쪽을 반대로 잡았어도 홈 안이다"""
SLOT_WALL_MM = (10.5, 14.0)
"""견줄 벽: 넓은 쪽으로 가운데에서 이 사이 (홈의 끝은 9 mm, 머리의 끝은 15 mm)"""
SLOT_OPEN = 0.6
"""홈 가운데가 둘레 벽보다 이만큼 넘게 비어 있어야 머리의 윗면이다. 많이 기운 도구는 머리의 옆면(30 × 22 mm의 막힌 면)이 위를 보아
윗면처럼 읽힌다 (12-28: 40° 넘게 기운 꼴에서 옆면을 윗면으로 냈다)"""
RANSAC = 200
MIN_TOP = 120
"""머리 윗면으로 읽힌 점이 이보다 적으면 못 찾은 것이다"""
MIN_LEDGE = 30
LEDGE_DEPTH_MM = (16.0, 31.0)
LEDGE_R_MM = (20.0, 45.0)
THIN = 0.5
"""턱의 점들이 넓은 쪽으로 늘어선 정도: 폭 ÷ 길이가 이보다 작아야 쓴다"""
LEVEL_MM = (26.5, 3.0)
"""넓은 쪽으로 기운 각을 다시 재는 높은 턱: 도구 축에서 이보다 멀고, 턱의 높이에서 이 안의 점"""
LEVEL_DEG = 8.0
"""턱으로 잰 기울기가 윗면으로 잰 것과 이보다 다르면 턱을 잘못 읽은 것이다: 쓰지 않는다"""
HINT_MM = 60.0
"""앞에서 본 자리에서 이 안에 있는 것만 다시 본다"""


def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> tuple[F, F]:
    """상자의 가운데와 반 크기 [mm]."""
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    return (lo + hi) / 2, (hi - lo) / 2


def parts() -> list[tuple[F, F]]:
    """도구를 이루는 상자들 (가운데, 반 크기) [mm, 도구 좌표]: 가짜 장을 그리는 데 쓴다. 홈은 머리를 벽 넷과 바닥으로 나눠 낸다."""
    hx, hy, hz = HEAD_MM[0] / 2, HEAD_MM[1] / 2, HEAD_MM[2]
    sx, sy, sd = SLOT_MM[0] / 2, SLOT_MM[1] / 2, SLOT_MM[2]
    t = BODY_MM[1] / 2
    hi, lo = LEDGE_MM
    return [  # 앞의 HEAD_PARTS개가 머리의 벽이다
        box(-hx, -sx, -hy, hy, 0.0, sd),
        box(sx, hx, -hy, hy, 0.0, sd),
        box(-sx, sx, -hy, -sy, 0.0, sd),
        box(-sx, sx, sy, hy, 0.0, sd),
        box(-hx, hx, -hy, hy, sd, hz),
        box(-26.0, 26.0, -t, t, lo, 29.0),  # 판과 낮은 턱
        box(-30.5, -26.0, -t, t, hi, 29.0),  # 높은 턱
        box(26.0, 30.5, -t, t, hi, 29.0),
        box(-36.5, -32.0, -t, t, hi, FOOT_MM),  # 바깥 기둥 (표식 턱)
        box(32.0, 36.5, -t, t, hi, FOOT_MM),
        box(-30.5, -22.0, -t, t, 28.5, 67.0),  # 틀 기둥
        box(22.0, 32.0, -t, t, 32.0, FOOT_MM),  # 덩이 기둥
        box(-22.5, 22.5, -t, t, 34.2, 35.0),  # 휘는 판 둘
        box(-22.5, 22.5, -t, t, 64.2, 65.0),
        box(-36.5, 36.5, -t, t, 70.0, FOOT_MM),  # 발
        box(-4.0, 4.0, -t, t, FOOT_MM - 0.5, LENGTH_MM),  # 가는 끝
    ]


HEAD_PARTS = 4


def cuboids(T: F, boxes: Sequence[tuple[F, F]]) -> list[tuple[F, F]]:
    """자세 T [m]에 놓인 상자들 (자세 4×4 [m], 반 크기 [m]): `tool_sight.render_depth`의 꼴."""
    out = []
    for center, half in boxes:
        P = T.copy()
        P[:3, 3] += T[:3, :3] @ (center * MM)
        out.append((P, half * MM))
    return out


@dataclass(frozen=True)
class Seen:
    """깊이로 본 걸친 도구."""

    T: F
    """도구 → 셀 [m] (머리 윗면 가운데, z가 도구 축, x가 넓은 쪽: 어느 쪽이 +x인지는 뜻이 없다)"""
    top: int
    """머리 윗면으로 읽힌 점 수"""
    size_mm: tuple[float, float]
    """읽힌 윗면의 크기 (넓은 쪽, 좁은 쪽)"""
    fill: float
    """머리 크기의 네모에 점이 찬 몫"""
    ledges: tuple[int, int]
    """양옆 턱으로 읽힌 점 수 (−x 쪽, +x 쪽). 둘 다 0이면 넓은 쪽을 윗면의 꼴로만 정했다"""
    rms_mm: float
    """윗면의 점들이 평면에서 벗어난 정도"""
    slot: float = 1.0
    """홈이 뚫려 보이는 정도 (0 ~ 1): 홈 가운데에 윗면의 점이 둘레 벽만큼 빽빽하면 0, 하나도 없으면 1"""

    @property
    def sure(self) -> bool:
        """턱이 양쪽 다 읽혔다: 넓은 쪽을 믿을 만하다."""
        return min(self.ledges) >= MIN_LEDGE

    @property
    def open(self) -> bool:
        """홈이 뚫려 보인다: 손가락이 들어갈 머리의 윗면이다 (옆면이나 턱이 아니다)."""
        return self.slot >= SLOT_OPEN

    @property
    def tilt_deg(self) -> float:
        """도구 축이 곧은 아래에서 기운 각."""
        return math.degrees(math.acos(min(1.0, max(-1.0, float(-self.T[2, 2])))))

    def told(self) -> dict[str, Any]:
        x, y, z = (self.T[:3, 3] / MM).tolist()
        yaw = math.degrees(math.atan2(self.T[1, 0], self.T[0, 0])) % 180.0
        return {
            "head_mm": [round(x, 1), round(y, 1), round(z, 1)],
            "tilt_deg": round(self.tilt_deg, 1),
            "yaw_deg": round(yaw, 1),
            "top": self.top,
            "size_mm": [round(v, 1) for v in self.size_mm],
            "fill": round(self.fill, 2),
            "ledges": list(self.ledges),
            "rms_mm": round(self.rms_mm, 2),
            "slot": round(self.slot, 2),
        }


def _plane(points: F, rng: np.random.Generator) -> tuple[F, NDArray[np.bool_]] | None:
    """위를 보는 평면 하나 (법선, 평면에 든 점). 세 점을 뽑아 가장 많은 점이 드는 평면을 고른 뒤 그 점들로 다듬는다."""
    count = len(points)
    if count < MIN_TOP:
        return None
    best: tuple[int, F, NDArray[np.bool_]] | None = None
    for _ in range(RANSAC):
        a, b, c = points[rng.choice(count, 3, replace=False)]
        n = np.cross(b - a, c - a)
        size = float(np.linalg.norm(n))
        if size < 1e-6:
            continue
        n = n / size * (1.0 if n[2] > 0 else -1.0)
        if n[2] < COS_TILT:
            continue
        on = np.abs((points - a) @ n) < PLANE_MM
        if best is None or int(on.sum()) > best[0]:
            best = (int(on.sum()), n, on)
    if best is None or best[0] < MIN_TOP:
        return None
    _, n, on = best
    for _ in range(2):
        inside = points[on]
        middle = inside.mean(axis=0)
        n = np.linalg.svd(inside - middle, full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n
        on = np.abs((points - middle) @ n) < PLANE_MM
        if int(on.sum()) < MIN_TOP:
            return None
    return n, on


def _flat(points: F, weights: F) -> tuple[F, F]:
    """무게를 준 점들에 맞는 평면: 지나는 점과, 위를 보는 법선."""
    c = (points * weights[:, None]).sum(axis=0) / weights.sum()
    spread = (points - c) * np.sqrt(weights)[:, None]
    n = np.asarray(np.linalg.svd(spread, full_matrices=False)[2][2], np.float64)
    return c, (n if n[2] > 0 else -n)


def _cover(u: Points, v: Points) -> tuple[float, float, float, float]:
    """넓은 쪽(u)과 좁은 쪽(v)으로 편 윗면의 점들 [mm]에 머리 크기(30 × 25)의 네모를 대어, 점이 가장 많이 들고 둘레에는 가장 적게
    남는 자리를 찾는다: 네모의 가운데 (u, v), 네모가 찬 몫, 점들이 네모에 든 몫. 가장자리가 한쪽만 번지거나 군데군데 비어도, 끝에서
    끝까지를 재는 것보다 자리가 덜 밀린다."""
    half = HEAD_MM[0] * 1.5
    n = round(2 * half / GRID_MM)
    iu = np.floor((u + half) / GRID_MM).astype(int)
    iv = np.floor((v + half) / GRID_MM).astype(int)
    ok = (iu >= 0) & (iu < n) & (iv >= 0) & (iv < n)
    grid = np.zeros((n, n), np.float32)
    grid[iu[ok], iv[ok]] = 1.0
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
    wu, wv = round(HEAD_MM[0] / GRID_MM), round(HEAD_MM[1] / GRID_MM)
    edge = round(3.0 / GRID_MM)

    def count(du: int, dv: int) -> NDArray[np.float32]:
        # 짝수 크기의 네모는 칸 i에서 [i - 크기/2, i + 크기/2)를 덮는다: 가운데가 칸의 앞 모서리다
        size, edge = (dv, du), cv2.BORDER_CONSTANT
        return np.asarray(
            cv2.boxFilter(grid, -1, size, normalize=False, borderType=edge), np.float32
        )

    inside = count(wu, wv)
    score = 2.0 * inside - (count(wu + 2 * edge, wv + 2 * edge) - inside)
    at = np.argwhere(score >= float(score.max()) - 0.01 * wu * wv)
    cu, cv_ = at.mean(axis=0)
    filled = float(inside[round(cu), round(cv_)])
    total = max(float(grid.sum()), 1.0)
    return cu * GRID_MM - half, cv_ * GRID_MM - half, filled / (wu * wv), filled / total


def _open(along: Points, across: Points) -> float:
    """머리 크기의 네모를 댄 자리에서 홈이 뚫려 보이는 정도 (0 ~ 1). along, across는 그 네모의 가운데에서 잰 윗면의 점들이다. 홈
    가운데의 점이 양 끝 벽의 점만큼 빽빽하면 0이고 하나도 없으면 1이다. 벽이 안 읽혔으면 알 수 없다: 0이다."""
    core = (np.abs(along) < SLOT_CORE_MM) & (np.abs(across) < SLOT_CORE_MM)
    lo, hi = SLOT_WALL_MM
    half = HEAD_MM[1] / 2 - 1.0
    wall = (np.abs(along) > lo) & (np.abs(along) < hi) & (np.abs(across) < half)
    if int(wall.sum()) < MIN_LEDGE:
        return 0.0
    thick = float(wall.sum()) / (2 * (hi - lo) * 2 * half)
    return float(np.clip(1.0 - float(core.sum()) / (2 * SLOT_CORE_MM) ** 2 / thick, 0.0, 1.0))


def _edges(along: Points, across: Points, eye: Points) -> F:
    """머리 크기의 네모를 댄 자리에서 가장자리를 다시 읽어, 가운데를 고칠 양 (넓은 쪽, 좁은 쪽) [mm]. along, across는 그 네모의 가운데에서
    잰 윗면의 점들이고 eye는 카메라다.

    카메라에서 옆면이 안 보이는 가장자리는 뒤의 것을 가려 또렷하지만 바깥으로 번져 읽히고, 옆면이 보이는 가장자리는 옆면의 점이 섞여
    흐리다. 또렷한 가장자리만 쓴다: 양쪽이 다 또렷한 쪽은 둘의 가운데를, 한쪽만 또렷한 쪽은 그 가장자리에서 반 크기와 번진 양(다른
    쪽에서 잰 것)만큼 들어온 곳을 가운데로 한다."""
    hu, hv = HEAD_MM[0] / 2, HEAD_MM[1] / 2
    spans = []
    for values, others, half, other, e in (
        (along, across, hu, hv, eye[0]),
        (across, along, hv, hu, eye[1]),
    ):
        mine = values[(np.abs(others) < other) & (np.abs(values) < half + 2 * FAT_MM)]
        if len(mine) < MIN_LEDGE:
            return np.zeros(2)
        lo, hi = np.percentile(mine, (1.5, 98.5))
        spans.append((float(lo), float(hi), half, float(e)))
    fat = [(hi - lo) / 2 - half for lo, hi, half, e in spans if abs(e) <= half]
    grown = float(np.clip(np.mean(fat), 0.0, FAT_MM)) if fat else FAT_MM / 3
    out = []
    for lo, hi, half, e in spans:
        if abs(e) <= half:
            out.append((lo + hi) / 2)
        else:  # 카메라 쪽 옆면이 보인다: 건너편 가장자리가 또렷하다
            out.append(lo + half + grown if e > 0 else hi - half - grown)
    return np.array(out)


def _head(part: F, on: F, n: F, eye: F) -> Seen | None:
    """덩어리의 점들(part) 가운데 한 평면(그 위의 점들 on, 법선 n)에서 머리 윗면을, 그 밑에서 턱을 찾는다 [mm]. eye는 카메라 자리다."""
    origin = np.median(on, axis=0)
    # 띠가 기운 윗면을 잘랐을 수 있다: 덩어리 전체에서 그 평면의 점을 모아 평면을 다듬기를 되풀이한다 (멀리 벗어난 점일수록 덜 친다)
    for _ in range(3):
        off = part - origin
        d = off @ n
        near = (np.abs(d) < SKIN_MM) & (np.linalg.norm(off - np.outer(d, n), axis=1) < HEAD_MM[0])
        if int(near.sum()) < MIN_TOP:
            return None
        origin, n = _flat(part[near], (1.0 - (d[near] / SKIN_MM) ** 2) ** 2)
    if n[2] < COS_TILT:
        return None
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    depth = (origin - part) @ n  # 평면 밑으로 내려간 양
    around = np.stack([(part - origin) @ e1, (part - origin) @ e2], axis=1)
    # 같은 평면의 딴 것은 뺀다
    skin = (np.abs(depth) < SKIN_MM) & (np.linalg.norm(around, axis=1) < HEAD_MM[0])
    if int(skin.sum()) < MIN_TOP:
        return None
    flat = around[skin]
    mid = np.zeros(2)
    wide: F = np.array([1.0, 0.0])
    narrow: F = np.array([0.0, 1.0])
    lower = np.zeros(len(part), bool)
    by_ledges, filled, inside = False, 0.0, 0.0
    for _ in range(2):  # 가운데를 찾고 나서 그 둘레로 한 번 더 본다
        # 양옆의 턱: 윗면보다 낮고, 머리 밖으로 나와 있다. 가운데를 지나는 줄로 늘어선 쪽이 도구의 넓은 쪽이다
        off = around - mid
        reach = np.linalg.norm(off, axis=1)
        lower = (
            (depth > LEDGE_DEPTH_MM[0])
            & (depth < LEDGE_DEPTH_MM[1])
            & (reach > LEDGE_R_MM[0])
            & (reach < LEDGE_R_MM[1])
        )
        by_ledges = False
        if int(lower.sum()) >= MIN_LEDGE:
            spread, ways = np.linalg.eigh(off[lower].T @ off[lower])
            if spread[0] < spread[1] * THIN**2:
                wide, by_ledges = np.asarray(ways[:, 1], np.float64), True
        if not by_ledges:
            # 턱이 안 읽혔다: 윗면의 긴 쪽으로 정한다 (30과 25라 덜 믿을 만하다)
            (_, _), (w, h), angle = cv2.minAreaRect(flat.astype(np.float32))
            a = math.radians(angle + (0.0 if w >= h else 90.0))
            wide = np.array([math.cos(a), math.sin(a)])
        narrow = np.array([-wide[1], wide[0]])
        u, v, filled, inside = _cover(flat @ wide, flat @ narrow)
        mid = wide * u + narrow * v
    if filled < FILL or inside < INSIDE:
        return None
    looking = np.array([(eye - origin) @ e1, (eye - origin) @ e2]) - mid
    shift = _edges(
        (flat - mid) @ wide, (flat - mid) @ narrow, np.array([looking @ wide, looking @ narrow])
    )
    mid = mid + wide * shift[0] + narrow * shift[1]
    along, across = (flat - mid) @ wide, (flat - mid) @ narrow
    slot = _open(along, across)
    own = (np.abs(along) < HEAD_MM[0] / 2 + 1.0) & (np.abs(across) < HEAD_MM[1] / 2 + 1.0)
    top = part[skin][own]
    if len(top) < MIN_TOP:
        return None
    x0, x1 = np.percentile(along[own], (1.5, 98.5))
    y0, y1 = np.percentile(across[own], (1.5, 98.5))
    # 머리에 든 점들로 평면을 다듬는다: 멀리 벗어난 점일수록 덜 친다
    c = top.mean(axis=0)
    for _ in range(3):
        c, n = _flat(top, np.clip(1.0 - ((top - c) @ n / SKIN_MM) ** 2, 0.0, None) ** 2)
    center = origin + e1 * mid[0] + e2 * mid[1]
    center = center + n * float((c - center) @ n)
    x = e1 * wide[0] + e2 * wide[1]
    x = x - n * float(x @ n)
    x = x / np.linalg.norm(x)
    # 넓은 쪽으로 기운 각은 양옆의 높은 턱으로 다시 잰다: 두 턱은 60 mm 넘게 떨어져 있어, 30 mm인 윗면보다 같은 깊이 틀림에 덜 기운다.
    # 이 각이 틀리면 물 때 도구의 발이 테두리 위에서 옆으로 끌린다
    rel = part - center
    u, v, deep = rel @ x, rel @ np.cross(x, n), -(rel @ n)
    ledge = (
        (np.abs(deep - LEDGE_MM[0]) < LEVEL_MM[1])
        & (np.abs(u) > LEVEL_MM[0])
        & (np.abs(u) < BODY_MM[0] / 2 + 1.0)
        & (np.abs(v) < BODY_MM[1] / 2 + 3.0)
    )
    left, right = ledge & (u < 0), ledge & (u > 0)
    if by_ledges and min(int(left.sum()), int(right.sum())) >= MIN_LEDGE:
        drop = float(np.median(deep[right]) - np.median(deep[left]))
        tilt = math.atan2(drop, float(u[right].mean() - u[left].mean()))
        if abs(tilt) < math.radians(LEVEL_DEG):
            x, n = math.cos(tilt) * x - math.sin(tilt) * n, math.cos(tilt) * n + math.sin(tilt) * x
    T = np.eye(4)
    T[:3, 0], T[:3, 2] = x, -n
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    T[:3, 3] = center * MM
    side = (around[lower] - mid) @ wide if by_ledges else np.zeros(0)
    ledges = (int((side < 0).sum()), int((side > 0).sum()))
    rms = float(np.sqrt(np.mean(((top - center) @ n) ** 2)))
    return Seen(T, len(top), (float(x1 - x0), float(y1 - y0)), filled, ledges, rms, slot)


def _fit(part: F, rng: np.random.Generator, eye: F) -> Seen | None:
    """덩어리 하나의 점들 [mm]에서 걸친 도구를 찾는다: 맨 위의 띠부터 내려 가며 보고, 홈이 뚫려 보이는 것, 턱까지 읽힌 것, 머리 크기의
    네모가 잘 찬 것의 차례로 고른다."""

    def rank(seen: Seen) -> tuple[bool, bool, float]:
        return (seen.open, seen.sure, seen.fill)

    high = float(part[:, 2].max())
    best: Seen | None = None
    tried = 0
    while tried < BANDS and high >= LOW_MM + BAND_MM / 2:
        band = part[(part[:, 2] > high - BAND_MM) & (part[:, 2] < high + 1.0)]
        if len(band) < MIN_TOP:
            # 점이 드문 높이다 (도구 위에 뜬 헛점 하나가 띠를 다 쓰게 하지 않는다): 그 밑의 점이 있는 높이로 건너뛴다
            below = part[part[:, 2] <= high - BAND_MM, 2]
            if not len(below):
                break
            high = float(below.max())
            continue
        tried += 1
        rest = band
        for _ in range(PLANES):
            plane = _plane(rest, rng)
            if plane is None:
                break
            n, on = plane
            seen = _head(part, rest[on], n, eye)
            if seen is not None and (best is None or rank(seen) > rank(best)):
                best = seen
            rest = rest[~on]
        high -= BAND_MM * 0.6
        done = best is not None and best.sure and best.open
        if best is not None and done and high + 1.0 < best.T[2, 3] / MM - BAND_MM:
            break  # 찾은 머리보다 아래만 남았다
    return best


def find(
    points: F,
    eye_mm: F,
    hint: F | None = None,
    area: tuple[tuple[float, float], tuple[float, float]] = AREA_MM,
    seed: int = 0,
    range_mm: float = RANGE_MM,
) -> Seen | None:
    """깊이 점들 [mm, 셀]에서 걸친 도구를 찾는다. eye_mm은 카메라 자리다. hint(도구 자세 [m])가 있으면 그 머리 둘레만 본다. 여럿이 보이면
    홈이 뚫려 보이고 턱까지 읽힌 것, 그 가운데 hint에 가깝거나(없으면) 높은 것을 낸다."""
    (x0, x1), (y0, y1) = area
    p = points[(points[:, 2] > LOW_MM) & (points[:, 2] < HIGH_MM)]
    p = p[(p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)]
    p = p[np.linalg.norm(p[:, :2], axis=1) > BASE_MM]
    p = p[np.linalg.norm(p - eye_mm, axis=1) > range_mm]
    if hint is not None:
        p = p[np.linalg.norm(p[:, :2] - hint[:2, 3] / MM, axis=1) < HINT_MM]
    if len(p) < MIN_TOP:
        return None
    cell = np.floor((p[:, :2] - p[:, :2].min(axis=0)) / CELL_MM).astype(int)
    grid = np.zeros(cell.max(axis=0) + 1, np.uint8)
    grid[cell[:, 0], cell[:, 1]] = 1
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(grid, connectivity=8)
    which = labels[cell[:, 0], cell[:, 1]]
    rng = np.random.default_rng(seed)
    found = []
    for k in range(1, count):
        part = p[which == k]
        seen = None if len(part) < MIN_TOP else _fit(part, rng, eye_mm)
        if seen is not None:
            found.append(seen)
    if not found:
        return None

    def rank(seen: Seen) -> tuple[bool, bool, float]:
        if hint is None:
            return (not seen.open, not seen.sure, -float(seen.T[2, 3]))
        return (not seen.open, not seen.sure, float(np.linalg.norm(seen.T[:3, 3] - hint[:3, 3])))

    return min(found, key=rank)


def apart(a: F, b: F) -> tuple[float, float]:
    """두 도구 자세가 다른 정도: 머리 윗면 가운데의 거리 [mm]와, 축이 벌어진 각과 넓은 쪽이 돌아간 각 가운데 큰 것 [°]. 넓은 쪽은 반 바퀴
    돌아가도 같은 것으로 본다."""
    far = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) / MM
    lean = math.degrees(math.acos(min(1.0, abs(float(a[:3, 2] @ b[:3, 2])))))
    turn = math.degrees(math.acos(min(1.0, abs(float(a[:3, 0] @ b[:3, 0])))))
    return far, max(lean, turn)


def grip_pose(T: F, back_mm: float = 0.0, flip: bool = False) -> F:
    """도구(자세 T)를 문 손의 끝점 자세에서 도구 축 뒤로 back_mm 물러난 자세 [m]. flip이면 반 바퀴 돌려 문다 (같은 쥠이다)."""
    out = T.copy()
    if flip:
        out[:3, 0], out[:3, 1] = -T[:3, 0], -T[:3, 1]
    out[:3, 3] += T[:3, 2] * (TCP_IN_MM - back_mm) * MM
    return out


def tool_of(tcp: F) -> F:
    """끝점 자세 tcp로 문 도구의 자세 [m] (`grip_pose`의 거꾸로)."""
    out = tcp.copy()
    out[:3, 3] -= tcp[:3, 2] * TCP_IN_MM * MM
    return out


def down_pose(x_mm: float, y_mm: float, z_mm: float, yaw_deg: float) -> F:
    """끝점 자세 [m]: 손이 곧게 아래를 보고, 손가락이 벌어지는 쪽이 셀 xy에서 yaw_deg (`push_tower.down_pose`)."""
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, 0], T[:3, 2] = (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, -1.0)
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    T[:3, 3] = np.array([x_mm, y_mm, z_mm]) * MM
    return T


def draw(
    image: NDArray[np.uint8],
    K: F,
    T_cam: F,
    seen: Seen | None,
    aim: F | None,
    tcp: F | None = None,
) -> Any:
    """찍은 장에 찾은 머리(초록 네모, 홈은 노랑), 넓은 쪽(초록 줄), 손가락이 들어갈 자리(빨간 동그라미: aim은 넣을 끝점 자세)를 그린다. tcp를
    주면 팔 셈으로 지금 손가락 끝이 있을 곳(파란 십자)과 거기서 들어갈 자리까지의 길(파란 줄)도 그린다: 장에 찍힌 진짜 손가락 끝이 십자에서
    벗어난 만큼이 카메라와 손 사이의 틀림이다."""
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    back = np.linalg.inv(T_cam)

    def px(points_mm: Sequence[Sequence[float]], T: F) -> NDArray[np.int32] | None:
        world = np.asarray(points_mm, float) * MM @ T[:3, :3].T + T[:3, 3]
        cam = world @ back[:3, :3].T + back[:3, 3]
        if cam[:, 2].min() <= 0.02:
            return None
        uv = cam @ K.T
        return np.rint(uv[:, :2] / uv[:, 2:]).astype(np.int32)

    if seen is not None:
        hx, hy = HEAD_MM[0] / 2, HEAD_MM[1] / 2
        sx, sy = SLOT_MM[0] / 2, SLOT_MM[1] / 2
        w = BODY_MM[0] / 2
        for ring, color in (
            ([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], (0, 220, 0)),
            ([(-sx, -sy, 0), (sx, -sy, 0), (sx, sy, 0), (-sx, sy, 0)], (0, 220, 220)),
            ([(-w, 0, LEDGE_MM[0]), (w, 0, LEDGE_MM[0])], (0, 220, 0)),
        ):
            at = px(ring, seen.T)
            if at is not None:
                cv2.polylines(out, [at], len(ring) > 2, color, 2, cv2.LINE_AA)
    goal = None if aim is None else px([(0.0, 0.0, TIP_PAST_MM)], aim)
    if goal is not None:
        cv2.circle(out, (int(goal[0, 0]), int(goal[0, 1])), 7, (0, 0, 255), 2, cv2.LINE_AA)
    tips = None if tcp is None else px([(0.0, 0.0, TIP_PAST_MM)], tcp)
    if tips is not None:
        at = (int(tips[0, 0]), int(tips[0, 1]))
        cv2.drawMarker(out, at, (255, 120, 0), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        if goal is not None:
            to = (int(goal[0, 0]), int(goal[0, 1]))
            cv2.line(out, at, to, (255, 120, 0), 1, cv2.LINE_AA)
    return out


# ---- 리허설의 통과 걸친 도구 ----

CUP_R_MM, CUP_H_MM = 36.0, 90.0
"""집의 연필꽂이 (12-28 사진에서 읽은 것, ±2 mm): 바깥 반지름과 높이"""
CUP_WALL_MM = 1.5
BITE_MM = (3.6, 3.0)
"""모은 손가락(10.8 × 8 mm)이 홈(18 × 14 mm)에 걸리지 않고 드는 옆 틀림의 한계 (도구 x, y). 손가락 끝의 비탈과, 가벼운 도구가 밀려 맞는
것은 치지 않았다: 실물은 이보다 너그러울 수 있다 (확인 필요)"""
BITE_DEG = (8.0, 12.0)
"""손과 도구의 축이 벌어진 각과 넓은 쪽이 돌아간 각의 한계"""
BITE_DEEP_MM = (1.5, 8.0)
"""끝점이 머리 윗면 밑으로 이만큼 들어가 있어야 벌려서 물린다"""
LEAN_OUT_DEG = 4.0
"""머리가 통 밖으로 이보다 기울면 넘어간다"""
HANG_MM = 2.0
"""발이 테두리 밖으로 이만큼은 나와 있어야 걸린다"""
HANG_SAFE_MM = 3.5
"""사람이 걸쳐 둘 때는 이만큼 넘게 나오게 둔다 (이보다 덜 나오면 손을 떼자마자 빠질 것 같아 다시 둔다고 보았다: 확인 필요)"""
GRAZE_MM = 2.0
"""가는 끝이 테두리에 이만큼까지 걸치는 것은 미끄러져 들어간다"""
STEP_MM = 0.5


@dataclass
class Rack:
    """리허설의 통과 그 위에 걸친 도구 (참값). 도구가 통 위에 없으면 hung이 None이다."""

    center_mm: tuple[float, float]
    hung: F | None = None
    """걸친 도구의 자세 (도구 → 셀) [m]"""
    radius_mm: float = CUP_R_MM
    height_mm: float = CUP_H_MM
    walls: int = 12
    """가짜 장에 그릴 때 통의 벽을 나누는 조각 수"""

    def hang(self, side_deg: float, off_mm: float, lean_deg: float) -> F:
        """통의 가운데에서 side_deg 쪽으로 off_mm 비킨 줄에 발이 앉고, 머리가 통 가운데 쪽으로 lean_deg 기운 도구의 자세 [m]. 그렇게 걸어
        둔다."""
        a, t = math.radians(side_deg), math.radians(lean_deg)
        n = np.array([math.cos(a), math.sin(a), 0.0])
        up = math.cos(t) * UP - math.sin(t) * n
        foot = np.array([*self.center_mm, self.height_mm]) + off_mm * n
        T = np.eye(4)
        T[:3, 0], T[:3, 2] = (-math.sin(a), math.cos(a), 0.0), -up
        T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
        T[:3, 3] = (foot + FOOT_MM * up) * MM
        self.hung = T
        return T

    def leans(self, off_mm: float) -> float:
        """발이 가운데에서 off_mm 비킨 줄에 앉았을 때, 가는 끝이 안벽에 닿도록 머리가 통 안쪽으로 기운 각 [°]: 그 줄에서 가장 기운 꼴이다."""
        room = self.radius_mm - CUP_WALL_MM - 4.0 - off_mm
        return math.degrees(math.asin(min(1.0, max(0.0, room / (LENGTH_MM - FOOT_MM)))))

    def hang_anyhow(self, rng: np.random.Generator) -> F:
        """사람이 대충 걸쳐 둔다. 비킨 쪽은 아무 데나, 비킨 양은 발이 테두리 밖으로 HANG_SAFE_MM 넘게 나오는 데서 통의 벽 9 mm 앞까지다.
        머리가 무거워, 열에 일곱은 통 안쪽으로 넘어가 가는 끝이 안벽에 기댄 꼴이고 (그 줄에서 가장 기운 꼴) 나머지는 곧게 선 것에서
        6°까지다. 이 몫은 재지 않았다 (확인 필요: 실물에서 어떻게 걸리는지는 실물 판의 장으로 본다)."""
        least = math.sqrt(max(0.0, self.radius_mm**2 - (BODY_MM[0] / 2 - HANG_SAFE_MM) ** 2))
        off = float(rng.uniform(least, max(least, self.radius_mm - 9.0)))
        most = self.leans(off)
        leaning = rng.random() < 0.7
        lean = most - float(rng.uniform(0.0, 1.5)) if leaning else float(rng.uniform(0.0, 6.0))
        return self.hang(float(rng.uniform(0.0, 360.0)), off, min(max(lean, 0.0), most))

    @staticmethod
    def drawn(seed: int, near_mm: tuple[float, float]) -> Rack:
        """씨앗으로 뽑은 통과 도구가 걸린 꼴: 통은 near_mm에서 35 mm 안의 아무 데나 두고, 반지름은 사진에서 읽은 값의 틀림만큼 다르게
        뽑는다 (CUP_R_MM ± 1.5 mm: 작을수록 도구가 더 기운다)."""
        rng = np.random.default_rng(seed + 7000)
        x, y = (v + float(rng.uniform(-35.0, 35.0)) for v in near_mm)
        rack = Rack((x, y), radius_mm=CUP_R_MM + float(rng.uniform(-1.5, 1.5)))
        rack.hang_anyhow(rng)
        return rack

    def cuboids(self) -> list[tuple[F, F]]:
        """통의 벽 조각들과, 그 뒤에 걸친 도구의 상자들: 가짜 장에 그린다."""
        out = []
        r, h, count = self.radius_mm, self.height_mm, self.walls
        for k in range(count):
            a = 2 * math.pi * k / count
            P = np.eye(4)
            P[:3, 0], P[:3, 1] = (math.cos(a), math.sin(a), 0.0), (-math.sin(a), math.cos(a), 0.0)
            P[:3, 3] = np.array([*self.center_mm, 0.0]) * MM + P[:3, 0] * r * MM
            P[2, 3] = h / 2 * MM
            half = np.array([CUP_WALL_MM / 2, r * math.tan(math.pi / count), h / 2]) * MM
            out.append((P, half))
        if self.hung is not None:
            out += cuboids(self.hung, parts())
        return out

    def faces(self, label: NDArray[np.int32]) -> None:
        """`cuboids`를 그린 면 번호(label)에서 머리의 벽 넷을 한 상자로 묶는다. 가짜 깊이는 면마다 통째로 다르게 벗어나게 읽는데
        (`tool_sight.like_real`), 머리 윗면은 조각 넷이 아니라 한 면이다."""
        first = self.walls
        for k in range(1, HEAD_PARTS):
            for axis in range(3):
                label[label == 3 * (first + k) + axis] = 3 * first + axis

    def bites(self, tcp: F) -> bool:
        """모은 손가락(참 끝점 tcp)이 걸친 도구의 홈 안에 있다: 벌리면 물린다."""
        if self.hung is None:
            return False
        p = np.linalg.inv(self.hung) @ tcp
        x, y, z = (p[:3, 3] / MM).tolist()
        lean = math.degrees(math.acos(min(1.0, float(p[2, 2]))))
        turn = math.degrees(math.acos(min(1.0, abs(float(p[0, 0])))))
        inside = (x / BITE_MM[0]) ** 2 + (y / BITE_MM[1]) ** 2 <= 1.0
        deep = BITE_DEEP_MM[0] <= z <= BITE_DEEP_MM[1]
        return inside and deep and lean <= BITE_DEG[0] and turn <= BITE_DEG[1]

    def struck(self, start: F, end: F) -> float | None:
        """모은 손가락이 참 끝점 start에서 end로 곧게 갈 때, 걸친 도구의 머리에 걸리는 곳 (길의 0 ~ 1). 홈으로 들어가면 손가락 어깨가
        윗면에 닿는 곳이고, 홈을 벗어나면 손가락 끝이 윗면에 닿는 곳이다. 머리에 닿지 않으면 None이다."""
        if self.hung is None:
            return None
        back = np.linalg.inv(self.hung)
        a, b = (back @ start)[:3, 3] / MM, (back @ end)[:3, 3] / MM
        if b[2] <= a[2]:
            return None
        for stop in (-TIP_PAST_MM, TCP_IN_MM):  # 손가락 끝이 윗면에, 어깨가 윗면에
            if not a[2] < stop <= b[2]:
                continue
            s = (stop - a[2]) / (b[2] - a[2])
            x, y = (a + (b - a) * s)[:2].tolist()
            slot = (x / BITE_MM[0]) ** 2 + (y / BITE_MM[1]) ** 2 <= 1.0
            head = abs(x) <= HEAD_MM[0] / 2 + 4.0 and abs(y) <= HEAD_MM[1] / 2 + 4.0
            if not head:
                return None
            if stop > 0 or not slot:
                return float(s)
        return None

    def touches(self, T: F) -> bool:
        """자세 T [m]의 도구가 통이나 책상에 닿아 있다: 발이 테두리에 앉았거나, 가는 끝이 테두리나 책상(통의 바닥)에 닿았다."""
        up = -T[:3, 2]
        center = np.array(self.center_mm)
        foot = T[:3, 3] / MM - FOOT_MM * up
        tip = T[:3, 3] / MM - LENGTH_MM * up
        wide = T[:3, 0]
        ends = [foot + wide * s * BODY_MM[0] / 2 for s in np.linspace(-1.0, 1.0, 15)]
        far = [float(np.linalg.norm(e[:2] - center)) for e in ends]
        on_rim = min(far) <= self.radius_mm and max(far) >= self.radius_mm - CUP_WALL_MM
        if on_rim and min(e[2] for e in ends) <= self.height_mm:
            return True
        out = float(np.linalg.norm(tip[:2] - center))
        if tip[2] <= self.height_mm and abs(out - self.radius_mm) <= 4.0 - GRAZE_MM:
            return True
        return bool(tip[2] <= 0.0)

    def lands(self, start: F, end: F) -> float | None:
        """문 도구가 자세 start에서 end로 곧게 갈 때 통이나 책상에 닿아 서는 곳 (길의 0 ~ 1). 닿지 않으면 None이다."""
        way = (end[:3, 3] - start[:3, 3]) / MM
        steps = max(1, math.ceil(float(np.linalg.norm(way)) / STEP_MM))
        for k in range(steps + 1):
            T = end.copy()
            T[:3, 3] = start[:3, 3] + way * MM * k / steps
            if self.touches(T):
                return k / steps
        return None

    def rests(self, T: F) -> F | None:
        """자세 T [m]에서 놓은 도구가 테두리에 걸려 있으면 그 자리 잡은 자세, 떨어지면 None. 발이 테두리 위(-3 ~ +10 mm)에서 테두리를
        양쪽으로 넘어 있고, 가는 끝이 통 속에 있고, 머리가 통 밖으로 넘어가지 않아야 한다. 가는 끝이 통 속 깊이(25 mm 넘게) 들어간 것은 발이
        테두리에서 20 mm까지 떠 있어도 미끄러져 내려와 걸린다. 걸린 도구는 발이 테두리 두 곳에 앉아 넓은 쪽이
        수평이 된다 (기운 채로 남지 않는다)."""
        up = -T[:3, 2]
        foot = T[:3, 3] / MM - FOOT_MM * up
        tip = T[:3, 3] / MM - LENGTH_MM * up
        center = np.array(self.center_mm)
        deep = self.height_mm - tip[2] > LENGTH_MM - FOOT_MM - LET_MM
        if not -3.0 <= foot[2] - self.height_mm <= (LET_MM if deep else 10.0):
            return None
        wide = T[:2, 0] / max(float(np.linalg.norm(T[:2, 0])), 1e-9)
        rel = foot[:2] - center
        slide = float(rel @ wide)
        normal = rel - wide * slide
        off = float(np.linalg.norm(normal))
        if off >= self.radius_mm - 3.0:
            return None
        half = math.sqrt(self.radius_mm**2 - off**2)
        if abs(slide) + half + HANG_MM > BODY_MM[0] / 2:
            return None
        if float(np.linalg.norm(tip[:2] - center)) > self.radius_mm:
            return None
        x = np.array([*wide, 0.0])
        if abs(float(up @ x)) > math.sin(math.radians(10.0)):
            return None
        up = up - x * float(up @ x)
        up = up / np.linalg.norm(up)
        if off > 1.0 and float(up[:2] @ (normal / off)) > math.sin(math.radians(LEAN_OUT_DEG)):
            return None
        out = np.eye(4)
        out[:3, 0], out[:3, 2] = x, -up
        out[:3, 1] = np.cross(out[:3, 2], out[:3, 0])
        out[:3, 3] = (np.array([foot[0], foot[1], self.height_mm]) + FOOT_MM * up) * MM
        return out


# ---- 팔을 움직여 집고 두기 ----

SCENE = "거치대"
GUESS_MM = (200.0, 200.0, 180.0)
"""아직 통을 못 봤을 때 장면에 넣는 상자: 통이 있을 만한 곳을 걸친 도구의 높이까지 덮는다"""
KEEP_OFF_MM = 150.0
"""본 뒤에 장면에 넣는 통의 상자 한 변: 통의 가운데는 재지 않으므로, 도구의 발 둘레로 통이 있을 수 있는 곳을 다 덮는다"""
CUP = "거치대/통"
"""장면에 넣는 통의 상자 이름"""
HUNG = "거치대/도구"
"""장면에 넣는, 통 위에 걸친 도구의 상자 이름 (본 뒤에만 넣는다)"""
HUNG_PADS_MM = (15.0, 9.0, 4.0)
"""걸친 도구의 상자는 본 도구보다 둘레로 이만큼 넉넉하다 (리허설에서 멀리서 잰 자세가 참값과 9 mm까지 달랐다). 쉬는 팔의 길을 막으면
다음 값으로 줄인다"""
FIT_STEP_MM, FIT_LEAST_MM, FITS = 5.0, 80.0, 24
"""통의 상자가 쉬는 팔과 겹치면 밑동 축에 가까운 변을 이만큼씩 물린다. 이보다 좁히지는 않는다. 물려 보는 횟수"""
FAR_MM = (280.0, 250.0, 220.0)
"""멀리서 찾을 때 손 끝점의 높이: 높은 데부터, 팔이 닿는 첫 높이에 선다. 280 mm면 카메라가 책상에서 360 mm쯤이고 머리 높이에서 가로
380 × 세로 220 mm쯤을 본다. 12-28 리허설: 300 mm 하나만 두었더니 건네받던 자리 위에서 팔이 닿지 않아 한 번도 보지 못했다"""
FAR_SHIFTS_MM = (0.0, 90.0, -60.0)
"""한 자리에서 못 찾으면 장의 좁은 쪽(손가락이 벌어지는 쪽)으로 이만큼 옮겨 다시 본다. 밑동에서 먼 쪽은 팔이 덜 닿아 덜 옮긴다"""
SWEEP_MM = ((170.0, -180.0), (90.0, -225.0), (0.0, -245.0), (235.0, -175.0))
"""그래도 못 찾으면 책상 왼쪽을 훑어 보는 자리들: 통은 사람이 두고 싶은 데 둔다 (왼쪽 변의 앞 모서리에서 뒤 모서리까지). 벌써 본 자리에서
SWEEP_NEAR_MM 안이면 건너뛴다"""
SWEEP_NEAR_MM = 60.0
WAYS = 6
"""도구 축 위에 설 때 해 보는 풀이의 수: 가까운 것부터, 길이 막히면 다음 것으로 간다"""
PRE_MM = 45.0
"""넣기 전에 도구 축 위에서 서는 곳: 머리 윗면에서 손가락 어깨까지. 카메라는 머리에서 140 mm쯤이다"""
PRESS_MM = 2.0
"""손가락 어깨가 머리 윗면에 닿고도 이만큼 더 가라고 한다: 닿으면 지킴이가 세운다"""
OUTS_MM = (62.0, 54.0)
"""물고 나서 축을 따라 뽑는 길이: 가는 끝 45 mm가 통 속에 있다. 팔이 닿는 끝이라 앞의 것만큼 못 뽑으면 다음 것으로 한다"""
UPS_MM = (40.0, 25.0, 12.0)
"""다 뽑은 데서 곧게 올리는 양: 기운 도구는 축을 따라 다 뽑아도 끝이 테두리에서 10 mm쯤 위일 뿐이라, 통의 상자에 걸려 어디로도 길을 못
찾는다 (12-28 실물 run12: 40° 기운 도구를 뽑고 서서 두지도 물러나지도 못했다). 둘 때는 거꾸로 온다"""
SAME_MM, SAME_DEG = 2.5, 5.0
"""선 자리에서 다시 잰 것이 앞에서 잰 것과 이 안이면 그대로 넣는다"""
WALK_MM = 6.0
"""물 때 도구가 손에 맞춰 끌리지 않게 무는 자리를 옮기는 양의 한계 (`Stand.shift`)"""
PULLS = 8
"""끌리는 양은 마지막 이만큼의 평균을 쓴다"""
HOME_MM = 6.0
"""둘 때 처음 걸려 있던 자리로 되돌리려고 문 자리에서 옮기는 양의 한계. 집기 전에 본 도구가 그 자리에서 이보다 멀면 누가 옮겨 놓은 것이다:
거기를 새 자리로 삼는다"""
LOOKS, TRIES = 4, 2
SHOTS = 4
EXPOSURES_US = (10000.0, 20000.0, 45848.0)
IN_MM_S, OUT_MM_S = 8.0, 20.0
GUARD_PERCENT = 15.0
SHALLOW_MM = 1.5
SAG_MM = 8.0
"""시킨 끝점과 선 끝점의 차가 이보다 크면 처짐이 아니다 (다른 풀이로 섰거나 길이 막혔다): 고쳐 시키지 않는다"""
"""넣다가 선 깊이(끝점이 머리 윗면 밑으로 들어간 양)가 이보다 얕으면 홈에 못 들어간 것이다"""
LET_MM = 20.0
"""둘 때 집은 자리보다 이만큼 위에서 걸려도 놓는다: 가는 끝이 벌써 25 mm 넘게 통 속이라 미끄러져 내려가 걸린다. 끝이 테두리에 걸렸으면
45 mm 위다"""
SLID_MM = 2.0
"""이보다 위에서 걸려 놓은 도구는 미끄러져 들어가며 옮겨 앉는다: 물 때 끌린 양으로 배우지 않는다 (12-29 리허설 stand11: 그것까지 배워 무는
자리를 계속 옮기다가, 네 번 두는 동안 걸리는 데가 8, 11, 12, 15 mm로 높아졌다)"""
SHORT_MM = 6.0
"""문 자리에서 축을 따라 이보다 올라와 있으면 벌써 뽑기 시작한 것이다"""
NEAR_DEG = 60.0
HAND_NEAR_DEG = (-64.8, 38.4, 80.0, 152.3, 89.3, 0.0)
"""책상 오른쪽에서 손이 아래를 보는 팔 꼴 (`push_tower.HAND_NEAR_DEG`)"""
HAND_YAW_DEG = 115.0
MARKS_TIP_MM = 92.0
"""표식을 읽을 때 도구 끝과 책상 사이 (`push_tower.HAND_TIP_MM`)"""
MARKS_J6_DEG = 12.0
"""표식은 J6가 이 안일 때만 읽는다 (`push_tower.J6_OK_DEG`)"""
MARKS_AWAY_MM = 120.0
"""표식은 통에서 이만큼 떨어진 책상 위에서 읽는다"""


def hung_box(T: F, pad_mm: float) -> Box:
    """통 위에 걸친 도구(자세 T [m])의 머리 윗면에서 발까지를, 둘레로 pad_mm 넉넉히 덮는 상자. 도구의 축을 따라 기운다."""
    P = T.copy()
    P[:3, 3] += P[:3, 2] * FOOT_MM / 2 * MM
    size = [BODY_MM[0] + 2 * pad_mm, HEAD_MM[1] + 2 * pad_mm, FOOT_MM + 2 * pad_mm]
    return Box(pose=Pose.from_matrix(P), size_mm=size)


def grade(seen: Seen) -> tuple[bool, bool, int]:
    """본 것을 믿는 차례: 홈이 뚫려 보이고, 턱까지 읽혔고, 윗면의 점이 많은 것."""
    return (seen.open, seen.sure, seen.top)


def leaned(held: F, home: F) -> F:
    """문 손 held [m]의 기움만 home의 것으로 바꾼 자세. 발의 높이는 그대로 둔다. 손을 반 바퀴 돌려 물었으면 home도 그쪽으로 돌려 쓴다."""
    out = held.copy()
    side = 1.0 if float(held[:3, 0] @ home[:3, 0]) >= 0.0 else -1.0
    out[:3, :3] = home[:3, :3] * np.array([side, side, 1.0])
    out[2, 3] += FOOT_MM * float(held[2, 2] - home[2, 2]) * MM
    return out


def pulled_in(lo: F, hi: F, axes: Sequence[int] = (0, 1)) -> tuple[F, F] | None:
    """책상 위의 네모 (두 구석 lo, hi [mm])에서 밑동 축에 가까운 변(axes: 0은 x 쪽 변, 1은 y 쪽 변)을 FIT_STEP_MM 물린 것. 더 좁힐
    수 없으면 없다."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    moved = False
    for k in axes:
        if hi[k] - lo[k] - FIT_STEP_MM < FIT_LEAST_MM:
            continue
        if lo[k] > 0.0:
            lo[k], moved = lo[k] + FIT_STEP_MM, True
        elif hi[k] < 0.0:
            hi[k], moved = hi[k] - FIT_STEP_MM, True
    return (lo, hi) if moved else None


class Lost(Exception):
    """통 위의 도구를 스스로 집거나 둘 수 없다: 사람 손으로 받는다."""


def raised(T: F, up_mm: float) -> F:
    """그 자세 그대로 곧게 위로 올린 자세."""
    out = T.copy()
    out[2, 3] += up_mm * MM
    return out


class Stand:
    """통 위에 걸쳐 둔 도구를 집고(`pick`) 도로 둔다(`put`). tool은 `push_tower.ToolArm`이다."""

    def __init__(
        self, tool: Any, near_mm: tuple[float, float], out: Path, table: Any = None
    ) -> None:
        self.tool = tool
        self.near_mm = near_mm
        """통이 있을 만한 자리: 여기부터 찾는다"""
        self.table = table
        """돌림판 (`tower_table.Table`). 돌림판을 쓰는 판은 탑에 붙은 좌표로 말하는데 (판이 돈 만큼 돌고, 판의 윗면이 높이 0이다) 통은
        책상에 붙어 있다. 여기서는 모두 책상(셀) 좌표로 셈하고 적는다: 팔의 풀이는 셀 좌표로 묻고 (`joints_for`), 끝점과 카메라 자리를
        읽을 때(`desk`)와 직선으로 갈 자세를 말할 때(`said`)만 바꾼다. 그 사이에 판이 돌아도 통의 자리는 그대로다"""
        self.out = out
        self.seen: Seen | None = None
        """마지막으로 본 걸친 도구"""
        self.cup: tuple[float, float, float] | None = None
        """본 통: 도구의 발이 앉은 곳 (x, y)과 테두리의 높이 [mm]"""
        self.held_at: F | None = None
        """스스로 집었을 때 문 끝점 자세 (책상 좌표): 도로 둘 자리다. 사람이 끼워 준 도구면 None이다"""
        self.joints: list[float] | None = None
        """그때의 관절 각"""
        self.flip = False
        self.shift = np.zeros(2)
        """잰 자리에서 더 옮겨 넣을 양 [mm]: 넣는 손의 끝점 x(손가락이 벌어지는 쪽, 그림의 위쪽)와 y(그림의 오른쪽). 카메라와 손
        사이의 틀림은 손에 붙어 다니므로 손의 축으로 적는다. 곁이 정해 주거나(`confirm`), 둔 도구가 옮겨 앉은 것을 보고 고친다(`put`)"""
        self.home: F | None = None
        """도구가 처음 걸려 있던 자세 (책상 좌표): 둘 때 여기로 되돌린다. 물 때마다 도구가 손에 맞춰 끌리므로, 문 자리에 그대로 두면 집고 둘
        때마다 테두리 위에서 옮겨 가 끝내 발이 테두리에서 빠진다 (12-28 리허설: 처음에 3.7 mm 옮겨 앉고 둘째에 떨어졌다)"""
        self.home_held: F | None = None
        """그 자리에서 처음 물었을 때 선 손 (책상 좌표): 둘 때 기움을 여기서 가져온다 (`leaned`)"""
        self.pulls: list[F] = []
        """집고 둘 때마다 잰, 옮기지 않고 물면 도구가 끌릴 양 [mm, 손의 x, y]: 카메라와 손 사이의 틀림이다. 한 번 잰 값은 1 mm쯤 흔들려서
        모아 평균을 쓴다"""
        self.drag = np.zeros(2)
        """다음에 물 때 도구가 끌릴 것으로 보는 양 [mm, 손의 x, y]: `shift`를 한계까지 옮기고도 남은 것이다"""
        self.sag = np.zeros(3)
        """시킨 끝점에서 선 끝점을 뺀 양 [m, 책상 좌표]. 팔은 시킨 자리보다 처져 서고, 도구를 쥐면 더 처진다 (12-28 리허설: 쥔 뒤에
        2.9 mm 더. 집은 자리로 가라고 그대로 시킨 손이 도구를 테두리 밑으로 눌렀다). 풀이로 간 자리에서 재고 (`stood`), 직선으로 갈 곳을
        그만큼 고쳐 시킨다 (`said`): 손이 서는 곳이 가려던 곳이 된다"""
        self.turned: list[float] | None = None
        """머리 위에 선 팔 꼴에서 손목(J6)을 물 각으로 돌린 관절 각"""
        self.out_mm = OUTS_MM[0]
        """그 팔 꼴로 뽑을 길이"""
        self.up_mm = UPS_MM[0]
        """다 뽑고 나서 곧게 올릴 양"""
        self.way_in: list[F] = []
        """문 도구의 끝이 아직 통에서 벗어나지 못했다: 이 자리들을 차례로 지나면 도로 둘 자리다. 이대로 길을 찾아 가면 통을 끌고 간다 (12-28
        실물 run9에서 통을 책상에서 떨어뜨렸다)"""
        self.fits: dict[tuple[int, int, int], tuple[F, F]] = {}
        """쉬는 팔에 맞춰 줄여 둔 통의 상자: (가운데 x, y, 한 변 [mm]) → 두 구석 [mm]"""
        self.looks = 0
        self.reads = True
        """집은 뒤에 표식을 읽는다: 집고 두기만 하는 연습에서는 끈다"""
        self.picked = self.put_back = self.failed = 0
        self.file = (out / "stand.jsonl").open("a", encoding="utf-8")
        fixed = None if table is None else getattr(tool.robot, "fixed", None)
        if fixed is not None:
            fixed.add(
                SCENE
            )  # 통의 상자는 판이 돌아도 책상의 그 자리에 있다 (`tower_table.TurnedRobot.fixed`)

    # ---- 적기 ----

    def row(self, what: str, **more: Any) -> None:
        line = {"what": what, **more}
        self.file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        self.file.flush()

    def told(self) -> dict[str, int]:
        return {"picked": self.picked, "put_back": self.put_back, "failed": self.failed}

    # ---- 팔 ----

    def desk(self, T: F) -> F:
        """판 프로그램이 말한 자세(끝점, 카메라 자리)를 책상(셀) 좌표로."""
        return T if self.table is None else self.table.at().matrix() @ T

    def said(self, T: F) -> Pose:
        """손이 책상(셀) 좌표의 자세 T에 서게, 판 프로그램에 말할 꼴: 직선으로 갈 곳에 쓴다. 처지는 만큼 고쳐 시킨다 (`sag`)."""
        out = T.copy()
        out[:3, 3] += self.sag
        return Pose.from_matrix(
            out if self.table is None else np.linalg.inv(self.table.at().matrix()) @ out
        )

    def stood(self, asked: F, what: str) -> None:
        """풀이로 자세 asked에 가서 선 뒤: 시킨 것과 선 것의 차를 재어 둔다."""
        sag = asked[:3, 3] - self.tcp()[:3, 3]
        far = float(np.linalg.norm(sag)) / MM
        self.row("stood", at=what, sag_mm=np.round(sag / MM, 2).tolist())
        if far > SAG_MM:
            self.tool.note(
                f"거치대: 시킨 자리에서 {far:.1f} mm 떨어져 섰다 ({what}): 처짐으로 보지 않는다"
            )
            sag = np.zeros(3)
        self.sag = sag

    def tcp(self) -> F:
        """지금 끝점 자세 (책상 좌표)."""
        return self.desk(self.tool.robot_tcp())

    def now_deg(self) -> list[float]:
        return [float(v) for v in self.tool.robot.state.controller.q_deg]

    def joints_for(self, T: F, near: Sequence[float]) -> list[float] | None:
        """끝점 자세 T의 풀이 가운데 near에 가장 가까운 관절 각."""
        robot = getattr(self.tool.robot, "raw", self.tool.robot)
        best: tuple[float, list[float]] | None = None
        for q in robot.ik(to_bus_pose(Pose.from_matrix(T)), near_deg=list(near), every=True):
            far = max(abs(a - b) for a, b in zip(q, near, strict=True))
            if best is None or far < best[0]:
                best = (far, list(q))
        return None if best is None else best[1]

    def down_joints(self, x_mm: float, y_mm: float, z_mm: float, j6_deg: float) -> list[float]:
        """그 자리에서 손이 곧게 아래를 보는 관절 각: 책상 오른쪽의 팔 꼴 가운데 J6가 0°에 가장 가까운 것. J6가 j6_deg를 넘는
        것뿐이면 없다."""
        robot = getattr(self.tool.robot, "raw", self.tool.robot)
        near = list(HAND_NEAR_DEG)
        best: tuple[float, list[float]] | None = None
        for turn in (0, 5, -5, 10, -10, 20, -20, 30, -30, 45, -45, 70, -70, 90):
            pose = Pose.from_matrix(down_pose(x_mm, y_mm, z_mm, HAND_YAW_DEG + turn))
            for q in robot.ik(to_bus_pose(pose), near_deg=near, every=True):
                apart_deg = max(abs(a - b) for a, b in zip(q[:5], near[:5], strict=True))
                if apart_deg <= NEAR_DEG and (best is None or abs(q[5]) < best[0]):
                    best = (abs(q[5]), list(q))
        if best is None or best[0] > j6_deg:
            raise Lost(f"({x_mm:.0f}, {y_mm:.0f}, {z_mm:.0f}) 위에서 아래를 보는 자세가 없다")
        return best[1]

    def rest_blocked(self, by: str = CUP) -> str | None:
        """지금 장면의 상자 by(통이나 걸친 도구) 때문에 팔이 쉬는 자세에서 일어나거나 거기 눕지 못하면 그 까닭이다. 움직이지 않고 로봇
        모듈에 묻는다: 팔과 선반과 묶인 선의 모양은 거기에 있다."""
        try:
            done = self.tool.ask(
                Chain(start=Named(name="rest"), steps=[Go(to=Named(name="rest_above"))])
            )
        except (Stopped, Interrupted):
            raise
        except Exception as error:  # 못 물었으면 모른다: 상자를 그대로 둔다
            why = f"{type(error).__name__} {error}"
        else:
            last = done.steps[-1] if isinstance(done, Checked) and done.steps else None
            why = "" if last is None or done.passed else f"{last.why} {last.nearest}"
        return why if by in why else None

    def scene(self, tall: bool) -> None:
        """통을 장면에 넣는다: 길 찾기가 피해 간다. tall이면 걸친 도구까지 덮고, 아니면 통만 덮는다 (손가락이 머리에 들어갈 때와 도구를 쥐고
        있을 때). 아직 통을 못 봤으면 있을 만한 곳을 넉넉히 덮는다.

        걸친 도구를 본 뒤에는 통은 테두리까지만 덮고, 도구는 본 자세대로 좁은 상자로 따로 덮는다 (`slim`). 통 둘레를 걸친 도구의 높이까지 다
        막아 두면 기운 도구나 책상 끝의 통 위에 설 팔의 길이 막힌다 (12-28 리허설 둘: 위팔이 통의 상자에 3 mm 걸려 서지 못했다). 도구가
        어디에 어떻게 걸렸는지 모를 때는 (못 봤다, 사람이 도로 걸쳐 두었다) 통 둘레를 그 높이까지 덮는다.

        상자는 통보다 넉넉해서 쉬는 팔과 겹칠 수 있고, 그러면 팔이 일어나지도 눕지도 못한다 (12-28 리허설 둘: 처음 넣은 상자가 선반과,
        다음에는 아래팔에 묶인 선과 겹쳐 팔이 깨어나지 못했다). 사람이 통을 놓을 때 팔이 거기 쉬고 있었으므로 통이 그 안에 있을 수는 없다:
        쉬는 자세의 길이 막히지 않을 때까지 밑동 쪽 변을 물리고, 길 찾기의 여유만큼 한 번 더 물린다."""
        if self.cup is None:
            (x, y), wide, high = self.near_mm, GUESS_MM[0], GUESS_MM[2]
        else:
            x, y, rim = self.cup
            wide, high = KEEP_OFF_MM, rim + (FOOT_MM + 12.0 if tall else 3.0)
        key = (round(x / 10), round(y / 10), round(wide))
        known = self.fits.get(key)
        half = wide / 2
        lo, hi = (np.array([x, y]) - half, np.array([x, y]) + half) if known is None else known
        asks = (
            tall and not self.tool.holding
        )  # 쥔 도구가 있으면 묻지 않는다: 쉬는 자세의 도구가 먼저 걸려 통이 가려진다
        slim = asks and self.cup is not None and self.seen is not None
        if not slim or known is None:
            self.box(lo, hi, high)
        if asks and known is None:
            why = self.rest_blocked()
            if why is not None:
                fit = self.fit(lo, hi, high, np.array([x, y]))
                if fit is None:
                    self.tool.note(f"거치대: 통의 상자를 물려도 쉬는 자세가 막힌다 ({why})")
                else:
                    lo, hi = fit
                    self.tool.note(
                        f"거치대: 통의 상자를 쉬는 팔에서 물렸다: {np.round(lo).tolist()} ~"
                        f" {np.round(hi).tolist()} mm"
                    )
                self.box(lo, hi, high)
            self.fits[key] = (lo, hi)
        if slim and self.cup is not None and self.seen is not None:
            self.slim(lo, hi, self.cup[2] + 3.0, self.seen)

    def slim(self, lo: F, hi: F, rim: float, seen: Seen) -> None:
        """걸친 도구를 본 뒤의 장면: 통(네모 lo ~ hi)은 테두리 높이 rim까지만 덮고, 도구는 본 자세대로 좁은 상자로 따로 덮는다. 도구의
        상자가 쉬는 팔의 길을 막으면 넉넉한 몫을 줄인다: 도구 자체는 쉬는 팔과 겹칠 수 없다 (팔이 쉬는 동안 사람이 걸쳐 두었다)."""
        for pad in HUNG_PADS_MM:
            self.box(lo, hi, rim, hung_box(seen.T, pad))
            if self.rest_blocked(HUNG) is None:
                return
        self.tool.note("거치대: 걸친 도구의 상자를 줄여도 쉬는 자세가 막힌다")

    def fit(self, lo: F, hi: F, high: float, at: F) -> tuple[F, F] | None:
        """쉬는 자세의 길이 막히지 않게 물린 통의 네모. x 쪽 변만, y 쪽 변만, 두 변을 같이 물려 보고, 되는 것 가운데 통이 있다고 믿는
        자리 at을 가장 넉넉히 덮는 것(같으면 넓은 것)을 고른다. 길 찾기는 검사보다 여유를 더 두므로 된 데서 한 번 더 물린다."""
        best: tuple[tuple[float, float], F, F] | None = None
        for axes in ((0,), (1,), (0, 1)):
            a, b = lo, hi
            for _ in range(FITS):
                smaller = pulled_in(a, b, axes)
                if smaller is None:
                    break
                a, b = smaller
                self.box(a, b, high)
                if self.rest_blocked() is None:
                    a, b = pulled_in(a, b, axes) or (a, b)
                    cover = float(min((at - a).min(), (b - at).min()))
                    score = (cover, float(np.prod(b - a)))
                    if best is None or score > best[0]:
                        best = (score, a, b)
                    break
        return None if best is None else (best[1], best[2])

    def box(self, lo: F, hi: F, high: float, hung: Box | None = None) -> None:
        """책상 위의 네모 (두 구석 [mm])에 높이 high인 통의 상자를 장면에 넣는다. hung은 같이 넣을 걸친 도구의 상자다."""
        T = np.eye(4)
        T[:3, 3] = np.array([*(lo + hi) / 2, high / 2]) * MM
        boxes = {CUP: Box(pose=Pose.from_matrix(T), size_mm=[*(hi - lo).tolist(), high])}
        if hung is not None:
            boxes[HUNG] = hung
        self.tool.ask(SceneSet(group=SCENE, boxes=boxes))

    def cover(self) -> None:
        """빈 손으로 다닐 때: 통과 걸친 도구를 피해 간다."""
        self.scene(tall=True)

    def handed(self) -> None:
        """사람이 도구를 받아 통 위에 도로 걸쳐 두었다 (대충): 어디에 어떻게 걸렸는지는 다시 찾는다. 통은 그 자리에 있다."""
        self.seen = self.home = self.held_at = self.joints = None
        self.cover()

    def uncover(self) -> None:
        """장면에서 통을 뺀다: 사람이 그 둘레에서 도구를 끼워 주거나, 쥔 도구의 끝이 통 속으로 들어간다."""
        self.tool.ask(SceneSet(group=SCENE))

    def close(self) -> None:
        """통 위에서 손가락을 모은다: 물려 있던 도구는 통에 걸린다. 사람이 잡기를 기다리지 않는다."""
        tool = self.tool
        tool.caught = True
        try:
            tool.ask(Grip(action="move", width_mm=0.0))
        finally:
            tool.caught = False
        tool.on = False
        if tool.world is not None:
            tool.world.tip = None

    # ---- 보기 ----

    def look(
        self, tag: str, hint: F | None, aim: F | None = None, range_mm: float = RANGE_MM
    ) -> Seen | None:
        """선 자리에서 깊이 장을 찍어 도구를 찾는다. 턱까지 읽힐 때까지 노출을 바꿔 본다. 찍은 장에 찾은 것을 그려 남긴다."""
        tool = self.tool
        tool.settle()
        best: Seen | None = None
        for us in dict.fromkeys((tool.near_us, *EXPOSURES_US)):
            self.looks += 1
            name = f"{self.looks:03d}-{tag}-{us / 1e3:.0f}ms"
            tool.expose(us)
            shots = tool.sight.shots(SHOTS, f"tool/stand/{name}")
            T_cam = self.desk(shots.T_cam)
            points = td.cell_points(median_depth(shots.depths), shots.K, T_cam)
            seen = find(points, T_cam[:3, 3] / MM, hint, range_mm=range_mm)
            told = None if seen is None else seen.told()
            self.row("look", tag=name, points=len(points), seen=told)
            try:
                picture = draw(shots.images[-1], shots.K, T_cam, seen, aim, self.tcp())
                overlay.save(self.out / "stand" / f"{name}.jpg", picture)
            except Exception as error:  # 그림이 없어도 판은 이어 간다
                tool.note(f"거치대: 그림을 못 남겼다 ({type(error).__name__} {error})")
            if seen is not None and (best is None or grade(seen) > grade(best)):
                best = seen
            if best is not None and best.open and best.sure:
                break
        if best is not None:
            self.check(tag, best)
        return best

    def check(self, tag: str, seen: Seen) -> None:
        """리허설: 잰 도구가 참값과 얼마나 다른지 적는다."""
        world = self.tool.world
        rack = None if world is None else getattr(world, "rack", None)
        if rack is not None and rack.hung is not None:
            far, turn = apart(seen.T, rack.hung)
            self.tool.note(f"[참] 거치대 {tag}: 잰 도구가 참값과 {far:.1f} mm, {turn:.1f}° 다르다")

    def found(self, seen: Seen) -> None:
        """본 도구와, 그 발이 앉은 통을 적어 둔다."""
        self.seen = seen
        foot = (seen.T[:3, 3] + seen.T[:3, 2] * FOOT_MM * MM) / MM
        self.cup = (float(foot[0]), float(foot[1]), float(foot[2]))

    def search(self) -> Seen:
        """멀리서 찾는다: 있을 만한 자리 위에서 보고, 없거나 덜 읽혔으면 (홈이 안 보이거나 턱이 안 읽혔다) 옆으로 옮겨 다른 쪽에서 본다.
        끝내 덜 읽힌 것뿐이면 그 가운데 가장 믿을 만한 것을 낸다: 가까이서 다시 재고, 거기서도 안 읽히면 넣지 않는다 (`pick`)."""
        tool = self.tool
        best: Seen | None = None
        a = math.radians(HAND_YAW_DEG)
        way = np.array([math.cos(a), math.sin(a)])
        x, y = self.near_mm if self.cup is None else self.cup[:2]
        spots = [np.array([x, y]) + way * shift for shift in FAR_SHIFTS_MM]
        spots += [np.array(at) for at in SWEEP_MM]
        stood: list[F] = []
        for k, at in enumerate(spots):
            if any(float(np.linalg.norm(at - was)) < SWEEP_NEAR_MM for was in stood):
                continue  # 거기서는 벌써 봤다
            why: Exception | None = None
            for z in FAR_MM:
                try:
                    q = self.down_joints(float(at[0]), float(at[1]), z, 180.0)
                    tool.ask(PathTo(to=Joints(q_deg=q)))
                except (Lost, Blocked) as error:
                    why = error
                    continue
                why = None
                break
            if why is not None:
                tool.note(f"거치대: 찾으러 설 자리 {k}에 못 섰다 ({why})")
                continue
            stood.append(at)
            seen = self.look(f"far{k}", None, range_mm=FAR_RANGE_MM)
            if seen is not None and (best is None or grade(seen) > grade(best)):
                best = seen
            if best is not None and best.open and best.sure:
                break
            if seen is not None:
                tool.note(f"거치대: 덜 읽혔다: 다른 쪽에서 더 본다 {seen.told()}")
        if best is None:
            raise Lost("통 위의 도구가 보이지 않는다")
        tool.note(f"거치대: 도구를 찾았다 {best.told()}")
        return best

    def stand_over(self, seen: Seen) -> Seen:
        """도구 축 위(머리에서 PRE_MM)에 서서 다시 잰다. 선 자리에서 잰 것이 앞에서 잰 것과 맞을 때까지 고쳐 선 뒤, 손목을 물 각으로
        돌린다."""
        tool = self.tool
        for k in range(LOOKS):
            self.found(seen)
            self.scene(tall=True)
            self.flip = self.go_over(seen)
            self.stood(grip_pose(seen.T, PRE_MM, self.flip), f"near{k}")
            again = self.look(f"near{k}", seen.T, self.aim(seen))
            if again is None:
                raise Lost("가까이서 보니 도구가 안 보인다")
            if not again.sure and seen.sure:
                # 가까이서는 턱이 덜 읽힐 수 있다: 넓은 쪽은 앞에서 읽은 것을 쓴다
                again = replace(again, T=_with_wide(again.T, seen.T), ledges=seen.ledges)
            far, turn = apart(seen.T, again.T)
            tool.note(
                f"거치대: 축 위에서 다시 쟀다 ({k + 1}번째): 앞과 {far:.1f} mm, {turn:.1f}° 다르다"
                f" {again.told()}"
            )
            seen = again
            if far <= SAME_MM and turn <= SAME_DEG:
                self.found(seen)
                self.turn_in(seen)
                return seen
        raise Lost("다시 잴 때마다 자리가 달라진다")

    def turn_in(self, seen: Seen) -> None:
        """머리 위에 선 채 손목을 물 각으로 돌린다: 다시 잰 자리에 맞춰 선다."""
        assert self.turned is not None
        T = grip_pose(seen.T, PRE_MM, self.flip)
        self.tool.ask(PathTo(to=Joints(q_deg=self.joints_for(T, self.turned) or self.turned)))
        self.stood(T, "over")

    def unturn(self) -> None:
        """선 자리에서 손목만 0°로 돌려 그리퍼를 카메라 앞에서 치운다. 못 돌리면 선 대로 본다."""
        try:
            self.tool.ask(PathTo(to=Joints(q_deg=[*self.now_deg()[:5], 0.0])))
        except (Blocked, Refused) as error:
            self.tool.note(f"거치대: 손목을 못 돌렸다: 선 대로 본다 ({error})")

    def reach(self, q: list[float], seen: Seen, flip: bool) -> str:
        """그 팔 꼴로 머리 위에서 넣고 축을 따라 다 뽑는 직선이 이어지는지 움직이지 않고 묻는다: 되면 빈 글이고, 뽑을 길이를 `out_mm`에
        둔다. 팔이 닿는 끝에 가까운 꼴에서는 뽑다가 길이 끊긴다."""

        def plain(T: F) -> Pose:
            """처짐을 고치지 않은, 판 프로그램에 말할 꼴."""
            at = T if self.table is None else np.linalg.inv(self.table.at().matrix()) @ T
            return Pose.from_matrix(at)

        why = ""
        for out, up in itertools.product(OUTS_MM, UPS_MM):
            ways = [grip_pose(seen.T, mm, flip) for mm in (-PRESS_MM, out)]
            ways.append(raised(ways[1], up))
            try:
                done = self.tool.ask(
                    Chain(start=Joints(q_deg=q), steps=[Line(to=plain(T)) for T in ways])
                )
            except (Stopped, Interrupted):
                raise
            except Exception as error:  # 못 물었으면 모른다: 해 본다
                self.tool.note(f"거치대: 넣고 뽑을 길을 못 물었다 ({type(error).__name__} {error})")
                self.out_mm, self.up_mm = out, up
                return ""
            if not isinstance(done, Checked) or done.passed:
                self.out_mm, self.up_mm = out, up
                return ""
            last = done.steps[-1] if done.steps else None
            what = ("넣기", f"{out:.0f} mm 뽑기", f"{up:.0f} mm 올리기")[
                max(len(done.steps), 1) - 1
            ]
            why = f"{what}: {'' if last is None else f'{last.why} {last.nearest}'}"
        return why

    def go_over(self, seen: Seen) -> bool:
        """도구 축 위(머리에서 PRE_MM)에 손목(J6)만 0°로 두고 선다: 물 각으로 돌린 그리퍼는 머리를 가린다 (12-28 실물의 가까운 장들).
        카메라는 J6보다 앞의 링크에 붙어 있어, 나중에 손목만 돌려도 본 자리는 그대로다. 물 각의 관절은 `turned`에 둔다.

        손가락은 두 쪽으로 넣을 수 있고 (반 바퀴 돌린 손) 팔 꼴도 여럿이다: 넣고 뽑는 길이 끝까지 이어지는 꼴 가운데 지금에 가까운 것부터 가
        보고, 길이 막히면 다음 꼴로 간다 (12-28 리허설: 가장 가까운 풀이 하나만 해 보다가, 그 꼴에서 아래팔의 선과 그리퍼가 겹쳐 서지
        못했다). 선 쪽(반 바퀴 돌렸는지)을 낸다."""
        robot = getattr(self.tool.robot, "raw", self.tool.robot)
        near = self.now_deg()
        ways: list[tuple[float, bool, list[float]]] = []
        for flip in (False, True):
            pose = to_bus_pose(Pose.from_matrix(grip_pose(seen.T, PRE_MM, flip)))
            for q in robot.ik(pose, near_deg=list(near), every=True):
                far = max(abs(a - b) for a, b in zip(q[:5], near[:5], strict=True))
                ways.append((far + 0.3 * abs(q[5]), flip, [float(v) for v in q]))
        if not ways:
            raise Lost(f"도구 축 위에 설 풀이가 없다 (기움 {seen.tilt_deg:.0f}°)")
        ways = sorted(ways, key=lambda w: w[0])[:WAYS]
        self.scene(tall=False)  # 넣고 뽑을 때의 장면이다
        clear, cut = [], ""
        for way in ways:
            if why := self.reach(way[2], seen, way[1]):
                cut = why
            else:
                clear.append((*way, self.out_mm, self.up_mm))
        self.scene(tall=True)
        if not clear:
            raise Lost(f"넣고 뽑을 길이 이어지는 팔 꼴이 없다 ({cut})")
        stuck: Blocked | None = None
        for _, flip, q, out, up in clear:
            try:
                self.tool.ask(PathTo(to=Joints(q_deg=[*q[:5], 0.0])))
            except Blocked as error:
                stuck = error
                continue
            self.turned, self.out_mm, self.up_mm = q, out, up
            return flip
        assert stuck is not None
        raise stuck

    def aim(self, seen: Seen, back_mm: float = 0.0) -> F:
        """잰 도구를 물 끝점 자세: `shift`만큼 옮긴다."""
        T = grip_pose(seen.T, back_mm, self.flip)
        T[:3, 3] += (T[:3, 0] * self.shift[0] + T[:3, 1] * self.shift[1]) * MM
        return T

    def picture(self, file: Path, us: float | None = None) -> None:
        """곁에 물을 때의 그림: 지금 장에 잰 머리와 손가락이 들어갈 자리."""
        tool = self.tool
        if us is not None:
            tool.expose(us)
        shots = tool.sight.shots(1, f"tool/ask/{file.stem}")
        aim = None if self.seen is None else self.aim(self.seen)
        picture = draw(
            shots.images[-1], shots.K, self.desk(shots.T_cam), self.seen, aim, self.tcp()
        )
        overlay.save(file, picture)

    def confirm(self) -> bool:
        """처음 잰 머리는 넣기 전에 곁에 그림으로 묻는다. 곁에서 답했으면 참이다: 그렇게 넣어 물리면 그 뒤로는 묻지 않는다 (`pick`)."""
        tool = self.tool
        if SCENE in tool.proven:
            return False
        words = {
            "go": "잰 대로 넣는다",
            "nudge": "더 옮겨 넣는다: 그림의 위쪽, 오른쪽으로 [mm]",
            "hand": "사람 손으로 받는다",
        }
        what = (
            "거치대: 처음 잰 머리다 (초록 네모가 머리, 빨간 동그라미가 손가락이 들어갈 자리, 파란 십자가"
            " 지금 손가락 끝)"
        )
        drawn, tool.desk.draw = tool.desk.draw, self.picture
        try:
            answer = tool.desk.ask(what, words, "go")
        finally:
            tool.desk.draw = drawn
        if answer.word == "hand":
            raise Lost("곁에서 사람 손으로 받으라고 했다")
        if answer.word == "nudge":
            self.shift = self.shift + np.array([*answer.values, 0.0, 0.0][:2])
        return answer.given

    # ---- 집기 ----

    def insert(self, seen: Seen) -> bool:
        """선 자리에서 잰 홈으로 곧게 넣어 벌려 문다. 못 넣거나 못 물면 손가락을 모아 도로 물러나고 거짓이다."""
        tool = self.tool
        back = self.said(self.tcp())
        self.scene(tall=False)  # 손가락이 머리 속으로 들어간다
        to = self.said(self.aim(seen, -PRESS_MM))
        g = tool.ask(
            GuardedLine(to=to, speed_mm_s=IN_MM_S, load_change_percent=GUARD_PERCENT, exit_to=back)
        )
        assert isinstance(g, Guarded)
        at = self.desk(g.tcp.to_matrix())[:3, 3]
        deep = float((at - seen.T[:3, 3]) @ seen.T[:3, 2]) / MM
        self.row("insert", deep_mm=round(deep, 1), tripped=g.tripped, load=g.load_change_percent)
        tool.note(f"거치대: 홈에 넣었다: 머리 윗면 밑으로 {deep:.1f} mm, 지킴이 {g.tripped}")
        held = False
        if deep >= SHALLOW_MM:
            tool.on = True
            grip = tool.ask(Grip(action="expand", width_mm=20.0))
            assert isinstance(grip, Gripped)
            held = grip.holding
            self.row("grip", holding=grip.holding, width_mm=round(grip.width_mm, 1))
            tool.note(f"거치대: 벌려 잡기: 쥠 {grip.holding}, 폭 {grip.width_mm:.1f} mm")
        if held:
            return True
        self.close()
        tool.ask(Line(to=back, speed_mm_s=OUT_MM_S))
        return False

    def marks_at(self) -> Iterator[list[float]]:
        """표식을 읽을 자리들의 관절 각: 통에서 떨어진 책상 위, J6가 0° 둘레. 앞의 것부터 서 본다."""
        assert self.cup is not None
        foot = np.array(self.cup[:2])
        z = LENGTH_MM - TCP_IN_MM + MARKS_TIP_MM
        spots = [np.array(self.near_mm)]
        ways = ((-0.6, 0.8), (0.0, 1.0), (-1.0, 0.0), (0.7, 0.7))
        spots += [foot + MARKS_AWAY_MM * np.array(v) for v in ways]
        for at in spots:
            if float(np.linalg.norm(at - foot)) < MARKS_AWAY_MM - 1.0:
                continue
            try:
                yield self.down_joints(float(at[0]), float(at[1]), z, MARKS_J6_DEG)
            except Lost:
                continue

    def pick(self) -> bool:
        """통 위의 도구를 집는다. 참이면 도구를 물어 장면에 붙이고 표식까지 읽은 뒤다. 거짓이면 손을 통 위에서 뺀 뒤다: 드물게, 뽑은 뒤에
        장면에 붙이지 못했으면 도구가 손에 남아 있다 (`ToolArm.on`)."""
        tool = self.tool
        self.held_at = self.joints = None
        if self.seen is None:
            self.home = None  # 어디에 걸려 있는지 모른다: 찾은 데가 새 자리다
        try:
            tool.ask(Grip(action="move", width_mm=0.0))
            try:
                seen = self.search()
            except Lost:
                if self.seen is None:
                    raise
                tool.note("거치대: 멀리서는 안 보인다: 두었던 자리 위에서 가까이 다시 본다")
                seen = self.seen
            for attempt in range(TRIES):
                seen = self.stand_over(seen)
                if not (seen.open and seen.sure):
                    # 머리의 옆면이나 턱을 윗면으로 읽었을 수 있다: 손가락을 대면 도구를 통에서 밀어 떨어뜨린다
                    raise Lost(f"머리의 홈이나 넓은 쪽이 읽히지 않는다: 넣지 않는다 {seen.told()}")
                told = self.confirm()
                if self.insert(seen):
                    if told:
                        tool.proven.add(SCENE)
                    break
                tool.note(f"거치대: 못 물었다 ({attempt + 1}번째): 다시 재어 넣는다")
            else:
                raise Lost(f"{TRIES}번 넣었지만 물지 못했다")
            held = self.tcp()
            if self.home is None or apart(self.home, seen.T)[0] > HOME_MM:
                # 처음 본 자리다 (또는 누가 옮겨 놓았다)
                self.home, self.home_held = seen.T.copy(), held.copy()
            self.held_at, self.joints = held, self.now_deg()
            out = held.copy()
            out[:3, 3] -= out[:3, 2] * self.out_mm * MM
            self.way_in = [held]
            tool.ask(Line(to=self.said(out), speed_mm_s=OUT_MM_S))
            self.way_in = [out, held]
            self.lift(out)
            self.way_in = []
            tool.attach()
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            self.failed += 1
            self.row("pick", ok=False, why=f"{type(error).__name__} {error}")
            tool.note(f"거치대: 스스로 집지 못했다 ({type(error).__name__} {error})")
            self.give_up()
            return False
        self.picked += 1
        self.row("pick", ok=True, held_at=np.round(held, 4).tolist(), joints=self.joints)
        tool.note("거치대: 도구를 스스로 집었다")
        self.read_marks()
        return True

    def lift(self, out: F) -> None:
        """다 뽑은 자리(out)에서 곧게 올린다. 미리 물은 높이가 안 닿으면 덜 올린다: 막힌 직선은 팔이 움직이기 전에 답이 온다."""
        ups = [self.up_mm, *(u for u in UPS_MM if u < self.up_mm)]
        for k, up in enumerate(ups):
            try:
                self.tool.ask(Line(to=self.said(raised(out, up)), speed_mm_s=OUT_MM_S))
            except Blocked:
                if k == len(ups) - 1:
                    raise
                continue
            self.up_mm = up
            return

    def read_marks(self) -> None:
        """쥔 도구의 표식을 통에서 떨어진 책상 위에서 읽는다. 집고 두기만 하는 연습이면 읽지 않는다 (`reads`)."""
        if not self.reads:
            return
        tool = self.tool
        j6 = self.now_deg()[5]
        why: Exception | None = Lost("표식을 읽을 자리가 없다")
        for q in self.marks_at():
            try:
                tool.path_to(q)
            except (Blocked, Refused) as error:
                why = error
                continue
            j6, why = q[5], None
            break
        if why is not None:
            tool.note(f"거치대: 표식을 읽을 자리에 못 섰다: 선 자리에서 읽는다 ({why})")
        tool.find_marks(j6)

    def give_up(self) -> None:
        """집다가 그만둔다. 아직 통 위에서 물고 있으면 손가락을 모아 통에 두고, 손을 위로 뺀다. 뽑다가 막혔으면 들어온 축으로 도로 내려서
        둔다. 다 뽑았으면 모으지 않는다 (떨어진다): 도구는 손에 남고 부른 쪽이 돌려준다."""
        tool = self.tool
        try:
            if tool.on and self.held_at is not None:
                tcp = self.tcp()
                lifted = float((self.held_at[:3, 3] - tcp[:3, 3]) @ self.held_at[:3, 2]) / MM
                if lifted > SHORT_MM and not self.way_in:
                    return
                if lifted > SHORT_MM:
                    tool.note(f"거치대: {lifted:.0f} mm 뽑다가 막혔다: 온 길로 도로 내려 둔다")
                    *before, last = self.way_in
                    for T in before:
                        tool.ask(Line(to=self.said(T), speed_mm_s=IN_MM_S))
                    g = tool.ask(
                        GuardedLine(
                            to=self.said(last),
                            speed_mm_s=IN_MM_S,
                            load_change_percent=GUARD_PERCENT,
                            exit_to=self.said(self.tcp()),
                        )
                    )
                    assert isinstance(g, Guarded)
                    gone = last[:3, 3] - self.desk(g.tcp.to_matrix())[:3, 3]
                    short = float(gone @ last[:3, 2]) / MM
                    self.row("lower", short_mm=round(short, 1), tripped=g.tripped)
                    if short > LET_MM:
                        tool.note(f"거치대: {short:.0f} mm 위에서 걸렸다: 놓지 않고 쥐고 있는다")
                        return
            if tool.on:
                self.close()
            self.way_in = []
            self.held_at = self.joints = None
            tcp = self.tcp()
            if self.seen is not None:
                # 손가락이 머리 가까이에 있으면 도구 축 뒤로 뺀다
                above = float((self.seen.T[:3, 3] - tcp[:3, 3]) @ self.seen.T[:3, 2]) / MM
                beside = float(np.linalg.norm((tcp[:3, 3] - self.seen.T[:3, 3])[:2])) / MM
                if above < PRE_MM - TCP_IN_MM - 1.0 and beside < HINT_MM:
                    tcp[:3, 3] -= tcp[:3, 2] * (PRE_MM - TCP_IN_MM - above) * MM
                    tool.ask(Line(to=self.said(tcp), speed_mm_s=OUT_MM_S))
            self.scene(tall=True)
        except (Stopped, Interrupted):
            raise
        except (Blocked, Refused) as error:
            tool.note(f"거치대: 손을 빼지 못했다 ({error})")

    # ---- 두기 ----

    def put(self) -> bool:
        """스스로 집은 도구를 집은 자리에 도로 둔다. 참이면 도구는 통 위에 있고 손은 비어 물러나 있다. 거짓이면 도구는 아직 손에 있다."""
        tool = self.tool
        if self.held_at is None or self.joints is None or not tool.on:
            return False
        release, moved = self.held_at.copy(), np.zeros(2)
        try:
            if self.home is not None and self.seen is not None:
                if self.home_held is not None:
                    # 기움은 처음 물었을 때의 것으로 둔다: 도구가 그렇게 걸려 있었으니 그대로 들어간다. 물 때마다 새로 잰 기움은 1 ~ 5° 흔들려,
                    # 가는 끝이 통의 안벽에 먼저 닿아 20 mm 위에서도 섰다 (12-29 시험)
                    release = leaned(release, self.home_held)
                # 처음 걸려 있던 자리로 되돌린다: 집기 전에 본 자리가 거기서 벗어난 양에서, 물 때 끌렸을 양을 뺀다. 테두리 위에서 옆으로만 옮긴다
                way = self.home[:3, 3] - self.seen.T[:3, 3] - release[:3, :2] @ self.drag * MM
                way[2] = 0.0
                far = float(np.linalg.norm(way)) / MM
                if far > HOME_MM:
                    way = way * (HOME_MM / far)
                release[:3, 3] += way
                moved = release[:3, :2].T @ way / MM
            out = release.copy()
            out[:3, 3] -= out[:3, 2] * self.out_mm * MM
            # 팔이 닿는 끝에서는 집을 때 올라간 높이가 조금 옮긴 자리에서 안 닿기도 한다: 덜 올라간 데로 돌아온다
            high, q = out, None
            for up in [self.up_mm, *(u for u in UPS_MM if u < self.up_mm)]:
                high = raised(out, up)
                q = self.joints_for(high, self.joints)
                if q is not None:
                    break
            if q is None:
                raise Lost("통 위로 돌아갈 풀이가 없다")
            self.scene(tall=False)
            tool.path_to(q)
            self.stood(high, "put")  # 도구를 쥔 팔은 집을 때보다 더 처져 선다
            self.uncover()  # 도구 끝이 통 속으로 들어간다
            back, to = self.said(out), self.said(release)
            tool.ask(Line(to=back, speed_mm_s=OUT_MM_S))
            g = tool.ask(
                GuardedLine(
                    to=to, speed_mm_s=IN_MM_S, load_change_percent=GUARD_PERCENT, exit_to=back
                )
            )
            assert isinstance(g, Guarded)
            gone = (release[:3, 3] - self.desk(g.tcp.to_matrix())[:3, 3]) @ release[:3, 2]
            short = float(gone) / MM
            self.row(
                "put",
                short_mm=round(short, 1),
                tripped=g.tripped,
                load=g.load_change_percent,
                moved=np.round(moved, 2).tolist(),
            )
            tool.note(
                f"거치대: 둘 자리의 {short:.1f} mm 위까지 내렸다 (지킴이 {g.tripped}, 집은 자리에서"
                f" ({moved[0]:+.1f}, {moved[1]:+.1f}) mm 옮긴 곳)"
            )
            if short > LET_MM:
                tool.ask(Line(to=back, speed_mm_s=OUT_MM_S))
                tool.ask(Line(to=self.said(high), speed_mm_s=OUT_MM_S))
                self.scene(tall=False)
                raise Lost(f"집은 자리보다 {short:.0f} mm 위에서 걸렸다: 통이 옮겨진 것 같다")
            self.close()
            tool.forget()
            away = self.tcp()
            away[:3, 3] -= away[:3, 2] * PRE_MM * MM
            tool.ask(Line(to=self.said(away), speed_mm_s=OUT_MM_S))
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            self.failed += 1
            self.row("put", ok=False, why=f"{type(error).__name__} {error}")
            tool.note(f"거치대: 스스로 두지 못했다 ({type(error).__name__} {error})")
            return False
        grip, before = release, self.seen
        self.held_at = self.joints = None
        self.put_back += 1
        self.row("put", ok=True)
        tool.note("거치대: 도구를 스스로 도로 두었다")
        try:
            self.unturn()
            again = None if before is None else self.look("put", before.T)
            if again is None or before is None:
                tool.note("거치대: 두고 나서 보니 도구가 안 보인다: 다음에는 처음부터 찾는다")
                self.seen = self.home = None
            else:
                # 물 때 손이 도구와 어긋나 있으면 도구가 손에 맞춰 끌린다. 집기 전과 둔 뒤에 같은 자리에서 본 차에서 일부러 옮긴 양을 빼면
                # 그 끌린 양이다: 다음에는 그만큼 옮겨 물어 끌리지 않게 한다
                walk = grip[:3, :2].T @ (again.T[:3, 3] - before.T[:3, 3]) / MM
                drag = walk - moved
                if short <= SLID_MM:
                    self.pulls.append(drag - self.shift)
                pull = np.mean(self.pulls[-PULLS:], axis=0) if self.pulls else -self.shift
                self.shift = np.clip(-pull, -WALK_MM, WALK_MM)
                self.drag = pull + self.shift  # 한계에 걸려 다 못 옮긴 만큼은 다음에도 끌린다
                self.row(
                    "walk",
                    mm=np.round(walk, 2).tolist(),
                    drag=np.round(drag, 2).tolist(),
                    shift=np.round(self.shift, 2).tolist(),
                )
                tool.note(
                    f"거치대: 둔 도구가 집기 전보다 ({walk[0]:+.1f}, {walk[1]:+.1f}) mm 옮겨 앉았다"
                    f" (물 때 끌린 양 ({drag[0]:+.1f}, {drag[1]:+.1f}) mm): 다음에는"
                    f" ({self.shift[0]:+.1f}, {self.shift[1]:+.1f}) mm 옮겨 문다"
                )
                self.found(again)
            self.scene(tall=True)
        except (Stopped, Interrupted):
            raise
        except Exception as error:  # 도구는 이미 손을 떠났다
            tool.note(f"거치대: 두고 나서 다시 보지 못했다 ({type(error).__name__} {error})")
        return True


def _with_wide(T: F, wide_from: F) -> F:
    """자세 T의 축과 자리는 그대로 두고, 넓은 쪽(x)만 wide_from의 것으로 맞춘다."""
    z = T[:3, 2]
    x = wide_from[:3, 0] - z * float(wide_from[:3, 0] @ z)
    out = T.copy()
    out[:3, 0] = x / np.linalg.norm(x)
    out[:3, 1] = np.cross(z, out[:3, 0])
    return out
