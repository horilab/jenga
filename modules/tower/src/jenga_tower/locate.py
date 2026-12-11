"""탑 찾기 (2026-12-12): 본 블록들로 탑 가운데와 방향을 푼다.

사람도 탑을 쌓는다 (12-12 실물 판 1: 사용자가 다시 쌓은 탑을 지난 판의 트윈으로 읽었다, "다시 쌓는다고 탑을 인식
못하면 되겠냐고"). 판과 차례는 로봇이 탑을 보는 것으로 시작하고, 값 파일의 탑 자리(`[tower]`)는 처음 어림으로만 쓴다.

- 층: 블록 가운데 높이로 센다 (층 L의 가운데는 두께 × (L − 0.5)).
- 방향: 블록마다 길이 방향 각을 층의 짝홀로 맞추고(짝수 층은 90° 뺀다) 180° 둘레로 모은다 (각을 두 배 해 평균, 남은 차가
  YAW_OUTLIER 넘는 블록은 빼고 다시). 180° 차이 나는 두 답 가운데 어림 방향에 가까운 쪽을 고른다: 자리 −1·+1과 끝면 쪽의
  약속이 바뀌지 않게.
- 가운데: 블록은 길이 방향으로 밀려 나올 수 있어(나온 길이) 그 쪽 자리로는 가운데를 잡지 못한다. 자리 사이 방향(across)으로만
  잰다: 홀수 층 블록이 한 축을, 짝수 층 블록이 다른 축을 잡는다. 블록마다 가장 가까운 자리(−1, 0, 1)에 짝짓고 가운데를 최소
  제곱으로 푸는 것을 되풀이한다. 남은 차가 OUTLIER 넘는 블록(탑 위에 놓인 것, 탑 밖의 것)은 뺀다. 짝홀 층 블록이 둘 다
  없으면 가운데의 한 축을 모르니 None이다.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from jenga_msgs import Block
from jenga_tower.params import JengaParams, TowerPlace

UPRIGHT = math.cos(math.radians(20.0))
"""블록 z 축과 셀 z의 코사인이 이것 넘어야 누운 블록이다"""
LEVEL = 0.004
"""블록 가운데 높이가 층 가운데에서 이만큼 [m] 안이어야 그 층의 블록이다"""
YAW_OUTLIER = math.radians(8.0)
"""방향을 모을 때 남은 차가 이것 넘는 블록은 뺀다"""
OUTLIER = 0.008
"""가운데를 풀 때 자리 사이 방향의 남은 차가 이것 [m] 넘는 블록은 뺀다 (블록 틈 1 mm, 인식 1 ~ 2 mm)"""
MIN_CONFIDENCE = 0.3
"""이만큼 넘게 믿는 블록만 쓴다"""


@dataclass(frozen=True)
class Located:
    """푼 탑 자리와 그 맞춤."""

    place: TowerPlace
    rms_mm: float
    """쓴 블록의 자리 사이 방향 남은 차의 제곱 평균 [mm]"""
    used: int
    odd: int
    """쓴 블록 가운데 홀수 층 수"""
    even: int
    yaw_spread_deg: float
    """쓴 블록 방향의 남은 차 제곱 평균 [°]"""

    def params(self, params: JengaParams) -> JengaParams:
        """이 자리의 탑으로 바꾼 값 (`TowerGeometry(...)`에 넣는다)."""
        return replace(params, tower=self.place)


def place_frame(place: TowerPlace) -> np.ndarray:
    """탑 자리의 좌표계 (4 × 4, 셀): 가운데 바닥이 원점, x가 홀수 층 블록의 길이 방향, z가 위."""
    c, s = math.cos(place.yaw), math.sin(place.yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = place.center
    return T


def carried(old: TowerPlace, new: TowerPlace) -> np.ndarray:
    """탑이 old에서 new로 옮겨질 때 탑에 붙은 것이 옮겨지는 변환 (4 × 4, 셀 → 셀)."""
    return place_frame(new) @ np.linalg.inv(place_frame(old))


def moved_by(old: TowerPlace, new: TowerPlace) -> tuple[float, float]:
    """두 탑 자리의 가운데 거리 [m]와 방향 차 [rad] (180° 둘레)."""
    d = float(np.hypot(new.center[0] - old.center[0], new.center[1] - old.center[1]))
    return d, abs(_wrap_half(new.yaw - old.yaw))


@dataclass(frozen=True)
class _Seen:
    xy: np.ndarray
    layer: int
    theta: float
    """층의 짝홀로 맞춘 방향 [rad] (180° 둘레)"""


def _wrap_half(a: float) -> float:
    """각을 (−90°, 90°]로 (180° 둘레의 차)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def locate_tower(
    params: JengaParams, blocks: list[Block], guess: TowerPlace | None = None
) -> Located | None:
    """본 블록(셀 좌표)으로 탑 자리를 푼다. guess(없으면 값 파일의 자리)는 180° 둘레의 방향 고르기와 층 수에만 쓴다."""
    guess = params.tower if guess is None else guess
    t, w = params.block.thickness, params.block.width
    seen: list[_Seen] = []
    for b in blocks:
        if b.confidence <= MIN_CONFIDENCE:
            continue
        T = b.pose.to_matrix()
        if abs(T[2, 2]) < UPRIGHT:
            continue
        z = float(T[2, 3])
        layer = round(z / t + 0.5)
        if layer < 1 or abs(z - t * (layer - 0.5)) > LEVEL:
            continue
        a = math.atan2(T[1, 0], T[0, 0])
        seen.append(_Seen(T[:2, 3].copy(), layer, a - (0.0 if layer % 2 else math.pi / 2)))
    if len(seen) < 3:
        return None

    keep = seen
    yaw = 0.0
    for _ in range(3):
        s = sum(math.sin(2 * b.theta) for b in keep)
        c = sum(math.cos(2 * b.theta) for b in keep)
        yaw = 0.5 * math.atan2(s, c)
        near = [b for b in seen if abs(_wrap_half(b.theta - yaw)) <= YAW_OUTLIER]
        if len(near) < 3:
            return None
        keep = near
    yaw = guess.yaw + _wrap_half(yaw - guess.yaw)  # 180° 둘레의 답 가운데 어림에 가까운 것

    def across(layer: int) -> np.ndarray:
        cy, sy = math.cos(yaw), math.sin(yaw)
        axis = np.array([cy, sy]) if layer % 2 else np.array([-sy, cy])
        return np.array([-axis[1], axis[0]])

    center = np.median(np.array([b.xy for b in keep]), axis=0)
    used: list[tuple[_Seen, float]] = []
    for _ in range(6):
        rows, rhs, used = [], [], []
        for b in keep:
            a = across(b.layer)
            p = float(a @ b.xy)
            index = max(-1, min(1, round((p - float(a @ center)) / w)))
            r = p - float(a @ center) - w * index
            if abs(r) > OUTLIER:
                continue
            rows.append(a)
            rhs.append(p - w * index)
            used.append((b, r))
        odd = sum(1 for b, _ in used if b.layer % 2)
        if odd == 0 or odd == len(used):
            return None
        new, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        done = float(np.linalg.norm(new - center)) < 1e-5
        center = new
        if done:
            break
    res = []
    for b, _ in used:
        a = across(b.layer)
        p = float(a @ b.xy)
        index = max(-1, min(1, round((p - float(a @ center)) / w)))
        res.append(p - float(a @ center) - w * index)
    odd = sum(1 for b, _ in used if b.layer % 2)
    spread = math.sqrt(sum(_wrap_half(b.theta - yaw) ** 2 for b, _ in used) / len(used))
    return Located(
        TowerPlace(center=(float(center[0]), float(center[1])), yaw=yaw, layers=guess.layers),
        math.sqrt(float(np.mean(np.square(res)))) * 1e3,
        len(used),
        odd,
        len(used) - odd,
        math.degrees(spread),
    )
