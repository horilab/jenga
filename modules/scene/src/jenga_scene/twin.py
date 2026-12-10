"""트윈 옮김 받기 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번, 0006의 1 "장면의 탑은 동작 직전 가까운 보기대로"): 장
하나로 맞춘 트윈 옮김(`jenga_msgs.TwinFix`, 인식의 `jenga_perception.twin`)을 장면 블록에 더한다. 계산만 한다.

장이 잡아 준 쪽만 옮긴다: 맞춘 점의 법선 n nᵀ 평균(`TwinFix.normals`)의 고유 쪽 가운데, 그 쪽을 잡아 준 점(고유값 ×
점 수)이 support_min 넘는 쪽의 성분만 더하고, 나머지 쪽은 그대로 둔다 (탑 옆면 하나만 본 장은 그 법선 쪽만 고친다). 팔 자세마다 틀어짐이 달라
(12-10 먼 보기 여섯 장이 서로 ±3.5 mm) 이 고침은 그 보기 둘레의 동작에 쓰는 것이다: 흐름이 동작 바로 앞의 보기로
다시 고친다.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from horilab_msgs import Pose
from jenga_msgs import SceneState, TwinFix


def held_shift(fix: TwinFix, support_min: float) -> np.ndarray:
    """옮김 [mm]에서 장이 잡아 준 쪽(그 쪽을 잡아 준 점이 support_min 넘는 고유 쪽)의 성분만."""
    values, vectors = np.linalg.eigh(np.asarray(fix.normals, float))
    shift = np.asarray(fix.shift_mm, float)
    out = np.zeros(3)
    for k in range(3):
        if values[k] * fix.points >= support_min:
            v = vectors[:, k]
            out += v * float(v @ shift)
    return out


FACE_MIN_COS = 0.2
"""카메라에서 이보다 비스듬한 면(78° 넘게)은 보이지 않는 것으로 친다 (`horilab_vision.render`의 MIN_COS와 같다)"""
OUTER_MM = 3.0
"""면 가운데에서 바깥으로 이만큼 나간 점이 다른 블록 안이면 그 면은 가려졌다 (탑 안쪽 면)"""


def view_estimate(
    camera: np.ndarray,
    state: SceneState,
    target: int,
    push: np.ndarray,
    half: np.ndarray,
    radius: float = 0.08,
) -> tuple[float, float]:
    """카메라 자세(카메라 → 셀, 4×4) camera에서 과녁 둘레(radius [m] 안) 블록을 볼 때의 (과녁까지 카메라 z [mm], 미는
    쪽 push가 잡힐 몫). 잡힐 몫은 보이는 바깥 면의 법선 n마다 (n·push)²을 보이는 넓이(넓이 × cos / 거리²)로 무게 매긴
    평균이다: 트윈 옮김(`TwinFix.held`)이 낼 값의 어림이다. 가림은 블록 상자로만 본다."""
    half = np.asarray(half, float)
    poses = {b.id: b.pose.to_matrix() for b in state.blocks}
    center = poses[target][:3, 3]
    eye, ahead = camera[:3, 3], camera[:3, 2]
    near = [T for T in poses.values() if np.linalg.norm(T[:3, 3] - center) <= radius]
    inverse = [np.linalg.inv(T) for T in poses.values()]
    total = weighted = 0.0
    for T in near:
        for axis in range(3):
            a, b = [k for k in range(3) if k != axis]
            area = 4.0 * half[a] * half[b]
            for sign in (1.0, -1.0):
                n = T[:3, axis] * sign
                c = T[:3, 3] + n * half[axis]
                to_eye = eye - c
                dist = float(np.linalg.norm(to_eye))
                cos = float(n @ to_eye) / dist
                if cos < FACE_MIN_COS or float(ahead @ (c - eye)) <= 0.0:
                    continue
                probe = np.append(c + n * OUTER_MM / 1000.0, 1.0)
                if any(np.all(np.abs((M @ probe)[:3]) <= half) for M in inverse):
                    continue
                w = area * cos / dist**2
                total += w
                weighted += w * float(n @ push) ** 2
    distance = float(ahead @ (center - eye)) * 1000.0
    return distance, (weighted / total if total > 0 else 0.0)


def apply_fix(
    state: SceneState, fix: TwinFix, support_min: float, ids: Iterable[int] | None = None
) -> SceneState:
    """트윈 옮김을 받은 장면: ids 블록(없으면 모두)을 잡힌 쪽 옮김만큼 옮긴다 (support_min은 params
    `[look] fix_support_min`)."""
    shift = held_shift(fix, support_min) / 1000.0
    chosen = None if ids is None else set(ids)
    blocks = []
    for b in state.blocks:
        if chosen is None or b.id in chosen:
            T = b.pose.to_matrix()
            T[:3, 3] += shift
            b = b.model_copy(update={"pose": Pose.from_matrix(T)})
        blocks.append(b)
    return state.model_copy(update={"blocks": blocks})
