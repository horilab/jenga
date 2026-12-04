"""솜씨의 끝점 자세 (0003의 1, 3): 본 블록 자세와 솜씨 값으로 도구 끝점 자세를 셈한다.

도구 좌표계는 컨트롤러와 같다: z가 도구 축(플랜지 밖으로), x가 손가락이 벌어지는 쪽이다 (horibot의
data/installation.toml의 [tool], studies/jenga.py의 flange_pose). 홈 잡기는 도구 축이 블록 윗면을 수직으로 내려보고
손가락이 블록의 길이 방향으로 벌어진다 (0001의 블록, studies/jenga.py의 stack_poses, pick_pose). 기운 블록도 같은 셈이라
그리퍼가 블록 기울기에 맞춰 기운다 (0001의 비전).
"""

import numpy as np
from numpy.typing import NDArray

from jenga_tower.params import GripValues

_SAME = np.diag([1.0, -1.0, -1.0])
"""도구 x가 블록 x 쪽 (블록 x 둘레 180°)."""
_FLIP = np.diag([-1.0, 1.0, -1.0])
"""도구 x가 블록 −x 쪽 (블록 y 둘레 180°)."""


def T_block_tool(grip: GripValues, thickness: float, *, flip: bool = False) -> NDArray[np.float64]:
    """홈을 잡은 도구 끝점을 블록 좌표계에서 본 자세. flip이면 손가락 x가 블록의 −x 쪽이다 (블록은 z 둘레 180°에 같은
    모양이라 둘 다 된다)."""
    T = np.eye(4)
    T[:3, :3] = _FLIP if flip else _SAME
    T[2, 3] = thickness / 2 - grip.tcp_below_top
    return T


def groove_grasp(
    T_block: NDArray[np.float64],
    grip: GripValues,
    thickness: float,
    toward: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """블록의 홈을 잡는 도구 끝점 자세. 손가락 방향은 블록 길이 방향의 두 쪽 가운데 toward(도구 x로 바라는 쪽)에
    가까운 쪽이다. toward가 없으면 블록 x 쪽이다."""
    T = T_block @ T_block_tool(grip, thickness)
    if toward is not None and float(T[:3, 0] @ toward) < 0.0:
        T = T_block @ T_block_tool(grip, thickness, flip=True)
    return T


def moved(T: NDArray[np.float64], offset: NDArray[np.float64]) -> NDArray[np.float64]:
    """T를 셀 좌표로 offset [m]만큼 옮긴 자세 (방향은 그대로)."""
    out = T.copy()
    out[:3, 3] += offset
    return out
