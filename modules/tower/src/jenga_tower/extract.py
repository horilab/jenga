"""밀기와 빼기, 탑 위에 놓기의 끝점 자세 (0003의 3). horibot의 studies/jenga.py(push_poses, side_grab_poses,
top_place_poses, 커밋 4ce4602)와 같은 셈을, 본 블록 자세에서 한다.

- 밀기 틀: 블록 가운데가 원점이고, x가 미는 방향(층의 길이 방향 × sign), z가 위다. 손가락은 −x 쪽 끝면으로 들어가고
  블록은 +x 쪽으로 나온다.
- 밀기: 도구 축이 미는 방향이고 수평이다. 손가락은 수평으로 다 벌리고, 미는 손가락만 블록 자리로 들어간다. side는
  그리퍼 가운데가 미는 손가락의 어느 옆에 있는지다 (+1이면 z × 미는 방향 쪽). 다른 손가락은 탑 옆 밖에 있어야 해서,
  양옆 자리는 side가 정해진다. 미는 손가락은 도구의 +x 쪽(finger 1)이나 −x 쪽(−1)이다: 평행 그리퍼라 끝점 자리는 같고
  도구 축 둘레로 반 바퀴 돈 자세다. 어느 쪽인지는 자세 표의 출발 자세가 정한다 (`push_hand`. horibot 설계 검토는 카메라
  쪽 손가락으로 끝면을 보며 미는 줄을 먼저 고른다).
- 옆에서 물기: 블록 틀의 +x 쪽 끝을 문다. 도구 축은 eta × (z × x)이고 손가락이 위아래로 벌어진다. 문 블록과 도구의
  관계는 놓을 때까지 그대로라, 탑 위에 놓을 때도 같은 eta로 놓는다 (손목을 돌리면 블록도 같이 돈다). 평행 그리퍼라
  도구 축 둘레로 반 바퀴 돌린 자세도 같은 물기다: 솜씨는 출발 자세에 선 도구 x에 가까운 쪽을 고른다 (`facing`. 설계 자세
  표의 출발 자세는 도구 x가 아래다, 2026-12-09 리허설).
- 탑 위에 놓기: 놓을 블록 틀(x가 문 끝 쪽)에 옆에서 문 자세를 곱한다.
"""

import numpy as np
from numpy.typing import NDArray

from jenga_tower.geometry import TowerGeometry, Z
from jenga_tower.params import JengaParams


def block_frame(center: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
    """가운데가 center이고 x가 수평 방향 x(단위로 맞춘다), z가 위인 블록 틀."""
    x = np.array([x[0], x[1], 0.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0] = x
    T[:3, 1] = np.cross(Z, x)
    T[:3, 2] = Z
    T[:3, 3] = center
    return T


def push_frame(
    geom: TowerGeometry, layer: int, sign: int, T_block: NDArray[np.float64]
) -> NDArray[np.float64]:
    """본 블록(T_block)을 sign 쪽으로 미는 틀."""
    if sign not in (-1, 1):
        raise ValueError(f"sign은 -1이나 1이다: {sign}")
    return block_frame(T_block[:3, 3], geom.axis(layer) * sign)


def T_block_push(params: JengaParams, s: float, side: int, finger: int = 1) -> NDArray[np.float64]:
    """미는 손가락 끝(가운데)이 끝면 가운데에서 s [m] 들어간 도구 끝점을 밀기 틀에서 본 자세. finger는 미는 손가락이
    도구의 +x 쪽(1)인지 −x 쪽(−1)인지다 (horibot studies/jenga.py의 push_poses와 같다)."""
    if side not in (-1, 1):
        raise ValueError(f"side는 -1이나 1이다: {side}")
    if finger not in (-1, 1):
        raise ValueError(f"finger는 -1이나 1이다: {finger}")
    g = params.grip
    offset = params.push.open / 2 + g.shank / 2
    x = -side * finger  # 도구 x의 밀기 틀 y 성분: 미는 손가락이 블록 가운데 줄에 온다
    T = np.eye(4)
    T[:3, 0] = [0.0, x, 0.0]
    T[:3, 1] = [0.0, 0.0, x]
    T[:3, 2] = [1.0, 0.0, 0.0]
    T[:3, 3] = [-params.block.length / 2 + s - g.tip_beyond_tcp, side * offset, 0.0]
    return T


def T_block_side(params: JengaParams, eta: int) -> NDArray[np.float64]:
    """블록 틀의 +x 쪽 끝을 옆에서 문 도구 끝점을 블록 틀에서 본 자세."""
    if eta not in (-1, 1):
        raise ValueError(f"eta는 -1이나 1이다: {eta}")
    e = params.extract
    T = np.eye(4)
    T[:3, 0] = [0.0, 0.0, 1.0]
    T[:3, 1] = [eta, 0.0, 0.0]
    T[:3, 2] = [0.0, eta, 0.0]
    T[:3, 3] = [
        params.block.length / 2 - e.grip_from_end,
        eta * (e.reach_past - params.grip.tip_beyond_tcp),
        0.0,
    ]
    return T


TOOL_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])
"""도구 축 둘레 반 바퀴 (도구 끝점 자세의 오른쪽에 곱한다)"""


def facing(T: NDArray[np.float64], tool_x: NDArray[np.float64] | None) -> NDArray[np.float64]:
    """도구 끝점 자세 T와 도구 축 둘레로 반 바퀴 돌린 것 가운데 도구 x가 tool_x에 가까운 것 (평행 그리퍼의 같은 잡기를
    손목을 덜 돌리는 쪽으로). tool_x를 모르면 T 그대로다."""
    if tool_x is None or float(T[:3, 0] @ tool_x) >= 0.0:
        return T
    return T @ TOOL_TURN


def default_side(index: int, sign: int) -> int:
    """다른 손가락이 탑 옆 밖에 오는 side: 양옆 자리는 바깥쪽, 가운데 자리는 z × 미는 방향 쪽."""
    return sign * index if index else 1


def push_hand(frame: NDArray[np.float64], T: NDArray[np.float64]) -> tuple[int, int]:
    """출발 자세에 선 도구 끝점 T의 (side, finger) (손목을 돌리지 않는다): 그리퍼 가운데가 블록 가운데 줄의 어느 옆에
    있는지가 side이고, 그 옆에서 도구 x가 어느 쪽인지로 미는 손가락을 안다. 도구 x만으로는 손가락을 모르면 옆을 반대로
    셈한다 (2026-12-09 리허설: −x 손가락 줄에서 끝면 앞 고쳐 서기가 "팔이 닿지 않는다"로 막힘)."""
    y = frame[:3, 1]
    side = 1 if float((T[:3, 3] - frame[:3, 3]) @ y) >= 0.0 else -1
    finger = -side if float(T[:3, 0] @ y) > 0.0 else side
    return side, finger


def eta_toward(frame: NDArray[np.float64], tool_z: NDArray[np.float64]) -> int:
    """도구 축이 tool_z에 가까운 eta."""
    return 1 if float(frame[:3, 1] @ tool_z) >= 0.0 else -1


def out_length(frame: NDArray[np.float64], T_block: NDArray[np.float64]) -> float:
    """블록이 밀기 틀의 +x 쪽으로 움직인 길이 [m] (틀은 민 블록을 처음 본 자리)."""
    return float((T_block[:3, 3] - frame[:3, 3]) @ frame[:3, 0])
