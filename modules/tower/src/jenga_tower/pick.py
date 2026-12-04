"""집는 자리 (0001의 자리와 자세): 사람이 블록을 홈이 위로 오게 늘어놓는 곳.

실물에서는 사람이 아무렇게나 놓고 인식이 찾는다. 가짜 세상과 시뮬레이션의 사람 흉내는 정한 자리에 나란히 놓는다.
"""

import math

import numpy as np
from numpy.typing import NDArray

from jenga_tower.params import JengaParams

PICK_PITCH = 27e-3
"""나란히 놓는 간격 [m]: 블록 폭 25 mm에 틈 2 mm"""


def pick_spots(params: JengaParams) -> list[NDArray[np.float64]]:
    """나란히 놓는 자리의 블록 자세 (셀 좌표의 4×4, m): 길이를 셀 y로 두고 x로 나란히, 집는 자리 가운데 줄에."""
    (x0, x1), (y0, y1) = params.pick.x, params.pick.y
    y = (y0 + y1) / 2
    spots: list[NDArray[np.float64]] = []
    for x in np.arange(x0 + params.block.width / 2 + 2e-3, x1, PICK_PITCH):
        T = np.eye(4)
        c, s = math.cos(math.pi / 2), math.sin(math.pi / 2)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:3, 3] = [float(x), y, params.block.thickness / 2]
        spots.append(T)
    return spots
