"""밀기·잡기·놓기 출발 자세의 끝점 (2026-12-12): 이름(`jenga_skills.names`)에서 탑 기하로 셈한다.

가짜 자세 표(`jenga_skills.fake.fake_table`)와, 판에서 찾은 탑 자리로 응용 자세를 옮기는 것(`PlaceTower`, 실물은 로봇
모듈의 IK가 표의 관절 각을 기준 자세로 푼다)이 같이 쓴다. 솜씨가 그 자세에서 셈해 가는 끝점과 같은 셈이다:

- 밀기 `jenga/밀기/{층}/{자리}/{sign}`: 끝면 앞 standoff, 도구 +x 손가락으로 민다 (`T_block_push`, `default_side`).
- 옆에서 잡기 `jenga/잡기/{층}/{자리}/{sign}/옆{eta}`: 미는 깊이만큼 나온 끝을 무는 자세에서 도구 축으로 approach 뒤.
- 탑 위에 놓기 `jenga/놓기/{층}/{자리}/{sign}/{eta}`: 놓는 자리에서 lift 위.
"""

import numpy as np
from numpy.typing import NDArray

from jenga_skills.names import _INDEX_OF, _PATTERNS, _SIGN_OF
from jenga_tower import (
    JengaParams,
    T_block_push,
    T_block_side,
    TowerGeometry,
    Z,
    default_side,
    moved,
    push_frame,
    spot_block,
)


def start_pose(params: JengaParams, geom: TowerGeometry, name: str) -> NDArray[np.float64] | None:
    """출발 자세 이름의 끝점 (도구 좌표계 → 셀, 4 × 4 [m]). 밀기·잡기·놓기가 아니면 None이다."""
    for kind in ("push", "grab", "place"):
        m = _PATTERNS[kind].fullmatch(name)
        if m is None:
            continue
        g = m.groups()
        layer, index, sign = int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]]
        if kind == "place":
            eta = _SIGN_OF[g[3]]
            B = spot_block(geom, layer, index, sign, params.top.overhang)
            return moved(B @ T_block_side(params, eta), Z * params.top.lift)
        frame = push_frame(geom, layer, sign, geom.T_cell_slot(layer, index))
        if kind == "push":
            side = default_side(index, sign)
            return frame @ T_block_push(params, -params.push.standoff, side)
        eta = _SIGN_OF[g[3]]
        out = moved(frame, frame[:3, 0] * params.push.depth)
        G = out @ T_block_side(params, eta)
        return moved(G, -G[:3, 2] * params.extract.approach)
    return None
