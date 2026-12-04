"""블록 MJCF 조각 (0003의 9의 단계 4, horibot 0050의 13): 블록 바디, 이름 규칙, 무게, 마찰, 닿는 모양.

horibot 시뮬레이션 서버가 띄울 때 이 조각을 받아 제 세상에 붙이고, jenga의 탑만 환경도 같은 조각을 쓴다.

- 이름: 몸체와 자유 관절이 `block00` ~ `block44`다 (블록 수는 처음 탑의 층 수 × 3). 붙일 때 앞머리를 더해도 된다.
- 닿는 모양은 둘이다 (MuJoCo의 contype/conaffinity 비트):
  - 바깥 상자 (contype 1, conaffinity 1|4): 블록끼리와 비트 4를 contype에 둔 세상(책상)에 닿는다. 상자 하나라 빠르고
    쌓임이 안정하다.
  - 홈 있는 모양 (contype 2, conaffinity 0): conaffinity에 비트 2를 둔 것에만 닿는다. 바닥, 양옆 벽, 양 끝의
    조각으로 블록 겉과 홈(입구 밑에서 45°로 넓어지는 끝벽 포함)을 만든다. 블록끼리와 책상에는 닿지 않는다.
  - 그래서 블록을 만지는 팔 쪽 모양(손가락, 그리퍼, 미는 손가락)은 contype 0, conaffinity 2로 둔다 (책상에도 닿으려면
    conaffinity 6). 바깥 상자에 닿으면 손가락이 홈에 들어가지 못한다.
- 홈 끝벽은 블록 폭 쪽 세 띠(손가락 끝 반폭 안과 그 양옆)와 깊이 쪽 네 켜(입구, 턱 위·아래의 원뿔, 넓은 속)로 나눈
  볼록 조각이다. 손가락 끝 모서리가 닿는 곳(턱 깊이, 끝 반폭)이 조각의 꼭짓점이라, 벌려 잡으면 설계대로 열림 폭
  10.0 mm에서 막힌다 (0001의 블록, `grasp_opening`).
- 넣지 않은 것: 깎은 모서리(0.8 mm), 끝면의 칠한 세로 홈, 무게 중심의 쏠림과 채움 비율 (상자 가운데, 고른 상자의 관성).
"""

import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from jenga_tower import JengaParams

OUTER_CONTYPE, OUTER_CONAFFINITY = 1, 1 | 4
GROOVE_CONTYPE, GROOVE_CONAFFINITY = 2, 0
WORLD_BIT = 4
"""책상처럼 바깥 상자가 닿는 세상: 그 모양의 contype에 둔다"""
TOUCH_BIT = 2
"""홈 있는 모양에 닿는 팔 쪽: 그 모양의 conaffinity에 둔다"""


def block_names(params: JengaParams) -> list[str]:
    """블록 몸체 이름: 처음 탑의 블록 수만큼."""
    return [f"block{i:02d}" for i in range(params.tower.layers * 3)]


@dataclass(frozen=True)
class _Piece:
    """블록 좌표계(가운데가 원점, x 길이, y 폭, z 두께, 홈은 +z)의 볼록 조각 하나."""

    name: str
    vertices: NDArray[np.float64]


def _wall_x(c: float, r: float, y: float) -> float:
    """홈 끝벽의 x: 가운데 c의 반지름 r 반원에서 폭 y인 곳."""
    return c + math.sqrt(max(r * r - y * y, 0.0))


def groove_pieces(params: JengaParams) -> list[_Piece]:
    """양 끝의 홈 끝벽 조각들 (+x 끝과 -x 끝)."""
    b, v, g = params.block, params.groove, params.grip
    top = b.thickness / 2
    c = v.half_length - v.half_width
    z_lip = top - v.lip
    z_cone = z_lip - v.undercut
    z_bot = top - v.depth
    z_barb = top - g.barb_below_top

    def radius(z: float) -> float:
        """깊이 z에서 끝벽 반원의 반지름: 입구는 반폭, 원뿔에서 45°로 넓어지고, 그 밑은 넓은 속."""
        return v.half_width + min(max(z_lip - z, 0.0), v.undercut)

    rows = [z_bot, z_cone]
    if z_cone < z_barb < z_lip:
        rows.append(z_barb)
    rows += [z_lip, top]
    strips = [-v.half_width, -g.tip_half_width, g.tip_half_width, v.half_width]
    pieces: list[_Piece] = []
    for s, end in ((1.0, "plus"), (-1.0, "minus")):
        for k, (za, zb) in enumerate(itertools.pairwise(rows)):
            for j, (ya, yb) in enumerate(itertools.pairwise(strips)):
                points = []
                for z in (za, zb):
                    for y in (ya, yb):
                        points.append((s * _wall_x(c, radius(z), y), y, z))
                        points.append((s * b.length / 2, y, z))
                pieces.append(_Piece(f"jenga-groove-{end}-{k}-{j}", np.array(points)))
    return pieces


def grasp_opening(params: JengaParams) -> float:
    """설계대로 벌려 잡을 때의 열림 폭 [m]: 손가락 끝 모서리(끝 반폭, 턱 깊이)가 끝벽에 닿는 x에서 턱 두께를 빼고 두 배."""
    v, g = params.groove, params.grip
    top = params.block.thickness / 2
    z = top - g.barb_below_top
    r = v.half_width + min(max(top - v.lip - z, 0.0), v.undercut)
    return 2 * (_wall_x(v.half_length - v.half_width, r, g.tip_half_width) - g.barb)


def _fmt(values: object) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.ravel(np.asarray(values, dtype=float)))


def _box(name: str, center: tuple[float, float, float], half: tuple[float, float, float]) -> str:
    return f'<geom name="{name}" class="jenga-groove" type="box" pos="{_fmt(center)}" size="{_fmt(half)}"/>'


def quat_wxyz(T: NDArray[np.float64]) -> NDArray[np.float64]:
    """회전 행렬 → MuJoCo 사원수 (w, x, y, z)."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(T[:3, :3]).ravel())
    return quat


def block_mjcf(
    params: JengaParams,
    poses: dict[str, NDArray[np.float64]] | None = None,
    *,
    grooves: bool = True,
    solref_time: float | None = None,
) -> str:
    """블록 조각 (MJCF): `<mujoco>` 안에 기본값 묶음, 홈 조각의 모양, 블록 몸체들.

    poses는 몸체 이름 → 처음 자세(셀 좌표의 4×4, m)이고, 없는 몸체는 원점에 둔다. grooves가 거짓이면 홈 있는 모양을
    넣지 않는다 (탑만 환경을 빠르게). solref_time을 주면 블록 닿음의 시간 상수로 쓰고, 없으면 붙이는 쪽의 값을 쓴다.
    """
    b, mu = params.block, params.sim.friction
    names = block_names(params)
    poses = poses or {}
    half = (b.length / 2, b.width / 2, b.thickness / 2)
    v = params.groove
    top = b.thickness / 2
    z_bot = top - v.depth
    wall = (b.width / 2 - v.half_width) / 2
    m = b.mass
    inertia = (
        m / 12 * (b.width**2 + b.thickness**2),
        m / 12 * (b.length**2 + b.thickness**2),
        m / 12 * (b.length**2 + b.width**2),
    )
    solref = f' solref="{solref_time:.6g} 1"' if solref_time is not None else ""
    pieces = groove_pieces(params) if grooves else []

    lines = [
        '<mujoco model="jenga-blocks">',
        "  <default>",
        '    <default class="jenga-block">',
        f'      <geom friction="{mu:.6g} 0.005 0.0001" condim="3"{solref}/>',
        '      <default class="jenga-outer">',
        f'        <geom type="box" size="{_fmt(half)}" contype="{OUTER_CONTYPE}"'
        f' conaffinity="{OUTER_CONAFFINITY}" group="3" rgba="0.9 0.9 0.85 1"/>',
        "      </default>",
        '      <default class="jenga-groove">',
        f'        <geom contype="{GROOVE_CONTYPE}" conaffinity="{GROOVE_CONAFFINITY}"'
        ' group="0" rgba="0.95 0.95 0.92 1"/>',
        "      </default>",
        "    </default>",
        "  </default>",
    ]
    if pieces:
        lines.append("  <asset>")
        lines += [f'    <mesh name="{p.name}" vertex="{_fmt(p.vertices)}"/>' for p in pieces]
        lines.append("  </asset>")
    lines.append("  <worldbody>")
    for name in names:
        T = poses.get(name, np.eye(4))
        lines.append(
            f'    <body name="{name}" childclass="jenga-block" pos="{_fmt(T[:3, 3])}"'
            f' quat="{_fmt(quat_wxyz(T))}">'
        )
        lines.append(f'      <freejoint name="{name}"/>')
        lines.append(f'      <inertial pos="0 0 0" mass="{m:.6g}" diaginertia="{_fmt(inertia)}"/>')
        lines.append(f'      <geom name="{name}/outer" class="jenga-outer"/>')
        if grooves:
            lines.append(
                "      "
                + _box(
                    f"{name}/bottom",
                    (0.0, 0.0, (-top + z_bot) / 2),
                    (half[0], half[1], (z_bot + top) / 2),
                )
            )
            for side in (1.0, -1.0):
                lines.append(
                    "      "
                    + _box(
                        f"{name}/wall{'+' if side > 0 else '-'}",
                        (0.0, side * (v.half_width + wall), (z_bot + top) / 2),
                        (half[0], wall, (top - z_bot) / 2),
                    )
                )
            lines += [
                f'      <geom name="{name}/{p.name}" class="jenga-groove" type="mesh" mesh="{p.name}"/>'
                for p in pieces
            ]
        lines.append("    </body>")
    lines += ["  </worldbody>", "</mujoco>"]
    return "\n".join(lines) + "\n"
