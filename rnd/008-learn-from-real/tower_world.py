"""실물에 맞추는 젠가 물리 (갈래 008): 블록마다 높이가 다른 탑, 휘는 도구, 오므리는 손.

`jenga_sim`의 블록 모델과 다른 것:

- 받침점이 블록 하나에 열여덟(길이 쪽 아홉 줄 × 폭 쪽 둘)이다. 열둘짜리는 세 자리에만 몰려 있어, 위 블록이 옆으로 3.5 ~ 16 mm
  비켜 얹히면 받치는 점이 없다. 12-23 실물 탑은 블록이 19 mm까지 끌려 나와 있었다.
- 도구와 손가락은 받침점이 아니라 블록 겉(다 큰 상자)에 닿는다.
- 도구 끝은 미는 쪽 용수철로 매달리고 3 mm에서 멈춤턱에 닿는다 (갈래 007의 도구: 판 44, 셈으로 0.29 N/mm).
- 손은 팔의 무름(세 쪽 밀림과 세 쪽 돌기)으로 매달린다. 손가락 둘은 적힌 폭까지 오므린다.

길이는 m, 각은 rad, 힘은 N이다.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import block_shape as bs
import mujoco
import numpy as np
from numpy.typing import NDArray

F = NDArray[np.float64]
Slot = tuple[int, int]

LENGTH, WIDTH, THICK = 0.075, 0.025, 0.01817
"""블록 [m]: 두께는 잰 보통 블록 셋의 평균 (params/jenga.toml)"""
MASS = 0.01193
G = 9.81
COLUMNS = np.linspace(-0.0333, 0.0333, 9)
ROWS = (-0.009, 0.009)
POINTS: F = np.array([(x, y) for x in COLUMNS for y in ROWS])
"""받침점 열여덟의 블록 좌표 (x 길이, y 폭) [m]"""
SUPPORT_R = 0.003
INSET = 0.001
"""바깥 상자의 윗면을 이만큼 낮춘다: 바로 선 탑에서는 받침점에만 얹히고, 기대거나 넘어지면 상자끼리 닿는다"""

OUTER, SKIN, WORLD, SUPPORT = 1, 2, 4, 8
TIP = 0.004
"""도구 끝의 반너비 [m] (8 × 8)"""
STOP = 0.003
"""도구의 멈춤턱 [m]"""


def name(slot: Slot) -> str:
    return f"b{slot[0]:02d}{slot[1]:+d}"


def rotz(a: float) -> F:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(x: float, y: float, z: float, yaw: float) -> F:
    T = np.eye(4)
    T[:3, :3] = rotz(yaw)
    T[:3, 3] = (x, y, z)
    return T


def quat(R: F) -> F:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def _f(v: Iterable[float] | F) -> str:
    return " ".join(f"{float(x):.7g}" for x in np.ravel(np.asarray(v, dtype=float)))


@dataclass(frozen=True)
class Spread:
    """흩는 폭. 재지 않은 값이라 넓게 두고, 실물의 휨과 맞는 것만 남겨 좁힌다."""

    thickness_mm: tuple[float, float] = (0.03, 0.12)
    """블록마다 두께 차의 표준편차를 탑마다 여기서 고르게 뽑는다"""
    bow_mm: float = 0.03
    twist_mm: float = 0.03
    rough_mm: float = 0.01
    friction: tuple[float, float] = (0.12, 0.22)
    """손 시험(겹친 블록이 약 10°에 미끄러짐)은 0.176"""
    spring: tuple[float, float] = (230.0, 360.0)
    """도구의 미는 쪽 용수철 [N/m]: 셈 290의 ±20 %쯤"""
    gap_mm: tuple[float, float] = (0.0, 0.6)
    """손으로 쌓은 탑에서 옆 블록과의 틈"""
    along_mm: float = 0.7
    yaw_deg: float = 0.3
    yaw_all: bool = False
    """옆 블록도 틀어 놓는다. False면 가운데 블록만 튼다 (12-24 아침까지의 탑)"""
    touch: float = 0.0
    """옆 블록이 틈 없이 맞닿아 놓이는 몫"""
    grip_block: tuple[float, float] = (0.0, 0.0)
    """블록마다 윗면의 마찰이 다른 정도(로그 표준편차)를 탑마다 여기서 고르게 뽑는다. 0이면 탑 전체가 마찰 하나다.
    마찰이 하나면 위 탑이 업혀 갈 때 옆 블록은 제 무게만큼의 차로 늘 제자리에 남는다: 실물에는 없는 깨끗함이다"""
    grip_point: float = 0.0
    """받침점마다 마찰이 다른 정도 (로그 표준편차)"""
    ends_mm: tuple[float, float] = (0.0, 0.0)
    """실물 모양 블록의 양 끝 윗면이 가운데보다 높거나 낮은 정도(표준편차)를 탑마다 여기서 고르게 뽑는다. 0이면 윗면이 평평하다.
    평평하면 위층 블록 셋이 모두 같은 두 블록(가장 두꺼운 둘)에 얹혀, 한 블록이 지는 몫이 0 아니면 거의 전부로 갈린다"""
    thick_scale: float = 1.0
    """블록마다 두께가 제 평균에서 벗어난 양에 곱하는 값 (얇게 뽑은 다섯의 0.2 mm는 그대로 둔다). 잰 셋의 흩어짐(0.05 mm)이
    블록 사이의 차인지 한 블록 안에서 잰 자리의 차인지 모른다 (확인 필요). 블록 사이의 차가 크면 민 블록이 위 블록 셋을 다 지거나
    하나도 안 지고, 한 블록 안의 차가 크면 끝마다 따로 갈린다"""
    slope: bool = False
    """끝 높이를 계단이 아니라 이어진 기울기로 넣는다 (`block_shape.sloped`): 블록이 쐐기이거나 가운데가 볼록·오목하다.
    계단이면 민 블록의 높은 곳이 위 블록 밑으로 들어가는 때가 3.5 mm 한 곳뿐이다. 기울기면 밀려 나간 만큼 조금씩 높아진다"""
    ends_bias_mm: tuple[float, float] = (0.0, 0.0)
    """양 끝의 윗면이 가운데보다 높은 양 가운데 모든 블록에 같은 몫을 탑마다 여기서 고르게 뽑는다 (음수면 가운데가 볼록하다).
    같은 프린터에서 같은 꼴로 뽑은 블록이라 한쪽으로 쏠린 모양이 있다면 블록마다가 아니라 다 같은 쪽이다. 블록 하나가 밀려
    나가면 그 볼록한 곳이 이웃의 낮은 곳 옆으로 옮겨 간다. 잰 적 없다 (확인 필요)"""


@dataclass
class Tower:
    """탑 하나: 자리마다 처음 자세와 받침점 높이, 이 탑의 마찰과 도구 단단함."""

    poses: dict[Slot, F]
    heights: dict[Slot, F]
    friction: float
    spring: float
    extra: dict[str, float] = field(default_factory=dict)
    grip: dict[Slot, F] = field(default_factory=dict)
    """자리마다 받침점 열여덟의 마찰 곱. 비어 있으면 탑의 마찰 하나를 쓴다"""
    thick: dict[Slot, float] = field(default_factory=dict)
    """자리마다 블록의 두께 [m]. 있으면 그 블록은 받침점이 아니라 실물 모양(`block_shape`: 깎은 모서리, 윗면 홈)으로 닿는다"""
    top: dict[Slot, float] = field(default_factory=dict)
    """실물 모양 블록마다 윗면(홈 둘레의 조각 넷)의 마찰 곱. 있으면 그 면에 얹힌 것과의 마찰을 이 면이 정한다"""
    ends: dict[Slot, tuple[float, float]] = field(default_factory=dict)
    """실물 모양 블록마다 −x 끝과 +x 끝의 윗면이 가운데보다 높은 양 [m] (`block_shape.shaped`)"""


def surface(rng: np.random.Generator, s: Spread, sigma: float) -> F:
    x, y = POINTS[:, 0] / (LENGTH / 2), POINTS[:, 1] / (WIDTH / 2)
    h = rng.normal(0.0, sigma)
    h = h + rng.normal(0.0, s.bow_mm) * (1.0 - x**2) + rng.normal(0.0, s.twist_mm) * x * y
    h = h + rng.normal(0.0, s.rough_mm, len(POINTS))
    return np.clip(h, -0.4, 0.4) * 1e-3


def draw(rng: np.random.Generator, s: Spread = Spread(), layers: int = 13) -> Tower:
    """손으로 쌓은 13층 탑 하나를 뽑는다. 홀수 층은 길이가 x, 짝수 층은 y다. 가운데가 (0, 0)이다."""
    sigma = rng.uniform(*s.thickness_mm)
    poses: dict[Slot, F] = {}
    heights: dict[Slot, F] = {}
    z = THICK / 2
    for layer in range(1, layers + 1):
        odd = layer % 2 == 1
        sides = {i: 0.0 for i in (-1, 0, 1)}
        for i in (-1, 1):
            gap = rng.uniform(*s.gap_mm) * 1e-3
            if s.touch > 0.0 and rng.random() < s.touch:
                gap = 0.0
            sides[i] = i * (WIDTH + gap)
        turns = {i: 0.0 for i in (-1, 0, 1)}
        if s.yaw_all:
            # 틀어진 모서리가 옆 블록을 파고들지 않게 그만큼 벌려 놓는다 (틈이 0이면 모서리가 맞닿는다)
            turns = {i: float(np.radians(rng.normal(0.0, s.yaw_deg))) for i in (-1, 0, 1)}
            for i in (-1, 1):
                sides[i] += i * LENGTH / 2 * (abs(np.sin(turns[i])) + abs(np.sin(turns[0])))
        for i in (-1, 0, 1):
            along = rng.normal(0.0, s.along_mm) * 1e-3
            turn = (
                turns[i]
                if s.yaw_all
                else (np.radians(rng.normal(0.0, s.yaw_deg)) if i == 0 else 0.0)
            )
            # 홀수 층: 자리 i는 +y 쪽으로, 짝수 층: 자리 i는 −x 쪽으로 (실물 탑의 이름과 같다)
            xy = (along, sides[i]) if odd else (-sides[i], along)
            poses[(layer, i)] = pose(xy[0], xy[1], z, turn if odd else np.pi / 2 + turn)
            heights[(layer, i)] = surface(rng, s, sigma)
        z += THICK + max(float(heights[(layer, i)].max()) for i in (-1, 0, 1)) + 2e-6
    extra = {"sigma_mm": sigma}
    grip: dict[Slot, F] = {}
    if s.grip_block[1] > 0.0 or s.grip_point > 0.0:
        spread = float(rng.uniform(*s.grip_block))
        extra["grip_sigma"] = spread
        for slot in poses:
            grip[slot] = np.exp(
                rng.normal(0.0, spread) + rng.normal(0.0, s.grip_point, len(POINTS))
            )
    return Tower(
        poses,
        heights,
        float(rng.uniform(*s.friction)),
        float(rng.uniform(*s.spring)),
        extra,
        grip,
    )


def draw_real(
    rng: np.random.Generator, s: Spread = Spread(yaw_all=True), layers: int = 13
) -> Tower:
    """실물 블록 묶음(보통 34개, 얇은 것 다섯)을 섞어 손으로 쌓은 탑. 블록은 설계 모양 그대로이고 면은 평평하다.

    쌓인 꼴(옆 틈, 길이 쪽 어긋남, 틀어짐)은 아직 실물 사진에서 뽑지 않아 `Spread`의 값을 쓴다 (확인 필요)."""
    thick = bs.block_set(rng)
    if s.thick_scale != 1.0:
        centre = bs.THICK - bs.THIN_BY * (thick < bs.THICK - bs.THIN_BY / 2)
        thick = centre + s.thick_scale * (thick - centre)
    spots: dict[Slot, tuple[float, float, float]] = {}
    sizes: dict[Slot, float] = {}
    k = 0
    for layer in range(1, layers + 1):
        odd = layer % 2 == 1
        turns = {i: float(np.radians(rng.normal(0.0, s.yaw_deg))) for i in (-1, 0, 1)}
        sides = {i: 0.0 for i in (-1, 0, 1)}
        for i in (-1, 1):
            gap = 0.0 if rng.random() < s.touch else rng.uniform(*s.gap_mm) * 1e-3
            sides[i] = i * (
                WIDTH + gap + LENGTH / 2 * (abs(np.sin(turns[i])) + abs(np.sin(turns[0])))
            )
        for i in (-1, 0, 1):
            sizes[(layer, i)] = float(thick[k % len(thick)])
            k += 1
            along = rng.normal(0.0, s.along_mm) * 1e-3
            xy = (along, sides[i]) if odd else (-sides[i], along)
            spots[(layer, i)] = (xy[0], xy[1], turns[i] if odd else np.pi / 2 + turns[i])
    spring = float(rng.uniform(*s.spring))
    # 면의 마찰과 끝 높이는 딸린 난수로 뽑는다: 같은 씨앗이면 이것들을 켜든 끄든 나머지(두께, 놓인 자리)가 같은 탑이다
    grip_rng, ends_rng = (np.random.default_rng(int(v)) for v in rng.integers(0, 2**62, 2))
    extra = {"sigma_mm": bs.THICK_SPREAD * 1e3}
    top: dict[Slot, float] = {}
    if s.grip_block[1] > 0.0:
        spread = float(grip_rng.uniform(*s.grip_block))
        extra["grip_sigma"] = spread
        top = {slot: float(np.exp(grip_rng.normal(0.0, spread))) for slot in spots}
    bias_rng = np.random.default_rng(int(rng.integers(0, 2**62)))
    ends: dict[Slot, tuple[float, float]] = {}
    if s.ends_mm[1] > 0.0 or s.ends_bias_mm != (0.0, 0.0):
        wide = float(ends_rng.uniform(*s.ends_mm)) if s.ends_mm[1] > 0.0 else 0.0
        bias = float(bias_rng.uniform(*s.ends_bias_mm)) if s.ends_bias_mm != (0.0, 0.0) else 0.0
        extra["ends_sigma_mm"] = wide
        extra["ends_bias_mm"] = bias
        if s.slope:
            extra["slope"] = 1.0
        for slot in spots:
            lo, hi = ends_rng.normal(0.0, wide * 1e-3, 2) + bias * 1e-3
            ends[slot] = (float(lo), float(hi))
    poses: dict[Slot, F] = {}
    z = 0.0
    for layer in range(1, layers + 1):
        high = 0.0
        for i in (-1, 0, 1):
            x, y, yaw = spots[(layer, i)]
            t = sizes[(layer, i)]
            # 아래층의 가장 높은 곳보다 20 µm 위에 놓고 가라앉힌다
            poses[(layer, i)] = pose(x, y, z + 20e-6 + t / 2, yaw)
            high = max(high, t + max(0.0, *ends.get((layer, i), (0.0, 0.0))))
        z += high + 20e-6
    return Tower(poses, {}, bs.FRICTION, spring, extra, {}, sizes, top, ends)


@dataclass(frozen=True)
class Tool:
    """도구 끝의 출발 자리: `face`는 미는 끝면의 가운데, `axis`는 미는 쪽(수평)."""

    face: F
    axis: F
    gap: float = 0.003
    side_k: float = 3000.0
    mass: float = 0.006
    damping: float = 0.4
    give_k: float | None = None
    """팔이 서보 센서 뒤에서 미는 쪽으로 무른 정도 [N/m] (확인 필요, `arm_steps.PUSH_MM_PER_N`). 주면 밑동과 도구 사이에 팔 끝의
    무게(`arm_mass`)가 용수철 셋(미는 쪽 give_k, 옆과 위 side_k)에 달리고, 도구는 그 앞에서 따로 휜다"""
    arm_mass: float = 0.15
    """그때 용수철에 달리는 팔 끝의 무게 [kg] (확인 필요: 손목과 그리퍼를 어림한 값)"""


@dataclass(frozen=True)
class Hand:
    """무는 손. R의 열은 (손가락이 벌어지는 쪽, 당기는 쪽, 다가가는 쪽), at은 손가락 사이 가운데의 도구 끝점 자리."""

    R: F
    at: F
    opening: float = 0.030
    k_move: tuple[float, float, float] = (800.0, 500.0, 800.0)
    k_turn: tuple[float, float, float] = (8.0, 8.0, 8.0)
    k_finger: float = 12000.0
    """손가락 하나의 단단함 [N/m]: 펜을 쥔 시험(0030)에서 한 쌍이 약 6 N/mm"""
    friction: float = 0.25
    pivot: float = 0.1
    """손이 도는 축이 손끝에서 뒤로 떨어진 거리 [m]"""


@dataclass(frozen=True)
class Table:
    """탑을 얹고 도는 돌림판 (갈래 006). 판과 굳힌 블록이 한 몸으로 축 둘레를 돈다."""

    axis: tuple[float, float]
    """도는 축의 자리 (x, y) [m]"""
    radius: float = 0.061
    """판의 반지름 [m] (지름 122)"""


class World:
    """탑과 도구나 손 하나가 든 물리. 돌림판을 주면 탑이 그 위에 선다."""

    def __init__(
        self,
        tower: Tower,
        *,
        frozen: Iterable[Slot] = (),
        tool: Tool | None = None,
        hand: Hand | None = None,
        table: Table | None = None,
        contact_s: float = 0.002,
        step_s: float = 0.001,
        solimp: str = "0.98 0.99 0.0005",
    ) -> None:
        self.tower, self.tool, self.hand, self.table = tower, tool, hand, table
        still = set(frozen)
        self.free = [s for s in tower.poses if s not in still]
        mu = tower.friction
        real = bool(tower.thick)
        lines = [
            '<mujoco model="tower-world">',
            f'  <option timestep="{step_s:.6g}" integrator="implicitfast" cone="elliptic" impratio="10">',
            f'    <flag multiccd="{"enable" if real else "disable"}"/>',
            "  </option>",
            '  <size memory="64M"/>',
            *self._assets(tower),
            "  <default>",
            f'    <geom condim="3" friction="{mu:.6g} 0.005 0.0001" solref="{contact_s:.6g} 1" solimp="{solimp}"/>',
            f'    <default class="outer"><geom type="box" size="{_f((LENGTH / 2, WIDTH / 2, (THICK - INSET) / 2))}"'
            f' contype="{OUTER}" conaffinity="{OUTER | WORLD | SUPPORT}" mass="0" rgba="0.92 0.92 0.88 1"/></default>',
            f'    <default class="support"><geom type="sphere" size="{SUPPORT_R:.6g}" contype="{SUPPORT}"'
            ' conaffinity="0" mass="0" group="3"/></default>',
            f'    <default class="skin"><geom type="box" size="{_f((LENGTH / 2, WIDTH / 2, THICK / 2))}"'
            f' contype="{SKIN}" conaffinity="0" mass="0" group="4"/></default>',
            f'    <default class="real"><geom type="mesh" contype="{OUTER | SKIN}" conaffinity="{OUTER | WORLD}"'
            ' mass="0" rgba="0.92 0.92 0.88 1"/></default>',
            "  </default>",
            "  <worldbody>",
            '    <light pos="0.3 -0.3 0.8" dir="-0.3 0.3 -0.8"/>',
            f'    <geom name="desk" type="plane" size="1 1 0.01" pos="0 0 {-0.004 if table else 0:.6g}"'
            f' contype="{WORLD}" conaffinity="{OUTER}" friction="0.3 0.005 0.0001" rgba="0.4 0.3 0.25 1"/>',
        ]
        # 돌림판과 같이 도는 것: 판, 굳힌 블록들. 축 자리의 몸 하나에 넣고 맨 끝에 닫는다
        turning: list[str] = []
        home = np.eye(4)
        if table is not None:
            home[:2, 3] = -np.asarray(table.axis, dtype=np.float64)
            turning = [
                f'    <body name="table" pos="{table.axis[0]:.6g} {table.axis[1]:.6g} 0">',
                '      <joint name="turn" type="hinge" axis="0 0 1" armature="10"/>',
                '      <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>',
                f'      <geom name="plate" type="cylinder" size="{table.radius:.6g} 0.002" pos="0 0 -0.002"'
                f' contype="{WORLD}" conaffinity="{OUTER}" friction="0.3 0.005 0.0001" rgba="0.1 0.1 0.1 1"/>',
            ]
        inertia = (
            MASS / 12 * (WIDTH**2 + THICK**2),
            MASS / 12 * (LENGTH**2 + THICK**2),
            MASS / 12 * (LENGTH**2 + WIDTH**2),
        )
        for slot, T in tower.poses.items():
            n = name(slot)
            if slot in tower.thick:
                t = tower.thick[slot]
                rub = mu * tower.top[slot] if slot in tower.top else None
                mesh = n if slot in tower.ends else f"t{round(t * 1e6)}"
                if slot in still:
                    if table is None:
                        lines += self._real(n, T, mesh, "    ", rub)
                    else:
                        turning += self._real(n, home @ T, mesh, "      ", rub)
                    continue
                own = bs.inertial(bs.THICK)  # 두께 차(0.2 mm 안)는 무게 나눔을 1 %도 바꾸지 않는다
                lines += [
                    f'    <body name="{n}" pos="{_f(T[:3, 3])}" quat="{_f(quat(T[:3, :3]))}">',
                    f'      <freejoint name="{n}"/>',
                    f'      <inertial pos="{_f(own.com)}" mass="{own.mass:.6g}" diaginertia="{_f(own.inertia)}"/>',
                    *self._real(n, np.eye(4), mesh, "      ", rub),
                    "    </body>",
                ]
                continue
            h = tower.heights[slot]
            rub = mu * tower.grip[slot] if slot in tower.grip else None
            if slot in still:
                if table is None:
                    lines += self._geoms(n, T, h, "    ", rub)
                else:
                    turning += self._geoms(n, home @ T, h, "      ", rub)
                continue
            lines += [
                f'    <body name="{n}" pos="{_f(T[:3, 3])}" quat="{_f(quat(T[:3, :3]))}">',
                f'      <freejoint name="{n}"/>',
                f'      <inertial pos="0 0 0" mass="{MASS:.6g}" diaginertia="{_f(inertia)}"/>',
                *self._geoms(n, np.eye(4), h, "      ", rub),
                "    </body>",
            ]
        if turning:
            lines += [*turning, "    </body>"]
        tail: list[str] = []
        if tool is not None:
            lines += self._tool(tool, tower.spring, mu)
        if hand is not None:
            body, tail = self._hand(hand)
            lines += body
        lines += ["  </worldbody>", *tail, "</mujoco>"]
        self.model = mujoco.MjModel.from_xml_string("\n".join(lines))
        self.data = mujoco.MjData(self.model)
        self.ids = {s: self.model.body(name(s)).id for s in self.free}
        # 밑동(팔이 보내는 자리)을 따라가는 미끄럼 관절 셋: 몸 틀의 x, y, z 차례
        self._lead: list[int] = []
        self._frame: F = np.eye(3)
        self._home: F = np.zeros(3)
        if tool is not None:
            up = np.array([0.0, 0.0, 1.0])
            self._frame = np.column_stack([tool.axis, np.cross(up, tool.axis), up])
            self._home = tool.face - tool.axis * (tool.gap + TIP)
            first = "flex" if tool.give_k is None else "give"
            self._lead = [int(self.model.joint(n).id) for n in (first, "side", "lift")]
        if hand is not None:
            self._frame = np.array(hand.R, dtype=np.float64)
            self._home = np.array(hand.at, dtype=np.float64)
            self._lead = [int(self.model.joint(f"move/{a}").id) for a in "xyz"]
        self.where: F = self._home.copy()
        """밑동의 지금 자리"""
        mujoco.mj_forward(self.model, self.data)

    # ---- 만들기 ----

    @staticmethod
    def _assets(tower: Tower) -> list[str]:
        """실물 모양 블록의 조각들. 윗면이 평평한 블록은 두께(µm)마다 한 벌이고, 끝 높이가 다른 블록은 블록마다 한 벌이다."""
        if not tower.thick:
            return []
        out = ["  <asset>"]
        for um in sorted({round(t * 1e6) for s, t in tower.thick.items() if s not in tower.ends}):
            for piece, v in bs.pieces(um * 1e-6).items():
                out.append(f'    <mesh name="t{um}/{piece}" vertex="{_f(v)}"/>')
        shape = bs.sloped if tower.extra.get("slope") else bs.shaped
        for slot, ends in tower.ends.items():
            for piece, v in shape(tower.thick[slot], ends).items():
                out.append(f'    <mesh name="{name(slot)}/{piece}" vertex="{_f(v)}"/>')
        return [*out, "  </asset>"]

    @staticmethod
    def _real(n: str, T: F, mesh: str, pad: str, rub: float | None = None) -> list[str]:
        """mesh: 조각 이름의 앞머리. rub: 윗면 조각들의 마찰. 주면 그 조각에 닿는 것과의 마찰을 이 값이 정한다 (priority)."""
        p, q = _f(T[:3, 3]), _f(quat(T[:3, :3]))
        own = "" if rub is None else f' friction="{rub:.6g} 0.005 0.0001" priority="1"'
        return [
            f'{pad}<geom name="{n}/{piece}" class="real" mesh="{mesh}/{piece}" pos="{p}" quat="{q}"'
            f"{'' if piece == 'base' else own}/>"
            for piece in bs.PIECES
        ]

    @staticmethod
    def _geoms(n: str, T: F, heights: F, pad: str, rub: F | None = None) -> list[str]:
        """rub: 받침점마다의 마찰. 주면 받침점의 마찰이 닿은 면의 마찰을 정한다 (priority)."""
        R, p, q = T[:3, :3], T[:3, 3], _f(quat(T[:3, :3]))
        outer = R @ np.array([0.0, 0.0, -INSET / 2]) + p
        out = [
            f'{pad}<geom name="{n}/outer" class="outer" pos="{_f(outer)}" quat="{q}"/>',
            f'{pad}<geom name="{n}/skin" class="skin" pos="{_f(p)}" quat="{q}"/>',
        ]
        for k, ((x, y), h) in enumerate(zip(POINTS, heights, strict=True)):
            at = R @ np.array([x, y, THICK / 2 - SUPPORT_R + h]) + p
            own = "" if rub is None else f' friction="{rub[k]:.6g} 0.005 0.0001" priority="1"'
            out.append(f'{pad}<geom name="{n}/s{k}" class="support" pos="{_f(at)}"{own}/>')
        return out

    @staticmethod
    def _tool(tool: Tool, spring: float, mu: float) -> list[str]:
        """도구는 세계에 바로 달린 몸이다. 밑동(팔이 보내는 자리)은 몸이 아니라 용수철의 쉬는 자리이고 `_set_base`가 옮긴다.

        밑동을 mocap 몸으로 두고 도구를 그 자식으로 달면, 밑동이 가도 도구에는 빠르기가 생기지 않아 닿은 면과의 마찰이 0으로 풀린다
        (12-24: 손가락이 블록을 11 N으로 물고도 끌지 못했다. 도구 끝과 끝면 사이의 옆 마찰도 같은 까닭으로 빠져 있었다)."""
        up = np.array([0.0, 0.0, 1.0])
        R = np.column_stack([tool.axis, np.cross(up, tool.axis), up])
        at = tool.face - tool.axis * (tool.gap + TIP)
        d = 2 * tool.damping * np.sqrt(spring * tool.mass)
        frame = f'pos="{_f(at)}" quat="{_f(quat(R))}" gravcomp="1"'
        flex = (
            f'      <joint name="flex" type="slide" axis="1 0 0" stiffness="{spring:.6g}" damping="{d:.6g}"'
            f' limited="true" range="{-STOP:.6g} {STOP:.6g}"/>'
        )
        tip = [
            f'      <inertial pos="0 0 0" mass="{tool.mass:.6g}" diaginertia="1e-6 1e-6 1e-6"/>',
            f'      <geom name="tip" type="box" size="{_f((TIP, TIP, TIP))}" contype="0" conaffinity="{SKIN}"'
            f' friction="{mu:.6g} 0.005 0.0001" rgba="0.2 0.4 0.9 1"/>',
        ]

        def slides(mass: float) -> list[str]:
            ds = 2 * tool.damping * np.sqrt(tool.side_k * mass)
            return [
                f'      <joint name="{n}" type="slide" axis="{ax}" stiffness="{tool.side_k:.6g}" damping="{ds:.6g}"/>'
                for n, ax in (("side", "0 1 0"), ("lift", "0 0 1"))
            ]

        if tool.give_k is not None:
            dg = 2 * tool.damping * np.sqrt(tool.give_k * tool.arm_mass)
            return [
                f'    <body name="arm" {frame}>',
                f'      <joint name="give" type="slide" axis="1 0 0" stiffness="{tool.give_k:.6g}" damping="{dg:.6g}"/>',
                *slides(tool.arm_mass),
                f'      <inertial pos="0 0 0" mass="{tool.arm_mass:.6g}" diaginertia="1e-5 1e-5 1e-5"/>',
                '      <body name="tip" gravcomp="1">',
                flex,
                *tip,
                "      </body>",
                "    </body>",
            ]
        return [f'    <body name="tip" {frame}>', flex, *slides(tool.mass), *tip, "    </body>"]

    @staticmethod
    def _hand(hand: Hand) -> tuple[list[str], list[str]]:
        mass, finger = 0.35, 0.05
        inertia = 1.2e-3
        lines = [
            f'    <body name="palm" pos="{_f(hand.at)}" quat="{_f(quat(hand.R))}" gravcomp="1">',
        ]
        for a, ax, k in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), hand.k_move, strict=True):
            d = 2 * 0.7 * np.sqrt(k * (mass + 2 * finger))
            lines.append(
                f'        <joint name="move/{a}" type="slide" axis="{ax}" stiffness="{k:.6g}" damping="{d:.6g}"/>'
            )
        for a, ax, k in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), hand.k_turn, strict=True):
            d = 2 * 0.7 * np.sqrt(k * inertia)
            lines.append(
                f'        <joint name="turn/{a}" type="hinge" axis="{ax}" pos="0 0 {-hand.pivot:.6g}" stiffness="{k:.6g}"'
                f' damping="{d:.6g}"/>'
            )
        lines.append(
            f'        <inertial pos="0 0 -0.08" mass="{mass:.6g}" diaginertia="{_f([inertia] * 3)}"/>'
        )
        for side, sign in (("up", 1.0), ("down", -1.0)):
            o = sign * hand.opening / 2
            tip = (o + sign * 0.0027, 0.0, 0.00025)
            shank = (o + sign * 0.004, 0.0, -0.02475)
            lines += [
                f'        <body name="{side}" gravcomp="1">',
                f'          <joint name="{side}" type="slide" axis="1 0 0"/>',
                f'          <inertial pos="{_f(tip)}" mass="{finger:.6g}" diaginertia="1e-5 1e-5 1e-5"/>',
                f'          <geom name="{side}/tip" type="box" pos="{_f(tip)}" size="0.0027 0.004 0.00475" contype="0"'
                f' conaffinity="{SKIN}" friction="{hand.friction:.6g} 0.005 0.0001" rgba="0.1 0.1 0.12 1"/>',
                f'          <geom name="{side}/shank" type="box" pos="{_f(shank)}" size="0.004 0.0065 0.02025"'
                f' contype="0" conaffinity="{SKIN}" friction="{hand.friction:.6g} 0.005 0.0001" rgba="0.1 0.1 0.12 1"/>',
                "        </body>",
            ]
        lines += ["    </body>"]
        kd = 2 * 0.7 * np.sqrt(hand.k_finger * finger)
        tail = ["  <actuator>"]
        for side in ("up", "down"):
            tail.append(
                f'    <position name="{side}" joint="{side}" kp="{hand.k_finger:.6g}" kv="{kd:.6g}"/>'
            )
        tail.append("  </actuator>")
        return lines, tail

    # ---- 돌리기 ----

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def turn(self, deg: Iterable[float], dt: float) -> float:
        """돌림판을 잰 각의 흐름대로 돌린다: deg는 dt초마다의 각(처음이 0) [도]. 돌린 각 [도]을 돌려준다.

        판은 무거운 몸이라 얹힌 것이 밀어도 제 흐름대로 가고, 얹힌 블록은 닿은 면의 마찰로만 따라 돈다.
        """
        assert self.table is not None
        m, d = self.model, self.data
        j = m.joint("turn")
        qa, da = int(j.qposadr[0]), int(j.dofadr[0])
        rad = np.radians(np.asarray(list(deg), dtype=np.float64))
        rate = np.gradient(rad, dt)
        first = float(d.qpos[qa])
        t = np.arange(round((len(rad) - 1) * dt / m.opt.timestep)) * m.opt.timestep
        k = np.minimum((t / dt).astype(np.int64), len(rad) - 2)
        u = t / dt - k
        # 잰 점 사이는 3차로 잇는다 (각과 빠르기가 둘 다 이어진다)
        angle = (
            (2 * u**3 - 3 * u**2 + 1) * rad[k]
            + (u**3 - 2 * u**2 + u) * dt * rate[k]
            + (-2 * u**3 + 3 * u**2) * rad[k + 1]
            + (u**3 - u**2) * dt * rate[k + 1]
        )
        speed = (
            (6 * u**2 - 6 * u) * rad[k] / dt
            + (3 * u**2 - 4 * u + 1) * rate[k]
            + (-6 * u**2 + 6 * u) * rad[k + 1] / dt
            + (3 * u**2 - 2 * u) * rate[k + 1]
        )
        for a, v in zip(angle, speed, strict=True):
            d.qpos[qa], d.qvel[da] = first + a, v
            mujoco.mj_step(m, d)
        d.qpos[qa], d.qvel[da] = first + rad[-1], 0.0
        return float(np.degrees(rad[-1]))

    def hold(self, seconds: float) -> None:
        """돌림판을 세워 둔 채 seconds만큼 기다린다."""
        assert self.table is not None
        j = self.model.joint("turn")
        qa, da = int(j.qposadr[0]), int(j.dofadr[0])
        still = float(self.data.qpos[qa])
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.data.qpos[qa], self.data.qvel[da] = still, 0.0
            mujoco.mj_step(self.model, self.data)

    def at(self, slot: Slot) -> F:
        """블록의 지금 자세 (4×4)."""
        b = self.ids[slot]
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[b].reshape(3, 3)
        T[:3, 3] = self.data.xpos[b]
        return T

    def snapshot(self) -> dict[Slot, F]:
        return {s: self.at(s) for s in self.free}

    def _set_base(self, to: F) -> None:
        """밑동을 to에 둔다: 따라가는 관절의 용수철이 쉬는 자리를 옮긴다. 도구나 손은 그 용수철에 끌려 제 빠르기로 따라온다."""
        u = self._frame.T @ (to - self._home)
        for j, v in zip(self._lead, u, strict=True):
            self.model.qpos_spring[self.model.jnt_qposadr[j]] = v
        if self.tool is not None and self.tool.give_k is None:
            # 휘는 관절의 멈춤턱도 밑동과 같이 간다
            self.model.jnt_range[self._lead[0]] = (u[0] - STOP, u[0] + STOP)
        self.where = np.array(to, dtype=np.float64)

    def move_base(self, to: F, speed: float) -> None:
        """도구나 손의 밑동을 지금 자리에서 to까지 speed로 곧게 보낸다."""
        start = self.where.copy()
        steps = max(1, round(float(np.linalg.norm(to - start)) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._set_base(start + (to - start) * k / steps)
            mujoco.mj_step(self.model, self.data)

    def glide(self, to: F, seconds: float) -> None:
        """도구나 손의 밑동을 지금 자리에서 to까지 seconds 동안 곧게 보낸다 (기록의 한 토막을 그대로 따라갈 때)."""
        start = self.where.copy()
        steps = max(1, round(seconds / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._set_base(start + (to - start) * k / steps)
            mujoco.mj_step(self.model, self.data)

    def bend(self, joint: str) -> float:
        """밑동을 따라가는 관절(`side`, `lift`, `give`, `move/x` 들)이 밑동에서 벗어난 양 [m]."""
        j = self.model.joint(joint)
        return float(self.data.qpos[j.qposadr[0]] - self.model.qpos_spring[j.qposadr[0]])

    def tilt_hand(self, deg: float, speed: float = 3.0) -> None:
        """손의 밑동을 다가가는 축(도구 z) 둘레로 지금보다 deg [°] 더 돌린다 (speed는 °/s)."""
        assert self.hand is not None
        j = int(self.model.joint("turn/z").qposadr[0])
        start = float(self.model.qpos_spring[j])
        steps = max(1, round(abs(deg) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self.model.qpos_spring[j] = start + np.radians(deg) * k / steps
            mujoco.mj_step(self.model, self.data)

    def push_to(self, depth: float, speed: float) -> None:
        """도구 밑동을 끝면에서 depth 깊이까지 (끝면 앞 gap에서 떠난다)."""
        assert self.tool is not None
        self.move_base(self._home + self.tool.axis * (self.tool.gap + depth), speed)

    @property
    def flex(self) -> float:
        """도구가 휜 양 [m] (밀면 +)."""
        if self.tool is not None and self.tool.give_k is None:
            return -self.bend("flex")
        return -float(self.data.joint("flex").qpos[0])

    def close_to(self, width: float, speed: float) -> None:
        """손가락 사이의 목표 폭을 width까지 좁힌다 (둘이 speed로 가까워진다)."""
        assert self.hand is not None
        now = self.hand.opening + 2 * float(self.data.ctrl[0])
        steps = max(1, round(abs(width - now) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._fingers(now + (width - now) * k / steps)

    def _fingers(self, width: float) -> None:
        assert self.hand is not None
        self.data.ctrl[0] = (width - self.hand.opening) / 2
        self.data.ctrl[1] = -(width - self.hand.opening) / 2
        mujoco.mj_step(self.model, self.data)

    def close_on(self, newton: float, speed: float, least: float) -> float:
        """두 손가락이 평균으로 newton [N]씩 누를 때까지 좁히고 그 목표 폭 [m]을 돌려준다. least보다 좁히지는 않는다. 실물은 서보 하나가 두
        손가락을 같이 움직여 합만 느낀다."""
        assert self.hand is not None
        width = self.hand.opening + 2 * float(self.data.ctrl[0])
        while width > least and float(np.abs(self.data.actuator_force[:2]).mean()) < newton:
            width -= speed * self.model.opt.timestep
            self._fingers(width)
        return width

    def hand_hits(self, slack: float = 3e-4) -> list[Slot]:
        """손이 지금 slack [m] 넘게 파고든 블록들. 손을 놓자마자 부르면 그 자리에 손이 들어갈 수 없다는 뜻이다.

        얼려 둔 블록이나 책상이면 (0, 0)으로 적는다."""
        own = {int(self.model.body(n).id) for n in ("palm", "up", "down")}
        back = {b: s for s, b in self.ids.items()}
        hit: set[Slot] = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a, b = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if c.dist < -slack and (a in own) != (b in own):
                hit.add(back.get(b if a in own else a, (0, 0)))
        return sorted(hit)

    def load_on(self, slot: Slot) -> float:
        """바로 위층이 이 블록을 누르는 힘 [N]."""
        body = self.ids[slot]
        above = {self.ids[s] for s in self.free if s[0] == slot[0] + 1}
        return self._force(body, above)

    def _force(self, body: int, others: set[int]) -> float:
        total, w = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            a, b = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if (a == body and b in others) or (b == body and a in others):
                mujoco.mj_contactForce(self.model, self.data, i, w)
                total += abs(float(w[0]))
        return total


def fallen(before: Mapping[Slot, F], now: Mapping[Slot, F], but: Slot | None = None) -> list[Slot]:
    """떨어지거나 넘어진 블록: 반 층 넘게 내려갔거나 30° 넘게 기울었다."""
    out = []
    for s, T0 in before.items():
        if s == but:
            continue
        T = now[s]
        tilt = float(np.degrees(np.arccos(np.clip(T[:3, 2] @ T0[:3, 2], -1.0, 1.0))))
        if T0[2, 3] - T[2, 3] > THICK / 2 or tilt > 30.0:
            out.append(s)
    return out
