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


@dataclass
class Tower:
    """탑 하나: 자리마다 처음 자세와 받침점 높이, 이 탑의 마찰과 도구 단단함."""

    poses: dict[Slot, F]
    heights: dict[Slot, F]
    friction: float
    spring: float
    extra: dict[str, float] = field(default_factory=dict)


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
            sides[i] = i * (WIDTH + rng.uniform(*s.gap_mm) * 1e-3)
        for i in (-1, 0, 1):
            along = rng.normal(0.0, s.along_mm) * 1e-3
            turn = np.radians(rng.normal(0.0, s.yaw_deg)) if i == 0 else 0.0
            # 홀수 층: 자리 i는 +y 쪽으로, 짝수 층: 자리 i는 −x 쪽으로 (실물 탑의 이름과 같다)
            xy = (along, sides[i]) if odd else (-sides[i], along)
            poses[(layer, i)] = pose(xy[0], xy[1], z, turn if odd else np.pi / 2 + turn)
            heights[(layer, i)] = surface(rng, s, sigma)
        z += THICK + max(float(heights[(layer, i)].max()) for i in (-1, 0, 1)) + 2e-6
    return Tower(
        poses,
        heights,
        float(rng.uniform(*s.friction)),
        float(rng.uniform(*s.spring)),
        {"sigma_mm": sigma},
    )


@dataclass(frozen=True)
class Tool:
    """도구 끝의 출발 자리: `face`는 미는 끝면의 가운데, `axis`는 미는 쪽(수평)."""

    face: F
    axis: F
    gap: float = 0.003
    side_k: float = 3000.0
    mass: float = 0.006
    damping: float = 0.4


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


class World:
    """탑과 도구나 손 하나가 든 물리."""

    def __init__(
        self,
        tower: Tower,
        *,
        frozen: Iterable[Slot] = (),
        tool: Tool | None = None,
        hand: Hand | None = None,
        contact_s: float = 0.002,
        step_s: float = 0.001,
        solimp: str = "0.98 0.99 0.0005",
    ) -> None:
        self.tower, self.tool, self.hand = tower, tool, hand
        still = set(frozen)
        self.free = [s for s in tower.poses if s not in still]
        mu = tower.friction
        lines = [
            '<mujoco model="tower-world">',
            f'  <option timestep="{step_s:.6g}" integrator="implicitfast" cone="elliptic" impratio="10"/>',
            '  <size memory="64M"/>',
            "  <default>",
            f'    <geom condim="3" friction="{mu:.6g} 0.005 0.0001" solref="{contact_s:.6g} 1" solimp="{solimp}"/>',
            f'    <default class="outer"><geom type="box" size="{_f((LENGTH / 2, WIDTH / 2, (THICK - INSET) / 2))}"'
            f' contype="{OUTER}" conaffinity="{OUTER | WORLD | SUPPORT}" mass="0" rgba="0.92 0.92 0.88 1"/></default>',
            f'    <default class="support"><geom type="sphere" size="{SUPPORT_R:.6g}" contype="{SUPPORT}"'
            ' conaffinity="0" mass="0" group="3"/></default>',
            f'    <default class="skin"><geom type="box" size="{_f((LENGTH / 2, WIDTH / 2, THICK / 2))}"'
            f' contype="{SKIN}" conaffinity="0" mass="0" group="4"/></default>',
            "  </default>",
            "  <worldbody>",
            '    <light pos="0.3 -0.3 0.8" dir="-0.3 0.3 -0.8"/>',
            f'    <geom name="desk" type="plane" size="1 1 0.01" contype="{WORLD}" conaffinity="{OUTER}"'
            ' friction="0.3 0.005 0.0001" rgba="0.4 0.3 0.25 1"/>',
        ]
        inertia = (
            MASS / 12 * (WIDTH**2 + THICK**2),
            MASS / 12 * (LENGTH**2 + THICK**2),
            MASS / 12 * (LENGTH**2 + WIDTH**2),
        )
        for slot, T in tower.poses.items():
            n, h = name(slot), tower.heights[slot]
            if slot in still:
                lines += self._geoms(n, T, h, "    ")
                continue
            lines += [
                f'    <body name="{n}" pos="{_f(T[:3, 3])}" quat="{_f(quat(T[:3, :3]))}">',
                f'      <freejoint name="{n}"/>',
                f'      <inertial pos="0 0 0" mass="{MASS:.6g}" diaginertia="{_f(inertia)}"/>',
                *self._geoms(n, np.eye(4), h, "      "),
                "    </body>",
            ]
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
        self._base = 0.0
        self._home: F = self.data.mocap_pos.copy()
        mujoco.mj_forward(self.model, self.data)

    # ---- 만들기 ----

    @staticmethod
    def _geoms(n: str, T: F, heights: F, pad: str) -> list[str]:
        R, p, q = T[:3, :3], T[:3, 3], _f(quat(T[:3, :3]))
        outer = R @ np.array([0.0, 0.0, -INSET / 2]) + p
        out = [
            f'{pad}<geom name="{n}/outer" class="outer" pos="{_f(outer)}" quat="{q}"/>',
            f'{pad}<geom name="{n}/skin" class="skin" pos="{_f(p)}" quat="{q}"/>',
        ]
        for k, ((x, y), h) in enumerate(zip(POINTS, heights, strict=True)):
            at = R @ np.array([x, y, THICK / 2 - SUPPORT_R + h]) + p
            out.append(f'{pad}<geom name="{n}/s{k}" class="support" pos="{_f(at)}"/>')
        return out

    @staticmethod
    def _tool(tool: Tool, spring: float, mu: float) -> list[str]:
        up = np.array([0.0, 0.0, 1.0])
        R = np.column_stack([tool.axis, np.cross(up, tool.axis), up])
        at = tool.face - tool.axis * (tool.gap + TIP)
        d = 2 * tool.damping * np.sqrt(spring * tool.mass)
        ds = 2 * tool.damping * np.sqrt(tool.side_k * tool.mass)
        return [
            f'    <body name="base" mocap="true" pos="{_f(at)}" quat="{_f(quat(R))}">',
            '      <body name="tip" gravcomp="1">',
            f'        <joint name="flex" type="slide" axis="1 0 0" stiffness="{spring:.6g}" damping="{d:.6g}"'
            f' limited="true" range="{-STOP:.6g} {STOP:.6g}"/>',
            f'        <joint name="side" type="slide" axis="0 1 0" stiffness="{tool.side_k:.6g}" damping="{ds:.6g}"/>',
            f'        <joint name="lift" type="slide" axis="0 0 1" stiffness="{tool.side_k:.6g}" damping="{ds:.6g}"/>',
            f'        <inertial pos="0 0 0" mass="{tool.mass:.6g}" diaginertia="1e-6 1e-6 1e-6"/>',
            f'        <geom name="tip" type="box" size="{_f((TIP, TIP, TIP))}" contype="0" conaffinity="{SKIN}"'
            f' friction="{mu:.6g} 0.005 0.0001" rgba="0.2 0.4 0.9 1"/>',
            "      </body>",
            "    </body>",
        ]

    @staticmethod
    def _hand(hand: Hand) -> tuple[list[str], list[str]]:
        mass, finger = 0.35, 0.05
        inertia = 1.2e-3
        lines = [
            f'    <body name="base" mocap="true" pos="{_f(hand.at)}" quat="{_f(quat(hand.R))}">',
            '      <body name="palm" gravcomp="1">',
        ]
        for a, ax, k in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), hand.k_move, strict=True):
            d = 2 * 0.7 * np.sqrt(k * (mass + 2 * finger))
            lines.append(
                f'        <joint name="move/{a}" type="slide" axis="{ax}" stiffness="{k:.6g}" damping="{d:.6g}"/>'
            )
        for a, ax, k in zip("xyz", ("1 0 0", "0 1 0", "0 0 1"), hand.k_turn, strict=True):
            d = 2 * 0.7 * np.sqrt(k * inertia)
            lines.append(
                f'        <joint name="turn/{a}" type="hinge" axis="{ax}" pos="0 0 -0.1" stiffness="{k:.6g}"'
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
        lines += ["      </body>", "    </body>"]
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

    def at(self, slot: Slot) -> F:
        """블록의 지금 자세 (4×4)."""
        b = self.ids[slot]
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[b].reshape(3, 3)
        T[:3, 3] = self.data.xpos[b]
        return T

    def snapshot(self) -> dict[Slot, F]:
        return {s: self.at(s) for s in self.free}

    def move_base(self, to: F, speed: float) -> None:
        """도구나 손의 밑동을 지금 자리에서 to까지 speed로 곧게 보낸다."""
        start = self.data.mocap_pos[0].copy()
        steps = max(1, round(float(np.linalg.norm(to - start)) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self.data.mocap_pos[0] = start + (to - start) * k / steps
            mujoco.mj_step(self.model, self.data)

    def push_to(self, depth: float, speed: float) -> None:
        """도구 밑동을 끝면에서 depth 깊이까지 (끝면 앞 gap에서 떠난다)."""
        assert self.tool is not None
        self.move_base(self._home[0] + self.tool.axis * (self.tool.gap + depth), speed)

    @property
    def flex(self) -> float:
        """도구가 휜 양 [m] (밀면 +)."""
        return -float(self.data.joint("flex").qpos[0])

    def close_to(self, width: float, speed: float) -> None:
        """손가락 사이의 목표 폭을 width까지 좁힌다 (둘이 speed로 가까워진다)."""
        assert self.hand is not None
        now = self.hand.opening + 2 * float(self.data.ctrl[0])
        steps = max(1, round(abs(width - now) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            w = now + (width - now) * k / steps
            self.data.ctrl[0] = (w - self.hand.opening) / 2
            self.data.ctrl[1] = -(w - self.hand.opening) / 2
            mujoco.mj_step(self.model, self.data)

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
