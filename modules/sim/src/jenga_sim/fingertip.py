"""손끝 환경 (0007의 4, Fable 검토 2026-12-12의 걸음 1): 밀기를 배우려고 줄인 탑.

탑 전체(39개)를 다 풀면 느려서 미는 블록 둘레만 푼다:

- 과녁 층과 위아래 한 층의 블록(아홉까지)은 자유 몸체다.
- 그 아래 층은 고정 받침이다 (블록 셋의 상자와 윗면 받침점, 블록마다 높이). 과녁이 2층이면 책상이 받침이다.
- 그 위 층들은 한 몸(위 덩어리)이다: 바로 위 층 블록 셋의 모양에 그 위 층들의 무게를 더한다.
- 손가락은 보낸 자리(mocap 손)에 용수철로 매달린다 (미는 쪽, 옆, 위아래 세기). 실물 손끝은 J5 쪽으로 무르다 (옆 1 N에
  4.9 mm, 0007의 2). 손가락의 무게는 팔이 받친다 (중력 보상).
- 미는 걸음은 실물 보며 밀기(`jenga_skills.tap.push_watched`)를 따른다: 출발 자리에서 앞 걸음까지 간 깊이를 지나 새 깊이까지
  곧게 밀고, 조금 물러난 뒤 출발 자리로 돌아와 선다. 출발 자리로 돌아오는 길과 앞 깊이까지 가는 빈 길은 손가락이 아무것도
  안 건드리는 동안 건너뛴다 (뛰어 놓기).

블록마다의 성질은 받침점 높이(`surface_heights`)로, 마찰과 닿음 시간 상수는 params로 준다. 무엇을 얼마나 흩을지, 관측과
보상은 학습 쪽(`jenga_learn`)이 정한다.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import mujoco
import numpy as np
from numpy.typing import NDArray

from jenga_sim.blocks import (
    WORLD_BIT,
    _fmt,
    block_defaults,
    block_geoms,
    block_inertial,
    block_names,
    quat_wxyz,
)
from jenga_sim.layout import tower_layout
from jenga_sim.tower_env import PUSHER_HALF, TOUCH_MARGIN
from jenga_tower import JengaParams, build_order

FINGER_MASS = 0.02
"""손가락 몸의 무게 [kg]: 용수철과 함께 손끝이 떠는 빠르기를 정한다 (300 N/m면 약 20 Hz)"""
SETTLE_S = 0.3
"""만든 뒤 가라앉히는 시간 [s]"""
PRE_CONTACT = 0.001
"""앞 깊이까지 뛰어 놓을 때 과녁 끝면 앞에 남기는 틈 [m]"""
FALL_DROP = 0.005
"""블록이 이만큼 넘게 내려가면 떨어진 것이다 [m]"""
FALL_TILT = np.radians(15.0)
"""블록이 이만큼 넘게 기울면 떨어진 것이다"""


@dataclass(frozen=True)
class FingertipCase:
    """한 판의 탑과 손가락. 흩을 값은 학습 쪽이 뽑아 준다."""

    layer: int
    """과녁 층 (2 ~ 층 수 − 1)"""
    index: int
    """과녁 자리 (−1, 0, 1)"""
    sign: int = 1
    """미는 쪽: +1이면 과녁 블록의 길이 축(x)을 따라, −1이면 거꾸로"""
    layers: int = 13
    """탑의 층 수"""
    surfaces: Mapping[str, Sequence[float]] = field(default_factory=dict)
    """블록 이름 → 받침점 높이 열둘 [m] (`surface_heights`)"""
    stiffness: tuple[float, float, float] = (300.0, 200.0, 300.0)
    """손가락 용수철 [N/m]: 미는 쪽, 옆, 위아래"""
    damping_ratio: float = 1.0
    standoff: float = 0.006
    """출발 자리에서 손가락 앞면과 과녁 끝면(참값) 사이 [m]"""
    offset: tuple[float, float] = (0.0, 0.0)
    """출발 자리의 옆·위 어긋남 [m] (과녁 끝면 가운데에서)"""


class FingertipEnv:
    """손끝 환경 한 판. 만들면 가라앉힌 탑과 출발 자리의 손가락에서 시작한다."""

    def __init__(self, params: JengaParams, case: FingertipCase) -> None:
        self.params, self.case = params, case
        L, n = case.layer, case.layers
        if not 2 <= L <= n - 1:
            raise ValueError(f"과녁 층은 2 ~ {n - 1}층이다: {L}")
        if case.index not in (-1, 0, 1) or case.sign not in (-1, 1):
            raise ValueError(f"과녁 자리는 −1·0·1, 미는 쪽은 ±1이다: {case.index}, {case.sign}")
        slots = [s for s in build_order(params) if s[0] <= n]
        names = block_names(params)[: len(slots)]
        self.layer_of = {name: s[0] for name, s in zip(names, slots, strict=True)}
        self.index_of = {name: s[1] for name, s in zip(names, slots, strict=True)}
        self.tower = tower_layout(params, n, case.surfaces)
        self.free = [name for name in names if L - 1 <= self.layer_of[name] <= L + 1]
        base = [name for name in names if self.layer_of[name] == L - 2]
        lump = [name for name in names if self.layer_of[name] == L + 2]
        above = [name for name in names if self.layer_of[name] > L + 2]
        self.target = next(
            name
            for name in self.free
            if self.layer_of[name] == L and self.index_of[name] == case.index
        )
        T = self.tower[self.target]
        self.axis = case.sign * T[:3, 0]
        """미는 쪽 (셀 좌표의 단위 벡터)"""
        self.across = np.cross(np.array([0.0, 0.0, 1.0]), self.axis)
        face = T[:3, 3] - self.axis * params.block.length / 2
        self.start = (
            face
            - self.axis * (case.standoff + PUSHER_HALF[0])
            + self.across * case.offset[0]
            + np.array([0.0, 0.0, case.offset[1]])
        )
        """출발 자리의 손(손가락 가운데) [m]"""
        xml = self._mjcf(base, lump, above)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._body = {
            name: self.model.body(name).id for name in [*self.free, *(["lump"] if lump else [])]
        }
        self._finger_q = [
            int(self.model.jnt_qposadr[self.model.joint(f"finger/{a}").id]) for a in "xyz"
        ]
        self._finger_v = [
            int(self.model.jnt_dofadr[self.model.joint(f"finger/{a}").id]) for a in "xyz"
        ]
        self._touch = int(self.model.sensor_adr[self.model.sensor("finger").id])
        self.hand_depth = 0.0
        """손이 출발 자리에서 미는 쪽으로 간 깊이 [m]"""
        mujoco.mj_forward(self.model, self.data)
        self.run(SETTLE_S)
        self.settled = self.poses()
        """가라앉힌 뒤의 자세: 움직임은 여기에 댄다"""

    def _mjcf(self, base: list[str], lump: list[str], above: list[str]) -> str:
        p, case = self.params, self.case
        s = p.sim
        b = p.block
        lines = [
            '<mujoco model="jenga-fingertip">',
            f'  <option timestep="{s.timestep:.6g}" integrator="implicitfast" cone="elliptic" impratio="10"/>',
            *block_defaults(p, s.contact_time),
            "  <worldbody>",
        ]
        # 책상은 늘 둔다: 과녁이 2층이면 받침이고, 높은 층이면 떨어진 블록이 받힌다
        lines.append(
            f'    <geom name="desk" type="plane" size="1 1 0.01" contype="{WORLD_BIT}" conaffinity="1"'
            f' friction="{s.desk_friction:.6g} 0.005 0.0001"/>'
        )
        for name in base:
            lines += block_geoms(p, name, case.surfaces.get(name), self.tower[name], indent="    ")
        for name in self.free:
            T = self.tower[name]
            lines += [
                f'    <body name="{name}" childclass="jenga-block" pos="{_fmt(T[:3, 3])}" quat="{_fmt(quat_wxyz(T))}">',
                f'      <freejoint name="{name}"/>',
                "      " + block_inertial(p),
                *block_geoms(p, name, case.surfaces.get(name)),
                "    </body>",
            ]
        if lump:
            centre = np.mean([self.tower[name][:3, 3] for name in lump], axis=0)
            frame = np.eye(4)
            frame[:3, 3] = centre
            stack = [*lump, *above]
            mass = b.mass * len(stack)
            com = np.mean([self.tower[name][:3, 3] for name in stack], axis=0) - centre
            height = (len({self.layer_of[name] for name in stack})) * b.thickness
            inertia = (
                mass / 12 * (b.length**2 + height**2),
                mass / 12 * (b.length**2 + height**2),
                mass / 12 * (2 * b.length**2),
            )
            lines += [
                f'    <body name="lump" childclass="jenga-block" pos="{_fmt(centre)}">',
                '      <freejoint name="lump"/>',
                f'      <inertial pos="{_fmt(com)}" mass="{mass:.6g}" diaginertia="{_fmt(inertia)}"/>',
            ]
            inv = np.linalg.inv(frame)
            for name in lump:
                lines += block_geoms(p, name, case.surfaces.get(name), inv @ self.tower[name])
            lines.append("    </body>")
        R = np.column_stack([self.axis, self.across, [0.0, 0.0, 1.0]])
        hand = np.eye(4)
        hand[:3, :3] = R
        kx, ky, kz = case.stiffness
        joints = "".join(
            f'      <joint name="finger/{a}" type="slide" axis="{ax}" stiffness="{k:.6g}"'
            f' damping="{2 * case.damping_ratio * np.sqrt(k * FINGER_MASS):.6g}"/>\n'
            for a, ax, k in (("x", "1 0 0", kx), ("y", "0 1 0", ky), ("z", "0 0 1", kz))
        )
        touch = " ".join(f"{h + TOUCH_MARGIN:.6g}" for h in PUSHER_HALF)
        lines += [
            f'    <body name="hand" mocap="true" pos="{_fmt(self.start)}" quat="{_fmt(quat_wxyz(hand))}">',
            '      <body name="finger" gravcomp="1">',
            joints.rstrip("\n"),
            f'        <inertial pos="0 0 0" mass="{FINGER_MASS:.6g}" diaginertia="1e-6 1e-6 1e-6"/>',
            f'        <geom name="finger" type="box" size="{_fmt(PUSHER_HALF)}" contype="0" conaffinity="1"'
            f' friction="{s.friction:.6g} 0.005 0.0001" solref="{s.contact_time:.6g} 1"/>',
            f'        <site name="finger" type="box" size="{touch}"/>',
            "      </body>",
            "    </body>",
            "  </worldbody>",
            '  <sensor>\n    <touch name="finger" site="finger"/>\n  </sensor>',
            "</mujoco>",
        ]
        return "\n".join(lines) + "\n"

    @property
    def time(self) -> float:
        return float(self.data.time)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def poses(self) -> dict[str, NDArray[np.float64]]:
        """자유 블록과 위 덩어리("lump")의 자세 (셀 좌표의 4×4, m)."""
        out = {}
        for name, body in self._body.items():
            T = np.eye(4)
            T[:3, :3] = self.data.xmat[body].reshape(3, 3)
            T[:3, 3] = self.data.xpos[body]
            out[name] = T
        return out

    def finger_force(self) -> float:
        """손가락이 받는 닿음 힘(수직 성분의 합) [N]."""
        return float(self.data.sensordata[self._touch])

    def target_moved(self) -> float:
        """과녁이 가라앉힌 자리에서 미는 쪽으로 간 길이 [m]."""
        body = self._body[self.target]
        return float((self.data.xpos[body] - self.settled[self.target][:3, 3]) @ self.axis)

    def _hand_at(self, depth: float) -> None:
        self.data.mocap_pos[0] = self.start + self.axis * depth
        self.hand_depth = depth

    def jump(self, depth: float) -> None:
        """손을 깊이 depth로 뛰어 놓고 손가락 용수철을 쉬게 한다. 손가락이 아무것도 안 건드리는 동안에만 쓴다."""
        self._hand_at(depth)
        self.data.qpos[self._finger_q] = 0.0
        self.data.qvel[self._finger_v] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def stroke(self, depth: float, speed: float) -> None:
        """손을 지금 깊이에서 depth까지 speed [m/s]로 곧게 보낸다."""
        start = self.hand_depth
        steps = max(1, round(abs(depth - start) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._hand_at(start + (depth - start) * k / steps)
            mujoco.mj_step(self.model, self.data)

    def push_step(
        self, depth: float, speed: float, back: float = 0.002, rest: float = 0.2
    ) -> float:
        """보며 밀기 한 걸음: 출발 자리에서 앞 깊이를 지나 depth까지 밀고, back만큼 물러난 뒤 출발 자리로 돌아와 rest만큼
        선다. 손가락이 과녁 끝면에 못 닿는 깊이면 서기만 한다. 돌려주는 것은 미는 동안 손가락이 받은 가장 큰 힘 [N]."""
        reach = self.case.standoff + self.target_moved() - PRE_CONTACT
        if depth <= reach:
            self.run(rest)
            return 0.0
        if reach > self.hand_depth:
            self.jump(reach)
        peak = 0.0
        start = self.hand_depth
        steps = max(1, round(abs(depth - start) / speed / self.model.opt.timestep))
        for k in range(1, steps + 1):
            self._hand_at(start + (depth - start) * k / steps)
            mujoco.mj_step(self.model, self.data)
            peak = max(peak, self.finger_force())
        self.stroke(max(0.0, depth - back), speed)
        self.jump(0.0)
        self.run(rest)
        return peak

    def load_on(self, name: str) -> float:
        """블록 name을 바로 위층 몸(블록이나 위 덩어리)이 누르는 힘 [N] (지금 자세에서, 닿음 힘의 수직 성분 합)."""
        m, d = self.model, self.data
        body = m.body(name).id
        above = {
            b
            for n, b in self._body.items()
            if n == "lump" or self.layer_of.get(n) == self.layer_of[name] + 1
        }
        total = 0.0
        wrench = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
            if (b1 == body and b2 in above) or (b2 == body and b1 in above):
                mujoco.mj_contactForce(m, d, i, wrench)
                total += abs(float(wrench[0]))
        return total

    def fallen(self) -> list[str]:
        """떨어진 블록 (과녁 밖에서 FALL_DROP 넘게 내려가거나 FALL_TILT 넘게 기운 것, 과녁도 같다)."""
        now = self.poses()
        out = []
        for name, T in now.items():
            T0 = self.settled[name]
            drop = T0[2, 3] - T[2, 3]
            tilt = float(np.arccos(np.clip(T[:3, 2] @ T0[:3, 2], -1.0, 1.0)))
            if drop > FALL_DROP or tilt > FALL_TILT:
                out.append(name)
        return out
