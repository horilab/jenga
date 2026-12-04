"""탑만 환경 (horibot 0046의 시뮬레이션, 0003의 1): 팔 없이 책상, 블록, 미는 손가락. 1층 학습과 블록 모델 확인에 쓴다.

전체 시뮬레이션(horibot)과 같은 블록 조각(`block_mjcf`)과 마찰 값을 쓴다. 한 걸음과 닿음의 시간 상수는 이 환경의 값이다
(`params/jenga.toml`의 [sim]). 홈 있는 모양은 기본으로 넣지 않는다: 미는 손가락은 블록 끝면만 밀어 바깥 상자로 된다.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from jenga_sim.blocks import TOUCH_BIT, WORLD_BIT, block_mjcf, block_names, quat_wxyz
from jenga_tower import JengaParams, TowerGeometry, place_target

PUSHER_HALF = (0.005, 0.004, 0.004)
"""미는 손가락의 반크기 [m]: 미는 쪽 10 mm, 옆과 위아래 8 mm (손가락 끝을 어림한 상자)"""
PUSHER_HOME = (0.0, 0.0, 1.0)
"""쓰지 않을 때 미는 손가락을 두는 곳: 탑 위 멀리"""


@dataclass(frozen=True)
class Push:
    """밀기 한 번의 결과."""

    force_mean: float
    """미는 손가락이 블록에 닿은 동안 받은 힘의 평균 [N]"""
    force_max: float
    """가장 큰 힘 [N]: 처음 닿을 때 튀는 값이 든다"""
    moved: float
    """민 블록이 길이 방향으로 간 거리 [m]"""
    others: float
    """다른 블록이 가장 많이 움직인 거리 [m]"""


def env_mjcf(params: JengaParams, poses: dict[str, NDArray[np.float64]], *, grooves: bool) -> str:
    """탑만 환경의 MJCF: 블록 조각에 한 걸음, 책상, 미는 손가락을 더한다."""
    blocks = block_mjcf(params, poses, grooves=grooves, solref_time=params.sim.contact_time)
    s = params.sim
    pusher_affinity = TOUCH_BIT if grooves else 1
    option = (
        f'  <option timestep="{s.timestep:.6g}" integrator="implicitfast" cone="elliptic"'
        ' impratio="10"/>\n'
    )
    world = (
        f'    <geom name="desk" type="plane" size="2 2 0.01" contype="{WORLD_BIT}" conaffinity="1"'
        f' friction="{s.desk_friction:.6g} 0.005 0.0001" rgba="0.35 0.25 0.2 1"/>\n'
        f'    <body name="pusher" mocap="true" pos="{" ".join(map(str, PUSHER_HOME))}">\n'
        f'      <geom name="pusher" type="box" size="{" ".join(map(str, PUSHER_HALF))}"'
        f' contype="0" conaffinity="{pusher_affinity}" rgba="0.2 0.4 0.9 1"/>\n'
        "    </body>\n"
    )
    head = '<mujoco model="jenga-blocks">\n'
    assert blocks.startswith(head) and "  <worldbody>\n" in blocks
    xml = '<mujoco model="jenga-tower">\n' + option + blocks.removeprefix(head)
    return xml.replace("  <worldbody>\n", "  <worldbody>\n" + world, 1)


class TowerEnv:
    """탑만 환경. `place`로 블록을 놓고, `run`으로 시간을 보내고, `push`로 민다."""

    def __init__(
        self, params: JengaParams, poses: dict[str, NDArray[np.float64]], *, grooves: bool = False
    ) -> None:
        self.params = params
        self.geom = TowerGeometry(params)
        self.names = block_names(params)
        self.model = mujoco.MjModel.from_xml_string(env_mjcf(params, poses, grooves=grooves))
        self.data = mujoco.MjData(self.model)
        self._qpos = {n: int(self.model.jnt_qposadr[self.model.joint(n).id]) for n in self.names}
        self._body = {n: self.model.body(n).id for n in self.names}
        self._pusher_geom = self.model.geom("pusher").id
        self.place(poses)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def place(self, poses: dict[str, NDArray[np.float64]]) -> None:
        """블록을 놓고 멈춘다 (주지 않은 블록은 그대로)."""
        for name, T in poses.items():
            a = self._qpos[name]
            self.data.qpos[a : a + 3] = T[:3, 3]
            self.data.qpos[a + 3 : a + 7] = quat_wxyz(T)
        self.data.qvel[:] = 0.0
        self.data.mocap_pos[0] = PUSHER_HOME
        mujoco.mj_forward(self.model, self.data)

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)

    def poses(self) -> dict[str, NDArray[np.float64]]:
        """블록마다 자세 (셀 좌표의 4×4, m): 참값."""
        out = {}
        for name, body in self._body.items():
            T = np.eye(4)
            T[:3, :3] = self.data.xmat[body].reshape(3, 3)
            T[:3, 3] = self.data.xpos[body]
            out[name] = T
        return out

    def _pusher_force(self) -> float:
        total = 0.0
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self._pusher_geom in (contact.geom1, contact.geom2):
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                total += abs(wrench[0])
        return total

    def push(
        self, layer: int, index: int, depth: float, *, speed: float = 0.01, gap: float = 0.005
    ) -> Push:
        """자리 (layer, index)의 블록을 길이 방향으로 depth만큼 민다: 미는 손가락을 끝면에서 gap 띄운 곳에서 출발해
        speed로 곧게 간다. 그 자리의 블록은 지금 그 자리에 가장 가까운 블록이다."""
        target = place_target(self.geom, self.params, layer, index)
        axis = target[:3, 0]
        before = self.poses()
        name = min(
            self.names, key=lambda n: float(np.linalg.norm(before[n][:3, 3] - target[:3, 3]))
        )
        start = target[:3, 3] - axis * (self.params.block.length / 2 + PUSHER_HALF[0] + gap)
        travel = gap + depth
        steps = max(1, round(travel / speed / self.model.opt.timestep))
        forces: list[float] = []
        for k in range(1, steps + 1):
            self.data.mocap_pos[0] = start + axis * travel * k / steps
            mujoco.mj_step(self.model, self.data)
            if (f := self._pusher_force()) > 0.0:
                forces.append(f)
        self.data.mocap_pos[0] = PUSHER_HOME
        after = self.poses()
        moved = float((after[name][:3, 3] - before[name][:3, 3]) @ axis)
        others = max(
            float(np.linalg.norm(after[n][:3, 3] - before[n][:3, 3]))
            for n in self.names
            if n != name
        )
        return Push(
            force_mean=float(np.mean(forces)) if forces else 0.0,
            force_max=max(forces, default=0.0),
            moved=moved,
            others=others,
        )
