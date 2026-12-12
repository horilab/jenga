"""가짜 세상과 가짜 인식 (0003의 8): 솜씨와 흐름을 버스와 실물 없이 끝까지 돌린다. 시험이 쓴다.

- 가짜 세상은 블록마다 참 자세를 갖고, 가짜 로봇(`horilab_robot.fake`)의 잡기, 풀기, 지킴이 있는 직선에 따라 블록을
  옮긴다. 물리는 흉내 내지 않는다: 놓은 블록은 놓은 자세 그대로 있고, 무너짐과 놓기 오차는 시험이 일으킨다.
  - 홈으로 잡기(벌려 잡기)와 나온 끝을 옆에서 물기(닫아 잡기)는 끝점이 그 잡는 자세 가까이에 있으면 잡힌다.
  - 지킴이 있는 직선: 쥔 블록이 내려가다 받치는 블록에 닿으면 선다. 쥔 것이 없으면 손가락 끝이 블록 끝면을 길이
    방향으로 밀어 블록을 옮긴다. 미는 부하는 블록마다 시험이 정하고(`loads`), 기준을 넘으면 끝면에 닿은 곳에서 선다.
- 가짜 인식은 가짜 세상의 블록을 답한다. 집는 자리를 보면 그 범위의 블록, 쌓는 동안 탑을 보면 탑 가운데에서 정한 거리
  안에서 위에서 보이는(위에 겹친 블록이 없는) 블록, 판 중에 탑을 보면(다시 보기, 끝면) 그 거리 안의 블록 전부다.
- 가짜 자세 표(`fake_table`)는 4층부터 맨 위층 아래까지(13층 탑이면 4~12층) 모든 자리의 밀기·물기와 탑 위에 놓기를
  담는다. 출발 자세의 끝점은 설계 코드와 같은 셈으로 둔다.
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Ask, Pose
from horilab_robot import GripAction
from horilab_robot.fake import FakeRobot
from jenga_msgs import Block, BlockMove, Look, SceneBlock, Seen
from jenga_skills.names import (
    PICK_VIEW,
    WAIT,
    Reach,
    end_view,
    grab_start,
    place_start,
    push_start,
    stack_start,
    top_view,
    tour_view,
)
from jenga_skills.starts import start_pose
from jenga_tower import (
    INDICES,
    PICK_PITCH,
    JengaParams,
    T_block_side,
    T_block_tool,
    TowerGeometry,
    fit_block,
    moved,
    pick_spots,
    place_target,
    slot_fit,
)

GRASP_REACH = 2.0e-3
"""끝점이 홈 잡기 자세에서 이만큼 안이면 잡힌다 (0001의 블록: 닫은 손가락 끝이 2.1~2.3 mm 어긋나도 들어간다)."""
GRASP_ALIGN = math.cos(math.radians(3.0))
"""도구 축과 손가락 방향이 홈 잡기 자세에서 이 각 안이면 잡힌다."""
SIDE_REACH = 3.0e-3
"""끝점이 나온 끝을 옆에서 무는 자세에서 이만큼 안이면 물린다."""
PUSH_ALIGN = math.cos(math.radians(5.0))
"""손가락 끝이 블록 길이 방향과 이 각 안으로 움직이면 끝면을 민다."""
FACE_SLACK = 1.0e-3
"""손가락 끝이 끝면에서 이만큼 앞에서 출발해도 닿은 채로 본다."""
LOOSE = 1.0
"""시험이 정하지 않은 블록을 밀 때의 부하 [%]: 헐겁다."""
SHRINK = 0.5e-3
"""블록 바닥이 겹치는지 볼 때 블록을 이만큼 줄인다: 맞닿은 이웃 블록은 겹친 것이 아니다."""
TOWER_VIEW = 0.15
"""탑을 보면 탑 가운데에서 이 거리 [m] 안의 블록을 본다."""
HIGH = 6e-3
"""`high_contacts` 동안 내려놓을 때 닿는 곳이 이만큼 높다 [m]."""
TURN = np.diag([-1.0, -1.0, 1.0, 1.0])
"""블록 틀을 z 둘레로 180° 돌린다 (블록은 같은 모양이다)."""
SCENE_MATCH = 10e-3
"""걸음 장에서 앞 장의 블록과 물음 장면의 블록을 가운데끼리 이 거리 [m] 안에서 짝짓는다 (블록 가운데는 18 mm 넘게 떨어진다)."""


def _rot_z(a: float) -> NDArray[np.float64]:
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


class FakeWorld:
    """가짜 세상. `horilab_robot.fake.World`다."""

    def __init__(self, params: JengaParams) -> None:
        self.params = params
        self.geom = TowerGeometry(params)
        self.blocks: dict[int, NDArray[np.float64]] = {}
        """블록 번호 → 블록 자세 (셀 좌표의 4×4, m)"""
        self.held: int | None = None
        self._tool_block: NDArray[np.float64] | None = None
        self.place_errors: list[tuple[float, float, float] | None] = []
        """다음 놓기부터 차례로 더하는 오차: 블록 좌표의 x, y [m]와 z 둘레 돌림 [rad]. None이면 그 놓기는 오차가 없다"""
        self.slips = 0
        """다음 잡기를 이만큼 놓친다"""
        self.high_contacts = 0
        """다음 내려놓기를 이만큼 HIGH만큼 위에서 닿는다 (책상이나 아래층이 높을 때)"""
        self.loads: dict[int, list[float]] = {}
        """블록 번호 → 밀 때마다 차례로 읽히는 부하 [%]. 마지막 값이 이어진다. 없으면 헐겁다"""
        self.falls = 0
        """다음 풀기부터 이만큼 놓은 블록이 탑에서 떨어진다 (탑 앞 책상으로)"""
        self.fallen: list[int] = []
        """떨어진 블록 번호 (차례대로)"""
        self._next = 0

    def add(self, T: NDArray[np.float64]) -> int:
        """블록 하나를 놓는다."""
        self._next += 1
        self.blocks[self._next] = np.array(T, dtype=float)
        return self._next

    def remove(self, ids: list[int]) -> None:
        for i in ids:
            del self.blocks[i]

    def _flat(self, x: float, y: float, yaw: float = 0.0) -> NDArray[np.float64]:
        T = _rot_z(yaw)
        T[:3, 3] = [x, y, self.params.block.thickness / 2]
        return T

    def in_pick_area(self, T: NDArray[np.float64]) -> bool:
        (x0, x1), (y0, y1) = self.params.pick.x, self.params.pick.y
        return x0 <= T[0, 3] <= x1 and y0 <= T[1, 3] <= y1

    def pick_area(self) -> list[int]:
        """집는 자리의 블록 (든 블록은 빼고)."""
        return [i for i, T in self.blocks.items() if i != self.held and self.in_pick_area(T)]

    def fill_pick_area(self, count: int) -> list[int]:
        """사람이 집는 자리에 블록을 홈이 위로 오게 채운다: 정한 자리(`pick_spots`) 가운데 빈 곳에만 (다섯까지)."""
        taken = [T[:2, 3] for T in (self.blocks[i] for i in self.pick_area())]
        free = [
            T
            for T in pick_spots(self.params)
            if all(np.linalg.norm(p - T[:2, 3]) > PICK_PITCH / 2 for p in taken)
        ]
        if count > len(free):
            raise ValueError(f"집는 자리에 {count}개를 놓을 빈 곳이 없다 ({len(free)}곳)")
        return [self.add(T) for T in free[:count]]

    def lay_flat_pick_area(self) -> list[int]:
        """사람이 집는 자리의 뒤집히거나 서거나 기댄 블록을 그 자리에 홈이 위로 눕힌다 (블록을 집지 못했다는 잠금 뒤).
        눕힌 블록 번호를 낸다."""
        out = []
        for i in self.pick_area():
            T = self.blocks[i]
            if T[2, 2] > 0.999:
                continue
            yaw = float(np.arctan2(T[1, 0], T[0, 0]))
            self.blocks[i] = self._flat(float(T[0, 3]), float(T[1, 3]), yaw)
            out.append(i)
        return out

    def around_tower(self) -> list[int]:
        """탑 가운데에서 정한 거리 안의 블록 (든 블록은 빼고)."""
        center = self.geom.center[:2]
        return [
            i
            for i, T in self.blocks.items()
            if i != self.held and np.linalg.norm(T[:2, 3] - center) <= TOWER_VIEW
        ]

    def tower_view(self) -> list[int]:
        """쌓는 동안 탑을 보면 보이는 블록: 위에서 보이는 것."""
        near = self.around_tower()
        return [i for i in near if self._visible(i, near)]

    def block_at(self, layer: int, index: int) -> int | None:
        """자리 (층, 자리)에 맞는 블록 (민 것 포함)."""
        for i in self.around_tower():
            fit = slot_fit(self.geom, self.params, Block(pose=Pose.from_matrix(self.blocks[i])))
            if fit is not None and fit[:2] == (layer, index):
                return i
        return None

    def drop(self, ids: list[int]) -> None:
        """블록이 탑 앞 책상으로 떨어진다 (탑을 보면 보이는 곳)."""
        cx, cy = self.geom.center[:2]
        for k, i in enumerate(ids):
            self.blocks[i] = self._flat(cx + 0.11, cy - 0.06 + 0.03 * ((len(self.fallen) + k) % 5))
        self.fallen.extend(ids)

    def load(self, i: int) -> float:
        """블록 i를 밀 때 읽히는 부하 [%]."""
        loads = self.loads.get(i)
        if not loads:
            return LOOSE
        return loads.pop(0) if len(loads) > 1 else loads[0]

    def tower_slots(self) -> dict[tuple[int, int], int]:
        """자리에 맞는 탑의 블록: (층, 자리) → 블록 번호."""
        out: dict[tuple[int, int], int] = {}
        for i, T in self.blocks.items():
            if i == self.held or self.in_pick_area(T):
                continue
            fit = fit_block(self.geom, self.params, Block(pose=Pose.from_matrix(T)))
            if fit is not None:
                out[(fit.layer, fit.index)] = i
        return out

    def straighten(self) -> None:
        """사람이 자리에 맞는 탑의 블록을 놓으려던 자리로 반듯하게 놓는다."""
        for (layer, index), i in self.tower_slots().items():
            self.blocks[i] = place_target(self.geom, self.params, layer, index)

    def topple(self, from_layer: int) -> list[int]:
        """from_layer층부터 위의 블록이 탑 앞 책상으로 떨어진다 (탑을 보면 보이는 곳). 떨어진 블록 번호를 낸다."""
        t = self.params.block.thickness
        fallen = [
            i
            for i, T in self.blocks.items()
            if i != self.held and not self.in_pick_area(T) and T[2, 3] > t * (from_layer - 1)
        ]
        self.drop(fallen)
        return fallen

    # ---- horilab_robot.fake.World ----

    def grasp(self, tcp: NDArray[np.float64], action: GripAction, width: float) -> float | None:
        if action not in ("expand", "close") or self.held is not None:
            return None
        if self.slips:
            self.slips -= 1
            return None
        grip, t = self.params.grip, self.params.block.thickness
        for i, T in self.blocks.items():
            for k in range(2):
                for x in (1, -1):
                    if action == "expand":
                        G = T @ T_block_tool(grip, t, flip=bool(k))
                        reach, gripped = GRASP_REACH, grip.grasp_width
                    else:
                        G = (T @ TURN if k else T) @ T_block_side(self.params, x)
                        reach, gripped = SIDE_REACH, t
                    # 평행 그리퍼라 도구 축 둘레 반 바퀴 돌린 자세(손가락 방향의 앞뒤)도 같은 잡기다
                    if (
                        np.linalg.norm(G[:3, 3] - tcp[:3, 3]) <= reach
                        and G[:3, 2] @ tcp[:3, 2] >= GRASP_ALIGN
                        and abs(G[:3, 0] @ tcp[:3, 0]) >= GRASP_ALIGN
                    ):
                        self.held, self._tool_block = i, np.linalg.inv(tcp) @ T
                        return gripped
        return None

    def release(self, tcp: NDArray[np.float64]) -> None:
        if self.held is None or self._tool_block is None:
            return
        T = tcp @ self._tool_block
        error = self.place_errors.pop(0) if self.place_errors else None
        if error is not None:
            dx, dy, turn = error
            E = _rot_z(turn)
            E[:2, 3] = [dx, dy]
            T = T @ E
        held = self.held
        self.blocks[held] = T
        self.held, self._tool_block = None, None
        if self.falls:
            self.falls -= 1
            self.drop([held])

    def guard(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        width: float,
        limit_percent: float,
    ) -> tuple[float | None, float | None]:
        if self.held is not None:
            return self.contact(start, end), None
        return self._push(start, end, width, limit_percent)

    def _push(
        self,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        width: float,
        limit_percent: float,
    ) -> tuple[float | None, float | None]:
        """손가락 끝이 블록 끝면을 길이 방향으로 민다."""
        grip, size = self.params.grip, self.params.block
        finger = width / 2 + grip.shank / 2
        for side in (1, -1):
            p0 = start[:3, 3] + start[:3, 0] * finger * side + start[:3, 2] * grip.tip_beyond_tcp
            p1 = end[:3, 3] + end[:3, 0] * finger * side + end[:3, 2] * grip.tip_beyond_tcp
            run = float(np.linalg.norm(p1 - p0))
            if run < 1e-9:
                continue
            u = (p1 - p0) / run
            for i in self.around_tower():
                T = self.blocks[i]
                along = float(u @ T[:3, 0])
                if abs(along) < PUSH_ALIGN:
                    continue
                d = T[:3, 0] * math.copysign(1.0, along)
                r0 = p0 - T[:3, 3]
                lateral = r0 - (r0 @ d) * d
                if (
                    abs(float(lateral @ T[:3, 1])) > size.width / 2
                    or abs(float(lateral @ T[:3, 2])) > size.thickness / 2
                ):
                    continue
                face = -size.length / 2
                s0, s1 = float(r0 @ d), float((p1 - T[:3, 3]) @ d)
                if not (face - FACE_SLACK <= s0 <= face + FACE_SLACK or s0 < face < s1):
                    continue
                if s1 <= face:
                    continue
                load = self.load(i)
                if load > limit_percent:
                    return min(1.0, max(0.0, (face - s0) / (s1 - s0))), load
                self.blocks[i] = moved(T, d * (s1 - face))
                return None, load
        return None, None

    def contact(self, start: NDArray[np.float64], end: NDArray[np.float64]) -> float | None:
        """쥔 블록이 start에서 end로 내려가다 처음 닿는 곳 (0~1의 비율). 닿지 않으면 None이다."""
        if self.held is None or self._tool_block is None:
            return None
        half = self.params.block.thickness / 2
        bottom0 = float((start @ self._tool_block)[2, 3]) - half
        B1 = end @ self._tool_block
        bottom1 = float(B1[2, 3]) - half
        if bottom1 >= bottom0:
            return None
        support = 0.0
        for i, T in self.blocks.items():
            if i == self.held or not self._overlap(B1, T):
                continue
            top = float(T[2, 3]) + half
            if top <= bottom0 + 1e-6:
                support = max(support, top)
            elif float(T[2, 3]) - half < bottom0 + 2 * half:
                return 0.0  # 내려가기 전부터 든 블록이 그 블록에 걸쳐 있다
        if self.high_contacts:
            self.high_contacts -= 1
            support += HIGH
        if bottom1 > support:
            return None
        return min(1.0, max(0.0, (bottom0 - support) / (bottom0 - bottom1)))

    def _overlap(self, A: NDArray[np.float64], B: NDArray[np.float64]) -> bool:
        """두 블록의 바닥이 위에서 볼 때 겹친다 (맞닿은 것은 겹치지 않는다)."""
        hl = self.params.block.length / 2 - SHRINK
        hw = self.params.block.width / 2 - SHRINK
        d = B[:2, 3] - A[:2, 3]
        for n in (A[:2, 0], A[:2, 1], B[:2, 0], B[:2, 1]):
            n = n / np.linalg.norm(n)
            ra = hl * abs(A[:2, 0] @ n) + hw * abs(A[:2, 1] @ n)
            rb = hl * abs(B[:2, 0] @ n) + hw * abs(B[:2, 1] @ n)
            if abs(d @ n) >= ra + rb:
                return False
        return True

    def _visible(self, i: int, among: list[int]) -> bool:
        T = self.blocks[i]
        top = float(T[2, 3]) + self.params.block.thickness / 2
        return not any(
            j != i and float(self.blocks[j][2, 3]) > top - 1e-6 and self._overlap(T, self.blocks[j])
            for j in among
        )


class FakePerception:
    """가짜 인식: 보라는 물음에 가짜 세상의 블록을 답한다."""

    def __init__(self, world: FakeWorld, clock: Callable[[], float] = lambda: 0.0) -> None:
        self.world = world
        self.clock = clock
        self.looks: list[Look] = []
        self.before: dict[str, dict[int, NDArray[np.float64]]] = {}
        """view → 잡아 둔 앞 장의 블록 자세 (톡 치고 보기)"""

    def answer(self, q: Look) -> Seen:
        self.looks.append(q)
        t_ms = round(self.clock() * 1000)
        if q.what == "before":
            self.before[q.view] = {i: T.copy() for i, T in self.world.blocks.items()}
            return Seen(t_ms=t_ms, still=True)
        if q.what == "change":
            # 가짜 인식에는 카메라가 없어 움직임을 셀 x·y [mm]로 답한다. 블록 번호는 물음의 장면에 블록이 있으면 그 장면의
            # 번호다 (실물 보기 모듈과 같다: 12-12 리허설에서 가짜 세상의 번호로 답해 과녁을 못 찾아 읽기가 늘 비었다),
            # 없으면 가짜 세상의 번호다
            ref = self.before.get(q.view, {})
            ids = (
                None
                if q.scene is None or not q.scene.blocks
                else self._scene_ids(q.scene.blocks, ref)
            )
            moves = []
            for i, T in self.world.blocks.items():
                block = i if ids is None else ids.get(i)
                if i in ref and block is not None:
                    d = (T[:3, 3] - ref[i][:3, 3]) * 1000.0
                    moves.append(
                        BlockMove(
                            block=block,
                            u_mm=float(d[0]),
                            v_mm=float(d[1]),
                            spread_mm=0.0,
                            pixels=5000,
                        )
                    )
            return Seen(t_ms=t_ms, moves=moves)
        if q.what == "pick_area":
            ids = self.world.pick_area()
        elif q.what == "tower":
            ids = self.world.tower_view()
        else:
            ids = self.world.around_tower()
        return Seen(
            t_ms=round(self.clock() * 1000),
            blocks=[Block(pose=Pose.from_matrix(self.world.blocks[i])) for i in ids],
            complete=True,
        )

    @staticmethod
    def _scene_ids(scene: list[SceneBlock], ref: dict[int, NDArray[np.float64]]) -> dict[int, int]:
        """가짜 세상 번호 → 장면 번호: 앞 장의 블록과 장면 블록(믿는 자세)을 가운데끼리 SCENE_MATCH 안에서 짝짓는다."""
        out: dict[int, int] = {}
        for b in scene:
            c = np.asarray(b.pose.xyz_mm, dtype=float) * 1e-3
            near = [(float(np.linalg.norm(T[:3, 3] - c)), i) for i, T in ref.items()]
            if near:
                d, i = min(near)
                if d <= SCENE_MATCH:
                    out[i] = b.id
        return out


def fake_table(params: JengaParams) -> tuple[Reach, dict[str, Pose]]:
    """가짜 자세 표: 이름 전부(`Reach`)와, 밀기·물기·놓기 출발 자세의 끝점 (가짜 로봇의 `poses`, `start_pose`). 4층부터
    맨 위층 아래까지 모든 자리를 두 쪽에서 밀고 두 도구 축으로 물며, 탑 위의 모든 층과 자리에 놓는다. 보는 자세와 쌓기
    출발 자세는 끝점을 두지 않는다 (가짜 로봇은 끝점을 모르는 이름 자세로도 간다)."""
    geom = TowerGeometry(params)
    names: set[str] = {WAIT, PICK_VIEW, tour_view(1)}
    names |= {top_view(k) for k in range(1, params.top.max_layer + 1)}
    names |= {stack_start(layer, index) for layer, index in geom.slots()}
    starts: list[str] = []
    for layer in range(4, geom.layers):
        for index in INDICES:
            for sign in (1, -1):
                names |= {end_view(layer, index, sign), end_view(layer, index, -sign)}
                starts.append(push_start(layer, index, sign))
                starts += [grab_start(layer, index, sign, eta) for eta in (1, -1)]
    for layer in range(geom.layers + 1, params.top.max_layer + 1):
        for index in INDICES:
            for sign in (1, -1):
                starts += [place_start(layer, index, sign, eta) for eta in (1, -1)]
    poses: dict[str, Pose] = {}
    for name in starts:
        T = start_pose(params, geom, name)
        assert T is not None, name
        poses[name] = Pose.from_matrix(T)
    return Reach.from_names(names | set(poses)), poses


class Fakes:
    """가짜 셋: 가짜 로봇이 가짜 세상을 움직이고, 보라는 물음은 가짜 인식이 답한다. `answer`를 실행기에 준다."""

    def __init__(self, params: JengaParams, **robot: Any) -> None:
        self.world = FakeWorld(params)
        self.robot = FakeRobot(world=self.world, **robot)
        self.perception = FakePerception(self.world, clock=lambda: self.robot.time_s)

    def answer(self, q: Ask) -> object:
        if isinstance(q, Look):
            self.robot.log.append(q)
            return self.perception.answer(q)
        return self.robot.answer(q)
