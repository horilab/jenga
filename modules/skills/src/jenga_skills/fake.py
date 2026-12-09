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
from jenga_msgs import Block, Look, NearFound, PlacedFound, Seen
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
from jenga_tower import (
    INDICES,
    PICK_PITCH,
    JengaParams,
    T_block_push,
    T_block_side,
    T_block_tool,
    TowerGeometry,
    Z,
    default_side,
    fit_block,
    moved,
    pick_spots,
    place_target,
    push_frame,
    slot_fit,
    spot_block,
)
from jenga_tower.params import SimValues

GRASP_REACH = 2.0e-3
"""끝점이 홈 잡기 자세에서 이만큼 안이면 잡힌다 (0001의 블록: 닫은 손가락 끝이 2.1~2.3 mm 어긋나도 들어간다)."""
GRASP_ALIGN = math.cos(math.radians(3.0))
"""도구 축과 손가락 방향이 홈 잡기 자세에서 이 각 안이면 잡힌다."""
LAND_ALIGN = math.cos(math.radians(10.0))
"""직선이 도구 축과 이 각 안으로 가면 블록 쪽으로 넣는 직선이다: 시뮬레이션 팔의 선 자리는 명령한 줄에서 1 mm쯤 비켜,
14 mm 내려가는 직선이 도구 축과 4°쯤 어긋났다 (2026-12-09 시뮬레이션 판)"""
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
MODEL = "참값"
"""가짜·참값 인식이 답에 적는 모델 판"""
MATCH_MM = 15.0
MATCH_DEG = 10.0
"""가까운 보기의 과녁 창 (`jenga_perception.near`와 같은 값): 블록이 과녁에서 이 안, 방향이 이 안이어야 그 블록이다"""
PLACED_WITHIN = 0.012
"""놓은 블록을 겨눈 자리에서 이만큼 [m] 안에서 찾는다 (이웃은 가운데 사이 26 mm)"""
NEIGHBOUR_WITHIN = 0.010
"""이웃 자세에서 이만큼 [m] 안에 블록이 있으면 그 이웃에 대어 잰 것이다"""
GROOVE_SEEN = math.cos(math.radians(30.0))
"""가짜 가까운 보기: 블록 z가 위에서 이 각 안이면 홈을 찾는다(기댄 블록 포함). 아래로 이 각 안이면 뒤집혀 둘레만 보이고,
그 사이(선 블록)는 둘레 맞춤이 안 된다 (가정)"""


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
        landed = self._land(start, end)
        if landed is not None:
            return landed, None
        return self._push(start, end, width, limit_percent)

    def _land(self, start: NDArray[np.float64], end: NDArray[np.float64]) -> float | None:
        """도구 축을 따라 블록 쪽으로 들어가는 직선 (집기의 홈 넣기, 기댄 블록은 그 기울기대로): 홈을 잡는 자리 가까이면
        손가락 어깨가 윗면에 얹히는 곳(잡는 깊이)에서, 홈을 비키거나 홈이 마주 보지 않으면(뒤집힘) 손가락 끝이 마주 보는
        면에 닿는 곳에서 선다. 닿는 곳이 없으면 None."""
        d = end[:3, 3] - start[:3, 3]
        run = float(np.linalg.norm(d))
        if run < 1e-9 or float(d @ start[:3, 2]) / run < LAND_ALIGN:
            return None
        u = d / run
        grip, size = self.params.grip, self.params.block
        tip0 = start[:3, 3] + start[:3, 2] * grip.tip_beyond_tcp
        hits: list[float] = []
        for i, T in self.blocks.items():
            if i == self.held:
                continue
            n = T[:3, 2]
            face = n if float(n @ -u) > 0.0 else -n
            if float(face @ -u) < GROOVE_SEEN:
                continue  # 선 블록의 옆면 쪽: 넣는 길이 아니다
            G = T @ T_block_tool(grip, size.thickness)
            off = G[:3, 3] - start[:3, 3]
            lateral = off - (off @ u) * u
            if face is n and np.linalg.norm(lateral) <= GRASP_REACH:
                f = float(off @ u) / run
            else:
                surface = T[:3, 3] + face * size.thickness / 2
                f = float((surface - tip0) @ face) / float(d @ face)
                local = T[:3, :3].T @ (tip0 + f * d - T[:3, 3])
                if abs(local[0]) > size.length / 2 or abs(local[1]) > size.width / 2:
                    continue
            if -1e-9 <= f <= 1.0 + 1e-9:
                hits.append(max(0.0, f))
        return min(hits) if hits else None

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


def _yaw(T: NDArray[np.float64]) -> float:
    return math.atan2(float(T[1, 0]), float(T[0, 0]))


def _half_turn_deg(a: float) -> float:
    """블록은 반 바퀴 돌려도 같은 모양이다: 각 [°]을 −90 ~ 90으로."""
    return (a + 90.0) % 180.0 - 90.0


def _turned(T: NDArray[np.float64], shift: NDArray[np.float64], turn: float) -> NDArray[np.float64]:
    """블록을 셀 xy로 shift만큼 옮기고 제 가운데에서 z 둘레로 turn [rad] 돌린다."""
    out = T.copy()
    out[:3, :3] = _rot_z(turn)[:3, :3] @ T[:3, :3]
    out[:2, 3] = T[:2, 3] + shift
    return out


class FakePerception:
    """가짜 인식 (참값): 보라는 물음에 가짜 세상의 블록을 답한다. 흩어짐(`noise`, 값 파일 [sim])을 주면 시뮬레이션 길의
    참값 인식이다 (0003의 4).

    - 먼 보기: 집는 자리는 치우침(12-08 pick-9에서 잰 크기, 방향은 씨앗으로) + 장마다 흩어짐, 탑은 흩어짐만 (탑 보기의
      치우침은 아직 재지 않았다).
    - 가까운 보기: 과녁 창 안 블록의 홈(윗면 가운데). 창 안에 블록이 없으면 no_block, 방향이 창 밖이면 far_from_target,
      홈이 위가 아니면 groove_edges(둘레는 다 보인다: 12-08 뒤집힌 블록 세 장과 같다).
    - 놓은 블록 재기: 겨눈 자세와 참 자세의 차. 카메라 오차가 없어 같은 사진의 이웃과의 차도 같다.
    """

    def __init__(
        self,
        world: FakeWorld,
        clock: Callable[[], float] = lambda: 0.0,
        *,
        noise: SimValues | None = None,
        seed: int = 0,
    ) -> None:
        self.world = world
        self.clock = clock
        """시각 [s]"""
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.bias = np.zeros(2)
        """집는 자리 먼 보기의 치우침 [m]"""
        if noise is not None:
            angle = float(self.rng.uniform(0.0, 2 * math.pi))
            self.bias = noise.far_bias * np.array([math.cos(angle), math.sin(angle)])
        self.looks: list[Look] = []

    def answer(self, q: Look) -> Seen:
        self.looks.append(q)
        t_ms = round(self.clock() * 1000)
        if q.what == "near":
            assert q.target is not None
            return Seen(t_ms=t_ms, model=MODEL, near=self._near(q.target.to_matrix()))
        if q.what == "placed":
            assert q.target is not None
            others = [n.to_matrix() for n in q.neighbours]
            return Seen(t_ms=t_ms, model=MODEL, placed=self._placed(q.target.to_matrix(), others))
        w = self.world
        if q.what == "pick_area":
            ids, bias = w.pick_area(), self.bias
        elif q.what == "tower":
            ids, bias = w.tower_view(), np.zeros(2)
        else:
            ids, bias = w.around_tower(), np.zeros(2)
        blocks = [Block(pose=Pose.from_matrix(self._far(w.blocks[i], bias))) for i in ids]
        return Seen(t_ms=t_ms, blocks=blocks, model=MODEL)

    def _normal(self, sigma: float, n: int | None = None) -> Any:
        if self.noise is None or sigma == 0.0:
            return np.zeros(n) if n is not None else 0.0
        return (
            self.rng.normal(0.0, sigma, n) if n is not None else float(self.rng.normal(0.0, sigma))
        )

    def _far(self, T: NDArray[np.float64], bias: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.noise is None:
            return T.copy()
        shift = bias + self._normal(self.noise.far_sigma, 2)
        return _turned(T, shift, self._normal(self.noise.far_yaw_sigma))

    def _nearest(self, xyz: NDArray[np.float64], within: float) -> int | None:
        """xyz(셀, m)에서 within 안의 가장 가까운 블록 (높이도 본다: 탑 가운데 자리는 아래층 가운데 블록과 xy가 같다,
        2026-12-09 시뮬레이션 판)."""
        w = self.world
        found = [
            (float(np.linalg.norm(T[:3, 3] - xyz)), i)
            for i, T in w.blocks.items()
            if i != w.held and np.linalg.norm(T[:3, 3] - xyz) <= within
        ]
        return min(found)[1] if found else None

    def _near(self, target: NDArray[np.float64]) -> NearFound:
        i = self._nearest(target[:3, 3], MATCH_MM * 1e-3)
        if i is None:
            return NearFound(found=False, why="no_block")
        B = self.world.blocks[i]
        if abs(_half_turn_deg(math.degrees(_yaw(B) - _yaw(target)))) > MATCH_DEG:
            return NearFound(found=False, why="far_from_target")
        if B[2, 2] <= -GROOVE_SEEN:
            return NearFound(found=False, why="groove_edges", face_vis=1.0)
        if B[2, 2] < GROOVE_SEEN:
            return NearFound(found=False, why="outer_edges")
        sigma = 0.0 if self.noise is None else self.noise.near_sigma
        yaw_sigma = 0.0 if self.noise is None else self.noise.near_yaw_sigma
        groove = B[:2, 3] + self._normal(sigma, 2)
        yaw = math.degrees(_yaw(B) + self._normal(yaw_sigma))
        mm = [round(float(v) * 1000, 3) for v in groove]
        return NearFound(
            found=True, groove_mm=mm, block_mm=mm, yaw_deg=round(yaw, 3), first="seg", face_vis=1.0
        )

    def _placed(
        self, aim: NDArray[np.float64], neighbours: list[NDArray[np.float64]]
    ) -> PlacedFound:
        i = self._nearest(aim[:3, 3], PLACED_WITHIN)
        if i is None:
            return PlacedFound(found=False, why="no_block")
        B = self.world.blocks[i]
        sigma = 0.0 if self.noise is None else self.noise.near_sigma
        yaw_sigma = 0.0 if self.noise is None else self.noise.near_yaw_sigma
        axis = aim[:2, 0] / np.linalg.norm(aim[:2, 0])
        across = np.array([-axis[1], axis[0]])
        d = B[:2, 3] - aim[:2, 3] + self._normal(sigma, 2)
        off = [round(float(d @ axis) * 1000, 3), round(float(d @ across) * 1000, 3)]
        turn = _half_turn_deg(math.degrees(_yaw(B) - _yaw(aim) + self._normal(yaw_sigma)))
        seen = sum(1 for N in neighbours if self._nearest(N[:3, 3], NEIGHBOUR_WITHIN) is not None)
        return PlacedFound(
            found=True,
            to_aim_mm=off,
            to_aim_deg=round(turn, 3),
            in_photo_mm=off if seen else None,
            in_photo_deg=round(turn, 3) if seen else None,
            neighbours=seen,
        )


def fake_table(params: JengaParams) -> tuple[Reach, dict[str, Pose]]:
    """가짜 자세 표: 이름 전부(`Reach`)와, 밀기·물기·놓기 출발 자세의 끝점 (가짜 로봇의 `poses`). 4층부터 맨 위층 아래까지
    모든 자리를 두 쪽에서 밀고 두 도구 축으로 물며, 탑 위의 모든 층과 자리에 놓는다. 보는 자세와 쌓기 출발 자세는 끝점을 두지
    않는다 (가짜 로봇은 끝점을 모르는 이름 자세로도 간다)."""
    geom = TowerGeometry(params)
    names: set[str] = {WAIT, PICK_VIEW, tour_view(1)}
    names |= {top_view(k) for k in range(1, params.top.max_layer + 1)}
    names |= {stack_start(layer, index) for layer, index in geom.slots()}
    poses: dict[str, Pose] = {}
    for layer in range(4, geom.layers):
        for index in INDICES:
            for sign in (1, -1):
                frame = push_frame(geom, layer, sign, geom.T_cell_slot(layer, index))
                names |= {end_view(layer, index, sign), end_view(layer, index, -sign)}
                start = push_start(layer, index, sign)
                T = frame @ T_block_push(params, -params.push.standoff, default_side(index, sign))
                poses[start] = Pose.from_matrix(T)
                out = moved(frame, frame[:3, 0] * params.push.depth)
                for eta in (1, -1):
                    G = out @ T_block_side(params, eta)
                    poses[grab_start(layer, index, sign, eta)] = Pose.from_matrix(
                        moved(G, -G[:3, 2] * params.extract.approach)
                    )
    for layer in range(geom.layers + 1, params.top.max_layer + 1):
        for index in INDICES:
            for sign in (1, -1):
                B = spot_block(geom, layer, index, sign, params.top.overhang)
                for eta in (1, -1):
                    P = B @ T_block_side(params, eta)
                    poses[place_start(layer, index, sign, eta)] = Pose.from_matrix(
                        moved(P, Z * params.top.lift)
                    )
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
