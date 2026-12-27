"""실물처럼 틀리는 리허설 (갈래 007, 2026-12-23).

시뮬레이션 로봇은 물은 자리에 그대로 서고 가짜 인식은 참값을 답한다. 그래서 자리가 틀려 생길 실패를 리허설은 하나도 찾지 못했다. 실물 팔은
셈한 자리에서 몇 mm 벗어나 서고, 그 양이 자세마다 다르다 (12-13 실물 장 90여 장: 믿는 탑에 견주어 옆 -9 ~ +4.5, 위아래 -3 ~ +2 mm).

- `ArmError`: 그 틀림. 자리와 도구 축을 따라 매끄럽게 달라지고, 씨앗마다 다르게 뽑는다. 크기는 위 숫자에 맞췄다.
- `Truth`: 가짜 세상의 물기와 놓기를 벗어난 자리에서 일어나게 하고, 사진으로 읽은 블록도 그만큼 벗어나게 한다. 물리는 흉내 내지 않는다. 다만
  비껴 놓았거나 이웃에 걸친 블록은 떨어뜨리고, 든 블록이나 손가락이 진짜 블록을 치면 센다: 셈으로는 놓은 것이라도 위에 올린 것으로 치지 않는다.
  빼다가 무너지는 것도 낸다 (12-23 실물 세 번을 잰 대로): 손이 높은 채 오므리면 블록이 들리고, 들린 블록을 당기거나 블록의 길이 방향에서
  비켜 당기면 위층이 따라오고, 많이 따라오면 무너진다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from tower_grip import in_hand  # pyright: ignore[reportMissingImports] (같은 폴더)
from tower_place import place_in  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import Attach, Grip, GuardedLine, Line, PathTo
from jenga_msgs import Seen
from jenga_tower.top import Box3, box_of, clip, depth_inside, footprint, hull, overlap, top_face

F = NDArray[np.float64]
MM = 1e-3

BY_AXIS_MM = (2.5, 2.5, 0.8)
"""도구 축이 바뀌며 달라지는 양 (셀 x, y, z마다의 표준편차)"""
BY_PLACE_MM = (1.2, 1.2, 1.5)
"""자리가 100 mm 바뀌며 달라지는 양. 위아래는 0.4였는데, 12-23 실물에서 재는 자리와 100 mm 앞의 무는 자리가 1.5 ~ 3 mm 달랐다"""
TILT_DEG = 0.3
"""손목 카메라가 캘리브레이션과 다르게 돌아가 있는 양"""
SEEN_MM, SEEN_DEG = 2.0, 0.7
"""사진 한 장으로 읽은 블록 하나의 흔들림 (실물 판 열 개에서 213번 읽어, 손으로 쌓은 탑의 어긋남까지 넣어 σ 2.1 ~ 2.4 mm)"""
STACK_LAYER_MM, STACK_BLOCK_MM = 1.0, 0.5
"""손으로 쌓은 탑에서 층마다, 블록마다 제자리에서 어긋난 양 (표준편차)"""
HAND_MM, HAND_DEG = 3.0, 3.0
"""사람이 탑 위에 놓은 블록이 반듯한 자리에서 벗어나는 양 (표준편차, 가정)"""
HAND_ASIDE_MM = 31.0
"""사람은 블록을 탑 옆면 밖으로 6 mm 넘게 내어 놓지 않는다 (가정)"""

FINGER_HALF_MM = 4.0
FINGER_BACK_MM, FINGER_TIP_MM, FINGER_THICK_MM = 40.0, 5.0, 8.0
"""손가락: 폭의 반, 도구 끝점에서 뒤와 앞으로의 길이, 벌어지는 쪽 두께"""
SHANK_HALF_MM, SHANK_TIP_MM = 6.5, -4.5
"""손가락의 줄기: 손끝보다 넓다. 도구 끝점에서 여기까지가 줄기다"""
CLOSED_MM = 2.0
"""손가락이 이보다 좁게 벌어져 있으면 오므린 것이다"""
SHOVE_STEP_MM, ROUND_MM = 0.5, 22.0
"""밀린 블록은 미는 점이 가운데에서 δ 비낀 만큼 1 mm에 δ / (ROUND² + δ²) rad씩 돈다 (바닥에 놓인 판을 천천히 밀 때의 어림)"""
PAD_WIDE_MM, PAD_DEEP_MM = 5.0, 8.0
"""물렸다고 보는 넓이: 손가락 폭 8 mm 가운데 이만큼, 깊이로 이만큼 블록에 걸쳐야 한다"""
HIT_MM = 1.0
"""이보다 깊이 겹치면 이웃에 걸친 것이다 (그 안은 밀려나 앉는다)"""
STAY_MM = 1.0
"""무게 중심이 받치는 곳 안으로 이만큼은 들어와야 떨어지지 않는다"""
STEP_MM = 5.0

GIVE = 0.6
"""손이 이만큼 높은 채 오므리면 그 가운데 블록이 들리는 몫이고, 나머지는 팔이 끌려 내려간다. 12-23 실물 9층: 2.6 mm 가운데 1.6 mm"""
FOLLOW_RISE_MM = 0.5
"""탑 속의 블록이 이만큼 넘게 들린 채 당겨지면 위층이 따라온다. 12-23 실물: 1.6 mm는 다 따라왔고, 0.2 ~ 0.7 mm는 안 따라왔다"""
FOLLOW_TURN_DEG = 12.0
"""블록의 길이 방향에서 이만큼 넘게 비켜 당겨도 따라온다 (가정: 12-23 실물 9층은 21°였지만 들리기도 했다)"""
FALL_MM = 10.0
"""위층이 이만큼 따라오면 무너진다 (블록 폭의 반쯤, 가정)"""
LAG_MM = 1.0
"""당기는 쪽이 바뀌면 팔이 톱니의 놀음만큼 늦게 간다: 12-23 실물 두 번 모두 처음 2.5 mm에서 아래층까지 1.2 mm쯤 따라온 것으로 읽혔다"""
FINGER_N_MM, SERVO_N_MM, STICK_N, FREE_MM = 7.0, 21.0, 3.0, 0.1
"""오므린 손가락의 힘: 손가락이 휘는 단단함과 서보가 목표를 따라가려는 세기 [N/mm], 서보의 마찰, 빈손일 때 목표에 못 미쳐 서는 양. 12-27 실물에서 꽉
문 기록으로 셈한 어림이다"""
DRAG_STEP_MM = 1.0
ALONE_MM = 25.0
"""탑 안에 이보다 짧게 남으면 위층에서 얹힌 것은 바깥 블록 하나다"""


def rotation(axis: F, angle: float) -> F:
    """axis 둘레로 angle [rad] 도는 3 × 3 (Rodrigues)."""
    n = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * K @ K


def stacked_by_hand(
    blocks: dict[int, F], slot_of: Callable[[int], tuple[int, int] | None], seed: int
) -> None:
    """가짜 탑을 사람이 쌓은 만큼 흩뜨린다: 층마다, 또 블록마다 옆으로 조금씩."""
    rng = np.random.default_rng(seed + 2000)
    layers = rng.normal(0.0, STACK_LAYER_MM * MM, (64, 2))
    for i in sorted(blocks):
        slot = slot_of(i)
        if slot is not None:
            blocks[i][:2, 3] += layers[slot[0]] + rng.normal(0.0, STACK_BLOCK_MM * MM, 2)


def fill_by_hand(world: Any, mine: int) -> None:
    """가짜 사람이 놓은 블록을 규칙대로 옮긴다: 맨 위층이 셋이 안 되면 그 층을 채우고, 차 있을 때만 새 층을 시작한다. 기본 가짜 사람은 반듯한
    자리가 옆 블록과 1 mm만 겹쳐도 한 층 위에 놓는데, 사람은 옆 블록을 밀어 자리를 낸다."""
    geom, params = world.geom, world.params
    thick, width = params.block.thickness, params.block.width + 0.3 * MM
    level = {k: round(float(T[2, 3]) / thick + 0.5) for k, T in world.blocks.items() if k != mine}
    layer = max(geom.layers + 1, *level.values())
    mates = [k for k, at in level.items() if at == layer]
    if len(mates) >= 3:
        layer, mates = layer + 1, []
    under = [T for k, T in world.blocks.items() if level.get(k) == geom.layers]
    center = np.mean([T[:3, 3] for T in under], axis=0)
    across = geom.across(layer)
    at = {k: float((world.blocks[k][:3, 3] - center) @ across) for k in mates}

    def room(c: float) -> float:
        return min((abs(c - a) for a in at.values()), default=math.inf)

    spots = np.arange(-30.0, 30.5, 1.0) * MM
    free = [c for c in spots if room(c) >= width]
    if free:  # 층의 옆면에 맞추거나 가운데
        c = min(free, key=lambda c: min(abs(abs(c) - 25.0 * MM), abs(c)))
    else:
        c = max(spots, key=room)
        for k, a in at.items():
            short = width - abs(c - a)
            if short > 0.0:
                world.blocks[k][:3, 3] += across * math.copysign(short, a - c)
    T = geom.T_cell_slot(layer, 0)
    T[:2, 3] = (center + across * c)[:2]
    T[2, 3] = (layer - 0.5) * thick
    world.blocks[mine] = T


def laid_by_hand(
    world: Any, was: dict[int, tuple[tuple[int, int] | None, F]], rng: np.random.Generator
) -> str:
    """가짜 사람이 방금 탑 위에 놓은 블록을 규칙대로 옮기고(`fill_by_hand`) 손으로 놓은 만큼 비뚤게 한다 (이웃과 겹치지 않는 데까지). 무엇을
    했는지 한 줄로 낸다. was: 옮기기 전 블록마다의 자리와 자세."""
    told = []
    moved = {i for i, (_, B) in was.items() if np.abs(world.blocks[i] - B).max() >= 1e-6}
    for i in moved:
        if world.blocks[i][2, 3] >= world.geom.layers * world.params.block.thickness:
            fill_by_hand(world, i)
    for i, (slot, before) in was.items():
        T = world.blocks[i]
        if i not in moved:
            continue
        name = "?" if slot is None else f"{slot[0]}층 {slot[1]:+d}"
        if T[2, 3] < world.geom.layers * world.params.block.thickness:
            told.append(f"{name}을 {np.linalg.norm(T[:3, 3] - before[:3, 3]) / MM:.0f} mm 밀었다")
            continue
        others = [box_of(B, world.params) for k, B in world.blocks.items() if k != i]

        def aside(B: F, T: F = T) -> float:
            return abs(float((B[:3, 3] - world.geom.slot_center(1, 0))[:2] @ T[:2, 1]))

        most = max(HAND_ASIDE_MM * MM, aside(T))
        for small in np.linspace(1.0, 0.0, 21):
            crooked = T.copy()
            turn = math.radians(float(rng.normal(0.0, HAND_DEG))) * small
            crooked[:3, :3] = rotation(np.array([0.0, 0.0, 1.0]), turn) @ T[:3, :3]
            crooked[:2, 3] += rng.normal(0.0, HAND_MM * MM, 2) * small
            box = box_of(crooked, world.params)
            free = aside(crooked) <= most and not any(overlap(box, other) for other in others)
            if small == 0.0 or free:
                world.blocks[i] = crooked
                break
        x, y, z = world.blocks[i][:3, 3] / MM
        told.append(f"{name}을 빼서 위 ({x:.0f}, {y:.0f}, {z:.0f}) mm에 놓았다")
    return ", ".join(told) or "아무것도 안 했다"


@dataclass(frozen=True)
class ArmError:
    """팔이 셈한 자리에서 벗어나 서는 양 [m, 셀]: 도구 끝점의 자리와 도구 축의 매끄러운 함수다."""

    by_place: F
    """3 × 3 [m/m]"""
    by_axis: F
    """3 × 3 [m]"""
    center: F
    tilt: F
    """손목 카메라가 제 자리에서 돌아간 3 × 3"""
    always: F = field(default_factory=lambda: np.zeros(3))
    """어디서나 더 벗어나는 양 [m] (`--arm-off`). 둘러본 인식(`Truth.seen`)에는 들어가지 않는다: 둘러본 뒤에 탑이 옮겨진 것과 같다"""

    @classmethod
    def draw(cls, seed: int, center: F) -> ArmError:
        rng = np.random.default_rng(seed)
        place = rng.normal(size=(3, 3)) * np.array(BY_PLACE_MM)[:, None] * MM / 0.1
        axis = rng.normal(size=(3, 3)) * np.array(BY_AXIS_MM)[:, None] * MM
        turn = rotation(rng.normal(size=3), math.radians(float(rng.normal(0.0, TILT_DEG))))
        return cls(place, axis, np.asarray(center, float), turn)

    def at(self, T: F) -> F:
        """팔 셈의 도구 끝점 자세 T에서 벗어난 양."""
        return self.by_place @ (T[:3, 3] - self.center) + self.by_axis @ T[:3, 2] + self.always

    def motion(self, T: F) -> F:
        """팔 셈의 자세 T로 섰을 때, 셈한 것(끝점, 카메라, 도구)을 실제로 있는 자리로 옮기는 4 × 4."""
        M = np.eye(4)
        M[:3, 3] = self.at(T)
        return M

    def true(self, T: F) -> F:
        """팔 셈의 자세 T로 섰을 때 실제로 선 자세."""
        return self.motion(T) @ T


def depth_of_overlap(a: F, b: F) -> float:
    """위에서 본 두 네모(꼭짓점 4 × 2)가 겹친 깊이: 떼어 놓으려면 밀어야 하는 가장 짧은 길이. 겹치지 않으면 0 밑이다."""
    best = math.inf
    for poly in (a, b):
        for k in range(len(poly)):
            edge = poly[(k + 1) % len(poly)] - poly[k]
            n = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
            pa, pb = a @ n, b @ n
            best = min(best, float(min(pa.max() - pb.min(), pb.max() - pa.min())))
    return best


def fingers(T: F) -> list[tuple[F, F]]:
    """진짜 도구 끝점이 T인 오므린 두 손가락의 상자들 (자세, 반 크기 [m]): 자세의 z가 위다. 줄기와 손끝이 따로다."""
    out = []
    up = T[:3, 0] * math.copysign(1.0, float(T[2, 0]))
    for half, back, tip in (
        (SHANK_HALF_MM, -FINGER_BACK_MM, SHANK_TIP_MM),
        (FINGER_HALF_MM, SHANK_TIP_MM, FINGER_TIP_MM),
    ):
        C = np.eye(4)
        C[:3, 0], C[:3, 2] = T[:3, 2], up
        C[:3, 1] = np.cross(up, T[:3, 2])
        C[:3, 3] = T[:3, 3] + T[:3, 2] * (back + tip) / 2 * MM
        out.append((C, np.array([(tip - back) / 2, half, FINGER_THICK_MM]) * MM))
    return out


class Wrong(Protocol):
    """셈한 자리에서 벗어나는 것: 팔만(`ArmError`), 또는 돌림판까지(`tower_table.TableError`)."""

    @property
    def tilt(self) -> F: ...

    @property
    def always(self) -> F: ...

    def motion(self, T: F) -> F: ...

    def true(self, T: F) -> F: ...

    def at(self, T: F) -> F: ...


class Truth:
    """가짜 세상(`jenga_skills.fake.FakeWorld`)을 벗어난 팔로 만진다."""

    def __init__(
        self,
        world: Any,
        error: Wrong,
        opened_mm: Callable[[], float],
        say: Callable[[str], None],
        seed: int = 0,
    ) -> None:
        self.world, self.error, self.say = world, error, say
        self.opened_mm = opened_mm
        """지금 손가락이 벌어진 폭"""
        self.rng = np.random.default_rng(seed + 1000)
        self.landed: list[tuple[bool, float, float]] = []
        """놓은 블록마다: (위에 앉았다, 무게 중심의 여유 [mm], 이웃과 겹친 깊이 [mm])"""
        self.shoved: list[tuple[float, float, float]] = []
        """위에서 밀려 간 블록마다: (탑 가운데에서 길이로 [mm], 돈 각 [°], 이웃과 겹친 깊이 [mm])"""
        self.hits: list[str] = []
        """든 블록이나 손가락이 진짜 블록을 친 일"""
        self.before: F | None = None
        """앞 움직임의 끝점 (팔 셈)"""
        self.rest: F | None = None
        """탑 속에서 문 블록이 놓여 있던 자세. 탑에서 다 나오면 없다"""
        self.carried_mm = 0.0
        """빼는 동안 위층이 따라온 합"""
        self.falls: list[str] = []
        """빼다가 무너진 일"""
        self.lag = np.zeros(3)
        """팔이 셈보다 늦은 양 [m]"""
        self.nipped = False
        """문 블록을 약하게 물고 있다 (`tower_grip.nip`): 로봇은 쥔 것이 없다고 안다"""
        self.slips_now: Callable[[], bool] = lambda: False
        """약하게 문 블록이 이번 당기는 걸음에서 손가락을 빠진다 (`faults`의 slip)"""
        self.moved_mm = self.open_mm = 0.0
        """손가락을 마지막으로 옮긴 폭과, 오므리기 앞에 벌려 두었던 폭"""
        self.made = world.grasp, world.release, world.guard
        world.grasp, world.release, world.guard = self.grasp, self.release, self.guard
        world.topple = self.topple

    # ---- 사진 ----

    def seen(self, seen: Seen, tcp: F) -> Seen:
        """도구 끝점 tcp에서 본 장으로 읽은 블록: 카메라가 벗어난 만큼 반대로 벗어나고, 블록마다 흔들린다."""
        back = np.linalg.inv(self.error.motion(tcp))
        blocks = []
        for b in seen.blocks:
            T = back @ b.pose.to_matrix()
            turn = rotation(np.array([0.0, 0.0, 1.0]), math.radians(self.rng.normal(0, SEEN_DEG)))
            T[:3, :3] = turn @ T[:3, :3]
            T[:3, 3] += self.error.always + self.rng.normal(0.0, SEEN_MM * MM, 3)
            blocks.append(b.model_copy(update={"pose": Pose.from_matrix(T)}))
        return seen.model_copy(update={"blocks": blocks})

    # ---- 물기와 놓기 ----

    def feeling(
        self, answer: Callable[[Any], Any], tcp: Callable[[], F | None]
    ) -> Callable[[Any], Any]:
        """손가락이 블록에 걸리는 것까지 답하는 로봇. 가짜 로봇은 폭을 옮기라면 늘 그 폭까지 간다: 실물 손가락은 블록보다 좁게 오므리면 블록에 걸려
        덜 오므라지고, 그만큼 약하게 문 것이다."""

        def respond(q: Any) -> Any:
            r = answer(q)
            if isinstance(q, Grip) and q.action == "move":
                return r.model_copy(update={"width_mm": self.stopped(tcp(), q.width_mm)})
            return r

        return respond

    def stopped(self, tcp: F | None, to_mm: float) -> float:
        """손가락을 to_mm까지 옮기라고 했을 때 서는 폭 [mm]."""
        w, thick = self.world, self.world.params.block.thickness / MM
        if to_mm > self.moved_mm:
            self.open_mm = to_mm
        self.moved_mm = to_mm
        if self.nipped and to_mm >= thick and tcp is not None:
            self.release(tcp)
        elif to_mm < thick and w.held is None and not w.slips and tcp is not None:
            self.nipped = self.grasp(tcp, "close", to_mm * MM) is not None
        if not self.nipped:
            return to_mm + FREE_MM
        return to_mm + (FINGER_N_MM * (thick - to_mm) + STICK_N) / (FINGER_N_MM + SERVO_N_MM)

    def slip(self) -> None:
        """약하게 문 블록이 손가락에서 빠진다: 블록은 그 자리에 남는다."""
        w = self.world
        w.held, w._tool_block = None, None
        self.rest, self.lag, self.nipped = None, np.zeros(3), False
        self.say("[참] 약하게 문 블록이 손가락에서 빠졌다")

    def grasp(self, tcp: F, action: str, width: float) -> float | None:
        w = self.world
        if action == "close" and self.nipped:  # 약하게 문 것을 꽉 문다
            self.nipped = False
            return float(w.params.block.thickness)
        if action != "close" or w.held is not None or w.slips:
            return self.made[0](self.error.true(tcp), action, width)
        T = self.error.true(tcp)
        size = w.params.block
        half = np.array([size.length, size.width, size.thickness]) / 2
        room = max(self.opened_mm(), self.open_mm) * MM / 2 - half[2]
        best: tuple[float, int, F] | None = None
        for i, B in w.blocks.items():
            if abs(float(T[:3, 0] @ B[:3, 2])) < 0.98:
                continue
            rel = np.linalg.inv(T) @ B
            if abs(float(rel[0, 3])) > room:
                continue
            # 손가락 바닥면(도구 y ± 4, z는 끝까지)의 점들 가운데 블록 위에 놓인 것
            y = np.arange(-FINGER_HALF_MM + 0.25, FINGER_HALF_MM, 0.5) * MM
            z = np.arange(-FINGER_BACK_MM, FINGER_TIP_MM, 0.5) * MM
            pts = np.stack(np.meshgrid([0.0], y, z, indexing="ij"), axis=-1)[0]
            local = (pts - rel[:3, 3]) @ rel[:3, :3]
            on = np.all(np.abs(local[..., :2]) <= half[:2], axis=-1)
            wide = float(on.any(axis=1).sum()) * 0.5
            deep = float(on.any(axis=0).sum()) * 0.5
            if wide < PAD_WIDE_MM or deep < PAD_DEEP_MM:
                continue
            if best is None or wide * deep > best[0]:
                best = (wide * deep, i, rel)
        if best is None:
            return None
        _, i, rel = best
        # 손가락이 오므려지며 블록이 손가락의 가운데로 오고 그 면에 맞춰 기운다: 팔이 휘거나 블록이 들린다 (`bend`)
        w.held, w._tool_block = i, in_hand(None, rel, half)
        self.rest = w.blocks[i].copy() if w.blocks[i][2, 3] < self.top_of_tower() else None
        self.carried_mm = 0.0
        self.say(f"[참] 물었다: 블록이 {self.risen(tcp):+.1f} mm 들렸다")
        return float(size.thickness)

    # ---- 탑 속의 블록을 문 손 ----

    def gap(self, tcp: F) -> float:
        """팔이 휘지 않는다면 문 블록이 놓여 있던 높이에서 뜰 양 [m]."""
        assert self.rest is not None and self.world._tool_block is not None
        free = self.error.true(tcp) @ self.world._tool_block
        return float(free[2, 3] - self.rest[2, 3])

    def bend(self, tcp: F) -> F:
        """탑 속의 블록을 문 팔이 휜 양 [m]: 블록을 들면 위층의 무게에 끌려 내려가고, 누르면 아래층에 밀려 올라간다. 늦은 양도 더한다."""
        if self.rest is None or self.world.held is None:
            return np.zeros(3)
        gap = self.gap(tcp)
        return self.lag + np.array([0.0, 0.0, -gap * (1.0 - GIVE) if gap > 0.0 else -gap])

    def risen(self, tcp: F) -> float:
        """문 블록이 놓여 있던 높이에서 뜬 양 [mm]."""
        return 0.0 if self.rest is None else GIVE * max(self.gap(tcp), 0.0) / MM

    def true(self, tcp: F) -> F:
        """팔 셈의 끝점 tcp에 실제로 선 자세."""
        out = self.error.true(tcp)
        out[:3, 3] += self.bend(tcp)
        return out

    def drag(self, start: F, end: F) -> None:
        """탑 속의 블록을 문 채 간다: 들렸거나 비켜 당기면 위층이 따라오고, FALL_MM 넘게 따라오면 위층이 무너진다."""
        v = end[:3, 3] - start[:3, 3]
        n = max(1, math.ceil(float(np.linalg.norm(v)) / (DRAG_STEP_MM * MM)))
        told, stops = "", [start.copy() for _ in range(n + 1)]
        for k in range(1, n + 1):
            stops[k][:3, 3] += v * k / n
            if self.rest is not None:
                told = self.drag_a_bit(stops[k - 1], stops[k]) or told
        if told:
            self.say(f"[참] {told} (합 {self.carried_mm:+.1f} mm)")

    def drag_a_bit(self, start: F, end: F) -> str:
        w = self.world
        assert self.rest is not None and w._tool_block is not None
        rise = max(self.risen(start), self.risen(end))
        was = self.true(start) @ w._tool_block
        v = end[:3, 3] - start[:3, 3]
        run = float(np.linalg.norm(v[:2]))
        way = v / max(run, 1e-9) * (1.0, 1.0, 0.0)
        # 가는 쪽이 바뀌면 놀음만큼 늦는다
        if run > 0.3 * MM:
            self.lag = -way * LAG_MM * MM
        now = self.true(end) @ w._tool_block
        w.blocks[w.held] = now
        went = (now[:3, 3] - was[:3, 3]) * (1.0, 1.0, 0.0)
        out = now[:3, 3] - w.geom.center
        axis = now[:3, 0] * math.copysign(1.0, float(now[:3, 0] @ out))
        half = w.params.block.length / 2
        inside = (2 * half - float(out @ axis)) / MM  # 안쪽 끝에서 탑의 바깥 면까지
        turn = (
            math.degrees(math.acos(float(np.clip(abs(way @ axis), 0.0, 1.0)))) if run > 0 else 0.0
        )
        if inside <= 0.0:
            self.rest = None  # 다 나왔다
            self.lag = np.zeros(3)
            return ""
        if run < 0.3 * MM or (rise <= FOLLOW_RISE_MM and turn <= FOLLOW_TURN_DEG):
            return ""
        above = [
            i
            for i, B in w.blocks.items()
            if i != w.held and B[2, 3] > self.rest[2, 3] + 5 * MM and self.near_tower(B)
        ]
        if inside <= ALONE_MM:  # 바로 위층의 바깥 블록 하나만
            next_up = [i for i in above if w.blocks[i][2, 3] < self.rest[2, 3] + 27 * MM]
            above = sorted(next_up, key=lambda i: -float(w.blocks[i][:3, 3] @ axis))[:1]
        for i in above:
            w.blocks[i][:3, 3] += went
        if inside > ALONE_MM:
            self.carried_mm += float(went @ axis) / MM
        why = f"블록이 {rise:.1f} mm 들리고 {turn:.0f}° 비켜 당겨져"
        if self.carried_mm > FALL_MM and above and not self.falls:
            self.falls.append(f"{why} 위층이 {self.carried_mm:.0f} mm 따라왔다")
            self.say(f"[참] 탑이 무너졌다: {self.falls[-1]}")
            w.drop(above)
        return f"{why} 위 블록 {len(above)}개가 따라왔다"

    def topple(self) -> None:
        """일부러 무너뜨린다 (`faults`의 fall): 문 블록보다 위의 층들. 쥔 것이 없으면 8층보다 위다."""
        w = self.world
        high = 8 * w.params.block.thickness if w.held is None else w.blocks[w.held][2, 3] + 5 * MM
        above = [
            i for i, B in w.blocks.items() if i != w.held and B[2, 3] > high and self.near_tower(B)
        ]
        self.falls.append("일부러")
        self.say(f"[참] 탑이 무너졌다: 일부러 위 블록 {len(above)}개를 떨어뜨렸다")
        w.drop(above)

    def near_tower(self, B: F) -> bool:
        return float(np.linalg.norm((B[:3, 3] - self.world.geom.center)[:2])) < 60 * MM

    def held_wrong(self, believed: F) -> None:
        """문 블록이 손 안에서 믿는 자리(도구에서 본 자세)보다 얼마나 벗어나 있는가: 놓을 때 그대로 비낀다."""
        true = self.world._tool_block
        assert true is not None
        off = believed[:3, :3].T @ (true[:3, 3] - believed[:3, 3]) / MM
        turn = math.degrees(math.asin(float(np.clip(believed[:3, 1] @ true[:3, 0], -1.0, 1.0))))
        self.say(
            f"[참] 문 블록이 믿는 것보다: 길이로 {off[0]:+.1f}, 폭으로 {off[1]:+.1f} mm, {turn:+.1f}°"
        )

    def held_at(self, tcp: F) -> F | None:
        """팔 셈의 끝점이 tcp일 때 든 블록의 진짜 자세."""
        w = self.world
        if w.held is None or w._tool_block is None:
            return None
        return self.true(tcp) @ w._tool_block

    def top_of_tower(self) -> float:
        g = self.world.geom
        return g.layers * self.world.params.block.thickness

    def release(self, tcp: F) -> None:
        w = self.world
        B = self.held_at(tcp)
        if B is None:
            return
        i, w.held, w._tool_block = w.held, None, None
        w.blocks[i] = B
        self.rest, self.lag, self.nipped = None, np.zeros(3), False
        if B[2, 3] < self.top_of_tower():
            return  # 탑 속에 도로 풀었다
        flat = B.copy()
        x = np.array([B[0, 0], B[1, 0], 0.0])
        flat[:3, 0] = x / np.linalg.norm(x)
        flat[:3, 2] = [0.0, 0.0, 1.0]
        flat[:3, 1] = np.cross(flat[:3, 2], flat[:3, 0])
        box = box_of(flat, w.params)
        foot, bottom = footprint(box), float(flat[2, 3] - box.half[2])
        others = [box_of(T, w.params) for j, T in w.blocks.items() if j != i]
        beside = [
            depth_of_overlap(foot, footprint(o))
            for o in others
            if abs(o.T[2, 3] - flat[2, 3]) < 1.7 * box.half[2] and top_face(o) is not None
        ]
        hit = max([0.0, *beside]) / MM
        faces = [f for f in map(top_face, others) if f is not None and f[0] <= bottom + 3 * MM]
        under = [(h, inter) for h, c in faces if len(inter := clip(foot, c))]
        height = max((h for h, _ in under), default=0.0)
        points = [p for h, inter in under if height - h < 1.5 * MM for p in inter]
        margin = depth_inside(hull(np.array(points)), flat[:2, 3]) / MM if points else -99.0
        ok = margin >= STAY_MM and hit <= HIT_MM
        self.landed.append((ok, margin, hit))
        along, aside = place_in(w.geom, flat)
        self.say(
            f"[참] 놓음: 탑에서 길이로 {along:+.1f}, 옆으로 {aside:+.1f} mm,"
            f" 무게 중심 여유 {margin:.1f} mm, 이웃과 겹침 {hit:.1f} mm,"
            f" {(bottom - height) / MM:.1f} mm 위에서 놓음 → {'앉았다' if ok else '떨어졌다'}"
        )
        if ok:
            flat[2, 3] = height + box.half[2]
            w.blocks[i] = flat
        else:
            w.drop([i])

    def guard(self, start: F, end: F, width: float, limit: float):
        move = end[:3, 3] - start[:3, 3]
        if self.nipped and self.slips_now():
            self.slip()
            return None, None
        if self.world.held is not None and self.rest is not None:
            self.drag(start, end)  # 탑 속의 블록: 위아래 블록에 스치며 간다
            return None, None
        if self.world.held is not None and abs(move[2]) < 0.3 * float(np.linalg.norm(move[:2])):
            return None, None
        return self.made[2](self.error.true(start), self.error.true(end), width, limit)

    # ---- 부딪힘 ----

    def went(self, q: object, tcp: F | None) -> None:
        """움직임 q가 tcp(팔 셈)에서 끝났다: 곧은 길은 가는 동안, 길 찾은 길은 끝에서만, 든 블록과 손가락이 진짜 블록을 쳤는지 본다. 빼는
        길(`GuardedLine`)은 탑 속이라 보지 않는다."""
        if isinstance(q, Attach) and self.world.held is not None and self.before is not None:
            self.held_wrong(np.linalg.inv(self.before) @ q.box.pose.to_matrix())
        if isinstance(q, Attach) or tcp is None:
            return
        before, self.before = self.before, tcp
        if isinstance(q, GuardedLine) and before is not None and self.world.held is None:
            self.shove(before, tcp)
        if not isinstance(q, Line | PathTo) or isinstance(q, GuardedLine):
            return
        path = [tcp]
        if isinstance(q, Line) and before is not None:
            run = float(np.linalg.norm(tcp[:3, 3] - before[:3, 3])) / MM
            n = max(1, math.ceil(run / STEP_MM))
            path = []
            for k in range(1, n + 1):
                T = tcp.copy()
                T[:3, 3] = before[:3, 3] + (tcp[:3, 3] - before[:3, 3]) * k / n
                path.append(T)
        for T in path:
            what = self.touched(T)
            if what:
                self.hits.append(what)
                self.say(f"[참] 부딪힘: {what}")
                return

    def shove(self, start: F, end: F) -> None:
        """오므린 손가락이 맨 위에 놓인 블록을 밀면 그만큼 밀려 간다: 가운데에서 비껴 밀면 돈다."""
        w = self.world
        if self.opened_mm() > CLOSED_MM:
            return
        a, b = self.true(start), self.true(end)
        go = (b[:3, 3] - a[:3, 3]) * (1.0, 1.0, 0.0)
        run = float(np.linalg.norm(go))
        if run < MM:
            return
        m = go / run
        n = math.ceil(run / (SHOVE_STEP_MM * MM))
        was = {i: B.copy() for i, B in w.blocks.items() if B[2, 3] > self.top_of_tower()}
        for k in range(1, n + 1):
            T = b.copy()
            T[:3, 3] = a[:3, 3] + (b[:3, 3] - a[:3, 3]) * k / n
            for C, half in fingers(T):
                for i in was:
                    B = w.blocks[i]
                    box = box_of(B, w.params)
                    if abs(C[2, 3] - B[2, 3]) > half[2] + box.half[2] - 0.5 * MM:
                        continue
                    foot, tip = footprint(box), footprint(Box3(C, half))
                    deep = depth_of_overlap(foot, tip)
                    shared = clip(foot, tip)
                    if deep <= 0.0 or len(shared) < 3:
                        continue
                    lever = shared.mean(axis=0) - B[:2, 3]
                    off = float(lever[0] * m[1] - lever[1] * m[0])
                    turn = deep * off / ((ROUND_MM * MM) ** 2 + off**2)
                    B[:3, :3] = rotation(np.array([0.0, 0.0, 1.0]), turn) @ B[:3, :3]
                    B[:3, 3] += m * deep
        for i, B in was.items():
            now = w.blocks[i]
            far = float(np.linalg.norm(now[:3, 3] - B[:3, 3])) / MM
            if far < 1.0:
                continue
            turned = math.degrees(math.acos(min(1.0, abs(float(now[:3, 0] @ B[:3, 0])))))
            (a0, _), (a1, s1) = place_in(w.geom, B), place_in(w.geom, now)
            foot = footprint(box_of(now, w.params))
            same = [j for j in was if j != i and abs(w.blocks[j][2, 3] - now[2, 3]) < 5 * MM]
            beside = [footprint(box_of(w.blocks[j], w.params)) for j in same]
            hit = max([0.0, *(depth_of_overlap(foot, o) for o in beside)]) / MM
            self.shoved.append((a1, turned, hit))
            self.say(
                f"[참] 밀어 넣음: 길이로 {a0:+.1f} → {a1:+.1f} mm (옆으로 {s1:+.1f}), {turned:.1f}° 돌았다,"
                f" 이웃과 겹침 {hit:.1f} mm"
            )

    def hand(self, tcp: F) -> tuple[int | None, list[tuple[F, F]]]:
        """그 자리에 선 손을 그릴 상자들 (자세, 반 크기 [m]): 두 손가락과 든 블록. 앞의 것은 든 블록의 번호다."""
        w = self.world
        T, held = self.true(tcp), self.held_at(tcp)
        parts: list[tuple[F, F]] = []
        if held is not None:
            parts.append((held, box_of(held, w.params).half))
        gap = (w.params.block.thickness if held is not None else self.opened_mm() * MM) / 2
        long = (FINGER_BACK_MM + FINGER_TIP_MM) / 2
        for s in (1.0, -1.0):
            C = T.copy()
            C[:3, 3] += T[:3, 0] * s * (gap + FINGER_THICK_MM / 2 * MM)
            C[:3, 3] += T[:3, 2] * (FINGER_TIP_MM - long) * MM
            parts.append((C, np.array([FINGER_THICK_MM / 2, FINGER_HALF_MM, long]) * MM))
        return w.held, parts

    def touched(self, tcp: F) -> str:
        """그 자리에서 든 블록이나 손가락이 진짜 블록과 HIT_MM 넘게 겹치면 그 말."""
        w = self.world
        held, parts = self.hand(tcp)
        for k, (T, half) in enumerate(parts):
            name = "든 블록" if held is not None and k == 0 else "손가락"
            for i, B in w.blocks.items():
                if i != held and overlap(Box3(T, half), box_of(B, w.params), HIT_MM / 2 * MM):
                    at = np.round(B[:3, 3] / MM, 0).astype(int).tolist()
                    return f"{name}이 {at} mm의 블록을 쳤다"
        return ""
