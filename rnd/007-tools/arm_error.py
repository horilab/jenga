"""실물처럼 틀리는 리허설 (갈래 007, 2026-12-23).

시뮬레이션 로봇은 물은 자리에 그대로 서고 가짜 인식은 참값을 답한다. 그래서 자리가 틀려 생길 실패를 리허설은 하나도 찾지 못했다. 실물 팔은
셈한 자리에서 몇 mm 벗어나 서고, 그 양이 자세마다 다르다 (12-13 실물 장 90여 장: 믿는 탑에 견주어 옆 -9 ~ +4.5, 위아래 -3 ~ +2 mm).

- `ArmError`: 그 틀림. 자리와 도구 축을 따라 매끄럽게 달라지고, 씨앗마다 다르게 뽑는다. 크기는 위 숫자에 맞췄다.
- `Truth`: 가짜 세상의 물기와 놓기를 벗어난 자리에서 일어나게 하고, 사진으로 읽은 블록도 그만큼 벗어나게 한다. 물리는 흉내 내지 않는다. 다만
  비껴 놓았거나 이웃에 걸친 블록은 떨어뜨리고, 든 블록이나 손가락이 진짜 블록을 치면 센다: 셈으로는 놓은 것이라도 위에 올린 것으로 치지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tower_place import place_in  # pyright: ignore[reportMissingImports] (같은 폴더)

from horilab_msgs import Pose
from horilab_robot import Attach, GuardedLine, Line, PathTo
from jenga_msgs import Seen
from jenga_tower.top import Box3, box_of, clip, depth_inside, footprint, hull, overlap, top_face

F = NDArray[np.float64]
MM = 1e-3

BY_AXIS_MM = (2.5, 2.5, 0.8)
"""도구 축이 바뀌며 달라지는 양 (셀 x, y, z마다의 표준편차)"""
BY_PLACE_MM = (1.2, 1.2, 0.4)
"""자리가 100 mm 바뀌며 달라지는 양"""
TILT_DEG = 0.3
"""손목 카메라가 캘리브레이션과 다르게 돌아가 있는 양"""
SEEN_MM, SEEN_DEG = 2.0, 0.7
"""사진 한 장으로 읽은 블록 하나의 흔들림 (실물 판 열 개에서 213번 읽어, 손으로 쌓은 탑의 어긋남까지 넣어 σ 2.1 ~ 2.4 mm)"""
STACK_LAYER_MM, STACK_BLOCK_MM = 1.0, 0.5
"""손으로 쌓은 탑에서 층마다, 블록마다 제자리에서 어긋난 양 (표준편차)"""
HAND_MM, HAND_DEG = 3.0, 3.0
"""사람이 탑 위에 놓은 블록이 반듯한 자리에서 벗어나는 양 (표준편차, 가정)"""

FINGER_HALF_MM = 4.0
FINGER_BACK_MM, FINGER_TIP_MM, FINGER_THICK_MM = 40.0, 5.0, 8.0
"""손가락: 폭의 반, 도구 끝점에서 뒤와 앞으로의 길이, 벌어지는 쪽 두께"""
PAD_WIDE_MM, PAD_DEEP_MM = 5.0, 8.0
"""물렸다고 보는 넓이: 손가락 폭 8 mm 가운데 이만큼, 깊이로 이만큼 블록에 걸쳐야 한다"""
HIT_MM = 1.0
"""이보다 깊이 겹치면 이웃에 걸친 것이다 (그 안은 밀려나 앉는다)"""
STAY_MM = 1.0
"""무게 중심이 받치는 곳 안으로 이만큼은 들어와야 떨어지지 않는다"""
STEP_MM = 5.0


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


def laid_by_hand(
    world: Any, was: dict[int, tuple[tuple[int, int] | None, F]], rng: np.random.Generator
) -> str:
    """가짜 사람이 방금 탑 위에 놓은 블록을 손으로 놓은 만큼 비뚤게 한다 (이웃과 겹치지 않는 데까지). 무엇을 했는지 한 줄로 낸다. was: 옮기기 전
    블록마다의 자리와 자세."""
    told = []
    for i, (slot, before) in was.items():
        T = world.blocks[i]
        if np.abs(T - before).max() < 1e-6:
            continue
        name = "?" if slot is None else f"{slot[0]}층 {slot[1]:+d}"
        if T[2, 3] < world.geom.layers * world.params.block.thickness:
            told.append(f"{name}을 {np.linalg.norm(T[:3, 3] - before[:3, 3]) / MM:.0f} mm 밀었다")
            continue
        others = [box_of(B, world.params) for k, B in world.blocks.items() if k != i]
        for small in np.linspace(1.0, 0.0, 21):
            crooked = T.copy()
            turn = math.radians(float(rng.normal(0.0, HAND_DEG))) * small
            crooked[:3, :3] = rotation(np.array([0.0, 0.0, 1.0]), turn) @ T[:3, :3]
            crooked[:2, 3] += rng.normal(0.0, HAND_MM * MM, 2) * small
            box = box_of(crooked, world.params)
            if small == 0.0 or not any(overlap(box, other) for other in others):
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

    def true(self, T: F) -> F:
        """팔 셈의 자세 T로 섰을 때 실제로 선 자세."""
        out = T.copy()
        out[:3, 3] += self.at(T)
        return out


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


class Truth:
    """가짜 세상(`jenga_skills.fake.FakeWorld`)을 벗어난 팔로 만진다."""

    def __init__(
        self,
        world: Any,
        error: ArmError,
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
        self.hits: list[str] = []
        """든 블록이나 손가락이 진짜 블록을 친 일"""
        self.before: F | None = None
        """앞 움직임의 끝점 (팔 셈)"""
        self.made = world.grasp, world.release, world.guard
        world.grasp, world.release, world.guard = self.grasp, self.release, self.guard

    # ---- 사진 ----

    def seen(self, seen: Seen, tcp: F) -> Seen:
        """도구 끝점 tcp에서 본 장으로 읽은 블록: 카메라가 벗어난 만큼 반대로 벗어나고, 블록마다 흔들린다."""
        off = self.error.always - self.error.at(tcp)
        blocks = []
        for b in seen.blocks:
            T = b.pose.to_matrix()
            turn = rotation(np.array([0.0, 0.0, 1.0]), math.radians(self.rng.normal(0, SEEN_DEG)))
            T[:3, :3] = turn @ T[:3, :3]
            T[:3, 3] += off + self.rng.normal(0.0, SEEN_MM * MM, 3)
            blocks.append(b.model_copy(update={"pose": Pose.from_matrix(T)}))
        return seen.model_copy(update={"blocks": blocks})

    # ---- 물기와 놓기 ----

    def grasp(self, tcp: F, action: str, width: float) -> float | None:
        w = self.world
        if action != "close" or w.held is not None or w.slips:
            return self.made[0](self.error.true(tcp), action, width)
        T = self.error.true(tcp)
        size = w.params.block
        half = np.array([size.length, size.width, size.thickness]) / 2
        room = self.opened_mm() * MM / 2 - half[2]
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
        off = float(rel[0, 3]) / MM
        # 손가락이 오므려지며 블록이 두 손가락 한가운데에 온다 (팔이 그만큼 휜다)
        rel[0, 3] = 0.0
        w.held, w._tool_block = i, rel
        self.say(f"[참] 물었다: 위아래로 {off:+.1f} mm 어긋남")
        return float(size.thickness)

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
        return self.error.true(tcp) @ w._tool_block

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
        if self.world.held is not None and abs(move[2]) < 0.3 * float(np.linalg.norm(move[:2])):
            return None, None  # 옆으로 빼는 길: 위아래 블록에 스친다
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

    def hand(self, tcp: F) -> tuple[int | None, list[tuple[F, F]]]:
        """그 자리에 선 손을 그릴 상자들 (자세, 반 크기 [m]): 두 손가락과 든 블록. 앞의 것은 든 블록의 번호다."""
        w = self.world
        T, held = self.error.true(tcp), self.held_at(tcp)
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
