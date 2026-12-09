"""장면 v1 (0003의 1, 0006의 1, 걸음 2): 본 것과 한 일을 모아 블록마다 자세·흩어짐·꼴·관계를 든다. 계산만 한다.

- 보기 넣기 (`Scene.add_view`): 인식이 낸 블록들(책상 평면 고침은 인식이 이미 했다)을 장면 블록에 짝짓는다. 짝이 셋
  넘으면 책상 위 옮김·돌림(3자유도)을 풀어 그 보기 전체에 얹고(`landmarks.solve`), 흩어짐 무게로 합친다. 짝이 없는
  블록은 새 번호를 받는다. 그 보기가 덮는 곳에서 보여야 하는데 안 보인 블록은 있음 믿음을 낮춘다.
- 가까운 보기 넣기 (`Scene.add_near`): 홈을 찾았으면 자리·방향을 그 값으로, 둘레가 다 보이는데 홈이 없으면 뒤집힘.
- 시도가 닿음(`touch`), 집어 간 블록 빼기(`remove`), 놓은 블록 넣기(`place`).
- 꼴은 자세로(`shape_of`), 관계(붙음, 받침)는 블록 상자로 셈한다.
- 지문(`fingerprint`)과 같은 장면인지(`same_scene`): 판단의 실패 기억이 "장면이 그대로인가"를 이것으로 본다.

흩어짐 값은 걸음 0·1의 숫자에서 왔고, 그 밖의 값(있음 믿음의 줄임, 닿은 블록의 흩어짐 키움, 지문의 창)은 가정이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from horilab_msgs import Pose
from jenga_msgs import SceneBlock, SceneState, Seen, Shape, ShapeFrom, Slot
from jenga_scene.landmarks import IDENTITY, Fix2d, Mark, solve, yaw_gap
from jenga_tower.params import JengaParams
from jenga_tower.top import Box3, box_of, overlap

SIGMA_FIXED_MM = 3.0
"""3자유도 고침이 풀린 먼 보기 한 번의 흩어짐 (걸음 0: 고친 보기끼리 같은 블록이 2.0 ~ 3.4 mm)"""
SIGMA_RAW_MM = 8.0
"""고침 없는 먼 보기 (걸음 0: 책상 평면만 고치면 3.7 ~ 9.5 mm)"""
SIGMA_NEAR_MM = 0.5
"""가까운 보기 (걸음 1: 같은 블록의 보기 사이 흩어짐 90 %가 0.6 ~ 0.8 mm)"""
SIGMA_DEG, SIGMA_NEAR_DEG = 2.0, 0.5
TOUCHED_GROW = 3.0
"""시도가 닿은 블록의 흩어짐을 이만큼 키운다 (가정)"""
PAIR_MM, PAIR_DEG = 20.0, 20.0
"""짝 창 (걸음 0의 `solve`와 같다)"""
MISS = 0.5
"""보여야 하는 곳에서 안 보이면 있음 믿음에 곱한다 (가정)"""
GONE = 0.05
"""있음 믿음이 이 아래면 장면에서 뺀다"""
TOUCH_GROW_M = 0.00075
"""붙음: 두 상자를 이만큼씩 키워 겹치면 붙었다 (둘레 사이 1.5 mm, 걸음 0의 실험 3)"""
SAME_LEVEL_M = 0.005
"""붙음은 가운데 높이 차가 이 안인 블록끼리 (가정)"""
SUPPORT_DZ_M = 0.002
"""받침: 위 블록을 이만큼 내려 아래 블록과 겹치면 얹혔다 (가정)"""
LEAN_DEG = 5.0
"""가장 곧은 축이 이보다 기울면 기댐 (Fable 설계 3절의 가정)"""
LEVEL_TOL_M = 0.003
"""누운 블록의 가운데 높이가 누운 층 높이에서 이만큼 안이어야 누운 꼴이다 (먼 보기 높이는 0.6 ~ 1 mm 낮게 나왔다)"""
FINGER_RADIUS_MM = 60.0
FINGER_MM, FINGER_DEG = 2.0, 5.0
"""지문: 과녁 둘레 60 mm 안 블록들이 2 mm·5° 넘게 움직이지 않았으면 같은 장면 (0007의 10의 가정)"""


def yaw_deg_of(T: np.ndarray) -> float:
    """블록 길이 방향(x축)의 셀 xy 방향 [°]."""
    return math.degrees(math.atan2(T[1, 0], T[0, 0]))


def yaw_gap_signed(a: float, b: float) -> float:
    """길이 방향(앞뒤 같음) a에서 b를 뺀 차 [°] (−90 ~ 90)."""
    return (a - b + 90.0) % 180.0 - 90.0


def shape_of(T: np.ndarray) -> Shape:
    """자세로 본 꼴. 가장 곧게 선 블록 축과 그 기울기로 가른다: 두께 축이 위면 누움(위·아래로 홈이 위·뒤집힘), 폭
    축이면 옆으로 섬, 길이 축이면 끝으로 섬, 그 축이 5° 넘게 기울면 기댐."""
    up = np.abs(T[2, :3])
    axis = int(np.argmax(up))
    tilt = math.degrees(math.acos(min(1.0, float(up[axis]))))
    if tilt > LEAN_DEG:
        return "leaning"
    if axis == 2:
        return "up" if T[2, 2] > 0 else "flipped"
    return "side" if axis == 1 else "end"


@dataclass
class _Block:
    id: int
    T: np.ndarray
    sigma_mm: float
    sigma_deg: float
    shape: Shape
    shape_from: ShapeFrom
    seen: int
    last_seen_ms: int
    touched: bool = False
    exist: float = 1.0
    slot: Slot | None = None
    group: list[int] = field(default_factory=list)
    on: list[int] = field(default_factory=list)

    def xy_mm(self) -> np.ndarray:
        return self.T[:2, 3] * 1000.0

    def mark(self) -> Mark:
        return Mark(self.xy_mm(), yaw_deg_of(self.T), self.exist)


def _fix3(fix: Fix2d) -> np.ndarray:
    """책상 위 고침(mm)을 4 × 4 (m)로."""
    F = np.eye(4)
    F[:2, :2] = fix.R
    F[:2, 3] = fix.t / 1000.0
    return F


class Scene:
    """장면. 블록 상자의 크기는 params의 [block]이다."""

    def __init__(self, params: JengaParams) -> None:
        self.params = params
        self.blocks: dict[int, _Block] = {}
        self.next_id = 0
        self.views = 0
        self.fixed = 0
        self.t_ms = 0

    # ---- 넣기 --------------------------------------------------------------------------------------

    def add_view(self, seen: Seen, region: tuple[np.ndarray, np.ndarray] | None = None) -> Fix2d:
        """먼 보기 하나를 넣는다. region은 그 보기가 덮는 셀 xy 상자 [m] (lo, hi): 그 안에서 안 보인 블록은 있음 믿음을
        줄인다. 푼 고침을 낸다."""
        obs = [b.pose.to_matrix() for b in seen.blocks]
        marks = [
            Mark(T[:2, 3] * 1000.0, yaw_deg_of(T), b.confidence)
            for T, b in zip(obs, seen.blocks, strict=True)
        ]
        known = [blk for blk in self.blocks.values() if blk.slot is None]
        fix = solve(marks, [blk.mark() for blk in known]) if known else IDENTITY
        F = _fix3(fix)
        sigma = SIGMA_FIXED_MM if fix.ok else SIGMA_RAW_MM
        moved = [F @ T for T in obs]
        paired: set[int] = set()
        for T in self._pair_order(moved):
            blk = self._nearest(T, exclude=paired)
            if blk is None:
                blk = self._new(T, sigma, SIGMA_DEG, seen.t_ms)
            else:
                self._merge(blk, T, sigma, SIGMA_DEG)
            blk.seen += 1
            blk.last_seen_ms = seen.t_ms
            blk.touched = False
            blk.exist = 1.0
            paired.add(blk.id)
        if region is not None:
            lo, hi = (np.asarray(v, float) * 1000.0 for v in region)
            for blk in list(self.blocks.values()):
                xy = blk.xy_mm()
                if (
                    blk.id not in paired
                    and blk.slot is None
                    and np.all(xy >= lo)
                    and np.all(xy <= hi)
                ):
                    blk.exist *= MISS
                    if blk.exist < GONE:
                        del self.blocks[blk.id]
        self.views += 1
        self.fixed += int(fix.ok)
        self.t_ms = max(self.t_ms, seen.t_ms)
        self._relate()
        return fix

    def add_near(
        self,
        block: int,
        *,
        found: bool,
        t_ms: int,
        block_xy_mm: tuple[float, float] | None = None,
        yaw_deg: float | None = None,
        why: str | None = None,
        face_vis: float = 0.0,
    ) -> None:
        """가까운 보기 하나의 답 (`jenga_perception.near.see_near`). 홈을 찾았으면 그 블록의 자리·방향을 가까운 보기
        값으로 두고, 꼴은 홈이 위다: 앞 자세가 위를 보는 쪽이면 그 기울기는 두고(기댄 블록) 길이 방향만 돌리며, 아니면 눕힌
        자세로 둔다. 둘레가 다 보이는데(가린 몫 10 % 안) 홈 가장자리가 없으면 뒤집힘으로 둔다 (2026-12-08 뒤집힌 블록 세 장
        모두 그랬다). 그 밖의 실패는 꼴을 바꾸지 않는다 (가림일 수 있다)."""
        blk = self.blocks.get(block)
        if blk is None:
            return
        if found and block_xy_mm is not None and yaw_deg is not None:
            T = blk.T.copy()
            if T[2, 2] > 0.0:
                turn = math.radians(yaw_gap_signed(yaw_deg, yaw_deg_of(T)))
                c, s = math.cos(turn), math.sin(turn)
                T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
            else:
                c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
                T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            T[:2, 3] = np.asarray(block_xy_mm, float) / 1000.0
            blk.T = T
            blk.sigma_mm, blk.sigma_deg = SIGMA_NEAR_MM, SIGMA_NEAR_DEG
            blk.shape, blk.shape_from = shape_of(T), "near"
            blk.seen += 1
            blk.last_seen_ms = t_ms
            blk.touched = False
        elif why == "groove_edges" and face_vis >= 0.9:
            blk.shape, blk.shape_from = "flipped", "near"
        self.t_ms = max(self.t_ms, t_ms)
        self._relate()

    def touch(self, ids: list[int]) -> None:
        """시도나 사람이 닿은 블록: 자세가 낡았을 수 있어 흩어짐을 키우고, 가까운 보기로 정한 꼴은 다음 보기의 자세에
        맡긴다 (사람이 뒤집힌 블록을 눕혔을 수 있다)."""
        for i in ids:
            blk = self.blocks.get(i)
            if blk is not None and not blk.touched:
                blk.touched = True
                blk.sigma_mm *= TOUCHED_GROW
                blk.sigma_deg *= TOUCHED_GROW
                if blk.shape_from == "near":
                    blk.shape, blk.shape_from = shape_of(blk.T), "pose"

    def remove(self, block: int) -> None:
        self.blocks.pop(block, None)
        self._relate()

    def place(self, T: np.ndarray, t_ms: int, slot: Slot | None = None) -> int:
        """놓은 블록 (놓은 자세, 놓은 솜씨가 안다). 다시 보기 전까지 흩어짐은 고친 먼 보기만큼이다."""
        blk = self._new(T, SIGMA_FIXED_MM, SIGMA_DEG, t_ms)
        blk.slot = slot
        self._relate()
        return blk.id

    # ---- 내기 --------------------------------------------------------------------------------------

    def state(self) -> SceneState:
        return SceneState(
            t_ms=self.t_ms,
            blocks=[
                SceneBlock(
                    id=b.id,
                    pose=Pose.from_matrix(b.T),
                    sigma_mm=b.sigma_mm,
                    sigma_deg=b.sigma_deg,
                    shape=b.shape,
                    shape_from=b.shape_from,
                    seen=b.seen,
                    last_seen_ms=b.last_seen_ms,
                    touched=b.touched,
                    exist=b.exist,
                    group=list(b.group),
                    on=list(b.on),
                    slot=b.slot,
                )
                for b in sorted(self.blocks.values(), key=lambda b: b.id)
            ],
            views=self.views,
            fixed=self.fixed,
        )

    # ---- 안 ----------------------------------------------------------------------------------------

    def _pair_order(self, moved: list[np.ndarray]) -> list[np.ndarray]:
        """장면 블록에 가까운 것부터 짝짓는다 (먼저 온 것이 가까운 짝을 뺏지 않게)."""

        def gap(T: np.ndarray) -> float:
            near = [np.linalg.norm(b.xy_mm() - T[:2, 3] * 1000.0) for b in self.blocks.values()]
            return min(near, default=math.inf)

        return sorted(moved, key=gap)

    def _nearest(self, T: np.ndarray, exclude: set[int]) -> _Block | None:
        xy, yaw = T[:2, 3] * 1000.0, yaw_deg_of(T)
        best: tuple[float, _Block] | None = None
        for b in self.blocks.values():
            if b.id in exclude:
                continue
            d = float(np.linalg.norm(b.xy_mm() - xy))
            if (
                d <= PAIR_MM
                and yaw_gap(yaw_deg_of(b.T), yaw) <= PAIR_DEG
                and (best is None or d < best[0])
            ):
                best = (d, b)
        return None if best is None else best[1]

    def _new(self, T: np.ndarray, sigma_mm: float, sigma_deg: float, t_ms: int) -> _Block:
        blk = _Block(self.next_id, T.copy(), sigma_mm, sigma_deg, shape_of(T), "pose", 0, t_ms)
        self.blocks[blk.id] = blk
        self.next_id += 1
        return blk

    def _merge(self, blk: _Block, T: np.ndarray, sigma_mm: float, sigma_deg: float) -> None:
        """옆 자리는 흩어짐 무게로 합치고, 방향·높이는 흩어짐이 작은 쪽을 쓴다."""
        w_old, w_new = 1.0 / blk.sigma_mm**2, 1.0 / sigma_mm**2
        xy = (blk.T[:2, 3] * w_old + T[:2, 3] * w_new) / (w_old + w_new)
        if sigma_deg <= blk.sigma_deg:
            new = T.copy()
            blk.sigma_deg = 1.0 / math.sqrt(1.0 / blk.sigma_deg**2 + 1.0 / sigma_deg**2)
        else:
            new = blk.T.copy()
        new[:2, 3] = xy
        blk.T = new
        blk.sigma_mm = 1.0 / math.sqrt(w_old + w_new)
        if blk.shape_from != "near":
            blk.shape = shape_of(new)

    def _relate(self) -> None:
        """붙음과 받침을 다시 셈한다 (블록 수십 개라 모두 견준다)."""
        boxes: dict[int, Box3] = {i: box_of(b.T, self.params) for i, b in self.blocks.items()}
        for b in self.blocks.values():
            b.group, b.on = [], []
        ids = sorted(self.blocks)
        for n, i in enumerate(ids):
            for j in ids[n + 1 :]:
                a, b = self.blocks[i], self.blocks[j]
                dz = a.T[2, 3] - b.T[2, 3]
                if abs(dz) <= SAME_LEVEL_M and overlap(boxes[i], boxes[j], shrink=-TOUCH_GROW_M):
                    a.group.append(j)
                    b.group.append(i)
                elif dz > SAME_LEVEL_M and _rests(boxes[i], boxes[j]):
                    a.on.append(j)
                elif -dz > SAME_LEVEL_M and _rests(boxes[j], boxes[i]):
                    b.on.append(i)
        # 자세만으로 낸 꼴을 높이와 받침으로 다시 본다: 기댄 꼴인데 기댈 블록이 없거나, 누운 꼴인데 가운데 높이가 누운
        # 층 높이(두께의 반 + 두께 × 층)에서 3 mm 넘게 벗어나면 꼴을 모른다 (2026-12-08 옆으로 선 블록을 먼 보기 상자가
        # 7° 기운 누운 블록으로 냈다, 장면 재생)
        t = self.params.block.thickness
        for b in self.blocks.values():
            if b.shape_from == "near":
                continue
            shape = shape_of(b.T)
            z = b.T[2, 3]
            level = t / 2 + t * max(0, round((z - t / 2) / t))
            if (shape == "leaning" and not b.on) or (
                shape in ("up", "flipped") and abs(z - level) > LEVEL_TOL_M
            ):
                shape = "unknown"
            b.shape = shape


def _rests(upper: Box3, lower: Box3) -> bool:
    """upper를 2 mm 내리면 lower와 겹친다: upper가 lower에 얹히거나 기댔다."""
    T = upper.T.copy()
    T[2, 3] -= SUPPORT_DZ_M
    return overlap(Box3(T=T, half=upper.half), lower)


# ---- 지문 ------------------------------------------------------------------------------------------


def fingerprint(state: SceneState, block: int | None, radius_mm: float = FINGER_RADIUS_MM) -> str:
    """과녁 블록 둘레 radius_mm 안 블록들의 번호·자리·방향·꼴 (0.1 mm, 0.1° 글자). block이 없으면 장면 전부(보는
    자리마다 "같은 장면을 이미 봤나"에 쓴다). 같은 장면인지는 `same_scene`이 창을 두고 견준다 (칸으로 잘라 해시하면
    칸 경계에서 잡음 하나로 바뀐다)."""
    by_id = {b.id: b for b in state.blocks}
    if block is not None and block not in by_id:
        return ""
    c = None if block is None else np.asarray(by_id[block].pose.xyz_mm[:2], float)
    parts = []
    for b in state.blocks:
        xy = np.asarray(b.pose.xyz_mm[:2], float)
        if c is not None and np.linalg.norm(xy - c) > radius_mm:
            continue
        T = b.pose.to_matrix()
        parts.append(
            f"{b.id}:{xy[0]:.1f}:{xy[1]:.1f}:{T[2, 3] * 1000:.1f}:{yaw_deg_of(T):.1f}:{b.shape}"
        )
    return ";".join(parts)


def same_scene(a: str, b: str, mm: float = FINGER_MM, deg: float = FINGER_DEG) -> bool:
    """두 지문이 같은 장면이다: 같은 블록들이 있고, 어느 것도 mm·deg 넘게 움직이거나 꼴이 바뀌지 않았다."""

    def parse(fp: str) -> dict[str, tuple[float, float, float, float, str]]:
        out = {}
        for part in filter(None, fp.split(";")):
            i, x, y, z, yaw, shape = part.split(":")
            out[i] = (float(x), float(y), float(z), float(yaw), shape)
        return out

    pa, pb = parse(a), parse(b)
    if set(pa) != set(pb):
        return False
    for k, (x, y, z, yaw, shape) in pa.items():
        x2, y2, z2, yaw2, shape2 = pb[k]
        if shape != shape2 or math.dist((x, y, z), (x2, y2, z2)) > mm or yaw_gap(yaw, yaw2) > deg:
            return False
    return True
