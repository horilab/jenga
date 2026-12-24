"""실물 블록의 모양과 무게 (갈래 008). 지어낸 값을 두지 않는다: 설계에서 온 값과 실물에서 잰 값만 쓰고, 잰 적 없는 것은 적어 둔다.

설계에서 온 것 (horibot `parts/jenga.py`, 눕혀서 뽑는다):

- 겉은 75 × 25 mm, 열두 모서리를 0.8 mm 깎았다.
- 윗면 가운데에 홈이 있다: 입구는 길이 18 × 폭 14 mm(양 끝은 반지름 7의 반원), 깊이 12 mm. 입구에서 3 mm 아래부터 양 끝이
  45°로 3.2 mm 넓어진다.
- 0.20 mm 층, 벽 두 겹(0.84 mm), 윗면 다섯 층, 아랫면 세 층, 채움 15 %.
- 블록 39개 가운데 다섯은 한 층(0.2 mm) 얇게 뽑았고, 어느 것인지 표시하지 않았다.

실물에서 잰 것:

- 무게 11.93 g (처음 15개를 한꺼번에 179.01 g, 12-06).
- 보통 블록 셋의 두께 18.12 ~ 18.22 mm, 평균 18.17 (캘리퍼스, 12-06).
- 겹친 두 블록이 약 10°에서 미끄러진다 (손 시험 한 번).

잰 적 없는 것 (확인 필요): 블록 서른아홉 개 하나하나의 두께, 얇은 블록의 실제 두께, 윗면과 밑면이 평평한 정도, 면마다의 미끄러움.

닿는 모양은 볼록한 조각 다섯으로 나눈다 (MuJoCo는 볼록한 것끼리만 부딪힌다): 밑판, 홈 양옆의 벽 둘, 홈 양 끝의 덩어리 둘.
홈 입구의 둥근 끝은 네모로 본다 (빈 곳이 모서리마다 10 mm² 크다. 위에 얹히는 블록은 평평해서 닿는 곳이 달라지지 않는다).

길이는 m, 무게는 kg이다. 블록 좌표는 x가 길이, y가 폭, z가 위이고, 원점은 겉 상자의 가운데다.
"""

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull, HalfspaceIntersection

F = NDArray[np.float64]

LENGTH, WIDTH = 0.075, 0.025
THICK = 0.01817
"""잰 보통 블록 셋의 평균"""
THICK_SPREAD = 0.00005
"""잰 셋(18.12, 18.17, 18.22)의 표준편차. 셋뿐이라 확인 필요"""
THIN_BY = 0.0002
"""얇은 블록은 한 층 얇게 뽑았다. 실제 두께는 잰 적 없다 (확인 필요)"""
THIN_COUNT, COUNT = 5, 39
MASS = 0.01193
FRICTION = 0.176
"""tan 10°"""
EDGE = 0.0008
SLOT_HL, SLOT_HW, SLOT_DEPTH = 0.009, 0.007, 0.012
SLOT_C = SLOT_HL - SLOT_HW
LIP, RISE = 0.003, 0.0032
WALL, TOP_SKIN, BOTTOM_SKIN, INFILL = 0.00084, 0.001, 0.0006, 0.15


def _clip(planes: list[tuple[F, float]], inside: F) -> F:
    """n · x ≤ d 들의 교집합의 꼭짓점."""
    rows = np.array([[*n, -d] for n, d in planes], dtype=np.float64)
    for again in range(5):
        try:
            points = HalfspaceIntersection(rows, inside).intersections
            return points[ConvexHull(points).vertices]
        except OSError:
            # scipy의 qhull은 부를 때마다 임시 파일을 하나 연다. 프로세스 여럿이 한꺼번에 돌면 윈도에서 드물게 못 연다
            # (12-24: 열두 프로세스로 120판을 돌리다 한 번, 그 한 번에 조각 하나가 통째로 날아갔다)
            if again == 4:
                raise
            time.sleep(0.2 * (again + 1))
    raise AssertionError


def _body(thick: float) -> list[tuple[F, float]]:
    """모서리를 깎은 겉모양의 면들."""
    a, b, h, c = LENGTH / 2, WIDTH / 2, thick / 2, EDGE
    planes: list[tuple[F, float]] = []
    for s in (1.0, -1.0):
        planes += [(np.array([s, 0, 0]), a), (np.array([0, s, 0]), b), (np.array([0, 0, s]), h)]
        for t in (1.0, -1.0):
            planes += [
                (np.array([s, t, 0]), a + b - c),
                (np.array([s, 0, t]), a + h - c),
                (np.array([0, s, t]), b + h - c),
            ]
    return planes


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> list[tuple[F, float]]:
    planes: list[tuple[F, float]] = []
    for k in range(3):
        n = np.zeros(3)
        n[k] = 1.0
        planes += [(n.copy(), hi[k]), (-n, -lo[k])]
    return planes


PIECES = ("base", "wall+", "wall-", "end+", "end-")


@lru_cache(maxsize=256)
def _pieces(thick_um: int) -> dict[str, F]:
    thick = thick_um * 1e-6
    a, b, h = LENGTH / 2, WIDTH / 2, thick / 2
    floor = h - SLOT_DEPTH
    body = _body(thick)
    big = 1.0
    boxes = {
        "base": ((-big, -big, -big), (big, big, floor)),
        "wall+": ((-SLOT_HL, SLOT_HW, floor), (SLOT_HL, big, big)),
        "wall-": ((-SLOT_HL, -big, floor), (SLOT_HL, -SLOT_HW, big)),
        "end+": ((SLOT_HL, -big, floor), (big, big, big)),
        "end-": ((-big, -big, floor), (-SLOT_HL, big, big)),
    }
    out = {}
    for name, (lo, hi) in boxes.items():
        mid = np.array(
            [
                np.clip(0.0, lo[0], hi[0])
                if abs(lo[0]) < big and abs(hi[0]) < big
                else (a + SLOT_HL) / 2 * np.sign(lo[0] + hi[0]),
                (b + SLOT_HW) / 2 * np.sign(lo[1] + hi[1]) if name.startswith("wall") else 0.0,
                (floor - h) / 2 if name == "base" else (floor + h) / 2,
            ]
        )
        out[name] = _clip(body + _box(lo, hi), mid)
    return out


def pieces(thick: float) -> dict[str, F]:
    """두께 thick인 블록의 볼록한 조각마다 꼭짓점 (n, 3)."""
    return _pieces(round(thick * 1e6))


def _shell(low: float, high: float) -> list[tuple[F, float]]:
    """모서리를 깎은 겉모양의 면들. 밑면은 z = −low, 윗면은 z = high다."""
    a, b, c = LENGTH / 2, WIDTH / 2, EDGE
    planes: list[tuple[F, float]] = [(np.array([0, 0, 1.0]), high), (np.array([0, 0, -1.0]), low)]
    for s in (1.0, -1.0):
        planes += [(np.array([s, 0, 0]), a), (np.array([0, s, 0]), b)]
        planes += [(np.array([s, 0, 1.0]), a + high - c), (np.array([s, 0, -1.0]), a + low - c)]
        planes += [(np.array([0, s, 1.0]), b + high - c), (np.array([0, s, -1.0]), b + low - c)]
        planes += [(np.array([s, t, 0]), a + b - c) for t in (1.0, -1.0)]
    return planes


@lru_cache(maxsize=512)
def _shaped(thick_um: int, ends_um: tuple[int, int]) -> dict[str, F]:
    half = thick_um * 1e-6 / 2
    a, b = LENGTH / 2, WIDTH / 2
    floor = half - SLOT_DEPTH
    big = 1.0
    tops = {
        "base": half,
        "wall+": half,
        "wall-": half,
        "end+": half + ends_um[1] * 1e-6,
        "end-": half + ends_um[0] * 1e-6,
    }
    boxes = {
        "base": ((-big, -big, -big), (big, big, floor)),
        "wall+": ((-SLOT_HL, SLOT_HW, floor), (SLOT_HL, big, big)),
        "wall-": ((-SLOT_HL, -big, floor), (SLOT_HL, -SLOT_HW, big)),
        "end+": ((SLOT_HL, -big, floor), (big, big, big)),
        "end-": ((-big, -big, floor), (-SLOT_HL, big, big)),
    }
    out = {}
    for name, (lo, hi) in boxes.items():
        inside = np.array(
            [
                {"end+": 1.0, "end-": -1.0}.get(name, 0.0) * (a + SLOT_HL) / 2,
                {"wall+": 1.0, "wall-": -1.0}.get(name, 0.0) * (b + SLOT_HW) / 2,
                (floor - half) / 2 if name == "base" else (floor + tops[name]) / 2,
            ]
        )
        out[name] = _clip(_shell(half, tops[name]) + _box(lo, hi), inside)
    return out


def shaped(thick: float, ends: tuple[float, float]) -> dict[str, F]:
    """양 끝의 윗면 높이가 가운데와 다른 블록의 조각들. thick는 가운데(홈 옆 벽)의 두께, ends는 −x 끝과 +x 끝의 덩어리 윗면이
    그보다 높은 양 [m]이다 (낮으면 음수). 밑면은 평평하다. 조각마다 윗면은 평평한 계단이다: 기울기는 넣지 않았다."""
    return _shaped(round(thick * 1e6), (round(ends[0] * 1e6), round(ends[1] * 1e6)))


def _tilted(low: float, slope: float, at0: float) -> list[tuple[F, float]]:
    """모서리를 깎은 겉모양의 면들인데 윗면이 길이 쪽으로 기운 것: 윗면은 z = at0 + slope · x, 밑면은 z = −low다."""
    a, b, c = LENGTH / 2, WIDTH / 2, EDGE
    planes: list[tuple[F, float]] = [
        (np.array([-slope, 0, 1.0]), at0),
        (np.array([0, 0, -1.0]), low),
    ]
    for s in (1.0, -1.0):
        planes += [(np.array([s, 0, 0]), a), (np.array([0, s, 0]), b)]
        planes += [
            (np.array([s, 0, 1.0]), a + at0 + slope * s * a - c),
            (np.array([s, 0, -1.0]), a + low - c),
        ]
        planes += [(np.array([-slope, s, 1.0]), b + at0 - c), (np.array([0, s, -1.0]), b + low - c)]
        planes += [(np.array([s, t, 0]), a + b - c) for t in (1.0, -1.0)]
    return planes


@lru_cache(maxsize=512)
def _sloped(thick_um: int, ends_um: tuple[int, int]) -> dict[str, F]:
    half = thick_um * 1e-6 / 2
    a, b = LENGTH / 2, WIDTH / 2
    floor = half - SLOT_DEPTH
    big = 1.0
    lo, hi = ends_um[0] * 1e-6, ends_um[1] * 1e-6
    k = SLOT_HL / a
    # 윗면 높이의 마디: 블록 끝(∓a)에서 lo, hi이고 홈 끝(∓SLOT_HL)에서 그 k배다. 마디 사이는 곧다
    wall = (hi - lo) * k / (2 * SLOT_HL)
    tops = {
        "base": (0.0, half),
        "wall+": (wall, half + (lo + hi) * k / 2),
        "wall-": (wall, half + (lo + hi) * k / 2),
        "end+": (
            hi * (1 - k) / (a - SLOT_HL),
            half + hi * k - hi * (1 - k) / (a - SLOT_HL) * SLOT_HL,
        ),
        "end-": (
            -lo * (1 - k) / (a - SLOT_HL),
            half + lo * k - lo * (1 - k) / (a - SLOT_HL) * SLOT_HL,
        ),
    }
    boxes = {
        "base": ((-big, -big, -big), (big, big, floor)),
        "wall+": ((-SLOT_HL, SLOT_HW, floor), (SLOT_HL, big, big)),
        "wall-": ((-SLOT_HL, -big, floor), (SLOT_HL, -SLOT_HW, big)),
        "end+": ((SLOT_HL, -big, floor), (big, big, big)),
        "end-": ((-big, -big, floor), (-SLOT_HL, big, big)),
    }
    out = {}
    for name, (lo_box, hi_box) in boxes.items():
        inside = np.array(
            [
                {"end+": 1.0, "end-": -1.0}.get(name, 0.0) * (a + SLOT_HL) / 2,
                {"wall+": 1.0, "wall-": -1.0}.get(name, 0.0) * (b + SLOT_HW) / 2,
                (floor - half) / 2 if name == "base" else (floor + half) / 2,
            ]
        )
        out[name] = _clip(_tilted(half, *tops[name]) + _box(lo_box, hi_box), inside)
    return out


def sloped(thick: float, ends: tuple[float, float]) -> dict[str, F]:
    """윗면이 계단 없이 이어져 기운 블록의 조각들. ends는 −x 끝과 +x 끝에서 윗면이 가운데 두께 thick보다 높은 양 [m]이다 (낮으면 음수).

    윗면 높이는 블록 끝에서 ends, 홈 끝(가운데에서 ±9 mm)에서 그 0.24배이고 그 사이는 곧다: 두 값이 반대면 블록 전체가 한쪽으로 얇아지는
    쐐기이고, 같으면 가운데가 볼록하거나 오목하다. 밑면은 평평하다. 실물 블록의 윗면을 잰 적은 없다 (확인 필요)."""
    return _sloped(round(thick * 1e6), (round(ends[0] * 1e6), round(ends[1] * 1e6)))


@dataclass(frozen=True)
class Inertial:
    mass: float
    com: F
    """무게 중심 (블록 좌표)"""
    inertia: F
    """무게 중심 둘레의 관성 (xx, yy, zz) [kg m²]. 블록이 세 쪽으로 대칭에 가까워 엇갈린 값은 버린다"""


def _solid(x: F, y: F, z: F, thick: float) -> NDArray[np.bool_]:
    """점이 블록의 살 안인가 (깎은 모서리, 홈, 홈 속의 넓어지는 곳까지)."""
    a, b, h, c = LENGTH / 2, WIDTH / 2, thick / 2, EDGE
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    inside = (ax <= a) & (ay <= b) & (az <= h)
    inside &= (ax + ay <= a + b - c) & (ax + az <= a + h - c) & (ay + az <= b + h - c)
    depth = h - z
    # 홈의 반길이는 깊이에 따라: 입구 3 mm는 곧고, 그 밑으로 45°로 3.2 mm 넓어진다
    grow = np.clip(depth - LIP, 0.0, RISE)
    reach = SLOT_HW + grow
    ex = np.maximum(ax - SLOT_C, 0.0)
    slot = (
        (depth >= 0.0)
        & (depth <= SLOT_DEPTH)
        & (ay <= SLOT_HW)
        & (np.hypot(ex, np.minimum(ay, SLOT_HW)) <= reach)
    )
    return inside & ~slot


@lru_cache(maxsize=256)
def _inertial(thick_um: int) -> Inertial:
    """뽑은 블록의 무게 나눔: 껍데기(벽 0.84, 윗면 1.0, 아랫면 0.6 mm)는 꽉 차고 속은 15 %다. 전체는 잰 무게에 맞춘다."""
    thick = thick_um * 1e-6
    step = 0.00025
    xs = np.arange(-LENGTH / 2 + step / 2, LENGTH / 2, step)
    ys = np.arange(-WIDTH / 2 + step / 2, WIDTH / 2, step)
    zs = np.arange(-thick / 2 + step / 2, thick / 2, step)
    x, y, z = np.meshgrid(xs, ys, zs, indexing="ij")
    solid = _solid(x, y, z, thick)
    skin = np.zeros_like(solid)
    for dx, dy, dz in (
        (WALL, 0, 0), (-WALL, 0, 0), (0, WALL, 0), (0, -WALL, 0), (0, 0, TOP_SKIN), (0, 0, -BOTTOM_SKIN),
    ):  # fmt: skip
        skin |= solid & ~_solid(x + dx, y + dy, z + dz, thick)
    weight = np.where(skin, 1.0, INFILL) * solid
    total = float(weight.sum())
    com = np.array([float((weight * v).sum()) / total for v in (x, y, z)])
    scale = MASS / total
    rx, ry, rz = x - com[0], y - com[1], z - com[2]
    inertia = np.array(
        [
            float((weight * (ry**2 + rz**2)).sum()),
            float((weight * (rx**2 + rz**2)).sum()),
            float((weight * (rx**2 + ry**2)).sum()),
        ]
    )
    return Inertial(MASS, com, inertia * scale)


def inertial(thick: float) -> Inertial:
    return _inertial(round(thick * 1e6))


def block_set(rng: np.random.Generator) -> F:
    """실물 블록 묶음 39개의 두께 [m]: 보통 34개와 얇은 것 다섯. 하나하나는 잰 적이 없어 잰 셋의 흩어짐으로 뽑는다 (확인 필요)."""
    thick = rng.normal(THICK, THICK_SPREAD, COUNT)
    thick[:THIN_COUNT] -= THIN_BY
    return rng.permutation(thick)


if __name__ == "__main__":
    for name, v in pieces(THICK).items():
        print(
            f"{name}: 꼭짓점 {len(v)}, x {v[:, 0].min() * 1e3:+.2f} ~ {v[:, 0].max() * 1e3:+.2f},"
            f" y {v[:, 1].min() * 1e3:+.2f} ~ {v[:, 1].max() * 1e3:+.2f}, z {v[:, 2].min() * 1e3:+.2f} ~ {v[:, 2].max() * 1e3:+.2f}"
        )
    i = inertial(THICK)
    box = MASS / 12 * np.array([WIDTH**2 + THICK**2, LENGTH**2 + THICK**2, LENGTH**2 + WIDTH**2])
    print(f"무게 중심 [mm] {i.com * 1e3}, 관성 {i.inertia}, 꽉 찬 상자였다면 {box}")
