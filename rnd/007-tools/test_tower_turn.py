"""사람이 둔 수 읽기의 시험 (갈래 007): 실물 카메라 자리와 렌즈 값으로 그린 깊이로 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_turn.py
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_turn as tt  # pyright: ignore[reportMissingImports]
from test_tower_depth import EYES, HALF, YAW, K, X, Y, slot  # pyright: ignore[reportMissingImports]
from tool_sight import render_depth  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose

Key = tuple[int, int]
ALL = {(k, i) for k in range(1, 14) for i in (-1, 0, 1)}


def on_top(level: int, along: float, aside: float, turn: float) -> tuple[np.ndarray, tt.Top]:
    """탑 위 level층째 블록의 자세와, 그것을 탑에 견준 자리. 층의 방향에서 turn°만큼 돌았다."""
    T = slot(13 + level, 0)
    axis, across = T[:3, 0].copy(), T[:3, 1].copy()
    T[:3, 3] += (axis * along + across * aside) * 1e-3
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
    a = math.radians(-YAW)
    d = T[:2, 3] * 1e3 - (X, Y)
    x = d[0] * math.cos(a) - d[1] * math.sin(a)
    y = d[0] * math.sin(a) + d[1] * math.cos(a)
    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0])) - YAW
    return T, tt.Top(level, x, y, yaw)


def shot(
    T_cam: np.ndarray,
    gone=(),
    outs: dict[Key, float] | None = None,
    tops=(),
    low_mm: float = 0.0,
    shift_mm=(0.0, 0.0),
    seed: int = 1,
):
    """그 카메라의 (점들 [mm], 카메라 자리). low_mm과 shift_mm만큼 팔이 틀리게 섰다고 안다."""
    outs = outs or {}
    boxes = [(slot(k, i, outs.get((k, i), 0.0)), HALF) for k, i in sorted(ALL - set(gone))]
    boxes += [(T, HALF) for T in tops]
    desk = np.eye(4)
    desk[:3, 3] = (X * 1e-3, Y * 1e-3, -0.005)
    boxes.append((desk, np.array([0.06, 0.06, 0.005])))  # 탑 밑의 책상: 1층의 구멍으로 보인다
    depth = render_depth(boxes, K, T_cam)
    rng = np.random.default_rng(seed)
    read = (depth > 0) & (rng.random(depth.shape) > 0.3)
    depth = np.where(read, depth + rng.normal(0.0, 1e-3, depth.shape), 0.0).astype(np.float32)
    off = np.array([*shift_mm, -low_mm])
    return td.cell_points(depth, K, T_cam) + off, T_cam[:3, 3] * 1e3 + off


ROLLS = {135.0: 8.0, 315.0: 171.0, 225.0: 330.0}
"""그쪽에 설 때 팔이 정하는 화면의 각 (시뮬레이션 컨트롤러의 풀이)"""


def side(deg: float, spot: tt.Spot = tt.SIDE_SPOTS[0], roll: float | None = None) -> np.ndarray:
    return tt.side_camera(X, Y, YAW, deg, spot, ROLLS[deg] if roll is None else roll)


def tour(view: str) -> np.ndarray:
    xyz, quat = EYES[view]
    return Pose(xyz_mm=xyz, quat_xyzw=quat).to_matrix()


def fit(points: np.ndarray, eye: np.ndarray, above: int = 0) -> td.Place:
    p = td.fit_place(points, eye, (X + 5.0, Y - 4.0, YAW + 1.5), above=above)
    assert p is not None
    return p


@pytest.mark.parametrize("deg", tt.SIDES_DEG)
@pytest.mark.parametrize("roll", [0.0, 90.0, 200.0])
def test_side_camera_looks_at_the_tower(deg: float, roll: float) -> None:
    T = side(deg, roll=roll)
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    local = np.linalg.inv(T) @ np.array([X * 1e-3, Y * 1e-3, 0.150, 1.0])
    assert abs(local[0]) < 1e-9 and abs(local[1]) < 1e-9 and local[2] > 0.2
    assert math.hypot(*(T[:2, 3] * 1e3 - (X, Y))) == pytest.approx(240.0)


def wrist_ik(tcp: np.ndarray, near: list[float] | None) -> list[list[float]]:
    """다섯 관절과 J6인 팔: J6 앞 링크는 자리와 도구 축이 정해지면 옆(x)이 늘 수평이다. 앞의 다섯은 자리와 축으로 대신한다."""
    x, y = tcp[2, 0], tcp[2, 1]
    a = math.degrees(math.atan2(x, y))  # 도구 축으로 -a만큼 되돌리면 x가 수평이다
    ways = [a, (a + 360.0) % 360.0 - 180.0]
    axis = tcp[:3, 2]
    joints = [*(tcp[:3, 3] * 1e3), math.degrees(math.atan2(axis[1], axis[0]))]
    found = [[*joints, 100.0 * k, q6] for k, q6 in enumerate(ways)]
    if near is None:
        return found
    return [min(found, key=lambda q: abs(q[4] - near[4]))]


@pytest.mark.parametrize("deg", tt.SIDES_DEG)
def test_arm_stands_where_the_wrist_camera_looks_at_the_tower(deg: float) -> None:
    """손목 카메라는 J6 앞 링크에 달려 있다: J6이 0°가 아닌 풀이로 서면 카메라는 107 mm 옆에 있다 (12-23 리허설 p1 ~ q4)."""
    to_tcp = np.linalg.inv(hand_eye())
    seen: list[np.ndarray] = []

    def camera(roll: float) -> np.ndarray:
        seen.append(side(deg, roll=roll))
        return seen[-1]

    ways = list(tt.stands(wrist_ik, camera, to_tcp))
    assert len(ways) == 2 and all(q[5] == 0.0 for q in ways)
    for q in ways:
        # 그 풀이의 끝점: 자리와 축은 관절에 있고, 옆이 수평이다
        a, axis_xy = math.radians(q[3]), side(deg)[:3, 2]
        assert math.cos(a) * axis_xy[0] + math.sin(a) * axis_xy[1] > 0.0
        near = min(seen, key=lambda T: np.linalg.norm((T @ to_tcp)[:3, 3] * 1e3 - q[:3]))
        tcp = near @ to_tcp
        assert np.allclose(tcp[:3, 3] * 1e3, q[:3], atol=1e-6)
        assert abs(tcp[2, 0]) < 0.01  # J6이 0°다: 그러면 카메라는 바라던 자리다
        assert np.allclose(near[:3, 2:], side(deg)[:3, 2:])


STACKS = {
    "없음": [],
    "둘": [on_top(1, 11.0, 25.0, 0.0), on_top(1, -11.0, -25.0, 2.0)],
    "셋": [on_top(1, 4.0, 26.0, 0.0), on_top(1, -5.0, 0.0, 1.5), on_top(1, 3.0, -26.5, -2.0)],
    "다섯": [
        on_top(1, 4.0, 26.0, 0.0),
        on_top(1, -5.0, 0.0, 1.5),
        on_top(1, 3.0, -26.5, -2.0),
        on_top(2, 5.0, 25.0, 3.0),
        on_top(2, 0.0, -25.0, 0.0),
    ],
}


@pytest.mark.parametrize("stack", list(STACKS))
@pytest.mark.parametrize("deg", tt.SIDES_DEG)
def test_tower_place_from_the_side(stack: str, deg: float) -> None:
    """위에 블록이 쌓여 맨 위 면이 가려도, 옆에서 본 한 장으로 자리와 층 높이를 안다."""
    tops = STACKS[stack]
    points, eye = shot(side(deg), tops=[T for T, _ in tops], low_mm=4.0)
    p = fit(points, eye, above=max((t.level for _, t in tops), default=0))
    assert math.hypot(p.x_mm - X, p.y_mm - Y) < 1.5 and abs(p.yaw_deg - YAW) < 1.0
    assert p.top_mm == pytest.approx(13 * td.LAYER_MM - 4.0, abs=1.0)


CORNER = ((1, -30.8, 36.3, 88.6), (2, -35.1, 38.9, 0.0), (1, 29.2, -7.2, 90.0))
"""리허설 e1에서 위에 놓인 블록 (층째, 탑 좌표 x, y [mm], 방향 [°]): 135° 쪽 모서리에 둘이 35 mm쯤 나와 쌓여 있다"""


def laid_at(level: int, x: float, y: float, turn: float) -> np.ndarray:
    """탑 좌표로 적은 자리에 누운 블록의 자세."""
    a, t = math.radians(YAW), math.radians(YAW + turn)
    T = np.eye(4)
    T[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    T[0, 3] = (X + x * math.cos(a) - y * math.sin(a)) * 1e-3
    T[1, 3] = (Y + x * math.sin(a) + y * math.cos(a)) * 1e-3
    T[2, 3] = (12.5 + level) * td.LAYER_MM * 1e-3
    return T


@pytest.mark.parametrize("roll", [0.0, 60.0, 120.0])
@pytest.mark.parametrize("spot", tt.SIDE_SPOTS)
@pytest.mark.parametrize("deg", tt.SIDES_DEG)
def test_tower_place_behind_blocks_stacked_on_the_near_corner(
    deg: float, spot: tt.Spot, roll: float
) -> None:
    """앞 모서리에 쌓인 블록이 맨 위 면을 가려도 두 옆면으로 푼다: 탑이 안 보인다고 두 번 읽고 무너졌다며 판을 마쳤다 (12-24 리허설 e1)."""
    points, eye = shot(side(deg, spot, roll), tops=[laid_at(*at) for at in CORNER])
    p = fit(points, eye, above=2)
    assert math.hypot(p.x_mm - X, p.y_mm - Y) < 1.5 and abs(p.yaw_deg - YAW) < 1.0
    assert p.top_mm == pytest.approx(13 * td.LAYER_MM, abs=1.5)


@pytest.mark.parametrize("spot", tt.SIDE_SPOTS)
@pytest.mark.parametrize("deg", tt.SIDES_DEG)
@pytest.mark.parametrize("stands", [9, 11, 12])
def test_side_faces_do_not_stand_for_a_lost_top(stands: int, deg: float, spot: tt.Spot) -> None:
    """위가 무너진 탑은 옆면이 멀쩡해도 풀지 않는다: 옆면이 맨 위층까지 있어야 한다."""
    gone = {(k, i) for k in range(stands + 1, 14) for i in (-1, 0, 1)}
    points, eye = shot(side(deg, spot), gone)
    assert td.fit_place(points, eye, (X + 5.0, Y - 4.0, YAW + 1.5), above=2) is None


@pytest.mark.parametrize("stack", list(STACKS))
def test_tower_place_from_above_when_the_top_is_covered(stack: str) -> None:
    """둘레/03: 새 층이 다 차 맨 위 면이 하나도 안 보여도 푼다."""
    tops = STACKS[stack]
    points, eye = shot(tour("03"), tops=[T for T, _ in tops], low_mm=4.0)
    p = fit(points, eye, above=max((t.level for _, t in tops), default=0))
    assert math.hypot(p.x_mm - X, p.y_mm - Y) < 1.5 and abs(p.yaw_deg - YAW) < 1.0
    assert p.top_mm == pytest.approx(13 * td.LAYER_MM - 4.0, abs=1.0)


@pytest.mark.parametrize("deg", tt.SIDES_DEG)
def test_whole_tower_has_no_empty_slot(deg: float) -> None:
    """멀쩡한 탑: 옆에서 본 한 장에 거의 모든 자리가 있다고 읽히고, 빈자리는 없다."""
    points, eye = shot(side(deg), low_mm=3.0)
    says = tt.read(tt.ends(points, eye, fit(points, eye)))
    assert not [k for k, v in says.items() if v is False]
    assert sum(v is True for v in says.values()) >= 36


@pytest.mark.parametrize("deg", tt.SIDES_DEG)
@pytest.mark.parametrize("key", [(1, 0), (2, 1), (5, -1), (6, 0), (9, 1), (11, 0), (12, -1)])
def test_empty_slot_is_seen_from_the_side(deg: float, key: Key) -> None:
    points, eye = shot(side(deg), gone={key}, tops=[on_top(1, 5.0, 3.0, 2.0)[0]], low_mm=3.0)
    found = tt.ends(points, eye, fit(points, eye, above=1))
    says = tt.read(found)
    assert [k for k, v in says.items() if v is False] == [key]


def test_empty_slot_next_to_known_empty_ones() -> None:
    """한 층에 둘째 빈자리: 앞에 뺀 자리를 안다고 주면 새 빈자리만 는다."""
    gone, new = {(7, 0), (10, -1), (9, 1)}, (7, 1)
    seen = [
        end
        for deg in tt.SIDES_DEG[:2]
        for points, eye in [shot(side(deg), gone=gone | {new})]
        for end in tt.ends(points, eye, fit(points, eye), gone=gone)
    ]
    out = tt.turned(ALL - gone, seen, (), [])
    assert out.gone == [new] and not out.lost


@pytest.mark.parametrize("low", [-4.0, 4.0])
@pytest.mark.parametrize("spot", tt.SIDE_SPOTS)
@pytest.mark.parametrize("key", [(1, 0), (5, -1), (8, 1), (11, 0), (12, -1)])
def test_empty_slot_is_seen_under_a_hidden_top(key: Key, spot: tt.Spot, low: float) -> None:
    """윗면이 가려 높이를 못 재면 믿는 높이로 읽는다. 팔이 믿는 자리보다 4 mm 낮거나 높게 섰어도 빈자리를 맞힌다. 나와 있는 블록 바로 밑의
    12층과 구멍이 얕게 보이는 1층은 못 찾을 수 있다: 뺀 자리가 없으면 다른 쪽에서 더 본다."""
    tops = [laid_at(*at) for at in CORNER]
    points, eye = shot(side(135.0, spot), {key}, tops=tops, low_mm=low)
    says = tt.read(tt.ends(points, eye, fit(points, eye, above=2)))
    empty = [k for k, v in says.items() if v is False]
    assert empty == [key] or (key[0] in (1, 12) and empty == [])


def test_layer_dragged_sideways_is_not_empty() -> None:
    """층이 통째로 3 mm 밀려 있어도, 블록이 4 mm 들어가 있어도 빈자리가 아니다."""
    outs = {(9, i): 3.0 for i in (-1, 0, 1)} | {(6, 0): 4.0, (11, 1): -4.0}
    for deg in tt.SIDES_DEG:
        points, eye = shot(side(deg), outs=outs)
        says = tt.read(tt.ends(points, eye, fit(points, eye)))
        assert not [k for k, v in says.items() if v is False]


def test_block_pushed_to_the_far_side_is_not_gone() -> None:
    """반대쪽으로 밀려 나간 블록은 뒤에서 보면 구멍 같다: 나와 있는 줄 알면 뺀 것으로 세지 않는다."""
    key = (9, 0)
    points, eye = shot(side(135.0), outs={key: 38.0})
    out = tt.turned(ALL, tt.ends(points, eye, fit(points, eye), gone={key}), {key}, [])
    assert out.gone == []


@pytest.mark.parametrize("stack", list(STACKS))
@pytest.mark.parametrize("new", [(1, 3.0, 0.0, 4.0), (1, -14.0, -25.0, -6.0), (2, 6.0, 20.0, 5.0)])
def test_new_block_on_top_is_found(stack: str, new: tuple[int, float, float, float]) -> None:
    """아는 블록 곁이나 위에 새로 놓은 블록: 둘레/03 한 장으로 자리와 방향을 안다."""
    known = STACKS[stack]
    T, at = on_top(*new)
    full = {t.level for _, t in known if sum(o.level == t.level for _, o in known) == 3}
    beside = any(
        t.level == at.level and math.hypot(t.x_mm - at.x_mm, t.y_mm - at.y_mm) < 25.0
        for _, t in known
    )
    if beside or at.level in full or (at.level == 2 and 1 not in full):
        pytest.skip("거기에는 놓을 수 없다")
    points, eye = shot(
        tour("03"), tops=[*(T for T, _ in known), T], low_mm=4.0, shift_mm=(5.0, -3.0)
    )
    p = fit(points, eye, above=max(t.level for _, t in [*known, (T, at)]))
    found = tt.laid(points, eye, p, [t for _, t in known])
    assert len(found) == 1 and found[0].level == at.level
    got = found[0]
    assert math.hypot(got.x_mm - at.x_mm, got.y_mm - at.y_mm) < 3.0
    assert abs((got.yaw_deg - at.yaw_deg + 90.0) % 180.0 - 90.0) < 3.0


@pytest.mark.parametrize("aside", [30.6, -30.6])
def test_block_half_hidden_behind_the_upper_layers_is_placed_right(aside: float) -> None:
    """12-23 리허설 s1: 안쪽 끝이 위층 블록에 가린 새 블록을 길이로 8 mm 바깥으로 읽었다. 가려서 안 보이는 것과, 끝 너머로 뚫려 보이는 것은
    다르다."""
    side_of = math.copysign(1.0, aside)
    known = [
        on_top(1, 31.8, 1.7, 0.0),
        on_top(1, -28.1, -31.9 * side_of, 0.0),
        on_top(2, 1.0, 23.0, 0.0),
        on_top(3, 31.3, -30.2 * side_of, 0.0),
    ]
    T, at = on_top(1, -32.0, aside, 0.0)
    points, eye = shot(tour("03"), {(12, 0), (11, 0)}, tops=[*(T for T, _ in known), T])
    found = tt.laid(points, eye, fit(points, eye, above=3), [t for _, t in known])
    assert len(found) == 1
    assert math.hypot(found[0].x_mm - at.x_mm, found[0].y_mm - at.y_mm) < 4.0


@pytest.mark.parametrize("stack", list(STACKS))
def test_nothing_new_on_top(stack: str) -> None:
    """믿는 자리가 실제와 3 mm·2° 다른 아는 블록은 새 블록이 아니다."""
    known = STACKS[stack]
    points, eye = shot(tour("03"), tops=[T for T, _ in known])
    p = fit(points, eye, above=max((t.level for _, t in known), default=0))
    off = [tt.Top(t.level, t.x_mm + 2.0, t.y_mm - 2.0, t.yaw_deg + 2.0) for _, t in known]
    assert tt.laid(points, eye, p, off) == []


ABOVE = np.array([0.0, 0.0, 5000.0])


def from_above(
    blocks: list[tt.Top], cuts: Sequence[tuple[float, float, bool]]
) -> tuple[np.ndarray, td.Place]:
    """바로 위에서 본 탑 윗면의 점들. cuts: y가 이 사이인 곳은 깊이가 비었거나 (참이면) 잘못 읽었다 (탑 속의 점으로 나온다)."""
    grid = np.arange(-60.0, 60.0, 1.0) + 0.5
    x, y = (v.ravel() for v in np.meshgrid(grid, grid))
    top = 13 * td.LAYER_MM
    z = np.where(np.maximum(abs(x), abs(y)) < 37.5, top, 0.0)
    for b in blocks:
        z = np.where(b.covers(x, y), top + b.level * td.LAYER_MM, z)
    seen = np.ones(len(x), dtype=bool)
    for low, high, wrong in cuts:
        cut = (y > low) & (y < high)
        z = np.where(cut, 60.0, z)
        seen &= ~cut | wrong
    place = td.Place(0.0, 0.0, 0.0, top, (), (0.0, 0.0), 0.0)
    return np.stack([x, y, z], axis=1)[seen], place


@pytest.mark.parametrize(
    ("at_y", "cuts"),
    [
        (2.0, [(6.0, 16.0, True)]),
        (2.0, [(-4.0, 4.0, True)]),
        (2.0, []),
        (2.0, [(6.0, 16.0, False)]),
        (2.0, [(14.0, 60.0, False)]),
        (2.0, [(-60.0, -8.0, False)]),
        (12.0, [(28.0, 42.0, True), (-60.0, -27.0, False)]),
    ],
)
def test_block_cut_by_a_hole_in_the_picture_is_one_block(
    at_y: float, cuts: list[tuple[float, float, bool]]
) -> None:
    """깊이가 빈 띠가 블록을 둘로 가르거나 한쪽 끝을 가려도 블록은 하나고, 자리도 맞다."""
    known = [tt.Top(1, 0.0, 29.0, 90.0), tt.Top(1, -29.0, -26.0, 90.0)]
    new = tt.Top(1, 27.0, at_y, 88.0)
    points, place = from_above([*known, new], cuts)
    (got,) = tt.laid(points, ABOVE, place, known)
    assert math.hypot(got.x_mm - new.x_mm, got.y_mm - new.y_mm) < 3.0
    assert abs((got.yaw_deg - new.yaw_deg + 90.0) % 180.0 - 90.0) < 3.0


@pytest.mark.parametrize("seed", range(6))
def test_smeared_edge_beside_a_block_does_not_pull_it(seed: int) -> None:
    """12-05 실물 (10단계, 앞 8): 블록 옆 17 mm가 블록 높이와 그보다 높은 곳이 섞여 읽히고, 블록 윗면은 셋에 하나가 안 읽혔다."""
    new = tt.Top(1, -25.0, 2.0, 90.0)
    points, place = from_above([new], [])
    x, y = points[:, 0], points[:, 1]
    spot = np.random.default_rng(seed).random((40, 40)).repeat(3, axis=0).repeat(3, axis=1).ravel()
    beside = (x > -12.5) & (x < 5.0) & (abs(y - 2.0) < 37.0)
    points[beside, 2] = place.top_mm + td.LAYER_MM + np.where(spot[beside] < 0.45, 9.0, 0.0)
    (got,) = tt.laid(points[~(new.covers(x, y) & (spot < 0.35))], ABOVE, place, [])
    assert math.hypot(got.x_mm - new.x_mm, got.y_mm - new.y_mm) < 4.0


def test_told_in_one_line() -> None:
    clear = tt.Turned([(7, 1)], [tt.Top(1, 3.0, -2.0, 88.0)])
    assert clear.clear and not clear.same
    assert "7층 +1" in clear.told() and "새 1층째" in clear.told()
    assert tt.Turned().same and not tt.Turned().clear
    assert not tt.Turned(lost=True).same and "안 보인다" in tt.Turned(lost=True).told()
    many = tt.Turned(unread=[(k, 0) for k in range(1, 12)]).told()
    assert "6층 +0 등 11곳" in many and "7층" not in many
    assert not tt.Turned([(7, 1), (6, 0)], [tt.Top(1, 0.0, 0.0, 0.0)]).clear
