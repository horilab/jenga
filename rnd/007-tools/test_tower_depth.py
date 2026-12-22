"""깊이로 탑 자리와 나온 블록 재기의 시험 (갈래 007): 12-22 실물 판 1의 카메라 자리와 렌즈 값으로 그린 깊이로 본다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tower_depth.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from tool_sight import render_depth  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose

K = np.array([[643.0, 0.0, 635.8], [0.0, 643.0, 358.8], [0.0, 0.0, 1.0]])
EYES = {
    "03": ([114.1, 323.8, 416.8], [0.9385, 0.0898, 0.0672, 0.3266]),
    "04": ([182.5, 144.0, 463.7], [-0.7518, -0.6561, -0.0105, 0.0645]),
    "01": ([166.9, 254.8, 466.1], [0.9886, -0.0157, -0.0149, 0.1493]),
    "05": ([215.0, 55.4, 429.0], [-0.8611, -0.4133, -0.0098, 0.2958]),
}
X, Y, YAW = 169.4, 196.0, 0.12
HALF = np.array([75.0, 25.0, td.LAYER_MM]) / 2e3


def slot(layer: int, index: int, out_mm: float = 0.0, yaw: float = YAW) -> np.ndarray:
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    axis = np.array([c, s, 0.0]) if layer % 2 else np.array([-s, c, 0.0])
    across = np.cross([0.0, 0.0, 1.0], axis)
    T = np.eye(4)
    T[:3, 0], T[:3, 1] = axis, across
    T[:3, 3] = np.array([X, Y, (layer - 0.5) * td.LAYER_MM]) + across * 25.0 * index + axis * out_mm
    T[:3, 3] *= 1e-3
    return T


def seen(view: str, outs: dict[tuple[int, int], float], above=(), gone=(), low_mm: float = 0.0):
    """그 보기의 (점들 [mm], 카메라 자리 [mm]). above: 탑 위에 놓인 블록들 (층, 자리, 밀린 양), low_mm: 장이 통째로 낮게 읽힌 양."""
    boxes = [
        (slot(k, i, outs.get((k, i), 0.0)), HALF)
        for k in range(1, 14)
        for i in (-1, 0, 1)
        if (k, i) not in gone
    ]
    boxes += [(slot(k, i, out), HALF) for k, i, out in above]
    xyz, quat = EYES[view]
    T_cam = Pose(xyz_mm=xyz, quat_xyzw=quat).to_matrix()
    depth = render_depth(boxes, K, T_cam)
    rng = np.random.default_rng(1)
    read = (depth > 0) & (rng.random(depth.shape) > 0.3)
    depth = np.where(read, depth + rng.normal(0.0, 1e-3, depth.shape), 0.0).astype(np.float32)
    points = td.cell_points(depth, K, T_cam)
    points[:, 2] -= low_mm
    return points, T_cam[:3, 3] * 1e3


TOPS = {
    "없음": [],
    "하나": [(14, 1, 11.0)],
    "둘, 엇갈려": [(14, 1, 11.0), (14, -1, -11.0)],
    "둘, 카메라 쪽": [(14, 1, -11.0), (14, -1, -11.0)],
    "둘, 멀리": [(14, 1, 26.0), (14, -1, 26.0)],
    "둘, 나란히": [(14, 1, 0.0), (14, -1, 0.0)],
    "셋": [(14, 1, 11.0), (14, -1, -11.0), (15, -1, 11.0)],
}


@pytest.mark.parametrize("view", list(EYES))
@pytest.mark.parametrize("above", list(TOPS))
def test_one_view_gives_the_tower_place(view: str, above: str) -> None:
    """어림이 7 mm·2° 틀려도 한 장으로 자리를 잡는다. 위에 놓인 블록이 모서리를 가려도 그렇고, 한 방향이 다 가리면 못 풂으로 답한다.
    둘레/03은 어떤 때도 푼다."""
    points, eye = seen(view, {}, above=TOPS[above])
    p = td.fit_place(points, eye, (X + 6.0, Y - 4.0, YAW + 2.0))
    if p is None:
        assert view != "03" and len(TOPS[above]) >= 2
        return
    clear = view == "03" or len(TOPS[above]) < 2
    assert math.hypot(p.x_mm - X, p.y_mm - Y) < (1.0 if clear else 1.5)
    assert abs(p.yaw_deg - YAW) < (0.6 if clear else 1.5)
    if len(TOPS[above]) < 3:
        assert td.on_top(points, p) == pytest.approx(len(TOPS[above]), abs=0.35)


@pytest.mark.parametrize("view", list(EYES))
@pytest.mark.parametrize("above", ["하나", "둘, 엇갈려", "둘, 카메라 쪽", "셋"])
def test_block_believed_on_top_is_seen_there_or_not(view: str, above: str) -> None:
    """위에 놓았다고 믿는 블록이 그 자리에 있는지: 있는 것을 없다고 하지 않고, 떨어져 없는 것은 둘레/03에서 없다고 안다. 4 mm·3° 비껴
    앉았거나 장이 5 mm 낮게 읽혀도 그렇다."""
    points, eye = seen(view, {}, above=TOPS[above], low_mm=5.0)
    p = td.fit_place(points, eye, (X + 3.0, Y - 2.0, YAW + 1.0))
    if p is None:
        return
    for k, i, out in TOPS[above]:
        T = slot(k, i, out + 4.0, yaw=YAW + 3.0)
        T[:3, 3] += slot(k, i)[:3, 1] * 4e-3
        assert td.is_there(points, p, T) is not False
        if view == "03" and k == 14:
            assert td.is_there(points, p, slot(k, i, out)) is True
        # 하나를 빼면 (떨어졌다) 그 자리에는 아래층 윗면만 보인다
        gone = [b for b in TOPS[above] if b[0] <= k and b != (k, i, out)]
        empty, eye = seen(view, {}, above=gone)
        q = td.fit_place(empty, eye, (X + 3.0, Y - 2.0, YAW + 1.0))
        assert q is None or td.is_there(empty, q, slot(k, i, out)) is not True
        if view == "03" and q is not None:
            assert td.is_there(empty, q, slot(k, i, out)) is False


def found_in(outs: dict[tuple[int, int], float], **scene) -> dict[tuple[int, int], td.Out]:
    found: dict[tuple[int, int], td.Out] = {}
    for view in ("03", "04"):
        points, eye = seen(view, outs, **scene)
        p = td.fit_place(points, eye, (X + 3.0, Y + 3.0, YAW - 1.0))
        assert p is not None
        for o in td.sticking_out(points, p):
            assert o.sign * o.out_mm == pytest.approx(outs[(o.layer, o.index)], abs=1.5)
            assert abs(o.side_mm) < 1.5 and abs(o.turn_deg) < 4.0
            found[(o.layer, o.index)] = o
    return found


def test_blocks_pushed_out_by_hand_are_found() -> None:
    """사람이 손으로 반쯤 밀어 둔 블록: 어느 쪽이든 두 보기 가운데 하나에는 보인다. 장이 통째로 5 mm 낮게 읽혀도 층을 맞게 센다."""
    outs = {(11, 0): 38.0, (10, 0): 33.0, (8, -1): -41.0}
    assert set(found_in(outs, low_mm=5.0)) == set(outs)


def test_block_under_another_is_found_after_the_upper_one_is_gone() -> None:
    """위에서 내려다보므로 같은 쪽으로 나온 아래 블록은 위 블록에 가린다. 위 것을 빼고 다시 보면 보인다."""
    outs = {(11, 0): 38.0, (7, 0): 44.0}
    assert (11, 0) in found_in(outs)
    assert set(found_in({(7, 0): 44.0}, gone={(11, 0)}, above=[(14, 1, 11.0)])) == {(7, 0)}


def test_untouched_tower_has_nothing_sticking_out() -> None:
    for view in ("03", "04"):
        points, eye = seen(view, {(12, 0): 6.0, (10, 1): -5.0})  # 사람이 쌓은 탑의 들쭉날쭉한 만큼
        p = td.fit_place(points, eye, (X, Y, YAW))
        assert p is not None and td.sticking_out(points, p) == []


def test_no_tower_is_none() -> None:
    assert td.fit_place(np.zeros((0, 3)), np.array([0.0, 0.0, 400.0]), (X, Y, YAW)) is None
    desk = np.stack(np.meshgrid(np.arange(50.0, 300.0), np.arange(50.0, 300.0)), -1).reshape(-1, 2)
    desk = np.column_stack([desk, np.full(len(desk), 1.0)])
    assert td.fit_place(desk, np.array([100.0, 100.0, 400.0]), (X, Y, YAW)) is None
