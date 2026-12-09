"""보기마다 블록으로 카메라를 고치는 셈: 장면을 만들고 보기마다 책상 위 옮김·돌림과 잡음을 얹어 본다."""

import math

import numpy as np

from jenga_replay.landmarks import Mark, cluster, rigid2d, solve, spread, turn_deg

RNG = np.random.default_rng(3)
SCENE = [
    Mark(
        np.array([120.0 + 30.0 * i, -200.0 + 45.0 * (j % 2) + 5.0 * i]),
        float(20 * i + 70 * j) % 180.0,
    )
    for i in range(4)
    for j in range(2)
]


def seen(shift: np.ndarray, turn: float, noise: float, drop: int = 0) -> list[Mark]:
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    R = np.array([[c, -s], [s, c]])
    out = []
    for k, m in enumerate(SCENE):
        if k < drop:
            continue
        xy = m.xy @ R.T + shift + RNG.normal(0.0, noise, 2)
        out.append(Mark(xy, (m.yaw + turn) % 180.0))
    return out


def test_two_point_sets_give_their_rigid_move() -> None:
    src = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 5.0]])
    c, s = math.cos(0.1), math.sin(0.1)
    R = np.array([[c, -s], [s, c]])
    Rf, t = rigid2d(src, src @ R.T + [3.0, -2.0])
    assert np.allclose(Rf, R)
    assert np.allclose(t, [3.0, -2.0])


def test_a_view_is_brought_back_onto_the_scene() -> None:
    marks = seen(np.array([6.0, -4.0]), 1.0, 0.3)
    fix = solve(marks, SCENE)
    assert fix.ok and fix.pairs == len(SCENE)
    back = np.array([fix.apply(m.xy) for m in marks])
    assert np.abs(back - np.array([m.xy for m in SCENE])).max() < 1.5
    # 잡음 0.3 mm를 블록 사이 100 mm 안팎에 두면 돌림은 0.2°쯤 흔들린다
    assert abs(turn_deg(fix.R) + 1.0) < 0.5


def test_a_wrong_block_does_not_pull_the_fix() -> None:
    marks = seen(np.array([5.0, 3.0]), 0.0, 0.2)
    marks[0] = Mark(marks[0].xy + np.array([9.0, 0.0]), marks[0].yaw)  # 짝이 틀린 블록 하나
    fix = solve(marks, SCENE)
    assert fix.ok and fix.pairs == len(SCENE) - 1
    assert np.linalg.norm(fix.t - (-np.array([5.0, 3.0]))) < 1.0


def test_too_few_pairs_leave_the_view_as_it_is() -> None:
    fix = solve(seen(np.zeros(2), 0.0, 0.2, drop=len(SCENE) - 2), SCENE)
    assert not fix.ok
    assert np.allclose(fix.apply(np.array([[1.0, 2.0]])), [[1.0, 2.0]])


def test_views_of_the_same_scene_group_into_its_blocks_and_tighten_after_the_fix() -> None:
    views = [seen(RNG.uniform(-6.0, 6.0, 2), RNG.uniform(-1.0, 1.0), 0.4) for _ in range(6)]
    groups = cluster(views)
    assert sorted(len(g) for g in groups) == [6] * len(SCENE)
    before = spread(groups, [[m.xy for m in v] for v in views])
    after = []
    for v, marks in enumerate(views):
        others = [
            Mark(
                np.median([views[a][i].xy for a, i in g if a != v], axis=0),
                views[g[0][0]][g[0][1]].yaw,
            )
            for g in groups
        ]
        fix = solve(marks, others)
        after.append([fix.apply(m.xy) for m in marks])
    tightened = spread(groups, after)
    assert np.median(tightened) < 0.5 * np.median(before)
