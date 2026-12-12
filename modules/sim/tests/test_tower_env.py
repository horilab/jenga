"""탑만 환경: 13층 탑이 서 있고, 블록마다 두께가 달라도 가만둔 탑은 흐르지 않고, 가운데 블록을 밀면 그 블록만
나온다 (0003의 8의 블록 MJCF, 9의 단계 4).

닿음 값은 실물 기록으로 맞출 때까지 가정이라, 숫자보다 성질을 본다.
"""

from pathlib import Path

import numpy as np
import pytest

from jenga_sim import TowerEnv, block_names, pick_layout, surface_heights, tower_layout
from jenga_tower import build_order, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def displacement(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    return max(float(np.linalg.norm(a[n][:3, 3] - b[n][:3, 3])) for n in a)


def tilt(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float:
    """블록마다 z축이 돌아간 가장 큰 각 [rad]."""
    return max(float(np.arccos(np.clip(a[n][:3, 2] @ b[n][:3, 2], -1, 1))) for n in a)


def test_the_13_layer_tower_stands() -> None:
    env = TowerEnv(P, tower_layout(P))
    start = env.poses()
    env.run(0.5)
    settled = env.poses()
    env.run(2.0)
    end = env.poses()
    assert displacement(start, settled) < 1.5e-3, "놓은 자리에서 조금만 가라앉는다"
    assert displacement(settled, end) < 0.1e-3, "가라앉은 뒤에는 서 있다"
    assert tilt(start, end) < np.radians(0.5)


def test_a_tower_of_uneven_blocks_stands_still() -> None:
    """블록마다 두께가 σ 0.1 mm로 달라 층이 조금씩 기운 탑도 가만두면 이웃 층끼리 0.1 mm 넘게 어긋나지 않는다.
    상자 면끼리 얹던 때는 닿는 점이 걸음마다 바뀌어 3.33초에 0.3 ~ 2.5 mm 흘렀다 (2026-12-12)."""
    rng = np.random.default_rng(6)
    names = block_names(P)
    surfaces = {
        n: surface_heights(P, thickness=float(np.clip(rng.normal(0.0, 1e-4), -2.5e-4, 2.5e-4)))
        for n in names
    }
    env = TowerEnv(P, tower_layout(P, surfaces=surfaces), surfaces=surfaces)
    env.run(0.5)
    before = env.poses()
    env.run(2.0)
    after = env.poses()
    layer_of = {n: layer for n, (layer, _) in zip(names, build_order(P), strict=False)}
    moved = {n: (after[n][:2, 3] - before[n][:2, 3]) for n in names}
    for n in names:
        below = [moved[b] for b in names if layer_of[b] == layer_of[n] - 1]
        base = np.mean(below, axis=0) if below else np.zeros(2)
        assert float(np.linalg.norm(moved[n] - base)) < 0.1e-3, n


def test_pushing_a_centre_block_moves_only_that_block() -> None:
    """5층 가운데 블록: 위 8층 24개(286 g)의 3분의 1이 얹혀, 위아래 면의 마찰(0.2)로 0.4 N쯤 든다."""
    env = TowerEnv(P, tower_layout(P))
    env.run(0.5)
    push = env.push(5, 0, 0.025)
    assert push.moved == pytest.approx(0.025, abs=2e-3)
    assert push.others < 3e-3, "탑의 다른 블록은 거의 그대로다"
    assert 0.2 < push.force_mean < 1.5


def test_the_pick_layout_lies_still() -> None:
    env = TowerEnv(P, pick_layout(P))
    start = env.poses()
    env.run(0.5)
    assert displacement(start, env.poses()) < 0.5e-3
    names = block_names(P)
    lying = [env.poses()[n] for n in names[:5]]
    assert all(abs(T[0, 0]) < 1e-6 for T in lying), "길이를 셀 y로 둔다"
