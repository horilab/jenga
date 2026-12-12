"""손끝 환경: 줄인 탑이 가만있고, 짐 없는 블록은 혼자 나오고 짐 받는 블록은 위층을 끌며, 끝면에 못 미치는 걸음은 아무것도
건드리지 않는다 (0007의 4, Fable 검토 2026-12-12의 걸음 1). 탑 전체와의 견줌은 jenga
`build/rl-review-2026-12-12/sim_fingertip_check.py` (찌르기 216번, 위층 옮김 상관 0.99, 가만·끌림 판정 96 % 같음)."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jenga_sim import block_names, surface_heights
from jenga_sim.fingertip import FingertipCase, FingertipEnv
from jenga_tower import build_order, load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
P = replace(P, sim=replace(P.sim, contact_time=0.002, timestep=0.001))
LAYER = 7


def target_name(layer: int, index: int) -> str:
    return next(
        n for n, s in zip(block_names(P), build_order(P), strict=False) if s == (layer, index)
    )


def case(index: int, target_dev: float, **kw: object) -> FingertipCase:
    """과녁 하나만 두께를 target_dev [m]만큼 다르게 한 탑."""
    surfaces = {target_name(LAYER, index): surface_heights(P, thickness=target_dev)}
    return FingertipCase(layer=LAYER, index=index, surfaces=surfaces, **kw)  # type: ignore[arg-type]


def upper_moved(env: FingertipEnv) -> float:
    now = env.poses()
    return max(
        float(np.linalg.norm(now[n][:3, 3] - env.settled[n][:3, 3]))
        for n in env.free
        if env.layer_of[n] == LAYER + 1
    )


def test_the_reduced_tower_stands_still() -> None:
    env = FingertipEnv(P, FingertipCase(layer=LAYER, index=-1))
    assert len(env.free) == 9 and "lump" in env.poses()
    before = env.poses()
    env.run(1.0)
    after = env.poses()
    assert max(float(np.linalg.norm(after[n][:3, 3] - before[n][:3, 3])) for n in after) < 0.02e-3


def test_a_loose_block_comes_out_alone() -> None:
    """두께가 0.2 mm 얇아 위층을 안 받는 블록: 밀면 민 만큼 나오고 위층은 그대로다."""
    env = FingertipEnv(P, case(-1, -0.0002, standoff=0.003))
    assert env.load_on(env.target) < 0.01
    peak = env.push_step(0.003 + 0.010, 0.004)
    assert peak > 0.0, "손가락 닿음 센서가 민 힘을 읽는다"
    assert env.target_moved() == pytest.approx(0.010, abs=1.5e-3)
    assert upper_moved(env) < 0.5e-3


def test_a_loaded_block_drags_the_layer_above() -> None:
    """두께가 0.2 mm 두꺼워 위층 짐을 받는 블록: 밀면 위층이 끌려온다."""
    env = FingertipEnv(P, case(-1, 0.0002, standoff=0.003))
    assert env.load_on(env.target) > 0.3
    env.push_step(0.003 + 0.010, 0.004)
    assert upper_moved(env) > 1.0e-3


def test_a_step_short_of_the_face_touches_nothing() -> None:
    env = FingertipEnv(P, FingertipCase(layer=LAYER, index=0, standoff=0.010))
    assert env.push_step(0.006, 0.004) == 0.0
    assert abs(env.target_moved()) < 0.01e-3
    assert env.fallen() == []


def test_the_second_layer_rests_on_the_desk() -> None:
    env = FingertipEnv(P, FingertipCase(layer=2, index=1))
    before = env.poses()
    env.run(0.5)
    after = env.poses()
    assert max(float(np.linalg.norm(after[n][:3, 3] - before[n][:3, 3])) for n in after) < 0.02e-3
