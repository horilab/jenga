"""블록 조각: 이름, 무게, 마찰, 닿는 비트가 약속대로이고, 홈 모양이 설계 치수를 따른다 (0003의 9의 단계 4)."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from jenga_sim import (
    GROOVE_CONAFFINITY,
    GROOVE_CONTYPE,
    OUTER_CONAFFINITY,
    OUTER_CONTYPE,
    block_mjcf,
    block_names,
    grasp_opening,
    tower_layout,
)
from jenga_tower import load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def compile_one(grooves: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_string(block_mjcf(P, grooves=grooves))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_bodies_are_named_and_weighed_as_promised() -> None:
    model, _ = compile_one()
    names = block_names(P)
    assert len(names) == 39 and names[0] == "block00" and names[-1] == "block38"
    for name in names:
        body = model.body(name)
        assert body.mass[0] == pytest.approx(0.01193)
        assert model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_FREE
    outer = model.geom("block00/outer")
    assert outer.size == pytest.approx([0.0375, 0.0125, 0.009])
    assert outer.friction[0] == pytest.approx(0.2)
    assert (outer.contype[0], outer.conaffinity[0]) == (OUTER_CONTYPE, OUTER_CONAFFINITY)
    groove = model.geom("block00/bottom")
    assert (groove.contype[0], groove.conaffinity[0]) == (GROOVE_CONTYPE, GROOVE_CONAFFINITY)


def test_without_grooves_a_block_is_one_box() -> None:
    model, _ = compile_one(grooves=False)
    assert model.ngeom == 39


def test_the_design_grasp_opening_is_the_grip_width() -> None:
    """홈 치수와 손가락 치수(horibot 설계 코드에서 옮김)로 셈한 열림 폭이 잡은 폭(10.0 mm)과 같다."""
    assert grasp_opening(P) == pytest.approx(P.grip.grasp_width, abs=0.01e-3)


def ray_x(model: mujoco.MjModel, data: mujoco.MjData, y: float, z: float) -> float:
    """block00(원점) 안 홈 가운데에서 +x로 쏜 광선이 홈 끝벽에 닿는 x [m]. 홈 있는 모양만 본다 (그룹 0)."""
    groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geom = np.array([-1], dtype=np.int32)
    return mujoco.mj_ray(
        model, data, np.array([0.0, y, z]), np.array([1.0, 0, 0]), groups, 1, -1, geom
    )


INSIDE = 1e-7
"""조각 사이 경계(손가락 끝 반폭, 턱 깊이)에 광선을 딱 맞추면 두 조각을 다 비껴간다: 경계 조금 안쪽으로 쏜다."""


def test_the_groove_end_wall_follows_the_design() -> None:
    model, data = compile_one()
    top = P.block.thickness / 2
    c = P.groove.half_length - P.groove.half_width
    tip, barb_z = P.grip.tip_half_width - INSIDE, top - P.grip.barb_below_top + INSIDE
    edge = P.grip.tip_half_width
    # 손가락 끝 모서리가 닿는 곳: 반지름 7 + (5.3 - 3) = 9.3 mm
    r = P.groove.half_width + (P.grip.barb_below_top - P.groove.lip)
    assert ray_x(model, data, tip, barb_z) == pytest.approx(c + np.sqrt(r**2 - edge**2), abs=1e-6)
    # 입구 (반지름 7 mm)와 넓은 속 (반지름 10.2 mm)
    lip_z, deep_z = top - 0.001, top - 0.010
    assert ray_x(model, data, tip, lip_z) == pytest.approx(
        c + np.sqrt(0.007**2 - edge**2), abs=1e-6
    )
    assert ray_x(model, data, tip, deep_z) == pytest.approx(
        c + np.sqrt(0.0102**2 - edge**2), abs=1e-6
    )


def test_the_groove_is_12_mm_deep() -> None:
    """위에서 홈 가운데로 쏜 광선은 홈 바닥(윗면에서 12 mm, 밑의 살 6 mm)에 닿는다."""
    model, data = compile_one()
    top = P.block.thickness / 2
    groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    geom = np.array([-1], dtype=np.int32)
    start = np.array([0.0, 0.0, top + 0.01])
    dist = mujoco.mj_ray(model, data, start, np.array([0, 0, -1.0]), groups, 1, -1, geom)
    assert dist == pytest.approx(0.01 + P.groove.depth, abs=1e-6)


def test_closed_fingers_fit_the_lip() -> None:
    """닫은 손가락(턱 두께 5.4 mm)이 입구에 들어간다: 끝 반폭 안에서 끝벽까지 2.3 mm 남는다 (0001의 블록)."""
    model, data = compile_one()
    top = P.block.thickness / 2
    room = ray_x(model, data, P.grip.tip_half_width - INSIDE, top - 0.001) - P.grip.barb
    assert room == pytest.approx(0.0023, abs=0.1e-3)


def test_the_tower_layout_puts_39_blocks_in_their_slots() -> None:
    poses = tower_layout(P)
    model = mujoco.MjModel.from_xml_string(block_mjcf(P, poses, grooves=False))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tops = sorted(data.xpos[model.body(n).id][2] for n in block_names(P))
    assert tops[0] == pytest.approx(0.009) and tops[-1] == pytest.approx(0.009 + 12 * 0.018)
