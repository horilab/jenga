"""블록 조각: 이름, 무게, 마찰, 닿는 비트가 약속대로이고, 홈 모양이 설계 치수를 따른다 (0003의 9의 단계 4).
받침점은 설계 윗면에 있고, 블록마다 준 높이만큼 오르내린다."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from jenga_sim import (
    GROOVE_CONAFFINITY,
    GROOVE_CONTYPE,
    OUTER_CONAFFINITY,
    OUTER_CONTYPE,
    SUPPORT_CONAFFINITY,
    SUPPORT_CONTYPE,
    block_mjcf,
    block_names,
    grasp_opening,
    support_points,
    surface_heights,
    tower_layout,
)
from jenga_tower import load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def compile_one(grooves: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """블록 조각을 만들고 자리만 셈한다 (블록이 모두 원점에 겹쳐 있어 닿음은 셈하지 않는다)."""
    model = mujoco.MjModel.from_xml_string(block_mjcf(P, grooves=grooves))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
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
    assert outer.size == pytest.approx([0.0375, 0.0125, 0.0085]), "윗면만 1 mm 낮춘 상자"
    assert outer.pos == pytest.approx([0.0, 0.0, -0.0005]), "밑면은 설계대로"
    assert outer.friction[0] == pytest.approx(0.2)
    assert (outer.contype[0], outer.conaffinity[0]) == (OUTER_CONTYPE, OUTER_CONAFFINITY)
    support = model.geom("block00/support0")
    assert (support.contype[0], support.conaffinity[0]) == (SUPPORT_CONTYPE, SUPPORT_CONAFFINITY)
    assert support.friction[0] == pytest.approx(0.2)
    groove = model.geom("block00/bottom")
    assert (groove.contype[0], groove.conaffinity[0]) == (GROOVE_CONTYPE, GROOVE_CONAFFINITY)


def test_without_grooves_a_block_is_one_box_and_twelve_supports() -> None:
    model, _ = compile_one(grooves=False)
    assert model.ngeom == 39 * 13


def test_supports_carry_the_block_above_at_the_design_top() -> None:
    """받침점 꼭대기가 설계 윗면이고, 위층 블록이 얹히는 세 자리(가운데와 양옆 26 mm)마다 위 블록 안과 홈 입구 밖에
    2×2로 있다. 위 블록이 받는 점이 한 줄에 서지 않는다."""
    model, data = compile_one(grooves=False)
    top = P.block.thickness / 2
    radius = float(model.geom("block00/support0").size[0])
    tops = [data.geom_xpos[model.geom(f"block00/support{k}").id][2] + radius for k in range(12)]
    assert tops == pytest.approx([top] * 12, abs=1e-9)
    pitch = P.block.width + P.stack.gap
    points = support_points(P)
    for c in (-pitch, 0.0, pitch):
        under = [(x, y) for x, y in points if abs(x - c) < P.block.width / 2]
        assert len(under) == 4
        assert len({x for x, _ in under}) == 2 and len({y for _, y in under}) == 2
        assert all(abs(y) > P.groove.half_width for _, y in under)


def test_surfaces_raise_and_lower_the_supports() -> None:
    """블록마다 준 높이는 만들 때 들어간다: 두께 +0.2 mm, 가운데가 0.1 mm 높게 휜 블록."""
    heights = surface_heights(P, thickness=0.0002, bow=0.0001)
    model = mujoco.MjModel.from_xml_string(
        block_mjcf(P, grooves=False, surfaces={"block00": heights})
    )
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    radius = float(model.geom("block00/support0").size[0])
    top = P.block.thickness / 2
    got = [
        data.geom_xpos[model.geom(f"block00/support{k}").id][2] + radius - top for k in range(12)
    ]
    assert got == pytest.approx(heights, abs=1e-8), "MJCF 글의 유효 숫자 6자리 안"
    middle = [h for (x, _), h in zip(support_points(P), heights, strict=True) if abs(x) < 0.01]
    ends = [h for (x, _), h in zip(support_points(P), heights, strict=True) if abs(x) > 0.03]
    assert min(middle) > max(ends) > 0.0002
    other = data.geom_xpos[model.geom("block01/support0").id][2] + radius
    assert other == pytest.approx(top, abs=1e-8), "높이를 주지 않은 블록은 설계대로"
    with pytest.raises(ValueError, match="받침점 높이는 12개다"):
        block_mjcf(P, grooves=False, surfaces={"block00": [0.0] * 6})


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


def test_the_tower_layout_lifts_each_layer_by_the_highest_support_below() -> None:
    names = block_names(P)
    surfaces = {
        names[0]: surface_heights(P, thickness=0.0002),
        names[4]: surface_heights(P, -0.0001),
    }
    flat, lifted = tower_layout(P), tower_layout(P, surfaces=surfaces)
    rise = {n: lifted[n][2, 3] - flat[n][2, 3] for n in names}
    assert [rise[n] for n in names[:3]] == pytest.approx([0.0] * 3)
    assert [rise[n] for n in names[3:6]] == pytest.approx([0.0002] * 3), "1층에서 가장 높은 받침점"
    assert [rise[n] for n in names[6:9]] == pytest.approx([0.0002] * 3), (
        "2층은 설계대로가 가장 높다"
    )
