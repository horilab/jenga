"""밀기와 옆에서 물기의 끝점 (0003의 3): horibot studies/jenga.py(push_poses, side_grab_poses)와 같은 셈이다."""

from pathlib import Path

import numpy as np
import pytest

from jenga_tower import (
    INDICES,
    TOOL_TURN,
    T_block_push,
    T_block_side,
    TowerGeometry,
    default_side,
    eta_toward,
    facing,
    load_params,
    push_frame,
    push_hand,
)

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
FINGER = P.push.open / 2 + P.grip.shank / 2
"""도구 끝점에서 손가락 가운데까지 (다 벌렸을 때)"""


def tip(T: np.ndarray, finger: float) -> np.ndarray:
    """도구 x로 finger만큼 옆, 도구 축으로 손가락 끝까지 간 점."""
    return (T @ np.array([finger, 0.0, P.grip.tip_beyond_tcp, 1.0]))[:3]


@pytest.mark.parametrize("finger", [1, -1])
@pytest.mark.parametrize("side", [1, -1])
def test_the_pushing_fingertip_starts_on_the_middle_of_the_end_face(side: int, finger: int) -> None:
    """미는 손가락이 도구 +x 쪽이든 −x 쪽이든 그 끝이 끝면 가운데에 오고, 끝점 자리는 같다 (도구 축 둘레 반 바퀴)."""
    for s in (0.0, 0.010):
        T = T_block_push(P, s, side, finger)
        assert tip(T, finger * FINGER) == pytest.approx([-P.block.length / 2 + s, 0.0, 0.0])
        assert T[:3, 2] == pytest.approx([1.0, 0.0, 0.0])  # 도구 축이 미는 방향
        assert abs(T[2, 0]) < 1e-12  # 손가락이 수평으로 벌어진다
        assert T == pytest.approx(T_block_push(P, s, side, -finger) @ TOOL_TURN)


@pytest.mark.parametrize("index", INDICES)
@pytest.mark.parametrize("sign", [1, -1])
def test_the_other_finger_stays_outside_the_tower(index: int, sign: int) -> None:
    layer = 6
    frame = push_frame(GEOM, layer, sign, GEOM.T_cell_slot(layer, index))
    T = frame @ T_block_push(P, 0.0, default_side(index, sign))
    other = tip(T, -FINGER) - GEOM.center
    edge = 1.5 * P.block.width + P.grip.shank / 2
    assert abs(float(other @ GEOM.across(layer))) > edge


def test_the_side_grab_holds_the_end_from_above_and_below() -> None:
    for eta in (1, -1):
        T = T_block_side(P, eta)
        end = P.block.length / 2 - P.extract.grip_from_end
        assert tip(T, 0.0) == pytest.approx([end, eta * P.extract.reach_past, 0.0])
        assert T[:3, 0] == pytest.approx([0.0, 0.0, 1.0])  # 손가락이 위아래로 벌어진다
        assert T[:3, 2] == pytest.approx([0.0, eta, 0.0])


def test_side_finger_and_eta_follow_the_start_pose() -> None:
    """자세 표의 출발 자세(끝면 앞)에서 옆과 미는 손가락을 함께 안다: 도구 x만 보면 −x 손가락 줄의 옆을 반대로 셈한다."""
    frame = push_frame(GEOM, 5, 1, GEOM.T_cell_slot(5, 0))
    for side in (1, -1):
        for finger in (1, -1):
            T = frame @ T_block_push(P, -P.push.standoff, side, finger)
            assert push_hand(frame, T) == (side, finger)
    for eta in (1, -1):
        T = frame @ T_block_side(P, eta)
        assert eta_toward(frame, T[:3, 2]) == eta


def test_the_side_grab_turns_on_the_tool_axis_toward_the_start_pose() -> None:
    """평행 그리퍼라 도구 축 둘레 반 바퀴도 같은 물기다: 출발 자세의 도구 x 쪽을 고르고, 끝점 자리와 도구 축은 같다."""
    T = push_frame(GEOM, 5, 1, GEOM.T_cell_slot(5, 0)) @ T_block_side(P, 1)
    assert facing(T, None) is T and facing(T, np.array([0.0, 0.0, 1.0])) is T
    down = facing(T, np.array([0.1, 0.0, -1.0]))
    assert down == pytest.approx(T @ TOOL_TURN)
    assert down[:3, 0] == pytest.approx(-T[:3, 0]) and down[:3, 2] == pytest.approx(T[:3, 2])
    assert down[:3, 3] == pytest.approx(T[:3, 3])
