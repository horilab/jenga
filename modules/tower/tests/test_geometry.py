"""탑의 자리 계산: 0001의 탑 자리와 horibot studies/jenga.py(Tower)의 약속과 같은지."""

from pathlib import Path

import numpy as np
import pytest

from jenga_msgs import Block
from jenga_tower import TowerGeometry, load_params

ROOT = Path(__file__).resolve().parents[3]
G = TowerGeometry(load_params(ROOT / "params" / "jenga.toml"))


def _key(block: Block) -> tuple[int, int]:
    assert block.slot is not None
    return block.slot.key()


def test_axes_alternate_by_layer_and_are_orthonormal() -> None:
    for layer in range(1, 14):
        axis, across = G.axis(layer), G.across(layer)
        assert np.linalg.norm(axis) == pytest.approx(1.0)
        assert np.linalg.norm(across) == pytest.approx(1.0)
        assert axis @ across == pytest.approx(0.0)
        assert np.allclose(axis, G.axis(layer + 2))
        assert axis @ G.axis(layer + 1) == pytest.approx(0.0)


def test_slot_centers_match_0001() -> None:
    # 탑 가운데 (170, 180) mm에서 1층 가운데 블록의 가운데는 높이 9 mm다
    assert np.allclose(G.slot_center(1, 0) * 1e3, [170.0, 180.0, 9.0])
    # 홀수 층은 x로 길고 +1이 y의 + 쪽(로봇에서 왼쪽)이다: 맨 위 13층 왼쪽 끝 블록
    assert np.allclose(G.slot_center(13, 1) * 1e3, [170.0, 205.0, 225.0])
    # 짝수 층은 y로 길고 +1이 x의 - 쪽이다
    assert np.allclose(G.slot_center(2, 1) * 1e3, [145.0, 180.0, 27.0])
    assert G.layer_top(13) == pytest.approx(0.234)


def test_block_frame_is_right_handed_and_moves_along_its_length() -> None:
    T = G.T_cell_slot(5, -1, protrusion=0.01)
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(T[:3, 3], G.slot_center(5, -1) + G.axis(5) * 0.01)


def test_end_faces_are_half_a_length_out() -> None:
    point, normal = G.end_face(4, 0, 1)
    assert np.allclose(point - G.slot_center(4, 0), normal * 0.0375)
    assert np.allclose(G.end_face(4, 0, -1)[1], -normal)
    with pytest.raises(ValueError):
        G.end_face(4, 0, 0)


def test_built_state_has_every_slot_once() -> None:
    state = G.built_state(t_ms=5)
    assert len(state.slots) == 39
    assert state.slot_keys() == set(G.slots())
    block = next(b for b in state.slots if _key(b) == (7, -1))
    assert np.allclose(block.pose.to_matrix(), G.T_cell_slot(7, -1))
    assert block.protrusion_mm == pytest.approx(0.0)


@pytest.mark.parametrize(("layer", "index"), [(0, 0), (1, 2), (3, -2)])
def test_bad_slots_are_refused(layer: int, index: int) -> None:
    with pytest.raises(ValueError):
        G.slot_center(layer, index)
