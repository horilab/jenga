"""트윈 옮김 받기: 장이 잡아 준 쪽만 옮기고, 고른 블록만 옮긴다."""

import numpy as np

from horilab_msgs import Pose
from jenga_msgs import SceneBlock, SceneState, TwinFix
from jenga_scene import apply_fix, fingerprint, held_shift, same_scene


def state() -> SceneState:
    blocks = []
    for i in range(3):
        T = np.eye(4)
        T[:3, 3] = [0.3, 0.025 * i, 0.1]
        blocks.append(
            SceneBlock(
                id=i,
                pose=Pose.from_matrix(T),
                sigma_mm=1.0,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
            )
        )
    return SceneState(t_ms=0, blocks=blocks)


def side_fix() -> TwinFix:
    """x 쪽 면만 본 장: x를 잡아 준 점은 19400이고, y(정해지지 않은 쪽의 작은 값)는 400, z는 200이라 문턱 1000에서
    안 잡힌다."""
    return TwinFix(
        shift_mm=[6.0, 0.4, 0.0],
        normals=[[0.97, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.01]],
        rms_mm=0.9,
        points=20000,
    )


def test_only_the_held_direction_moves() -> None:
    assert np.allclose(held_shift(side_fix(), 1000.0), [6.0, 0.0, 0.0])
    moved = apply_fix(state(), side_fix(), 1000.0)
    for before, after in zip(state().blocks, moved.blocks, strict=True):
        d = np.asarray(after.pose.xyz_mm) - np.asarray(before.pose.xyz_mm)
        assert np.allclose(d, [6.0, 0.0, 0.0], atol=1e-6)
    # 옮긴 장면은 다른 장면이다 (판단이 막힌 톡을 다시 연다)
    assert not same_scene(fingerprint(state(), 0), fingerprint(moved, 0))


def test_only_chosen_blocks_move() -> None:
    moved = apply_fix(state(), side_fix(), 1000.0, ids=[1])
    xs = [round(b.pose.xyz_mm[0], 3) for b in moved.blocks]
    assert xs == [300.0, 306.0, 300.0]
