"""장면 v1: 보기 넣기(짝짓기와 3자유도 고침, 합치기, 안 보인 블록), 꼴, 관계(붙음, 받침), 가까운 보기, 지문."""

import math
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Pose
from jenga_msgs import Block, Seen
from jenga_scene import Scene, fingerprint, same_scene, shape_of
from jenga_tower.params import load_params

PARAMS = load_params(Path(__file__).resolve().parents[3] / "params" / "jenga.toml")
TOP = 0.01817


def rot(axis: str, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def lying(x_mm: float, y_mm: float, yaw_deg: float, z: float = TOP / 2) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot("z", yaw_deg)
    T[:3, 3] = [x_mm / 1000, y_mm / 1000, z]
    return T


def view(
    Ts: list[np.ndarray], t_ms: int, shift_mm: tuple[float, float] = (0, 0), turn_deg: float = 0
) -> Seen:
    """보기 하나: 블록들을 책상 위로 통째로 옮기고 돌린 것 (카메라 자리 오차)."""
    F = np.eye(4)
    F[:3, :3] = rot("z", turn_deg)
    F[:2, 3] = np.asarray(shift_mm) / 1000
    return Seen(t_ms=t_ms, blocks=[Block(pose=Pose.from_matrix(F @ T), confidence=0.9) for T in Ts])


SPREAD = [lying(150 + 40 * i, -150 - 35 * (i % 2), 20 * i) for i in range(5)]


def test_a_second_view_is_fixed_onto_the_first_and_merged() -> None:
    scene = Scene(PARAMS)
    first = scene.add_view(view(SPREAD, 1000))
    assert not first.ok and len(scene.blocks) == 5
    fix = scene.add_view(view(SPREAD, 2000, shift_mm=(3.0, -2.0), turn_deg=1.0))
    assert fix.ok and fix.pairs == 5
    state = scene.state()
    assert len(state.blocks) == 5 and state.fixed == 1
    for b, T in zip(state.blocks, SPREAD, strict=True):
        assert np.linalg.norm(np.asarray(b.pose.xyz_mm[:2]) - T[:2, 3] * 1000) < 0.3
        assert b.seen == 2 and b.sigma_mm < 3.0 and b.shape == "up"


def test_a_block_missing_where_it_should_be_seen_fades_away() -> None:
    scene = Scene(PARAMS)
    scene.add_view(view(SPREAD, 1000))
    region = (np.array([0.1, -0.25]), np.array([0.35, -0.1]))
    for k in range(5):
        scene.add_view(view(SPREAD[:4], 2000 + k), region)
        if k == 0:
            assert scene.blocks[4].exist == pytest.approx(0.5)
    assert 4 not in scene.blocks and len(scene.blocks) == 4


def test_touching_blocks_are_grouped_and_a_block_on_another_rests_on_it() -> None:
    three = [lying(200, -150 + 25.5 * k, 0) for k in (-1, 0, 1)]
    apart = lying(200, -60, 0)  # 가운데 줄에서 64.5 mm
    across = lying(200, -150, 90, z=TOP + TOP / 2)  # 셋 위에 가로로 얹힘
    scene = Scene(PARAMS)
    scene.add_view(view([*three, apart, across], 1000))
    s = {b.id: b for b in scene.state().blocks}
    assert sorted(s[1].group) == [0, 2] and s[0].group == [1] and s[3].group == []
    assert sorted(s[4].on) == [0, 1, 2]
    assert s[1].on == []


def test_a_leaning_block_rests_on_the_block_it_leans_on() -> None:
    """15° 기운 블록: 아래 끝은 책상에, 밑면이 누운 블록의 위 모서리에 걸쳤다."""
    lower = lying(200, -150, 0)
    th = math.radians(15.0)
    x_a = np.array([0.0, -math.cos(th), math.sin(th)])  # 낮은 끝 → 높은 끝
    z_a = np.array([0.0, math.sin(th), math.cos(th)])
    edge = np.array([0.200, -0.1375, TOP])  # 누운 블록의 +y 위 모서리
    contact = TOP / math.sin(th) - 0.0375  # 가운데에서 닿는 곳까지 (낮은 끝이 책상에 닿게)
    lean = np.eye(4)
    lean[:3, :3] = np.stack([x_a, np.cross(z_a, x_a), z_a], 1)
    lean[:3, 3] = edge - contact * x_a + TOP / 2 * z_a
    scene = Scene(PARAMS)
    scene.add_view(view([lower, lean], 1000))
    s = {b.id: b for b in scene.state().blocks}
    assert s[1].shape == "leaning" and s[1].on == [0]
    assert s[0].on == [] and s[0].group == []


@pytest.mark.parametrize(
    ("R", "shape"),
    [
        (np.eye(3), "up"),
        (rot("x", 180), "flipped"),
        (rot("x", 90), "side"),
        (rot("y", 90), "end"),
        (rot("y", 8), "leaning"),
        (rot("z", 70) @ rot("x", 3), "up"),
    ],
)
def test_shape_from_the_pose(R: np.ndarray, shape: str) -> None:
    T = np.eye(4)
    T[:3, :3] = R
    assert shape_of(T) == shape


def test_a_near_view_sets_the_block_or_finds_it_flipped() -> None:
    scene = Scene(PARAMS)
    scene.add_view(view(SPREAD[:2], 1000))
    scene.add_near(0, found=True, t_ms=1500, block_xy_mm=(150.4, -149.8), yaw_deg=0.3)
    scene.add_near(1, found=False, t_ms=1600, why="groove_edges", face_vis=1.0)
    s = {b.id: b for b in scene.state().blocks}
    assert s[0].sigma_mm == pytest.approx(0.5) and s[0].shape_from == "near"
    assert s[0].pose.xyz_mm[0] == pytest.approx(150.4)
    assert s[1].shape == "flipped" and s[1].shape_from == "near"
    # 다시 본 먼 보기는 가까운 보기의 꼴을 덮지 않는다
    scene.add_view(view(SPREAD[:2], 2000))
    assert {b.id: b for b in scene.state().blocks}[1].shape == "flipped"


def test_the_fingerprint_holds_for_noise_and_changes_when_a_block_moves() -> None:
    row = [lying(200, -150 + 40 * k, 0) for k in (-1, 0, 1)]
    scene = Scene(PARAMS)
    scene.add_view(view(row, 1000))
    a = fingerprint(scene.state(), 1)
    assert a.count(";") == 2
    scene.add_view(view(row, 2000, shift_mm=(0.4, -0.3)))
    assert same_scene(a, fingerprint(scene.state(), 1))
    moved = Scene(PARAMS)
    moved.add_view(view([row[0], row[1], lying(206, -110, 0)], 1000))
    assert not same_scene(a, fingerprint(moved.state(), 1))
    turned = Scene(PARAMS)
    turned.add_view(view([row[0], lying(200, -150, 7), row[2]], 1000))
    assert not same_scene(a, fingerprint(turned.state(), 1))
    gone = Scene(PARAMS)
    gone.add_view(view(row[:2], 1000))
    assert not same_scene(a, fingerprint(gone.state(), 1))


def test_a_touched_block_is_less_certain_until_seen_again() -> None:
    scene = Scene(PARAMS)
    scene.add_view(view(SPREAD[:1], 1000))
    before = scene.blocks[0].sigma_mm
    scene.touch([0])
    assert scene.blocks[0].touched and scene.blocks[0].sigma_mm == pytest.approx(3 * before)
    scene.add_view(view(SPREAD[:1], 2000))
    assert not scene.blocks[0].touched


def test_a_lean_without_support_or_a_lying_shape_at_a_wrong_height_is_unknown() -> None:
    """2026-12-08: 옆으로 선 블록(가운데 11 ~ 14 mm)을 먼 보기 상자가 7° 기운 누운 블록으로 냈다."""
    tilted = np.eye(4)
    tilted[:3, :3] = rot("y", 7.0)
    tilted[:3, 3] = [0.200, -0.110, 0.0143]
    high = lying(300, -150, 0, z=0.0141)  # 누운 꼴인데 누운 층 높이(9.1, 27.3 mm)에서 멀다
    scene = Scene(PARAMS)
    scene.add_view(view([tilted, high], 1000))
    assert [b.shape for b in scene.state().blocks] == ["unknown", "unknown"]


def test_a_near_view_of_a_leaning_block_keeps_its_tilt() -> None:
    """기댄 블록의 홈을 찾으면 자리와 길이 방향만 고치고 기울기는 둔다 (걸음 3의 집기는 그 기울기대로 다가간다)."""
    th = math.radians(20.0)
    T = np.eye(4)
    T[:3, :3] = [
        [1.0, 0.0, 0.0],
        [0.0, math.cos(th), -math.sin(th)],
        [0.0, math.sin(th), math.cos(th)],
    ]
    T[:3, 3] = [0.15, -0.15, 0.02]
    scene = Scene(PARAMS)
    scene.add_view(Seen(t_ms=1000, blocks=[Block(pose=Pose.from_matrix(T))]))
    scene.add_near(0, found=True, t_ms=1500, block_xy_mm=(151.0, -150.5), yaw_deg=2.0)
    (b,) = scene.state().blocks
    R = b.pose.to_matrix()
    assert b.shape == "leaning" and b.shape_from == "near"
    assert math.degrees(math.acos(R[2, 2])) == pytest.approx(20.0, abs=1e-6)
    assert b.pose.xyz_mm[:2] == pytest.approx([151.0, -150.5])


def test_a_touched_block_forgets_the_shape_the_near_view_gave() -> None:
    """가까운 보기로 뒤집힘이라 둔 블록도 사람이 만진 뒤에는 다음 보기의 자세로 꼴을 본다 (사람이 눕혔을 수 있다)."""
    scene = Scene(PARAMS)
    scene.add_view(Seen(t_ms=1000, blocks=[Block(pose=Pose.from_matrix(np.eye(4)))]))
    scene.add_near(0, found=False, t_ms=1500, why="groove_edges", face_vis=1.0)
    assert scene.state().blocks[0].shape == "flipped"
    scene.touch([0])
    (b,) = scene.state().blocks
    assert b.shape == "up" and b.shape_from == "pose"
