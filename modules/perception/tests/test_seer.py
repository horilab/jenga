"""보기 하나의 셈 (seer.Seer): 물음(`Look`)과 버티기에서 답(`Seen`)이 나오는지 그린 장으로 본다. 셈 자체(가까운 보기,
놓은 블록 재기)는 test_near가 보고, 여기는 물음의 과녁 자세가 셈의 과녁·윗면 높이로 들어가고 답의 칸으로 나오는지 본다."""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from modules.perception.tests.test_near import ACROSS, CENTER, YAW, K, camera_pose, render
from pydantic import ValidationError

from horilab_msgs import Pose
from horilab_vision.models import Piece
from jenga_msgs import Look
from jenga_perception.far import CLASSES
from jenga_perception.hold import Hold
from jenga_perception.near import TOP
from jenga_perception.seer import Seer, SeerError, yaw_of
from jenga_tower import load_params

P = load_params(Path(__file__).resolve().parents[3] / "params" / "jenga.toml")


def block_pose(xy: np.ndarray, yaw: float, z: float = TOP / 2) -> Pose:
    T = np.eye(4)
    T[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    T[:3, 3] = [xy[0], xy[1], z]
    return Pose.from_matrix(T)


def hold_of(image: np.ndarray, depth: np.ndarray, T: np.ndarray) -> Hold:
    """그린 장 하나의 버티기 (왼쪽 눈 영상은 BGR)."""
    return Hold(
        images=(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),),
        depths=(depth,),
        K=K,
        T_cam=T,
        t_ms=1234,
        frames=("7",),
    )


def test_near_takes_the_target_from_the_look_and_answers_in_mm() -> None:
    T = camera_pose()
    image, depth, masks = render(T, [CENTER], YAW)
    calls: list[tuple[int, ...]] = []

    def predict(bgr: np.ndarray) -> list[Piece]:
        calls.append(bgr.shape)
        return [Piece(CLASSES.index("top"), 0.9, m) for m in masks]

    seer = Seer(P, predict=predict, model="rfdetr-seg-medium@0123456789ab")
    rough = CENTER + np.array([0.006, -0.004])
    look = Look(view="가까운 보기", what="near", target=block_pose(rough, YAW + math.radians(3)))
    seen = seer.see(look, hold_of(image, depth, T))
    assert seen.near is not None and seen.near.found, seen.near
    assert seen.near.first == "seg" and calls == [(720, 1280, 3)], "모델은 장 하나에 한 번"
    assert seen.near.groove_mm == pytest.approx(list(CENTER * 1000), abs=0.2)
    assert seen.near.yaw_deg is not None
    assert abs((seen.near.yaw_deg - math.degrees(YAW) + 90) % 180 - 90) < 0.5
    assert seen.t_ms == 1234 and seen.frames == ["7"] and seen.camera is not None
    assert seen.model == "rfdetr-seg-medium@0123456789ab" and not seen.blocks


def test_near_without_a_model_starts_from_the_depth_box() -> None:
    T = camera_pose()
    image, depth, _ = render(T, [CENTER], YAW)
    look = Look(view="가까운 보기", what="near", target=block_pose(CENTER, YAW))
    seen = Seer(P).see(look, hold_of(image, depth, T))
    assert seen.near is not None and seen.near.found and seen.near.first == "depth"


def test_the_target_height_sets_the_top_face() -> None:
    """윗면 높이는 과녁 가운데 z + 두께의 반이다: 10 mm 높게 주면 다른 평면에 펴서 찾지 못한다."""
    T = camera_pose()
    image, depth, _ = render(T, [CENTER], YAW)
    look = Look(view="가까운 보기", what="near", target=block_pose(CENTER, YAW, TOP / 2 + 0.010))
    seen = Seer(P).see(look, hold_of(image, depth, T))
    assert seen.near is not None and not seen.near.found


def test_placed_is_measured_against_the_neighbours_of_the_look() -> None:
    along = np.array([math.cos(YAW), math.sin(YAW)])
    aim_n = CENTER - 0.013 * ACROSS
    aim_p = CENTER + 0.013 * ACROSS
    T = camera_pose()
    image, depth, _ = render(T, [aim_n, aim_p + 0.0006 * along - 0.0008 * ACROSS], YAW)
    look = Look(
        view="놓은 뒤 위 보기",
        what="placed",
        target=block_pose(aim_p, YAW),
        neighbours=[block_pose(aim_n, YAW)],
    )
    seen = Seer(P).see(look, hold_of(image, depth, T))
    placed = seen.placed
    assert placed is not None and placed.found and placed.neighbours == 1
    assert placed.in_photo_mm == pytest.approx([0.6, -0.8], abs=0.25)


def test_a_far_view_needs_the_model() -> None:
    T = camera_pose()
    image, depth, _ = render(T, [CENTER], YAW)
    with pytest.raises(SeerError):
        Seer(P).see(Look(view="jenga/집는 자리 보기", what="pick_area"), hold_of(image, depth, T))


def test_near_and_placed_need_a_target() -> None:
    with pytest.raises(ValidationError, match="target"):
        Look(view="가까운 보기", what="near")
    with pytest.raises(ValidationError, match="target"):
        Look(view="놓은 뒤 위 보기", what="placed")


def test_yaw_is_the_block_length_direction() -> None:
    assert yaw_of(block_pose(CENTER, YAW).to_matrix()) == pytest.approx(YAW)
