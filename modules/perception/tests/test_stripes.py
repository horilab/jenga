from pathlib import Path

import numpy as np
from modules.perception.tests.scene import SIZE, K, block, draw, look_at

from jenga_perception.stripes import read_end
from jenga_tower import load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")


def test_lines_give_the_end_face_offset_from_a_rough_guess() -> None:
    T = block((0.0, 0.0, 0.009), 0.0)
    # 끝면(+x) 앞 18 cm에서 조금 위에서 본다 (먼 보기와 비슷한 화소: 1 mm에 3.5화소쯤)
    T_cam = look_at(np.array([0.22, 0.02, 0.05]), np.array([0.0375, 0.0, 0.009]))
    drawn = draw([T], T_cam, P.marks)
    inv = np.linalg.inv(T_cam)
    face_center = np.array([SIZE[0] / 2, 0.0, 0.009])
    eu, ev = inv[:3, :3] @ T[:3, 1], inv[:3, :3] @ T[:3, 2]
    # 다른 읽기가 옆으로 1.5 mm, 아래로 0.8 mm 틀린 가운데를 줬다
    guess = face_center - 0.0015 * T[:3, 1] + 0.0008 * T[:3, 2]
    c0 = inv[:3, :3] @ guess + inv[:3, 3]
    read = read_end(drawn.image[:, :, 0], K, c0, eu, ev, P.marks)
    assert read is not None
    assert abs(read.lateral - 0.0015) < 0.0003
    assert abs(read.height + 0.0008) < 0.0003
    assert abs(read.length - P.marks.length) < 0.0005
    assert read.score > 0.5


def test_no_lines_no_reading() -> None:
    T = block((0.0, 0.0, 0.009), 0.0)
    T_cam = look_at(np.array([0.22, 0.02, 0.05]), np.array([0.0375, 0.0, 0.009]))
    drawn = draw([T], T_cam, marks=None)  # 칠하지 않은 끝면
    inv = np.linalg.inv(T_cam)
    c0 = inv[:3, :3] @ np.array([SIZE[0] / 2, 0.0, 0.009]) + inv[:3, 3]
    read = read_end(
        drawn.image[:, :, 0], K, c0, inv[:3, :3] @ T[:3, 1], inv[:3, :3] @ T[:3, 2], P.marks
    )
    assert read is None
