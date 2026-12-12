from pathlib import Path

import numpy as np
from modules.perception.tests.scene import Drawn, K, block, draw, look_at

from horilab_vision.boxes import BoxFit
from horilab_vision.models import Piece
from jenga_perception.far import (
    RMS_SCALE,
    SIZE_SCALE,
    Region,
    Segment,
    block_shaped,
    outline_crop,
    see_far,
    vote,
)
from jenga_perception.hold import Hold, middle
from jenga_tower import load_params

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
REGION = Region(np.array([-0.1, -0.1, 0.006]), np.array([0.1, 0.1, 0.2]))


def _tower() -> list[np.ndarray]:
    """두 층: 1층은 블록이 x 쪽으로 셋 나란하고, 2층은 그와 직각으로 셋."""
    first = [block((0.0, y, 0.009), 0.0) for y in (-0.025, 0.0, 0.025)]
    second = [block((x, 0.0, 0.027), 90.0) for x in (-0.025, 0.0, 0.025)]
    return first + second


def _fake_segmenter(drawn: Drawn, crop: tuple[int, int, int, int]) -> Segment:
    """그린 면 번호를 조각으로 내는 가짜 모델 (모델 대신 정답)."""
    x0, y0, x1, y1 = crop
    ids = drawn.ids[y0:y1, x0:x1]

    def segment(image: np.ndarray) -> list[Piece]:
        assert image.shape[:2] == ids.shape
        pieces = []
        for number, (_, axis, _) in enumerate(drawn.faces, start=1):
            mask = ids == number
            if mask.sum() >= 150:
                pieces.append(Piece(cls=axis, score=0.9, mask=mask))
        return pieces

    return segment


def test_tower_blocks_come_back_from_depth_and_pieces() -> None:
    blocks = _tower()
    # 1층 블록의 +x 끝면 쪽, 조금 위에서 본다 (먼 보기의 둘레 자세처럼)
    T_cam = look_at(np.array([0.20, -0.08, 0.12]), np.array([0.0, 0.0, 0.015]))
    drawn = draw(blocks, T_cam, P.marks)
    hold = Hold(
        images=(drawn.image,) * 3,
        depths=(drawn.depth,) * 3,
        K=K,
        T_cam=T_cam,
        t_ms=1,
        frames=("a", "b", "c"),
    )
    crop = outline_crop(drawn.depth, K, T_cam, REGION, P.look.crop_margin_px)
    assert crop is not None
    far = see_far(hold, _fake_segmenter(drawn, crop), P, REGION, model="fake@0")
    seen = far.seen
    assert seen.table_z_mm is not None and abs(seen.table_z_mm) < 0.5
    assert seen.model == "fake@0" and seen.frames == ["a", "b", "c"]
    # 보이는 블록마다 하나씩, 1 mm 안으로
    truth = [T[:3, 3] for T in blocks]
    matched = []
    for b in seen.blocks:
        T = b.pose.to_matrix()
        i = int(np.argmin([np.linalg.norm(c - T[:3, 3]) for c in truth]))
        assert np.linalg.norm(truth[i] - T[:3, 3]) < 0.001
        assert T[2, 2] > 0.99  # 눕힌 블록은 z가 위
        matched.append(i)
    assert len(set(matched)) == len(matched) >= 4
    # 끝면이 보인 블록은 줄로도 읽는다: 비스듬해 못 읽은 것은 있어도, 다르게 읽은 것은 없다
    ends = [a for a, b in zip(far.agreement, seen.blocks, strict=True) if "end" in b.faces]
    assert ends.count("agree") >= 4 and "differ" not in ends
    assert "readings_differ" not in seen.warnings
    # 잘 보였나: 모델이 본 블록 면의 깊이가 다 읽혔고, 거리는 카메라에서 탑까지다
    q = seen.quality
    assert q is not None and q.pixels > 1000 and q.depth_read > 0.99 and q.depth_match is None
    assert q.distance_mm is not None and 150 < q.distance_mm < 260


def test_a_box_that_does_not_fit_the_block_shape_is_not_a_block() -> None:
    """2026-12-12 실물 판 1: 하얀 위팔을 블록 면으로 본 상자는 믿음 1e-13이었다. 그 판의 진짜 블록은 가장 낮은 믿음이
    0.057이라 크기 차 6.8 mm, rms 1.7 mm 아래다."""

    def fit(size_error: float, rms: float) -> BoxFit:
        return BoxFit(
            T=np.eye(4), measured=(True, True, True), faces=(), rms=rms, size_error=size_error
        )

    assert block_shaped(fit(0.0068, 0.0017)), "그 판에서 가장 덜 믿은 진짜 블록의 한계"
    assert not block_shaped(fit(4 * SIZE_SCALE, 0.0005)), "크기가 블록과 16 mm 다르다"
    assert not block_shaped(fit(0.002, 4 * RMS_SCALE)), "면이 평평하지 않다 (원통)"


def test_pieces_must_show_in_more_than_half_the_frames() -> None:
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    steady = Piece(cls=0, score=0.9, mask=mask)
    flicker = Piece(cls=1, score=0.8, mask=np.roll(mask, 1, axis=1))
    voted = vote([[steady, flicker], [steady], [steady]])
    assert [(v.cls, round(v.seen, 2)) for v in voted] == [(0, 1.0)]
    assert middle(list(range(7)), 3) == [2, 3, 4]
