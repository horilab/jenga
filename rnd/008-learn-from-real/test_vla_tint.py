"""깊이 그림의 시험 (`vla_data.tinted`, `vla_data.face_of`, `vla_twin.seen_view`, `vla_data.keep_only`, `vla_data.Said`).

밀 때 손목 카메라는 미는 쪽을 거의 따라 본다: 블록과 끌려가는 이웃은 카메라에서 멀어지는 쪽으로 움직이고, 그 양은 컬러 그림이
아니라 D405의 깊이에 있다. SmolVLA가 그것을 그림에서 읽으려면 깊이가 그림에 있어야 한다. 그림은 실물 장과 트윈에서 같은 코드로
만든다: 밀기의 첫 장과 견줘 뒤로 물러난 곳은 빨갛게, 앞으로 나온 곳은 파랗게, 밝기는 눈의 그림 그대로다."""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vla_data as vd  # noqa: E402
import vla_twin as vt  # noqa: E402

LENS = {"fx": 643.0, "fy": 643.0, "cx": 635.8, "cy": 358.8}
SHAPE = (720, 1280)
AT_MM = 200.0
TILT = np.radians(17.0)
NORMAL = np.array([np.sin(TILT), 0.0, np.cos(TILT)])
RIGHT = np.array([np.cos(TILT), 0.0, -np.sin(TILT)])
DOWN = np.array([0.0, 1.0, 0.0])
ORIGIN = np.array([0.0, 0.0, AT_MM])
TOOL = ((300, 560), (330, 520), 45.0)
"""밀대의 판: 화소의 줄 구간과 칸 구간, 처음에 면보다 앞에 있는 양 [mm]"""
PLAIN = np.full((*SHAPE, 3), 150, np.uint8)
"""무늬가 없는 눈의 그림: D405는 이런 면의 깊이를 못 읽거나 틀리게 읽는다"""
EYE = PLAIN.copy()
EYE[:, ::6] = 130
"""세로 줄이 여섯 화소마다 있는 눈의 그림 (가로 밝기 기울기가 실물 블록 끝면의 것쯤이다): 어디서나 깊이를 믿을 수 있다"""
Height = Callable[[np.ndarray, np.ndarray], np.ndarray]


def seen(
    height: Height | None = None,
    closer_mm: float = 0.0,
    tool: tuple[tuple[int, int], tuple[int, int], float] | None = TOOL,
    wide_mm: float | None = None,
) -> np.ndarray:
    """탑의 옆면을 손목 카메라에서 본 깊이 [mm, 못 읽은 화소는 0]. 면은 처음에 카메라 앞 AT_MM에 TILT만큼 비스듬히 서 있고, 카메라는
    그 법선 쪽으로 closer_mm 다가가 있다. height(a, b)는 면 위 자리(카메라가 처음 보던 곳에서 오른쪽 a, 아래 b [mm])마다 면에서
    뒤로 물러난 양 [mm]이다. tool은 카메라에 붙어 같이 가는 밀대의 판이고, wide_mm을 주면 면의 너비가 그만큼뿐이다 (그 밖은 못
    읽는 먼 배경)."""
    us, vs = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[0]))
    ray = np.stack(
        [(us - LENS["cx"]) / LENS["fx"], (vs - LENS["cy"]) / LENS["fy"], np.ones(SHAPE)], axis=-1
    )
    along = ray @ NORMAL
    z = (AT_MM * NORMAL[2] - closer_mm) / along
    p = closer_mm * NORMAL + ray * z[..., None] - ORIGIN
    a, b = p @ RIGHT, p @ DOWN
    depth = z if height is None else z + height(a, b) / along
    if wide_mm is not None:
        depth = np.where(np.abs(a) < wide_mm / 2, depth, 0.0)
    if tool is not None:
        (r0, r1), (c0, c1), ahead = tool
        depth[r0:r1, c0:c1] = (AT_MM * NORMAL[2] / along)[r0:r1, c0:c1] - ahead
    return depth.astype(np.float32)


def uneven(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """블록마다(25 x 15 mm) ±1.5 mm 들쭉날쭉한 면: 실물 탑은 처음부터 이렇다."""
    table = np.random.default_rng(3).uniform(-1.5, 1.5, (64, 64))
    return table[np.floor(b / 15.0).astype(int) % 64, np.floor(a / 25.0).astype(int) % 64]


def pushed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """밀던 가운데 블록은 20 mm 들어가고, 바로 위층은 6 mm, 옆 블록은 3 mm 끌려간 면."""
    out = uneven(a, b)
    out = out + np.where((b >= 0) & (b < 15) & (a >= 0) & (a < 25), 20.0, 0.0)
    out = out + np.where((b >= -15) & (b < 0), 6.0, 0.0)
    return out + np.where((b >= 0) & (b < 15) & (a >= 25) & (a < 50), 3.0, 0.0)


def noisy(depth: np.ndarray, seed: int = 0, mm: float = 0.9) -> np.ndarray:
    """실물 D405처럼 이웃 화소와 같이 오르내리는 잡음을 얹은 깊이 (200 mm 앞 면에서 잰 크기)."""
    rng = np.random.default_rng(seed)
    coarse = rng.standard_normal((depth.shape[0] // 8 + 2, depth.shape[1] // 8 + 2))
    field = np.kron(coarse, np.ones((8, 8)))[: depth.shape[0], : depth.shape[1]]
    return np.where(depth > 0, depth + mm * field, 0).astype(np.float32)


def redness(color: np.ndarray) -> float:
    return float(color[0] - color[2])


def spot(image: np.ndarray, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """원본(1280 × 720)의 조각이 그림에서 차지하는 자리의 평균 색 (R, G, B). 가장자리 화소는 뺀다."""
    a, b = vd.TINT_COLUMNS
    w, h = vd.TINT_SIZE
    y0, y1 = (round(v * h / SHAPE[0]) for v in rows)
    x0, x1 = (round((v - a) * w / (b - a)) for v in cols)
    return image[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3].reshape(-1, 3).mean(axis=0)


def red_at(image: np.ndarray, a: float, b: float, closer_mm: float = 0.0, half: int = 5) -> float:
    """면 위 자리 (a, b)가 그림에서 보이는 곳 둘레의 빨간 정도 (카메라가 closer_mm 다가가 있을 때)."""
    p = ORIGIN + a * RIGHT + b * DOWN - closer_mm * NORMAL
    u = LENS["fx"] * p[0] / p[2] + LENS["cx"]
    v = LENS["fy"] * p[1] / p[2] + LENS["cy"]
    lo, hi = vd.TINT_COLUMNS
    x = round((u - lo) * vd.TINT_SIZE[0] / (hi - lo))
    y = round(v * vd.TINT_SIZE[1] / SHAPE[0])
    assert half <= x < vd.TINT_SIZE[0] - half and half <= y < vd.TINT_SIZE[1] - half
    return redness(
        image[y - half : y + half + 1, x - half : x + half + 1].reshape(-1, 3).mean(axis=0)
    )


def window(a: float, b: float, closer_mm: float, half: int) -> tuple[slice, slice]:
    """면 위 자리 (a, b)가 `moved_since`의 결과(가로 `TINT_COLUMNS` 안)에서 보이는 곳 둘레의 창 (카메라가 closer_mm 다가가 있을 때)."""
    p = ORIGIN + a * RIGHT + b * DOWN - closer_mm * NORMAL
    y = round(LENS["fy"] * p[1] / p[2] + LENS["cy"])
    x = round(LENS["fx"] * p[0] / p[2] + LENS["cx"]) - vd.TINT_COLUMNS[0]
    return slice(y - half, y + half + 1), slice(x - half, x + half + 1)


STILL = ((37.5, 22.5), (12.5, -22.5), (62.5, 37.5), (12.5, 52.5))
"""`pushed`에서 안 움직인 블록의 가운데들"""


def test_what_went_back_since_the_push_began_is_red() -> None:
    start = vd.face_of(EYE, seen(uneven), LENS)
    assert start is not None
    out = vd.tinted(EYE, seen(pushed, closer_mm=20.0), LENS, start)

    assert out.shape == (vd.TINT_SIZE[1], vd.TINT_SIZE[0], 3) and out.dtype == np.uint8
    above, beside = red_at(out, 37.5, -7.5, 20.0), red_at(out, 37.5, 7.5, 20.0)
    assert red_at(out, 12.5, 7.5, 20.0) > 120  # 20 mm 들어간 블록은 다 찬 빨강
    assert above > 50 and red_at(out, 12.5, -7.5, 20.0) > 50  # 6 mm 끌려간 위층
    assert 15 < beside < above - 15  # 3 mm는 그보다 옅다: 색의 짙기가 간 양이다
    for a, b in STILL:
        assert abs(red_at(out, a, b, 20.0)) < 8  # 안 움직인 블록은 칠하지 않는다
    assert abs(redness(spot(out, (320, 540), (350, 500)))) < 2  # 밀대도 칠하지 않는다


def test_how_far_the_face_went_back_is_given_in_millimetres() -> None:
    """색만이 아니라 물러난 양도 낸다 (`moved_since`): 실물 밀기에서 "시작과 견줘 몇 mm 넘게 물러난 면의 몫"을 재는 데 쓴다
    (`tint_check.py`). 끌려간 위층은 6 mm, 옆 블록은 3 mm, 안 움직인 곳은 0이다."""
    start = vd.face_of(EYE, seen(uneven), LENS)
    assert start is not None
    got = vd.moved_since(EYE, seen(pushed, closer_mm=20.0), LENS, start)
    assert got is not None
    moved, usable = got
    lo, hi = vd.TINT_COLUMNS
    assert moved.shape == usable.shape == (SHAPE[0], hi - lo)

    def at(a: float, b: float) -> float:
        p = ORIGIN + a * RIGHT + b * DOWN - 20.0 * NORMAL
        x = round(LENS["fx"] * p[0] / p[2] + LENS["cx"]) - lo
        y = round(LENS["fy"] * p[1] / p[2] + LENS["cy"])
        assert usable[y - 4 : y + 5, x - 4 : x + 5].all()
        return float(moved[y - 4 : y + 5, x - 4 : x + 5].mean())

    assert at(37.5, -7.5) == pytest.approx(6.0, abs=0.4)
    assert at(37.5, 7.5) == pytest.approx(3.0, abs=0.4)
    assert max(abs(at(a, b)) for a, b in STILL) < 0.4
    # 밀대의 화소와 깊이가 없는 화소는 쓸 수 없는 화소다
    (r0, r1), (c0, c1), _ = TOOL
    assert not usable[r0 + 10 : r1 - 10, c0 - lo + 10 : c1 - lo - 10].any()
    assert vd.moved_since(EYE, np.zeros(SHAPE, np.float32), LENS, start) is None


def test_the_tool_coming_close_to_the_face_does_not_become_the_zero() -> None:
    """밀대는 카메라에 붙어 있어 밀수록 면에 다가간다. 면에서 `FACE_NEAR_MM` 안까지 오면 높이만으로는 면과 가를 수 없고, 넓은 밀대가
    "앞쪽에 몰린 자리"로 잡히면 0점이 밀대에 끌려 면 전체가 물러난 것으로 나온다 (12-23 실물 장에서 본 흠). 밀대는 늘 같은
    화소이므로, 시작 때 면보다 한참 앞에 있던 화소는 그 뒤로도 쓰지 않는다.

    좁은 면(너비 30 mm)과, 면과 나란한 넓은 판(시작 때 면보다 95 mm 앞)이다. 카메라가 90 mm 다가가면 판은 면의 5 mm 앞이고, 판의
    화소가 보이는 면의 화소보다 많다. 판 아래의 면은 시작 때 비스듬히 보였으므로 그 칸에는 견줄 높이가 있다."""
    rows, cols, ahead = (120, 600), (400, 552), 95.0
    along = (np.arange(*cols) - LENS["cx"]) / LENS["fx"] * NORMAL[0] + NORMAL[2]
    plate = ((AT_MM * NORMAL[2] - ahead) / along).astype(np.float32)

    def frame(closer_mm: float) -> np.ndarray:
        depth = seen(uneven, closer_mm, tool=None, wide_mm=30.0)
        depth[rows[0] : rows[1], cols[0] : cols[1]] = plate[None, :]
        return depth

    start = vd.face_of(EYE, frame(0.0), LENS)
    assert start is not None
    got = vd.moved_since(EYE, frame(90.0), LENS, start)
    assert got is not None
    moved, usable = got
    lo, _ = vd.TINT_COLUMNS

    assert not usable[rows[0] + 10 : rows[1] - 10, cols[0] - lo + 10 : cols[1] - lo - 10].any()
    face = usable[20:100]  # 판의 위쪽 줄들에 보이는 면
    assert face.sum() > 3000
    assert abs(float(np.median(moved[20:100][face]))) < 0.5


def test_blocks_that_were_uneven_from_the_start_are_not_painted() -> None:
    """블록은 처음부터 1 ~ 2 mm씩 들쭉날쭉하다. 칠하는 것은 시작 뒤로 달라진 것뿐이다: 카메라가 다가가기만 했으면 아무것도 칠하지
    않는다. 한 장 안에서 면에 견주면 들쭉날쭉한 만큼 칠해져, 실물의 끌림(3 ~ 7 mm)과 가를 수 없었다."""
    start = vd.face_of(EYE, seen(uneven), LENS)
    out = vd.tinted(EYE, seen(uneven, closer_mm=22.0), LENS, start)

    spots = [(a, b) for a in (12.5, 37.5, 62.5) for b in (-37.5, -22.5, -7.5, 7.5, 22.5, 37.5)]
    assert max(abs(red_at(out, a, b, 22.0)) for a, b in spots) < 8
    heights = uneven(np.array([a for a, _ in spots]), np.array([b for _, b in spots]))
    assert (
        np.abs(heights).max() > 1.2
    )  # 이 블록들은 실제로 들쭉날쭉하다 (면에 견주면 빨간 정도 16을 넘는다)


def test_a_frame_alone_is_its_own_start() -> None:
    out = vd.tinted(EYE, seen(uneven), LENS)

    assert max(abs(red_at(out, a, b)) for a, b in STILL) < 8


def test_the_colour_is_the_same_whatever_the_seed() -> None:
    """실물 깊이는 면 위에서도 0.9 mm쯤 오르내린다. 그래도 색은 뽑는 난수와 상관없이 같아야 한다: 걸음마다 색이 제멋대로 바뀌면
    그림에서 읽을 수 없다."""
    first, now = noisy(seen(uneven), 0), noisy(seen(pushed, closer_mm=20.0), 1)
    outs = [
        vd.tinted(EYE, now, LENS, vd.face_of(EYE, first, LENS, seed), seed) for seed in range(5)
    ]
    spots = ((37.5, 22.5), (37.5, -7.5), (37.5, 7.5))
    reds = [[red_at(out, a, b, 20.0, half=12) for a, b in spots] for out in outs]

    assert np.ptp(np.array(reds), axis=0).max() < 6
    still, above, beside = np.mean(reds, axis=0)
    assert abs(still) < 16 and above > 50 and 15 < beside < above - 15
    # 안 움직인 블록 넷의 평균은 0이다 (하나하나는 그 자리의 잡음만큼 오르내린다)
    assert abs(np.mean([red_at(outs[-1], a, b, 20.0, half=12) for a, b in STILL])) < 6


def test_what_did_not_move_is_the_zero_even_when_most_of_the_face_was_dragged() -> None:
    """미는 층 위가 통째로 끌려가면 끌려간 면이 안 움직인 면보다 넓게 보인다. 밀면 카메라에서 멀어지므로 0점은 앞에 있는 쪽이다:
    끌려간 쪽이 빨갛고 안 움직인 쪽은 칠하지 않는다."""

    def dragged(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return uneven(a, b) + np.where(b < 22.0, 7.0, 0.0)  # 면의 60 %가 7 mm 끌려갔다

    start = vd.face_of(EYE, noisy(seen(uneven), 0), LENS)
    out = vd.tinted(EYE, noisy(seen(dragged, closer_mm=10.0), 1), LENS, start)

    assert abs(red_at(out, 37.5, 37.5, 10.0, half=12)) < 10
    assert abs(red_at(out, 12.5, 52.5, 10.0, half=12)) < 10
    assert red_at(out, 37.5, -22.5, 10.0, half=12) > 60
    assert red_at(out, 12.5, 7.5, 10.0, half=12) > 60


@pytest.mark.parametrize("far_mm", [14.0, 24.0, 38.0])
def test_a_wide_part_dragged_far_is_red_and_the_rest_is_the_zero(far_mm: float) -> None:
    """미는 층 위가 통째로 블록을 업고 멀리(8 mm 넘게) 가면, 그 장에서 가장 뒤에 몰린 면은 끌려간 쪽이다. 그래도 0점은 안 움직인
    쪽이다: 끌려간 쪽이 다 찬 빨강이고 안 움직인 쪽은 칠하지 않는다. 트윈 12-25의 그림(`t1-vla1`, 위층이 14 ~ 24 mm 업혀 간
    걸음)에서 본 흠: 안 움직인 쪽이 "면보다 8 mm 넘게 앞에 새로 든 것"으로 빠져 0점이 끌려간 쪽에 잡히고, 그림에는 아무것도
    빨갛지 않았다."""

    def dragged(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return uneven(a, b) + np.where(b < 0.0, far_mm, 0.0)  # 면의 위쪽 반이 통째로 갔다

    start = vd.face_of(EYE, noisy(seen(uneven), 0), LENS)
    assert start is not None
    depth = noisy(seen(dragged, closer_mm=far_mm), 1)
    out = vd.tinted(EYE, depth, LENS, start)
    got = vd.moved_since(EYE, depth, LENS, start)
    assert got is not None
    moved, usable = got

    def read(a: float, b: float) -> float:
        """그 자리 둘레에서 쓸 수 있는 화소의 평균. 시험의 잡음(0.9 mm, 8화소 덩이)이 두 장에서 겹쳐 자리마다 1.3 mm쯤 오르내리고,
        덩이 사이가 가파른 곳은 시작 때 적지 못한 칸이다. 덩이 사이가 3 mm 넘게 끊기면 한 칸에 높이가 여럿이라 그 둘레 2칸(열두
        화소 네모)도 적지 못한다 (실물의 잡음은 이웃 화소 사이에서 0.1 mm쯤 다르다: 끊기는 것은 이 시험의 잡음뿐이다): 창을 그보다
        넓게 잡는다."""
        here = window(a, b, far_mm, 12)
        assert usable[here].sum() > 120
        return float(moved[here][usable[here]].mean())

    still = [(37.5, 37.5), (12.5, 52.5), (62.5, 22.5), (37.5, 67.5), (62.5, 52.5)]
    gone = [(37.5, -22.5), (12.5, -37.5), (62.5, -52.5), (37.5, -52.5)]
    assert max(abs(red_at(out, a, b, far_mm, half=12)) for a, b in still) < 16
    assert min(red_at(out, a, b, far_mm, half=12) for a, b in gone) > 100
    assert abs(np.mean([read(a, b) for a, b in still])) < 1.0
    assert np.mean([read(a, b) for a, b in gone]) == pytest.approx(far_mm, abs=1.0)


def test_the_tower_face_is_the_plane_even_when_the_tool_plate_looks_bigger() -> None:
    """밀대의 판은 탑 면과 나란하고 카메라에 가까워 면보다 넓게 보일 수 있다. 그래도 견주는 면은 뒤에 있는 탑의 옆면이다."""
    plate = ((60, 660), (300, 640), 45.0)
    first = seen(uneven, tool=plate, wide_mm=80.0)
    assert (first[:, 300:640] > 0).sum() > 1.5 * (
        first[:, 640:] > 0
    ).sum()  # 판이 면보다 넓게 보인다
    start = vd.face_of(EYE, first, LENS)
    out = vd.tinted(EYE, seen(pushed, closer_mm=20.0, tool=plate, wide_mm=80.0), LENS, start)

    assert red_at(out, 12.5, 7.5, 20.0) > 120
    assert red_at(out, 12.5, -7.5, 20.0) > 50 and red_at(out, 31.0, -7.5, 20.0) > 50
    for a, b in ((12.5, 22.5), (31.0, 37.5), (12.5, -22.5)):
        assert abs(red_at(out, a, b, 20.0)) < 8
    assert abs(redness(spot(out, (100, 620), (320, 620)))) < 2


def test_only_what_was_the_face_at_the_start_is_painted() -> None:
    """견줄 것이 없는 곳은 깊어도 칠하지 않는다. 밀대는 카메라에 붙어 있어, 다가가면 처음에 가렸던 면의 한쪽이 드러난다 (여기서는 면
    위 −116 ~ −98 mm): 시작 때 못 본 자리다. 처음부터 면보다 깊던 곳(빠진 블록의 구멍)도 탑의 옆면이 아니다: 실물에서는 그런
    곳의 깊이가 장마다 생겼다 없어졌다 한다."""

    def gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return uneven(a, b) + np.where((a >= 50) & (a < 75) & (b >= 0) & (b < 15), 40.0, 0.0)

    def later(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        deeper = np.where(
            (a >= 50) & (a < 75) & (b >= 0) & (b < 15), 9.0, 0.0
        )  # 구멍의 깊이가 다르게 읽혔다
        # 밀대가 가렸던 자리는 4 mm 물러나 있다 (더 깊으면 이 시험의 면은 비스듬한 눈길을 따라 가린 자리 밖으로 나간다)
        return (
            pushed(a, b)
            + gap(a, b)
            - uneven(a, b)
            + deeper
            + np.where((a > -116) & (a < -98) & (b > 5) & (b < 35), 4.0, 0.0)
        )

    start = vd.face_of(EYE, seen(gap), LENS)
    out = vd.tinted(EYE, seen(later, closer_mm=20.0), LENS, start)

    assert abs(red_at(out, -107.0, 20.0, 20.0)) < 2  # 시작 때 밀대가 가렸던 자리
    assert (
        abs(red_at(out, 62.5, 7.5, 20.0)) < 2
    )  # 처음부터 있던 구멍 (카메라가 거의 똑바로 들여다보는 자리)
    assert (
        red_at(out, 37.5, -7.5, 20.0) > 50 and abs(red_at(out, 37.5, 22.5, 20.0)) < 8
    )  # 면은 그대로 읽힌다


def test_the_side_of_the_tower_is_not_painted() -> None:
    """탑의 모서리 너머로 보이는 옆면은 가파르다: 면 위 한 자리에 높이가 여럿이라 시작과 견줄 수 없다. 칠하지 않는다."""

    def with_side(depth: np.ndarray) -> np.ndarray:
        out = depth.copy()
        out[:, 800:] += (
            np.arange(SHAPE[1] - 800, dtype=np.float32)[None, :] * 0.9
        )  # 화소마다 0.9 mm씩 멀어지는 면
        return out

    start = vd.face_of(EYE, with_side(seen(uneven)), LENS)
    out = vd.tinted(EYE, with_side(seen(uneven, closer_mm=20.0)), LENS, start)

    assert abs(redness(spot(out, (100, 600), (820, 900)))) < 8
    assert max(abs(red_at(out, a, b, 20.0)) for a, b in STILL[:2]) < 8


END_MM = 40.0
"""탑 면의 오른쪽 끝 (면 위 자리 [mm]). 이 시험들의 카메라는 면 위 자리로 58.5 mm 앞에 있다 (AT_MM x sin TILT): 끝보다 18.5 mm
바깥이라 그 너머로 탑의 옆면이 비스듬히 보인다 (12-23 실물 여섯 밀기의 카메라는 끝보다 0.8 ~ 23 mm 바깥에 있었다)"""


def seen_past_the_end(height: Height, closer_mm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """`seen`과 같은데 면이 END_MM에서 끝나고 그 너머로 탑의 옆면(면에 수직, 깊이 75 mm)이 보이는 깊이와, 옆면이 보이는 화소.
    옆면의 깊이는 여섯 화소에 두 화소만 읽힌다 (실물 D405는 비스듬한 면을 드문드문 읽는다): 읽힌 화소의 좌우 넷째 이웃이 비어
    있어 가파른지 견줄 수 없다. 밀대는 없다."""
    us, vs = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[0]))
    ray = np.stack(
        [(us - LENS["cx"]) / LENS["fx"], (vs - LENS["cy"]) / LENS["fy"], np.ones(SHAPE)], axis=-1
    )
    along, across = ray @ NORMAL, ray @ RIGHT
    z = (AT_MM * NORMAL[2] - closer_mm) / along
    p = closer_mm * NORMAL + ray * z[..., None] - ORIGIN
    a, b = p @ RIGHT, p @ DOWN
    eye_at = float((closer_mm * NORMAL - ORIGIN) @ RIGHT)
    to_side = np.where(across < 0, (END_MM - eye_at) / np.minimum(across, -1e-9), np.inf)
    deep = closer_mm - AT_MM * NORMAL[2] + along * to_side
    side = (a > END_MM) & (deep > 0) & (deep < 75.0)
    depth = np.where(a <= END_MM, z + height(a, b) / along, 0.0)
    depth = np.where(side & (us % 6 < 2), to_side, depth)
    return depth.astype(np.float32), side[:, vd.TINT_COLUMNS[0] : vd.TINT_COLUMNS[1]]


def test_the_side_of_the_tower_read_only_in_patches_is_not_painted() -> None:
    """손목 카메라는 밀대 옆에 붙어 있어 탑 면의 끝보다 바깥에서 본다. 그 너머로 보이는 탑의 옆면은 면 위 한 자리(끝)에 깊이가
    0 ~ 75 mm로 여럿이다. 깊이가 촘촘히 읽히면 가파른 곳으로 빠지지만(위 시험), 실물에서는 드문드문 읽혀 이웃 화소와 견줄 수 없고
    시작 때 적힌 높이와 견줘 수십 mm 물러난 것으로 칠해졌다 (12-23 실물 여섯 밀기의 안 움직인 곳에서 10 mm 넘게 틀리게 읽힌
    화소 0.55 ~ 0.81 %, 그 가운데 값 40 mm. `log.md`). 한 칸에 높이가 여럿인 곳은 칠하지 않는다. 면은 끝 가까이까지 그대로 읽힌다."""
    first, _ = seen_past_the_end(uneven)
    start = vd.face_of(EYE, first, LENS)
    assert start is not None
    depth, side = seen_past_the_end(pushed, closer_mm=20.0)
    got = vd.moved_since(EYE, depth, LENS, start)
    assert got is not None
    moved, usable = got

    wrong = usable & (np.abs(moved) > vd.FACE_STEEP_MM)
    assert side.sum() > 5000
    assert wrong[side].mean() < 0.01
    for a in (12.5, 36.0):  # 끝에서 4 mm 안쪽까지
        assert usable[window(a, 22.5, 20.0, 2)].all()  # 안 움직인 블록
        assert abs(float(moved[window(a, 22.5, 20.0, 2)].mean())) < 0.4
        assert usable[window(a, -7.5, 20.0, 2)].all()  # 6 mm 끌려간 위층
        assert float(moved[window(a, -7.5, 20.0, 2)].mean()) == pytest.approx(6.0, abs=0.4)


def on_face(closer_mm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """화소마다 보이는 면 위 자리 (오른쪽 a, 아래 b [mm]). 면을 평평하다고 친 것이다 (`seen`과 같은 셈)."""
    us, vs = np.meshgrid(np.arange(SHAPE[1]), np.arange(SHAPE[0]))
    ray = np.stack(
        [(us - LENS["cx"]) / LENS["fx"], (vs - LENS["cy"]) / LENS["fy"], np.ones(SHAPE)], axis=-1
    )
    z = (AT_MM * NORMAL[2] - closer_mm) / (ray @ NORMAL)
    p = closer_mm * NORMAL + ray * z[..., None] - ORIGIN
    return p @ RIGHT, p @ DOWN


def long_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """긴 옆면만 보이는 층인가: 15 mm 층을 하나 걸러 하나씩 (실물 탑은 층마다 엇갈려 쌓여, 미는 쪽에서 끝면과 긴 옆면이 번갈아 보인다)."""
    return np.floor(b / 15.0).astype(int) % 2 == 1


def eye_of(
    plain: Callable[[np.ndarray, np.ndarray], np.ndarray], closer_mm: float = 0.0
) -> np.ndarray:
    """면 위에 2 mm마다 세로 줄이 있고, plain(a, b)가 참인 곳만 무늬가 없는 눈의 그림 (카메라가 closer_mm 다가가 있을 때)."""
    a, b = on_face(closer_mm)
    line = (np.floor(a).astype(int) % 2 == 0) & ~plain(a, b)
    return np.repeat(np.where(line, 130, 150).astype(np.uint8)[..., None], 3, axis=2)


def test_depth_is_trusted_only_where_the_eye_sees_marks_side_by_side() -> None:
    """D405는 빛을 쏘지 않고 두 눈의 그림을 가로로 맞대어 깊이를 낸다: 가로로 무늬가 없는 면은 맞댈 것이 없어 못 읽거나 틀리게 읽는다.
    실물 12-23 밀기의 닿기 전 걸음 17장(아무것도 안 움직였다)에서, 눈의 그림의 가로 밝기 기울기가 1 단계/화소 아래인 곳은 43 %가
    못 읽혔고 읽힌 화소의 35 ~ 47 %가 첫 장과 3 mm 넘게 달랐다. 2를 넘는 곳은 3 %가 못 읽혔고 3 ~ 4 %가 3 mm 넘게 달랐다
    (`log.md`). 가로 줄 무늬(가로로는 밝기가 그대로다)와 카메라의 잡음은 무늬가 아니다."""
    eye = PLAIN.copy()
    eye[:240, ::6] = 130  # 세로 줄: 가로로 밝기가 바뀐다
    eye[240:480:6] = 130  # 가로 줄
    noise = np.random.default_rng(0).normal(0.0, 2.0, (240, SHAPE[1], 1))
    eye[480:] = np.clip(150 + noise, 0, 255).astype(np.uint8)  # 무늬 없는 면에 카메라의 잡음만

    ok = vd.sure(eye)

    assert ok.shape == SHAPE and ok.dtype == np.bool_
    assert ok[20:220, 20:-20].all()
    assert not ok[260:460, 20:-20].any()
    assert not ok[500:700, 20:-20].any()
    assert not vd.sure(PLAIN).any()


@pytest.mark.parametrize("wrong_mm", [-5.0, 8.0])
def test_a_face_without_marks_is_not_painted_however_its_depth_reads(wrong_mm: float) -> None:
    """긴 옆면만 보이는 층은 무늬가 없다. 실물에서 그런 층의 깊이는 아무것도 안 움직였는데도 장마다 다르게 읽혔다 (12-23의 닿기 전
    17장: 층의 가운데 값이 첫 장과 1.7 ~ 2.3 mm, 가장 크게 9.7 mm 달랐고, 끝면이 보이는 층은 0.1 mm였다). 그런 면은 칠하지 않고
    0점을 찾는 데도 쓰지 않는다: 가까이 읽힌 민무늬 면이 0점이 되면 안 움직인 면 전체가 물러난 것으로 칠해진다. 끝면이 보이는
    층이 끌려간 것은 그대로 읽힌다."""

    def read(wrong: float, dragged_mm: float = 0.0) -> Height:
        def height(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            out = uneven(a, b) + np.where(long_side(a, b), wrong, 0.0)
            # 끝면이 보이는 층 하나가 끌려갔다
            return out + np.where((b >= -30) & (b < -15), dragged_mm, 0.0)

        return height

    start = vd.face_of(eye_of(long_side), seen(read(2.0)), LENS)
    assert start is not None
    eye, depth = eye_of(long_side, 20.0), seen(read(wrong_mm, 6.0), closer_mm=20.0)
    out = vd.tinted(eye, depth, LENS, start)
    got = vd.moved_since(eye, depth, LENS, start)
    assert got is not None
    moved, usable = got

    for a, b in ((12.5, 22.5), (37.5, -7.5), (62.5, 52.5)):  # 긴 옆면만 보이는 층
        assert abs(red_at(out, a, b, 20.0)) < 8
        assert not usable[window(a, b, 20.0, 4)].any()
    for a, b in ((12.5, 7.5), (37.5, 37.5), (62.5, -52.5)):  # 끝면이 보이는, 안 움직인 층
        assert abs(red_at(out, a, b, 20.0)) < 8
        assert usable[window(a, b, 20.0, 4)].all()
        assert abs(float(moved[window(a, b, 20.0, 4)].mean())) < 0.4
    assert red_at(out, 37.5, -22.5, 20.0) > 50  # 끝면이 보이는, 6 mm 끌려간 층
    assert float(moved[window(37.5, -22.5, 20.0, 4)].mean()) == pytest.approx(6.0, abs=0.4)


def test_with_no_marks_anywhere_the_picture_is_left_untinted() -> None:
    """눈의 그림에 무늬가 하나도 없으면 믿을 깊이가 없다: 면을 못 찾은 것으로 치고 칠하지 않는다."""
    assert vd.face_of(PLAIN, seen(uneven), LENS) is None
    start = vd.face_of(EYE, seen(uneven), LENS)
    assert start is not None
    assert vd.moved_since(PLAIN, seen(pushed, closer_mm=20.0), LENS, start) is None
    out = vd.tinted(PLAIN, seen(pushed, closer_mm=20.0), LENS, start)
    assert (out[..., 0] == out[..., 2]).all()


def test_the_tool_is_left_out_even_where_it_has_no_marks() -> None:
    """밀대는 흰 면이 많아 무늬가 없다. 그래도 시작 때 면보다 한참 앞에 읽힌 화소는 밀대로 적어 둔다 (밀대의 깊이는 틀려도 면보다
    한참 앞이다): 밀다가 그 화소에 무늬가 생겨도(그림자, 블록의 모서리) 면으로 치지 않는다."""
    plain_tool = EYE.copy()
    (r0, r1), (c0, c1), _ = TOOL
    plain_tool[r0:r1, c0:c1] = 150
    start = vd.face_of(plain_tool, seen(uneven), LENS)
    assert start is not None
    lo, _ = vd.TINT_COLUMNS

    assert start.tool[r0 + 10 : r1 - 10, c0 - lo + 10 : c1 - lo - 10].all()
    # 밀대가 면 5 mm 앞까지 왔고 그 화소에 무늬가 보인다: 그래도 쓰지 않는다
    near = seen(uneven, closer_mm=40.0)
    got = vd.moved_since(EYE, near, LENS, start)
    assert got is not None
    assert not got[1][r0 + 10 : r1 - 10, c0 - lo + 10 : c1 - lo - 10].any()


def test_the_brightness_is_that_of_the_eye() -> None:
    eye = np.full((*SHAPE, 3), 60, np.uint8)
    eye[:, 640:] = 200
    eye[:, ::6] -= 20
    out = vd.tinted(eye, seen(uneven, tool=None), LENS)

    dark, bright = spot(out, (100, 600), (400, 600)), spot(out, (100, 600), (700, 880))
    assert bright.mean() - dark.mean() > 60
    assert abs(redness(dark)) < 8 and abs(redness(bright)) < 8


def test_with_too_little_depth_the_picture_is_left_untinted() -> None:
    out = vd.tinted(EYE, np.zeros(SHAPE, np.float32), LENS)

    assert (out[..., 0] == out[..., 2]).all()
    assert vd.face_of(EYE, np.zeros(SHAPE, np.float32), LENS) is None


def test_the_heap_in_front_or_at_the_back_can_be_picked() -> None:
    """값이 몰린 자리 (`crowded`): 가장 많이 몰린 곳, 앞의 것, 뒤의 것. 너무 작은 덩이(가장 큰 덩이의 0.3배 아래)는 치지 않는다."""
    rng = np.random.default_rng(0)
    v = np.concatenate(
        [rng.normal(0.0, 0.8, 6000), rng.normal(-7.0, 0.8, 3000), rng.normal(9.0, 0.8, 300)]
    )

    most, front, back = (
        vd.crowded(v, 2.0, (-30.0, 30.0), pick) for pick in ("most", "front", "back")
    )
    assert most is not None and front is not None and back is not None
    assert abs(most) < 0.2 and abs(front + 7.0) < 0.2 and abs(back) < 0.2
    assert vd.crowded(v[:100], 2.0, (-30.0, 30.0)) is None


def tower(layers: int = 12, rough_m: float = 0.0) -> list[np.ndarray]:
    """층마다 블록 셋을 엇갈려 쌓은 탑의 블록 자세들 (4 × 4, m). 짝수 층의 긴 쪽이 x다. rough_m을 주면 블록마다 그만큼까지 x로
    들쭉날쭉하게 놓는다."""
    _, width, thick = vt.BLOCK
    rng = np.random.default_rng(5)
    out = []
    for k in range(layers):
        for i in (-1, 0, 1):
            T = np.eye(4)
            if k % 2:
                T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
                T[:3, 3] = (i * width, 0.0, (k + 0.5) * thick)
            else:
                T[:3, 3] = (0.0, i * width, (k + 0.5) * thick)
            T[0, 3] += rng.uniform(-rough_m, rough_m)
            out.append(T)
    return out


def camera(
    layer: int, closer_m: float = 0.0, back_m: float = 0.24, side_deg: float = 17.0
) -> np.ndarray:
    """layer 층 높이에서, 그 층의 블록을 미는 쪽(+x)을 side_deg 비스듬히 따라 보는 카메라의 자세 (z가 앞, x가 오른쪽, y가 아래).
    처음에는 탑 가운데를 back_m 떨어져 보고, 밀대와 함께 미는 쪽으로 closer_m 다가가 있다."""
    a = np.radians(side_deg)
    z = np.array([np.cos(a), np.sin(a), 0.0])
    x = np.array([np.sin(a), -np.cos(a), 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = (
        np.array([0.0, 0.0, (layer + 0.5) * vt.BLOCK[2]])
        - back_m * z
        + np.array([closer_m, 0.0, 0.0])
    )
    return T


def test_values_all_at_one_point_still_give_that_point() -> None:
    """값이 한 점에 다 몰려 있으면(가짜 깊이의 반듯한 면) 몰린 정도가 그 둘레에서 평평하다. 앞·뒤의 끝을 골라도 답은 그 값이다:
    못 찾았다고(NaN) 내면 그 장의 면을 못 찾은 것으로 넘어가 그림이 칠해지지 않는다."""
    flat = np.full(2000, 200.0)
    for pick in ("most", "front", "back"):
        assert vd.crowded(flat, 2.5, (0.0, 500.0), pick) == pytest.approx(200.0)
    assert vd.face_of(EYE, np.full(SHAPE, 200.0, np.float32), LENS) is not None


def test_the_twin_picture_shows_the_layers_dragged_along_in_red() -> None:
    """트윈에서 그린 깊이 그림: 미는 블록이 20 mm 들어가고 위의 두 층이 6 mm 끌려가면, 20 mm 다가간 카메라의 그림에서 두 층 위(끝면이
    보이는 층)의 면이 빨갛다. 바로 위층은 긴 옆면만 보인다: 무늬가 없어 실물 D405가 깊이를 못 읽는 면이라 트윈에서도 칠하지
    않는다 (`vla_data.sure`). 블록이 처음부터 1 mm씩 들쭉날쭉한 것은 칠해지지 않는다."""
    layer = 8  # 긴 쪽이 x인 층의 가운데 블록을 +x로 민다
    K = vt.lens_matrix(LENS)
    style = vt.look(np.random.default_rng(0))
    still = tower(rough_m=0.001)
    moved = [T.copy() for T in still]
    moved[3 * layer + 1][0, 3] += 0.020
    for k in (layer + 1, layer + 2):
        for i in range(3):
            moved[3 * k + i][0, 3] += 0.006
    first, near = camera(layer), camera(layer, closer_m=0.020)

    def face(image: np.ndarray, k: int, T_cam: np.ndarray) -> float:
        """k층의 카메라 쪽 면(가운데 블록 자리)의 빨간 정도: 그 면의 가운데 둘레 화소."""
        p = np.array([-vt.BLOCK[0] / 2, 0.0, (k + 0.5) * vt.BLOCK[2], 1.0])
        cam = np.linalg.inv(T_cam) @ p
        u, v = (K @ (cam[:3] / cam[2]))[:2]
        a, b = vd.TINT_COLUMNS
        x = round((u - a) * vd.TINT_SIZE[0] / (b - a))
        y = round(v * vd.TINT_SIZE[1] / SHAPE[0])
        return redness(image[y - 3 : y + 4, x - 4 : x + 5].reshape(-1, 3).mean(axis=0))

    rng = np.random.default_rng(1)
    image, mm = vt.seen_view(still, K, first, style, rng=rng)
    start = vd.face_of(image, mm, LENS)
    assert start is not None
    before = vd.tinted(image, mm, LENS, start)
    image, mm = vt.seen_view(moved, K, near, style, rng=rng)
    after = vd.tinted(image, mm, LENS, start)

    assert before.shape == (vd.TINT_SIZE[1], vd.TINT_SIZE[0], 3)
    for k in (layer + 1, layer + 2, layer - 2, layer + 3):
        assert abs(face(before, k, first)) < 12
    assert face(after, layer + 2, near) > 50  # 끌려간 층 가운데 끝면이 보이는 층만 빨갛다
    assert (
        abs(face(after, layer + 1, near)) < 12
    )  # 같이 끌려갔지만 긴 옆면만 보이는 층: 칠하지 않는다
    assert abs(face(after, layer - 2, near)) < 12 and abs(face(after, layer + 3, near)) < 12


def test_the_twin_depth_has_the_flaws_of_the_real_camera() -> None:
    """그린 깊이는 흠이 없다. 실물처럼 망친 것(`like_d405`)은 모서리 둘레가 비고 잡음이 있어야 한다 (크기는 실물 장에서 잰 것)."""
    depth = np.full(SHAPE, 0.2, np.float32)
    depth[:, 640:900] = 0.23
    depth[:, 900:] = 0.17
    depth[:100] = np.inf
    out = vt.like_d405(depth, np.random.default_rng(0))

    assert (out[:100] == 0).all()  # 아무것도 없는 곳은 못 읽은 것
    assert (
        out[150:600, 638:642] == 0
    ).mean() > 0.99  # 깊이가 끊기는 모서리(두 쪽으로 두 화소씩)는 비어 있다
    # 가까운 물체(900부터)의 왼쪽은 오른쪽 눈에서 가려 못 읽는다: 폭은 두 깊이의 어긋남 차 643 × 0.018 × (1/0.17 − 1/0.23) = 17.8화소
    assert (out[150:600, 885:898] == 0).mean() > 0.9
    assert (out[150:600, 860:878] == 0).mean() < 0.2
    inside = out[150:600, 100:500]
    read = inside[inside > 0]
    assert 0.9 < len(read) / inside.size < 0.99  # 면 안쪽에도 빈 화소가 있다 (실물에서 잰 몫 0.044)
    assert 5e-4 < float(np.std(read)) < 1.2e-3  # 200 mm 앞 면의 잡음 (실물에서 잰 것 0.9 mm쯤)
    # 이웃 화소와는 같이 오르내린다 (실물: 한 화소 차의 표준편차/√2가 0.11 mm)
    both = (inside[:, 1:] > 0) & (inside[:, :-1] > 0)
    step = (inside[:, 1:] - inside[:, :-1])[both]
    assert 5e-5 < float(step.std() / np.sqrt(2)) < 2.5e-4


def test_only_the_kept_cells_of_the_state_are_given() -> None:
    """눈이 깊이에서 읽은 숫자(block, above, beside, base, below)를 가리면 그 칸은 못 읽은 것으로 간다."""
    state = np.arange(2 * len(vd.STATE), dtype=np.float32).reshape(2, -1)
    kept = vd.keep_only(state, ("at_mm", "flex_mm", "layer", "index"))

    names = list(vd.STATE)
    for c, name in enumerate(names):
        if name in ("at_mm", "flex_mm", "layer", "index"):
            assert (kept[:, c] == state[:, c]).all()
        else:
            assert np.isnan(kept[:, c]).all()
    assert not np.isnan(state).any()  # 받은 것은 바꾸지 않는다
    with pytest.raises(ValueError):
        vd.keep_only(state, ("no_such_cell",))


def test_what_was_seen_is_said_along_with_the_move() -> None:
    """움직임 뒤에 "본 것"(가린 칸의 읽기)을 붙여 같이 말하게 한다. 묶음의 걸음마다 지금 걸음의 값을 적고, 못 읽은 칸은 평균으로 둔다."""
    state = np.full((3, len(vd.STATE)), 1.0, np.float32)
    c = {name: i for i, name in enumerate(vd.STATE)}
    state[:, c["above_mm"]] = (0.0, 2.0, 4.0)
    state[:, c["beside_mm"]] = (1.0, np.nan, 3.0)
    said = vd.Said.of(("above_mm", "beside_mm"), [state])

    assert said.cells == ("above_mm", "beside_mm")
    np.testing.assert_allclose(said.mean, (2.0, 2.0), atol=1e-6)
    move = np.zeros((4, 2), np.float32)
    out = said.joined(move, state[2])
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out[:, :2], move)
    np.testing.assert_allclose(out[:, 2], (4.0 - 2.0) / said.std[0], rtol=1e-5)
    assert (said.joined(move, state[1])[:, 3] == 0).all()  # 못 읽은 칸은 평균(0)
    back = said.spoken(out[:, 2:])
    np.testing.assert_allclose(back[:, 0], 4.0, rtol=1e-5)
    again = vd.Said.from_json(said.to_json())
    np.testing.assert_allclose(again.std, said.std)


def test_the_twin_truth_replaces_the_noisy_reading(tmp_path: Path) -> None:
    """트윈의 밀기에는 참값이 같이 적힌다: 본 것을 잴 때는 눈의 잡음이 든 읽기가 아니라 참값과 견준다. 실물은 읽기뿐이다."""
    state = np.zeros((2, len(vd.STATE)), np.float32)
    state[:, vd.STATE.index("above_mm")] = (0.7, -0.4)  # 잡음이 든 읽기
    picture = np.zeros((vd.SIZE[1], vd.SIZE[0], 3), np.uint8)
    tint = np.zeros((vd.TINT_SIZE[1], vd.TINT_SIZE[0], 3), np.uint8)
    truth = {k: [0.0, 0.0] for k in vd.TRUTH} | {"above_mm": [0.0, 1.5]}
    for name, meta in (
        ("sim", {"source": "sim", "end": "left", "truth": truth}),
        ("real", {"source": "real", "end": "out"}),
    ):
        vd.write_episode(
            tmp_path / name,
            {"wrist": [picture] * 2, vd.TINT: [tint] * 2},
            state,
            [(1, 0), (0, 1)],
            vd.task_of(5, 0),
            meta,
        )
    sim, real = (vd.read_episode(tmp_path / name) for name in ("sim", "real"))

    c = vd.STATE.index("above_mm")
    np.testing.assert_allclose(vd.seen_truly(sim)[:, c], (0.0, 1.5))
    np.testing.assert_allclose(vd.seen_truly(real)[:, c], (0.7, -0.4))
    np.testing.assert_allclose(sim.state[:, c], (0.7, -0.4))  # 상태는 읽기 그대로다
    assert sim.image(1, vd.TINT).shape == (vd.TINT_SIZE[1], vd.TINT_SIZE[0], 3)
    assert sim.meta["views"] == ["wrist", vd.TINT]
