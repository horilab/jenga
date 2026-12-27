"""당기는 동안 바로 위아래층을 따라가는 눈의 시험 (갈래 007, 2026-12-28): 12-27 실물 당기기 두 번의 선 장으로.

uv run python -X utf8 -m pytest -n 0 build/wt/007-pull/rnd/007-tools/test_tower_follow.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import tower_follow as tf  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_grip as tg  # pyright: ignore[reportMissingImports]

ROOT = Path(__file__).resolve().parents[2]
RECORDS = next((p / "records/games" for p in ROOT.parents if (p / "records/games").is_dir()), ROOT)
PULLS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent / "follow_shots.json").read_text(encoding="utf-8")
)["pulls"]
HALF = np.array([75.0, 25.0, 18.17]) / 2e3
UPPER, LOWER = ((8, -1), (8, 0)), ((6, -1), (6, 0))
"""7층 0번을 당길 때 위아래층의 당기는 쪽 블록과 가운데 블록"""


def seen(pull: dict[str, Any]) -> tuple[list[str], list[tg.Frame]]:
    """선 자리의 이름과 장: 첫 장은 오므린 뒤다."""
    frames = []
    for f in pull["frames"]:
        file = RECORDS / f["file"]
        if not file.exists():
            pytest.skip("실물 장이 이 PC에 없다")
        image = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        k, eye, tcp = np.array(pull["K"]), np.array(f["eye"]), np.array(f["tcp"])
        frames.append(tg.Frame(image.astype(np.uint8), k, eye, tcp))
    return [f["tag"] for f in pull["frames"]], frames


def around_of(pull: dict[str, Any]) -> tg.Around:
    blocks = {tuple(b["slot"]): np.array(b["pose"]) for b in pull["blocks"]}
    ring = {k: T for k, T in blocks.items() if k[0] != pull["layer"]}
    return tg.Around(pull["layer"], ring, HALF, np.array(pull["out"]))


def ahead(offs: dict[tuple[int, int], tf.Off], key: tuple[int, int]) -> float:
    """아래층보다 더 나온 양: 손이 셈한 만큼 가지 못한 양은 모든 면에 똑같이 보인다."""
    return offs[key].out_mm - float(np.median([offs[k].out_mm for k in LOWER if k in offs]))


def test_the_layer_above_is_followed_through_a_real_pull_that_drags_it() -> None:
    """첫 당기기에 위층 둘이 4 mm 딸려 왔고, 도로 넣으면 바깥 블록은 남고 가운데 블록만 반쯤 돌아갔다. 앞 장과만 견주던 눈은 도로 넣은 뒤로 위층을
    한 번도 읽지 못했다."""
    tags, frames = seen(PULLS[0])
    follow = tf.Follow(around_of(PULLS[0]).at, 7, HALF, np.array(PULLS[0]["out"]))
    follow.start(frames[0])
    rows = [follow.read(f) for f in frames[1:]]
    assert len(rows) == 14 and all(set(UPPER + LOWER) <= set(r) for r in rows)
    first = dict(zip(tags[1:4], rows, strict=False))
    assert ahead(first["당김03"], UPPER[0]) < 0.8
    assert ahead(first["당김07"], UPPER[0]) == pytest.approx(3.9, abs=0.4)
    assert ahead(first["당김07"], UPPER[1]) == pytest.approx(4.3, abs=0.4)
    assert ahead(first["도로1"], UPPER[0]) == pytest.approx(4.0, abs=0.4)
    assert ahead(first["도로1"], UPPER[1]) == pytest.approx(1.7, abs=0.4)
    # 마지막 장을 펴서 자로 재면 가운데 블록은 처음 장보다 8.2 mm 나와 있다
    assert rows[-1][UPPER[1]].out_mm == pytest.approx(8.1, abs=0.3)


def test_the_height_of_the_hand_does_not_drift_over_the_stops() -> None:
    """앞 장과 견준 것을 더하면 이 당기기에서 -4.2 mm까지 내려갔다. 다시 문 자리로 돌아오면 손은 처음 높이에 있다."""
    tags, frames = seen(PULLS[0])
    around = around_of(PULLS[0])
    around.start(frames[0])
    rise, back = 0.0, []
    for tag, (a, b) in zip(tags[1:], itertools.pairwise(frames), strict=True):
        step = around.step(a, b)
        rise += step.raised
        assert abs(rise) < 1.3
        assert (
            step.upper is not None and step.lower is not None and set(step.faces) == set(tg.FACES)
        )
        if tag.startswith("도로"):
            back.append(rise)
    assert len(back) == 3 and all(abs(r) < 0.3 for r in back)


def test_a_real_pull_that_came_out_leaves_the_layer_above_where_it_was() -> None:
    """빠진 물기: 위층은 끝까지 가만히 있다. 31 mm부터는 가운데 블록이 장 밖이고 그 자리에 바깥 블록이 보인다: 가운데 블록이 왔다고 하지 않는다."""
    tags, frames = seen(PULLS[1])
    follow = tf.Follow(around_of(PULLS[1]).at, 7, HALF, np.array(PULLS[1]["out"]))
    follow.start(frames[0])
    rows = dict(zip(tags[1:], (follow.read(f) for f in frames[1:]), strict=True))
    for tag in ("당김03", "당김07", "당김11", "당김15"):
        assert all(abs(ahead(rows[tag], k)) < 0.4 for k in UPPER), (tag, rows[tag])
    for tag in ("당김31", "당김38"):
        assert UPPER[0] in rows[tag] and UPPER[1] not in rows[tag], (tag, rows[tag])
        assert abs(ahead(rows[tag], UPPER[0])) < 1.0


def test_an_inner_block_cannot_pass_the_outer_one() -> None:
    follow = tf.Follow(around_of(PULLS[1]).at, 7, HALF, np.array(PULLS[1]["out"]))
    follow.faces = {k: tf._Face(T[:3, 3], follow.out) for k, T in follow.blocks.items()}
    offs = {(8, -1): tf.Off(1.0, 0.0, 0.99), (8, 0): tf.Off(9.0, 0.0, 0.95)}
    assert set(follow._in_order(offs)) == {(8, -1)}
    offs[8, 0] = tf.Off(3.0, 0.0, 0.95)  # 바깥 블록이 돌면 틈보다 조금 더 나올 수 있다
    assert set(follow._in_order(offs)) == {(8, -1), (8, 0)}
    assert set(follow._in_order({(8, 0): tf.Off(9.0, 0.0, 0.95)})) == {(8, 0)}
