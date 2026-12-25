"""기록된 먼 보기를 판 중 인식 그대로 다시 돌려 트윈과 견주기 (`vision_seen.py`)의 시험.

가짜 판 폴더는 `test_vision_again.py`의 것을 쓴다. 장에는 화소마다 제 자리를 적어 둔다: 가짜 모델이 자른 장의 첫 화소를 읽어
어디를 잘랐는지 알고, 그 칸에 맞춘 조각을 낸다 (판 중 인식이 장을 어떻게 자르는지를 시험이 따로 셈하지 않는다).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import vision_again as va
import vision_seen as vs
from test_vision_again import SHAPE, TRUE, tower, truth, write_game

from horilab_vision.models import Piece

PARAMS = Path(__file__).resolve().parents[2] / "params"


def where() -> np.ndarray:
    """화소마다 제 자리를 적은 장 (BGR): 파랑 = x의 아래 여덟 비트, 초록 = y의 아래 여덟 비트, 빨강 = 둘의 위 비트."""
    ys, xs = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    return np.stack([xs % 256, ys % 256, xs // 256 + 16 * (ys // 256)], axis=-1).astype(np.uint8)


def corner_of(image: np.ndarray) -> tuple[int, int]:
    """자른 장의 왼쪽 위가 온 장의 어디인가."""
    b, g, r = (int(v) for v in image[0, 0])
    return b + 256 * (r % 16), g + 256 * (r // 16)


def sees_all(image: np.ndarray, floor: float) -> list[Any]:
    """정답 면을 다 내는 가짜 모델."""
    x0, y0 = corner_of(image)
    h, w = image.shape[:2]
    return [Piece(cls, 0.9, mask[y0 : y0 + h, x0 : x0 + w].copy()) for cls, mask in truth()]


def sees_nothing(image: np.ndarray, floor: float) -> list[Any]:
    return []


def game_at(folder: Path, looks: list[dict[str, Any]]) -> Path:
    """가짜 판 폴더에 그 판의 값 파일(탑 자리를 가짜 탑에 맞춘 것)을 두고, 장을 자리 적은 장으로 바꾼다."""
    game = write_game(folder, looks)
    own = game / "settings/params"
    own.mkdir(parents=True)
    text = (PARAMS / "jenga.toml").read_text(encoding="utf-8")
    assert "center_mm = [170.0, 180.0]" in text
    (own / "jenga.toml").write_text(
        text.replace("center_mm = [170.0, 180.0]", "center_mm = [300.0, 0.0]"), encoding="utf-8"
    )
    for image in (game / "camera/wrist").glob("i*.png"):
        cv2.imwrite(str(image), where())
    return game


def test_blocks_pair_with_the_nearest_twin_block_once() -> None:
    twin = np.array([[0.0, 0.0, 0.0], [0.025, 0.0, 0.0]])
    found = np.array([[0.004, 0.0, 0.0], [0.002, 0.0, 0.0], [0.030, 0.0, 0.0], [0.1, 0.0, 0.0]])
    pairs = vs.match(found, twin)
    assert {i: j for i, (j, _) in pairs.items()} == {1: 0, 2: 1}  # 더 가까운 것이 그 블록을 갖는다
    assert pairs[1][1] == pytest.approx(0.002)
    # 이웃 블록 사이의 반보다 먼 것은 빈 트윈 블록이 있어도 잇지 않는다
    assert vs.match(np.array([[0.020, 0.0, 0.0]]), twin[:1]) == {}
    assert list(vs.match(np.array([[0.011, 0.0, 0.0]]), twin[:1])) == [0]
    assert vs.match(np.zeros((0, 3)), twin) == {}
    assert vs.match(found, np.zeros((0, 3))) == {}


def test_a_look_is_replayed_as_the_game_saw_it(tmp_path: Path) -> None:
    fallen = tower() | {"jenga/탑/떨어진/0": np.eye(4)}
    game = game_at(
        tmp_path / "2026-12-25_09-10-11_real-a",
        [
            {"twin": tower(), "said": TRUE},
            {"twin": fallen, "said": TRUE, "view": "jenga/보기/둘레/04"},
        ],
    )
    done, left = vs.replay(game, [("seg@abc", sees_all), ("seg@none", sees_nothing)], PARAMS)
    assert len(done) == 1 and done[0]["view"] == "jenga/보기/둘레/03"
    assert any("둘레/04" in why and "떨어진" in why for why in left)
    record = done[0]
    assert (
        record["twin"] == 15 and record["recorded"] == 2 and record["recorded_model"] == "seg@abc"
    )
    good, none = record["models"]["seg@abc"], record["models"]["seg@none"]
    # 조각이 깊이 평면과 블록 상자를 지나 블록이 되고, 그 가운데가 트윈의 블록 자리다
    assert good["blocks"] >= 6 and good["alone"] == 0
    assert len(good["matched"]) == good["blocks"] and set(good["matched"]) <= set(tower())
    assert max(good["gap_mm"]) < 6.0
    assert none["blocks"] == 0 and none["matched"] == []
    total = vs.total_of(done, "seg@abc")
    assert total["looks"] == 1 and total["matched"] == good["blocks"]
    assert total["visible"] == len(record["visible"]) >= good["blocks"]
    assert total["replayed"] == 1 and total["recorded"] == 2
    assert (
        vs.total_of(done, "seg@none")["replayed"] == 0
    )  # 판에 쓴 모델이 아니면 기록과 견주지 않는다
    only_good, only_none, p = vs.paired(done, "seg@abc", "seg@none")
    assert (only_good, only_none) == (good["blocks"], 0) and p < 0.05
    assert "트윈과 짝지은 것" in vs.told("판", "seg@abc", total)


def test_a_block_the_twin_does_not_have_is_counted_alone(tmp_path: Path) -> None:
    """트윈에서 맨 위층을 뺀다: 모델은 그 층의 블록도 내고, 그것들은 짝이 없다."""
    shorter = {k: v for k, v in tower().items() if "/05/" not in k}
    game = game_at(tmp_path / "2026-12-25_09-10-12_real-b", [{"twin": tower(), "said": TRUE}])
    moves = (game / "moves.jsonl").read_text(encoding="utf-8")
    # 깊이는 다섯 층으로 그려 두고, 답 뒤의 트윈만 네 층으로 바꾼다
    lines = []
    for line in moves.splitlines():
        m = json.loads(line)
        if m["type"] == "SceneSet" and m["phase"] == "ask":
            m["body"]["boxes"] = {k: v for k, v in m["body"]["boxes"].items() if k in shorter}
        lines.append(json.dumps(m, ensure_ascii=False))
    (game / "moves.jsonl").write_text("\n".join(lines), encoding="utf-8")
    done, _ = vs.replay(game, [("seg@abc", sees_all)], PARAMS)
    row = done[0]["models"]["seg@abc"]
    assert done[0]["twin"] == 12
    assert row["alone"] >= 1 and row["blocks"] == len(row["matched"]) + row["alone"]


def test_a_look_without_its_frames_is_left_out(tmp_path: Path) -> None:
    game = game_at(tmp_path / "2026-12-25_09-10-13_real-c", [{"twin": tower(), "said": TRUE}])
    looks, _ = va.looks_of(game)
    assert looks[0].frames == (1, 2, 3, 4, 5) and looks[0].ask == {
        "view": looks[0].view,
        "what": "whole",
    }
    (game / "camera/wrist/i2.png").unlink()
    done, left = vs.replay(game, [("seg@abc", sees_all)], PARAMS)
    assert done == [] and any("기록에 없다" in why for why in left)


def test_games_are_grouped_by_the_split() -> None:
    split = {"test": ["a"], "hold": ["b"]}
    assert [vs.group_of(name, split) for name in ("a", "b", "c")] == ["test", "hold", "train"]
