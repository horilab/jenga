"""기록된 먼 보기를 판 중 인식 그대로 다시 돌려 트윈과 견주기 (`vision_seen.py`)의 시험.

가짜 판 폴더는 `test_vision_again.py`의 것을 쓴다. 장에는 화소마다 제 자리를 적어 둔다: 가짜 모델이 자른 장의 첫 화소를 읽어
어디를 잘랐는지 알고, 그 칸에 맞춘 조각을 낸다 (판 중 인식이 장을 어떻게 자르는지를 시험이 따로 셈하지 않는다).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import vision_again as va
import vision_seen as vs
from mcap.writer import Writer
from test_vision_again import SHAPE, TRUE, WRONG, pose_of, tower, truth, write_game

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


def on_a_table(game: Path, deg: float = 150.0) -> np.ndarray:
    """가짜 판 폴더를 돌림판 위에서 둔 판으로 바꾼다. 판의 기록(moves.jsonl)은 탑에 붙은 좌표라 그대로 둔다: 탑은 돌지 않고 판의
    윗면이 높이 0이다 (갈래 007 `tower_table`). 돌림판 파일을 두고, 버스 기록에 인식 모듈이 낸 답(셀 좌표의 카메라 자세)을 적는다.
    탑 좌표 → 셀 (4 × 4)을 낸다. 판이 150도 돌아 있어, 셀에서 탑은 값 파일의 탑 자리 둘레(볼 곳을 안 알려 줄 때 보는 곳) 밖이다."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y, high = 0.205, 0.192, 0.0424
    out = np.eye(4)
    out[:2, :2] = [[c, -s], [s, c]]
    out[:3, 3] = [x - c * x + s * y, y - s * x - c * y, high]
    kept = {"axis_mm": [x * 1e3, y * 1e3], "height_mm": high * 1e3, "turns": []}
    (game / "table.json").write_text(json.dumps(kept), encoding="utf-8")
    (game / "bus").mkdir()
    with (game / "bus/bus.mcap").open("wb") as f:
        writer = Writer(f)
        writer.start(profile="", library="test")
        state = writer.register_channel(
            topic="robot/horibot/state", message_encoding="json", schema_id=0
        )
        seen = writer.register_channel(
            topic="jenga/perception/seen", message_encoding="json", schema_id=0
        )
        writer.add_message(channel_id=state, log_time=1, publish_time=1, data=b"{}", sequence=0)
        lines = (game / "moves.jsonl").read_text(encoding="utf-8").splitlines()
        for k, m in enumerate(json.loads(line) for line in lines):
            if m["type"] != "Seen" or not m["body"].get("camera"):
                continue
            camera = pose_of(out @ va.matrix_of(m["body"]["camera"]))
            body = {"sender": "perception", "type": "seen", "body": m["body"] | {"camera": camera}}
            writer.add_message(
                channel_id=seen,
                log_time=k + 2,
                publish_time=k + 2,
                data=json.dumps(body).encode(),
                sequence=k,
            )
        writer.finish()
    return out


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


def test_blocks_are_measured_against_the_twin_settled_on_the_depth(tmp_path: Path) -> None:
    """답에 적힌 카메라 자세가 틀리면 낸 블록도 그만큼 옮겨져 있다. 정답 그리기가 그 장의 깊이에 맞춰 고친 양을 알면, 그만큼
    움직인 트윈과 견준다: 남는 거리가 인식의 틀림이다."""
    game = game_at(tmp_path / "2026-12-25_09-10-14_real-d", [{"twin": tower(), "said": WRONG}])
    bundles = tmp_path / "labels"
    assert va.label_game(game, bundles / game.name)["images"] == 1
    plain, _ = vs.replay(game, [("seg@abc", sees_all)], PARAMS)
    settled, _ = vs.replay(game, [("seg@abc", sees_all)], PARAMS, bundles / game.name)
    assert plain[0]["settled"] is False and settled[0]["settled"] is True
    far = float(np.median(plain[0]["models"]["seg@abc"]["gap_mm"]))
    near = float(np.median(settled[0]["models"]["seg@abc"]["gap_mm"]))
    assert (
        far > 3.0 and near < 2.0
    )  # 틀린 자세는 3 mm 넘게 옮겨져 있고, 깊이에 맞춘 트윈과는 2 mm 안이다
    total = vs.total_of(settled, "seg@abc")
    assert total["settled_looks"] == 1 and total["gap_settled_mm_median"] == pytest.approx(
        near, abs=0.06
    )
    assert vs.total_of(plain, "seg@abc")["gap_settled_mm_median"] is None
    assert "깊이로 맞춘 트윈" in vs.told("판", "seg@abc", total)


def test_the_tower_place_solved_from_the_blocks_is_measured(tmp_path: Path) -> None:
    """판은 본 블록으로 탑 자리를 푼다 (`jenga_tower.locate.locate_tower`). 모델이 낸 블록으로 푼 자리가 깊이로 맞춘 트윈의
    자리와 얼마나 다른지, 자리를 풀지 못한 보기가 몇인지를 센다."""
    game = game_at(tmp_path / "2026-12-25_09-10-15_real-e", [{"twin": tower(), "said": WRONG}])
    bundles = tmp_path / "labels"
    assert va.label_game(game, bundles / game.name)["images"] == 1
    models = [("seg@abc", sees_all), ("seg@none", sees_nothing)]
    done, _ = vs.replay(game, models, PARAMS, bundles / game.name)
    good, none = done[0]["models"]["seg@abc"], done[0]["models"]["seg@none"]
    assert none["place"] is None  # 블록이 없으면 자리를 풀지 못한다
    assert good["place"]["used"] >= 3
    assert good["place"]["off_mm"] < 3.0 and good["place"]["off_deg"] < 1.0
    total = vs.total_of(done, "seg@abc")
    assert total["placed"] == 1 and total["place_off_mm_median"] == good["place"]["off_mm"]
    assert total["place_off_deg_median"] == good["place"]["off_deg"]
    empty = vs.total_of(done, "seg@none")
    assert empty["placed"] == 0 and empty["place_off_mm_median"] is None
    assert "탑 자리를 푼 보기 1" in vs.told("판", "seg@abc", total)
    # 깊이로 맞춘 것이 없으면 자리는 풀되 견주지 않는다 (판의 트윈은 그 판이 쓴 모델의 블록으로 푼 것이라 그쪽에 치우친다)
    plain, _ = vs.replay(game, models[:1], PARAMS)
    assert plain[0]["models"]["seg@abc"]["place"] == {"used": good["place"]["used"]}
    assert vs.total_of(plain, "seg@abc")["place_off_mm_median"] is None


def test_a_game_on_the_turntable_is_replayed_in_the_cell_frame(tmp_path: Path) -> None:
    """돌림판 위의 판은 기록이 탑에 붙은 좌표다. 인식은 셀 좌표로 보고 답했다: 버스 기록의 그 답에서 카메라 자세를 찾아 그 자세로
    다시 돌리고, 낸 블록을 탑 좌표로 되돌려 트윈과 견준다. 같은 장면을 책상에서 둔 판으로 적은 것과 같은 블록이 나온다."""
    look = {"twin": tower(), "said": TRUE}
    desk = game_at(tmp_path / "2026-12-25_09-10-16_real-f", [look])
    table = game_at(tmp_path / "2026-12-25_09-10-17_real-g", [look])
    on_a_table(table)
    models = [("seg@abc", sees_all)]
    plain, _ = vs.replay(desk, models, PARAMS)
    turned, left = vs.replay(table, models, PARAMS)
    assert left == [] and plain[0]["on_table"] is False and turned[0]["on_table"] is True
    a, b = plain[0]["models"]["seg@abc"], turned[0]["models"]["seg@abc"]
    assert len(a["matched"]) >= 6 and b["matched"] == a["matched"]
    assert b["alone"] == 0 and b["below"] == 0 and max(b["gap_mm"]) < 6.0
    assert a["place"] is not None and b["place"] == a["place"]  # 탑 자리도 탑 좌표의 블록으로 푼다
    # 버스 기록에 그 보기의 답이 없으면 견주지 않고 까닭을 적는다
    (table / "bus/bus.mcap").unlink()
    done, left = vs.replay(table, models, PARAMS)
    assert done == [] and any("버스 기록" in why for why in left)


def test_blocks_below_the_turntable_top_are_left_out(tmp_path: Path) -> None:
    """판 프로그램은 돌림판 윗면보다 낮은 블록(책상에 떨어진 것)을 탑의 것으로 치지 않는다 (갈래 007 `in_tower_frame`). 다시
    돌릴 때도 빼고, 뺀 수를 적는다. 같은 그림이 나오게 탑과 카메라를 같이 낮춘 판으로 본다: 맨 아래층이 판 윗면보다 낮다."""

    def lower(T: np.ndarray) -> np.ndarray:
        out = T.copy()
        out[2, 3] -= 0.020
        return out

    game = game_at(tmp_path / "2026-12-25_09-10-18_real-h", [{"twin": tower(), "said": TRUE}])
    low = {name: lower(T) for name, T in tower().items()}
    sunk = game_at(
        tmp_path / "2026-12-25_09-10-19_real-i",
        [{"twin": low, "said": lower(TRUE), "true": lower(TRUE)}],
    )
    on_a_table(game)
    on_a_table(sunk)
    models = [("seg@abc", sees_all)]
    whole = vs.replay(game, models, PARAMS)[0][0]["models"]["seg@abc"]
    cut = vs.replay(sunk, models, PARAMS)[0][0]["models"]["seg@abc"]
    first = [name for name in whole["matched"] if "/01/" in name]
    assert first, "맨 아래층에서 본 블록이 있어야 이 시험이 뜻이 있다"
    assert cut["below"] == len(first) and cut["blocks"] == whole["blocks"] - len(first)
    assert cut["matched"] == [name for name in whole["matched"] if "/01/" not in name]
    assert vs.total_of(vs.replay(sunk, models, PARAMS)[0], "seg@abc")["below"] == len(first)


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
