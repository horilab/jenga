"""휨이 안 읽히는 시도의 시험 (`senses.py`, `extract_fit.py --blind`, `extract.py run --blind`, `real_judge.tries_of`).

12-27 실물 판에서 두 번째로 문 도구는 표식이 안 읽혀 휨이 끝까지 비었다. 값 망은 닿았는지를 휨으로만 알아서, 위층이 블록과 같이
27 mm를 끌려가는 것을 눈이 읽고 있는데도 계속 밀어 탑을 무너뜨렸다. 휨이 비어도 카메라만으로 닿은 자리와 끌림을 가르는 칸이 있고,
그런 시도를 학습과 견줌에 섞을 수 있고, 앞서 배운 값 망의 답은 한 숫자도 안 달라지는지를 지킨다. 물리를 돌리지 않는다."""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import extract_fit as ef  # noqa: E402
import real_judge as rj  # noqa: E402
import senses as sn  # noqa: E402

F = NDArray[np.float64]
R = sn.READ.index
NAN = float("nan")


def pushed(steps: int, above: float, flex: float = NAN, touch: int = 3) -> F:
    """밀기의 읽기: touch걸음째부터 블록이 1 mm씩 가고, 위층은 그 above배만큼 같이 간다."""
    a = np.full((steps, len(sn.READ)), NAN)
    a[:, R("phase")] = sn.PUSHING
    a[:, R("sent")] = a[:, R("at")] = -3.0 + np.arange(steps)
    gone = np.maximum(np.arange(steps) - touch, 0).astype(float)
    a[:, R("flex")] = np.where(gone > 0, flex, 0.0 if np.isfinite(flex) else NAN)
    a[:, R("block")] = gone
    a[:, R("above")] = above * gone
    a[:, R("beside")] = a[:, R("below")] = 0.0
    return a


def cell(x: NDArray[np.float32], name: str) -> float:
    return float(x[sn.EYE[sn.EYE_CELLS.index(name)]])


def test_drag_shows_in_the_cells_even_without_the_flex() -> None:
    """휨이 끝까지 비어도 닿은 것과 민 양과, 위층이 블록과 같이 가는 정도가 칸에 나온다."""
    dragged = sn.features(pushed(14, 1.0), 11, 0)
    clean = sn.features(pushed(14, 0.0), 11, 0)
    assert dragged.shape == (sn.SIZE,)
    for x in (dragged, clean):
        assert cell(x, "flex_unread") == 1.0 and cell(x, "touched") == 1.0
        assert cell(x, "gone") * 40.0 == pytest.approx(10.0, abs=0.5)
    assert cell(dragged, "above_slope") == pytest.approx(1.0, abs=0.05)
    assert cell(clean, "above_slope") == pytest.approx(0.0, abs=0.05)


def test_the_cells_say_when_the_layer_above_is_not_read() -> None:
    """ "못 봄"과 "안 움직임"은 다르다: 위층이 안 읽히면 그 칸이 선다."""
    a = pushed(10, 0.0, flex=0.3)
    assert cell(sn.features(a, 12, 0), "above_unread") == 0.0
    a[:, R("above")] = NAN
    x = sn.features(a, 12, 0)
    assert cell(x, "above_unread") == 1.0 and cell(x, "flex_unread") == 0.0
    assert np.isfinite(x).all()


def test_before_the_touch_the_eye_cells_are_quiet() -> None:
    x = sn.features(pushed(3, 1.0), 9, 0)
    assert cell(x, "touched") == 0.0 and cell(x, "gone") == 0.0 and cell(x, "above_slope") == 0.0


def net(path: Path, size: int) -> sn.QPolicy:
    rng = np.random.default_rng(3)
    np.savez(
        path,
        nets=1,
        layers=1,
        w0_0=rng.normal(size=(9, size)),
        b0_0=rng.normal(size=9),
        mean=np.zeros(size),
        scale=np.ones(size),
    )
    return sn.QPolicy(path)


def test_nets_taught_before_these_cells_answer_as_before(tmp_path: Path) -> None:
    """앞서 배운 망(44칸, 돌림판 전의 38칸)은 새 칸을 모른다: 그 칸을 빼고 넣은 답과 같다."""
    x = sn.features(pushed(12, 0.7, flex=0.4), 8, 1)
    old = sn.SIZE - len(sn.EYE)
    assert (old, old - len(sn.LOOK)) == (44, 38)
    mid = net(tmp_path / "44.npz", old)
    np.testing.assert_array_equal(mid.values(x), mid.values(x[:old]))
    first = net(tmp_path / "38.npz", old - len(sn.LOOK))
    np.testing.assert_array_equal(
        first.values(x), first.values(np.delete(x[:old], sn.LOOK, axis=-1))
    )
    assert net(tmp_path / "new.npz", sn.SIZE).values(x).shape == (1, 9)


def rows_of(steps: int) -> F:
    c = ex.COLS.index
    rows = np.zeros((steps, len(ex.COLS)))
    rows[:, c("phase")] = sn.PUSHING
    rows[:, c("sent")] = rows[:, c("went")] = 3.0 + np.arange(steps)
    rows[:, c("flex")] = 0.4
    rows[:, c("block")] = np.arange(steps)
    rows[1:, c("action")] = ex.PUSH1
    rows[:, c("mask")] = float(2 ** len(ex.ACTIONS) - 1)
    return rows


def test_a_blind_attempt_loses_only_the_flex() -> None:
    rows = rows_of(9)
    for seed in range(5):
        seen = sn.Senses(np.random.default_rng(seed)).read(rows, ex.COLS)
        blind = sn.Senses(np.random.default_rng(seed), blind=True).read(rows, ex.COLS)
        rest = [j for j in range(len(sn.READ)) if j != R("flex")]
        np.testing.assert_array_equal(seen[:, rest], blind[:, rest])
        assert np.isnan(blind[:, R("flex")]).all() and np.isfinite(seen[:, R("flex")]).all()


def test_the_lessons_can_mix_in_blind_draws() -> None:
    """몫을 0으로 두면 앞과 한 숫자도 안 다르고, 1이면 모든 읽기가 휨 없이 배운다. 사이면 시도와 읽기마다 갈린다."""
    rows = rows_of(8)
    meta: dict[str, Any] = {"result": "left", "over_mm": 0.0, "layer": 8, "place": 0, "seed": 1}
    job = (rows, meta, tuple(ex.COLS), 4, 5, sn.Reward())
    plain, none = ef.one(job), ef.one((*job, None, 0.0))
    np.testing.assert_array_equal(plain["x"], none["x"])
    unread = sn.EYE[sn.EYE_CELLS.index("flex_unread")]
    every = ef.one((*job, None, 1.0))
    assert (every["x"][:, unread] == 1.0).all() and (every["x"][:, 3:9] == 0.0).all()
    some = [ef.one((rows, meta, tuple(ex.COLS), 4, s, sn.Reward(), None, 0.33)) for s in range(60)]
    share = np.mean([s["x"][:, unread].mean() for s in some])
    assert 0.2 < share < 0.46


def test_games_can_be_played_with_the_flex_unread() -> None:
    """견줌에서 휨이 안 읽히는 판의 몫: 0이면 없고 1이면 모두이고, 같은 탑이면 누가 두든 같다."""
    assert not any(ex.blind_game(s, 0.0) for s in range(50))
    assert all(ex.blind_game(s, 1.0) for s in range(50))
    some = [ex.blind_game(s, 0.33) for s in range(600)]
    assert 0.25 < float(np.mean(some)) < 0.41
    assert some == [ex.blind_game(s, 0.33) for s in range(600)]


def toppled_game(folder: Path, gone_at: int, steps: int) -> Path:
    """11층을 밀다가 gone_at걸음째에 위층이 떨어진 판: 그때부터 위층의 면이 하나도 안 읽힌다 (12-27 실물 그대로)."""
    tool = folder / "tool"
    tool.mkdir(parents=True)
    rows = []
    for k in range(1, steps + 1):
        fell = k >= gone_at
        up = {"13/-1": None, "13/+0": k * 1.0, "13/+1": k * 1.0, "12/+1": k * 1.0}
        faces = {"9/+0": 0.0, "10/+1": 0.1, "11/+1": 0.2, **({} if fell else up)}
        rows.append(
            {
                "layer": 11,
                "index": 0,
                "k": k,
                "sent_mm": -4.0 + k,
                "at_mm": -4.0 + k,
                "flex_mm": None,
                "block_mm": -1.0 if fell else float(k),
                "above_mm": None if fell else float(k),
                "beside_mm": 0.2,
                "base_mm": 0.0,
                "below_mm": 0.0,
                "faces": faces,
                "pick": 0,
                "verdict": "go",
            }
        )
    (tool / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    result = {"extracted": [], "placed": [], "fell": []}
    (tool / "summary.json").write_text(json.dumps({"result": result}), encoding="utf-8")
    return folder


def test_the_push_that_felled_the_tower_ends_where_it_fell(tmp_path: Path) -> None:
    """무너진 뒤에 허공을 민 걸음은 배우지 않는다: 무너뜨린 걸음의 손짓이 끝이고, 끌려간 양은 무너지기 바로 앞의 것이다."""
    folder = toppled_game(tmp_path / "2026-12-27_15-47-36_real-push-tower", 21, 26)
    (t,), skipped = rj.tries_of(folder, {(11, 0)})
    assert (t["result"], skipped, t["who"]) == ("fell", [], "real-q")
    assert len(t["actions"]) == len(t["reads"]) == len(t["masks"]) == 20
    assert t["over_mm"] == pytest.approx(20.0)
    assert t["reads_ends"][-1][R("above")] == pytest.approx(20.0)


def test_a_push_that_fell_without_block_reads_ends_as_before(tmp_path: Path) -> None:
    """블록마다의 읽기가 없는 앞 판이나, 위층이 끝까지 읽힌 판은 전과 같이 마지막 줄만 버린다."""
    folder = toppled_game(tmp_path / "g", 99, 12)
    (t,), _ = rj.tries_of(folder, {(11, 0)})
    assert t["result"] == "fell" and len(t["actions"]) == 11
