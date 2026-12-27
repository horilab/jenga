"""당기는 법 가르기의 시험 (`pull_ways.py`): 되살린 탑이 기록과 같고, 법마다 쓰는 사본이 서로를 건드리지 않아야 짝 견줌이 된다."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import extract_fit as ef  # noqa: E402
import pull_ways as pw  # noqa: E402
import relive as rl  # noqa: E402
import senses as sn  # noqa: E402
import tower_world as tw  # noqa: E402

SEED, WORLD, SLOT = 900000, "ends-grip", (9, 0)
OUT_MM = 38.0


@pytest.fixture(scope="module")
def record() -> pw.Record:
    """9층 가운데 블록이 38 mm 밀려 나와 있고, 3층 가운데 블록은 앞서 빠진 탑."""
    t = tw.draw_real(np.random.default_rng(SEED), rl.WORLDS[WORLD][0])
    before = {s: T.copy() for s, T in t.poses.items() if s != (3, 0)}
    u = ex.flat(before[SLOT][:3, 0])
    held = {s: T.copy() for s, T in before.items()}
    held[SLOT][:3, 3] += u * OUT_MM * 1e-3
    rows = np.zeros((4, len(ex.COLS)))
    rows[:, ex.COLS.index("phase")] = ex.PUSHING
    rows[-1, ex.COLS.index("block")] = OUT_MM
    return pw.Record(
        seed=SEED,
        attempt=1,
        world=WORLD,
        slot=SLOT,
        u=u,
        hidden={
            "high_mm": 0.2,
            "width_mm": 16.6,
            "side": 1.0,
            "bite_mm": 9.5,
            "past_mm": 3.0,
            "toward_deg": 10.0,
            "palm": 1.5,
        },
        before=before,
        held=held,
        rows=rows,
        reads=np.zeros((4, len(sn.READ))),
        result="out",
        ends=True,
    )


def test_a_pose_comes_back_from_the_row_it_was_written_in() -> None:
    row = np.zeros((len(ex.ORDER), 7), np.float32)
    T = tw.pose(0.1, 0.2, 0.05, 0.4)
    row[5, :3], row[5, 3:] = T[:3, 3], tw.quat(T[:3, :3])
    (got,) = pw.poses_of(row).items()
    assert got[0] == ex.ORDER[5]
    assert got[1] == pytest.approx(T, abs=1e-6)


def test_pairs_are_counted_with_the_chance_of_the_split() -> None:
    a = [True] * 7 + [False] * 3 + [True] * 20 + [False] * 18
    b = [False] * 7 + [True] * 3 + [True] * 20 + [False] * 18
    only_a, only_b, p = pw.paired(a, b)
    assert (only_a, only_b) == (7, 3)
    assert p == pytest.approx(0.34, abs=0.01)
    assert pw.paired(a, a) == (0, 0, 1.0)


def test_the_tower_is_the_one_in_the_record(record: pw.Record) -> None:
    at = pw.restored(record, ex.Traces.load())
    assert (3, 0) not in at.t.poses and (3, 0) not in at.t.thick
    assert at.t.poses[SLOT] == pytest.approx(record.held[SLOT])
    fresh = tw.draw_real(np.random.default_rng(SEED), rl.WORLDS[WORLD][0])
    assert at.t.thick[SLOT] == fresh.thick[SLOT] and at.t.friction == fresh.friction
    assert at.value("block") == OUT_MM


def test_one_way_does_not_touch_the_tower_of_the_next(record: pw.Record) -> None:
    base = pw.restored(record, ex.Traces.load())
    lines = len(base.rows)
    ends = []
    for _ in range(2):
        at = pw.twin_of(base)
        at.bite()
        at._note(ex.GRIP)
        assert not at.done and at.phase == ex.PULLING
        dice = np.random.default_rng(0)
        for _ in range(3):
            pw.WAYS["swing2"]()(at, dice)
        ends.append((at.value("block"), at.value("over"), [v.tolist() for v in at.reads[-1:]]))
        assert at.value("block") > OUT_MM + 6.0
    # 사본끼리 한 치도 다르지 않고, 처음 것은 그대로다
    assert repr(ends[0]) == repr(ends[1])
    assert base.t.poses[SLOT] == pytest.approx(record.held[SLOT])
    assert len(base.rows) == lines and base.phase == ex.PUSHING


def bitten(record: pw.Record, high_mm: float) -> ex.Attempt:
    """손을 블록 가운데보다 high_mm 높게 대고 문 시도."""
    at = pw.restored(replace(record, hidden=record.hidden | {"high_mm": high_mm}), ex.Traces.load())
    at.bite()
    at._note(ex.GRIP)
    assert not at.done
    return at


def test_the_run_program_lowers_a_lifted_block_before_it_pulls(record: pw.Record) -> None:
    """실물 판 프로그램(갈래 007의 `tower_grip.pull_out`)은 물 때 블록이 0.4 mm 넘게 떴으면 당기기 전에 내려놓는다. 안 떴으면 그대로 당긴다."""
    dice = np.random.default_rng(0)
    high = bitten(record, 1.5)
    lift = ex.lift_mm(high.reads)
    assert lift > 0.5
    pw.WAYS["program"]()(high, dice)
    assert high.nudge == pytest.approx(-(min(lift, 1.0) + 0.2)) and high.sent == 3.0
    level = bitten(record, 0.0)
    assert abs(ex.lift_mm(level.reads)) < 0.4
    pw.WAYS["program"]()(level, dice)
    assert level.nudge == 0.0 and level.sent == 3.0


def test_the_run_program_puts_the_block_back_when_the_tower_follows(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """위층이 따라오면 도로 넣고 낮춰 다시 당긴다. 세 번 그래도 따라오면 놓는다."""
    monkeypatch.setattr(ex.Program, "follows", lambda *_: True)
    at, way, dice = bitten(record, 0.0), pw.WAYS["program"](), np.random.default_rng(0)
    lows = []
    for _ in range(3):
        way(at, dice)
        assert not at.done and at.sent == 0.0
        lows.append(at.nudge)
    assert lows[0] <= -0.5 and lows == sorted(lows, reverse=True)
    way(at, dice)
    assert at.done and at.result == "let-go"


def test_a_soft_hand_gives_only_up_and_down(record: pw.Record) -> None:
    at = bitten(record, 0.2)
    j = {k: at.w.model.joint(f"move/{k}").id for k in "xyz"}
    before = {k: float(at.w.model.jnt_stiffness[i]) for k, i in j.items()}
    pw.WAYS["soft3"]()(at, np.random.default_rng(0))
    after = {k: float(at.w.model.jnt_stiffness[i]) for k, i in j.items()}
    assert after["x"] == pytest.approx(before["x"] / 3)
    assert (after["y"], after["z"]) == (before["y"], before["z"])


def test_a_taught_net_pulls_as_one_more_way(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """배운 값 망도 법 하나로 넣어 같은 탑, 같은 물기에서 규칙과 짝으로 견준다. 이름은 값 망의 폴더 이름이다."""
    asked: list[str] = []

    class Net:
        def __init__(self, path: str, eps: float, doubt: float) -> None:
            assert (eps, doubt) == (0.0, 0.0)
            asked.append(path)

        def __call__(self, at: ex.Attempt, dice: np.random.Generator) -> int:
            return ex.PULL_UP

    monkeypatch.setattr(ex, "Learned", Net)
    at = bitten(record, 0.0)
    name = "D:/fits/v8/q.npz"
    way = pw.way_of(name)
    way(at, np.random.default_rng(0))
    pw.way_of(name)
    assert asked == [name]  # 파일은 한 번만 읽는다
    assert at.nudge == ex.NUDGE_MM and at.sent == ex.PULL_MM
    assert pw.label(name) == "v8" and pw.label("level") == "level"


def test_every_try_that_chose_to_bite_is_pulled_again(tmp_path: Path, record: pw.Record) -> None:
    """배운 기록의 물기를 다시 당긴 끝은 시도의 열쇠로 적는다: 학습이 같은 열쇠로 찾는다 (`extract_fit.keys_of`). 옆에서 보고 그만둔
    시도도 물기를 골랐으니 든다. 이미 다시 당긴 것은 건너뛴다."""
    folder = tmp_path / "extract-x" / "desktop"
    folder.mkdir(parents=True)
    col = ex.COLS.index
    kinds = [
        ("out", [ex.PUSH1, ex.GRIP, ex.PULL], [ex.PUSHING, ex.PUSHING, ex.PULLING, ex.PULLING]),
        ("left", [ex.PUSH1, ex.LEAVE], [ex.PUSHING] * 3),
        ("left", [ex.PUSH1, ex.GRIP, ex.LEAVE], [ex.PUSHING, ex.PUSHING, ex.LOOKING, ex.LOOKING]),
        ("no-room", [ex.PUSH1, ex.GRIP], [ex.PUSHING, ex.PUSHING, ex.PULLING]),
        ("out", [ex.PUSH1, ex.GRIP, ex.DID], [ex.PUSHING, ex.PUSHING, ex.PULLING, ex.PULLING]),
    ]
    rows, meta, first = [], [], [0]
    for i, (result, acts, phases) in enumerate(kinds):
        part = np.zeros((len(phases), len(ex.COLS)))
        part[1:, col("action")], part[:, col("phase")] = acts, phases
        rows.append(part)
        first.append(first[-1] + len(part))
        meta.append(
            {"seed": SEED, "attempt": i, "world": WORLD, "layer": 9, "place": 0, "result": result}
            | {"u": record.u.tolist(), "hidden": record.hidden, "grip": {}}
            | ({"program": True} if ex.DID in acts else {})  # 이미 그 법으로 당긴 것
        )
    pose = np.zeros((first[-1], len(ex.ORDER), 7), np.float32)
    pose[:, :, 3] = 1.0
    np.savez_compressed(
        folder / "part-0000001.npz",
        rows=np.concatenate(rows),
        poses=pose,
        first=np.array(first),
        meta=json.dumps(meta),
        cols=json.dumps(ex.COLS),
    )
    found = pw.bites([str(folder)])
    keys = ef.keys_of([str(folder)])
    assert len(keys) == 5 and [r.key for r in found] == [keys[0], keys[2]]
    assert [len(r.rows) for r in found] == [2, 2]
    out = tmp_path / "again"
    out.mkdir()
    (out / "ends-pc.jsonl").write_text(
        json.dumps({"key": keys[0], "result": "out", "over_mm": 0.1}) + "\n", encoding="utf-8"
    )
    assert [r.key for r in pw.left(found, out)] == [keys[2]]
    assert [r.key for r in pw.left(found, out, 2, 0)] == []  # 나눈 몫은 누가 얼마나 했든 그대로다
    assert [r.key for r in pw.left(found, out, 2, 1)] == [keys[2]]
    assert (
        pw.go_again(found[0], str(out)) is None
    )  # 그 사이에 다른 프로세스가 적은 것은 당기지 않는다
    with (out / "ends-pc.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps({"key": keys[2]})[:-3])  # 쓰는 중인 줄
    assert [r.key for r in pw.left(found, out)] == [keys[2]]
    assert ef.pulled_ends([str(out)]) == {keys[0]: {"result": "out", "over_mm": 0.1}}
