"""당기는 법 가르기의 시험 (`pull_ways.py`): 되살린 탑이 기록과 같고, 법마다 쓰는 사본이 서로를 건드리지 않아야 짝 견줌이 된다."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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
            "roll_off": 0.0,
            "roll_bias": 0.0,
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


def end(result: str, over: float = 0.0, most: float = 0.0) -> dict[str, object]:
    return {"result": result, "over": over, "most": most, "s": 1.0}


def test_ways_are_scored_on_the_bites_they_share(tmp_path: Path) -> None:
    """같은 물기를 따로 돌린 폴더 둘은 (탑, 시도)로 잇고, 모든 법이 해 본 물기에서만 견준다. 점수는 배울 때의 것이다."""
    first = [
        {"seed": k, "attempt": 0, "was": "out", "ways": {"program": end("fell" if k < 5 else "out", 1.0, 4.0)}}
        for k in range(10)
    ]  # fmt: skip
    second = [
        {"seed": k, "attempt": 0, "was": "out", "ways": {"net": end("out", 2.0, 20.0)}}
        for k in range(8)
    ]
    for name, rows in (("a", first), ("b", second)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    was, told = pw.compared([str(tmp_path / "a"), str(tmp_path / "b")])
    assert was == {"out": 8} and list(told) == ["program", "net"]
    program, net = told["program"], told["net"]
    assert (program["out"], program["fell"], program["clean"]) == (3, 5, 3)
    assert (net["out"], net["fell"], net["clean"]) == (8, 0, 0)
    assert program["score"] == pytest.approx((5 * -5.0 + 3 * 0.9) / 8)
    assert net["score"] == pytest.approx(0.8)
    low, high = net["better"]
    assert low < net["score"] - program["score"] < high and low > 0
    assert net["pair"] == pw.paired([True] * 8, [False] * 5 + [True] * 3)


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


def test_the_run_program_lowers_a_lifted_block_before_it_pulls(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """실물 판 프로그램(갈래 007의 `tower_grip.pull_out`)은 물 때 블록이 0.4 mm 넘게 떴으면 당기기 전에 내려놓는다. 안 떴으면 그대로 당긴다.
    둘레는 안 따라온다고 읽혔을 때다."""
    monkeypatch.setattr(ex.Around, "said", lambda *_: "")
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
    monkeypatch.setattr(ex.Around, "said", lambda *_: "all")
    at, way, dice = bitten(record, 0.0), pw.WAYS["program"](), np.random.default_rng(0)
    lows = []
    for _ in range(3):
        way(at, dice)
        assert not at.done and at.sent == 0.0
        lows.append(at.nudge)
    assert lows[0] <= -0.5 and lows == sorted(lows, reverse=True)
    way(at, dice)
    assert at.done and at.result == "let-go"


def test_the_run_program_pulls_on_when_one_block_still_rides(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """위층의 블록 하나만 따라오면 똑같이 세 번 낮춰 다시 당기고, 그래도 따라오면 놓지 않고 그냥 뺀다. 그 뒤로는 더 보지 않는다
    (갈래 007 `tower_grip.pull_out`의 enough)."""
    said = iter(["one", "one", "one", "one"])
    monkeypatch.setattr(ex.Around, "said", lambda *_: next(said, "all"))
    at, way, dice = bitten(record, 0.0), pw.WAYS["program"](), np.random.default_rng(0)
    for _ in range(3):
        way(at, dice)
        assert not at.done and at.sent == 0.0
    low = at.nudge
    while not at.done:
        way(at, dice)
    assert at.result != "let-go" and at.nudge == low


@pytest.mark.parametrize("name", ["program-quit", "unroll-quit"])
def test_a_hand_that_quits_lets_go_when_one_block_still_rides(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """견줄 후보: 세 번 낮춰도 한 블록이 따라오면 그냥 빼지 않고 놓는다."""
    monkeypatch.setattr(ex.Around, "said", lambda *_: "one")
    at, way, dice = bitten(record, 0.0), pw.WAYS[name](), np.random.default_rng(0)
    for _ in range(3):
        way(at, dice)
        assert not at.done
    way(at, dice)
    assert at.done and at.result == "let-go"


def test_a_hand_that_goes_on_does_so_where_the_rule_lets_go(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """견줄 후보: 되돌리기 규칙이 놓을 자리에서 놓지 않고, 그 뒤로는 흔들며 (또는 끝을 들며) 끝까지 당긴다."""
    import pull_learn as pl
    from pull_cells import FACES, LET_GO, SHAKE, TRIES_MOST

    every = {n: 9.0 if n[0] == "+" else 0.0 for n in FACES}
    monkeypatch.setattr(ex.Around, "faces", lambda *_: every)  # 늘 위층이 다 따라온다
    done: list[int] = []
    plain = pl.Hand.do

    def watched(hand: pl.Hand, act: int) -> None:
        done.append(act)
        plain(hand, act)

    monkeypatch.setattr(pl.Hand, "do", watched)

    def played(name: str) -> tuple[str, list[int], pw.Way]:
        at, way, dice = bitten(record, 0.0), pw.WAYS[name](), np.random.default_rng(0)
        done.clear()
        while not at.done:
            way(at, dice)
        return at.result, list(done), way

    result, plainly, way = played("unroll-hand")
    assert result == "let-go" and plainly[-1] == LET_GO and plainly.count(LET_GO) == 1
    assert way.hand.pull.tries == TRIES_MOST  # type: ignore[attr-defined]
    result, on, _ = played("unroll-shake")
    before = len(plainly) - 1
    assert result != "let-go" and on[:before] == plainly[:before]
    assert set(on[before:]) == {SHAKE}


def test_a_shaking_hand_shakes_only_after_something_followed(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """견줄 후보: 둘레가 따라온 뒤부터는 옆으로 흔들며 당긴다."""
    said = iter(["", "one"])
    monkeypatch.setattr(ex.Around, "said", lambda *_: next(said, ""))
    at, way, dice = bitten(record, 0.0), pw.WAYS["program-shake"](), np.random.default_rng(0)
    sides: list[float] = []
    plain = at.w.move_base

    def watched(to: np.ndarray, speed: float) -> None:
        sides.append(float((np.asarray(to) - at.grip_at) @ at.grip_side) * 1e3)
        plain(to, speed)

    at.w.move_base = watched  # type: ignore[method-assign]
    way(at, dice)
    assert at.sent == 3.0 and np.ptp(sides) < 1.0
    way(at, dice)  # 따라왔다: 도로 넣고 낮춘다
    sides.clear()
    way(at, dice)
    assert at.sent > 0.0 and np.ptp(sides) > 3.0


def two_frames(
    shift: dict[tuple[int, int], float], run: float = 4.0, went: float | None = None
) -> SimpleNamespace:
    """5층에서 +x로 run만큼 당기는 시도의 앞뒤 두 걸음. shift의 블록만 그만큼(mm) 당기는 쪽으로 갔고, 손은 went만큼 (없으면 보낸 만큼) 갔다.
    손은 -y 쪽에서 들어온다."""
    first = np.zeros((len(ex.ORDER), 7), np.float32)
    start = {}
    for i, (layer, place) in enumerate(ex.ORDER):
        along = 0.0 if layer % 2 else place * 0.025  # 홀수 층은 당기는 쪽으로 놓였다
        first[i, :3] = (along, place * 0.025 if layer % 2 else 0.0, (layer - 0.5) * tw.THICK)
        first[i, 3] = 1.0
        start[(layer, place)] = np.eye(4)
        start[(layer, place)][:3, 3] = first[i, :3]
    second = first.copy()
    for slot, mm in shift.items():
        second[ex.ORDER.index(slot), 0] += mm * 1e-3
    rows, hands = np.zeros((2, len(ex.COLS))), np.zeros((2, 7), np.float32)
    rows[1, ex.COLS.index("sent")] = run
    hands[1, 0] = (run if went is None else went) * 1e-3
    return SimpleNamespace(
        layer=5,
        slot=(5, 0),
        out=np.array([1.0, 0.0, 0.0]),
        approach=np.array([0.0, 1.0, 0.0]),
        start=start,
        poses=[first, second],
        rows=rows,
        hands=hands,
    )


def told(shift: dict[tuple[int, int], float], run: float = 4.0, times: int = 200) -> Counter[str]:
    """같은 걸음을 여러 번 읽었을 때 나오는 말의 수."""
    at, out = two_frames(shift, run), Counter[str]()
    for i in range(times):
        around = ex.Around(np.random.default_rng(i))
        around.said(at, run)  # type: ignore[arg-type]
        out[around.said(at, run)] += 1  # type: ignore[arg-type]
    return out


def test_eyes_tell_one_rider_from_the_whole_tower() -> None:
    """실물 당기기 다섯에서 본 대로 읽는다: 나가는 쪽과 가운데 블록은 거의 늘, 반대쪽 끝은 한 번도 안 읽혔다. 한 블록만 얹혀 오면 "one", 위층이
    다 오면 "all"이다. 아무것도 안 따라오면 잠잠하다."""
    still = told({})
    assert still[""] >= 190
    rider = told({(6, 1): 4.0})  # 가운데 블록이 안 읽힌 걸음에서는 "all"이라고 한다
    assert rider["one"] >= 150 and rider["one"] + rider["all"] >= 185
    far = told({(6, -1): 4.0})  # 카메라가 못 보는 자리
    assert far[""] >= 190
    every = told({(n, i): 4.0 for n in range(6, 14) for i in (-1, 0, 1)})
    assert every["all"] >= 190


def test_eyes_do_not_read_a_long_step() -> None:
    """끝면의 홈 무늬가 되풀이되어 6.5 mm보다 긴 걸음은 읽지 못한다."""
    around = ex.Around(np.random.default_rng(0))
    assert around.said(two_frames({(6, 1): 9.0}, 9.0), 9.0) == ""  # type: ignore[arg-type]


def test_a_pulled_block_goes_well_clear_before_it_goes_up(
    record: pw.Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    """12-27 실물 판에서 팔은 다 뺀 블록을 든 채 탑에서 60 mm 더 물러난 뒤에 올랐다: 뒤끝이 탑 면에서 70 mm 떨어진 데다. 그보다 가까이서 들면
    위층에서 나와 있는 블록을 블록의 뒤끝이 들어 올린다 (12-27까지의 트윈은 16 mm에서 들어 탑을 무너뜨렸다)."""
    monkeypatch.setattr(ex.Around, "said", lambda *_: "")  # 당기는 동안은 곧게
    at = bitten(record, 0.0)
    moves: list[np.ndarray] = []
    plain = at.w.move_base

    def watched(to: np.ndarray, speed: float) -> None:
        moves.append(np.asarray(to) - at.w.where)
        plain(to, speed)

    at.w.move_base = watched  # type: ignore[method-assign]
    way, dice = pw.WAYS["program"](), np.random.default_rng(0)
    while not at.done:
        way(at, dice)
    assert at.result == "out"
    out, up = moves[-2] * 1e3, moves[-1] * 1e3
    assert float(out @ at.out) + ex.FREE_MM - tw.LENGTH * 1e3 >= 70.0 and abs(out[2]) < 1e-6
    assert up[2] >= 30.0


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
