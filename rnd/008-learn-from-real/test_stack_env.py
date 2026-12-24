"""놓기·쌓기 환경의 시험 (갈래 008): 자리 셈, 팔과 읽기의 틀림, 규칙이 두는 한 번, 떨어뜨림, 조각 파일의 꼴."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import extract as ex
import stack_env as se


@pytest.fixture(scope="module")
def cut() -> se.Start:
    """블록 셋을 미리 빼 둔 13층 탑."""
    return se.cut_start(3, pulled=3)


def test_aside_is_the_real_programs() -> None:
    """옆 자리는 갈래 007의 `NewLayer.aside`와 같다: 빈 층의 옆은 31.25 mm, 둘이 놓였으면 그 가운데."""
    assert se.aside([], 0) == 0.0
    assert se.aside([], 1) == pytest.approx(31.25)
    assert se.aside([], -1) == pytest.approx(-31.25)
    assert se.aside([-30.0, 33.0], 0) == pytest.approx(1.5)
    assert se.aside([2.0], 1) == pytest.approx((2.0 + 25.0 + 37.5) / 2)


def test_start_has_a_free_block_to_place(cut: se.Start) -> None:
    assert len(cut.pool) == 3
    assert all(s not in cut.tower.poses for s in cut.pool)
    assert len(cut.tower.poses) == 36


def test_first_choice_is_the_spot(cut: se.Start) -> None:
    at = se.Placement.fresh(cut, np.random.default_rng(1))
    assert at.phase == se.CHOOSING
    assert at.layer == 14
    assert at.mask()[: se.SPOTS].all()
    assert not at.mask()[se.RELEASE]


def test_filled_spot_is_not_offered(cut: se.Start) -> None:
    at = se.Placement.fresh(cut, np.random.default_rng(1))
    T = np.eye(4)
    T[:3, 3] = (0.0, 0.0, 13.5 * se.tw.THICK)
    T[:3, :3] = se.tw.rotz(np.pi / 2)
    cut2 = cut.copy()
    cut2.tower.poses[(14, 0)] = T
    cut2.tower.thick[(14, 0)] = se.tw.THICK
    again = se.Placement.fresh(cut2, np.random.default_rng(1))
    assert at.mask()[: se.SPOTS].sum() == 6
    assert again.mask()[: se.SPOTS].sum() == 4


def test_arm_misses_where_it_was_sent(cut: se.Start) -> None:
    """팔은 보낸 만큼 가지 않는다: 실물 기록의 틀림이 걸음마다 쌓인다. 처음 선 자리도 어긋나 있다."""
    off = []
    for k in range(3):
        at = se.Placement.fresh(cut, np.random.default_rng(k))
        at.step(0)
        off.append(at.truth("off_out"))
        for _ in range(4):
            at.step(se.IN)
        moved = at.truth("off_out") - off[-1]
        assert -8.0 < moved < -1.0
        assert abs(moved + 4.0) > 0.01
    assert np.ptp(off) > 0.5


def test_reads_are_not_the_truth_and_say_no_force(cut: se.Start) -> None:
    at = se.Placement.fresh(cut, np.random.default_rng(5))
    at.step(0)
    read = dict(zip(se.READ, at.reads[-1], strict=True))
    assert read["off_v"] != pytest.approx(at.truth("off_v"), abs=1e-6)
    assert not {"touch", "force", "load"} & set(se.READ)


def test_rule_puts_a_block_on_top(cut: se.Start) -> None:
    ends = []
    for k in range(3):
        at = se.Placement.fresh(cut, np.random.default_rng(10 + k))
        rule = se.Rule(look=True)
        while not at.done:
            at.step(rule(at, np.random.default_rng(0)))
        assert at.k > 10
        ends.append(at.result)
        if at.result == "placed":
            assert at.end["over_v_mm"] < 15.0
            assert (14, at.index) in at.t.poses
    assert ends.count("placed") >= 2


def test_letting_go_beside_the_tower_drops_the_block(cut: se.Start) -> None:
    at = se.Placement.fresh(cut, np.random.default_rng(2))
    at.step(0)
    for _ in range(14):
        at.step(se.OUT)
    at.step(se.RELEASE)
    assert at.done
    assert at.result == "dropped"


def test_scattered_blocks_do_not_overlap() -> None:
    start = se.scatter_start(4, layers=2)
    assert len(start.pool) == 6
    assert not start.tower.poses
    assert start.table is not None
    for a, b in ((a, b) for a in start.pool for b in start.pool if a < b):
        d = np.linalg.norm(start.table[a][:2, 3] - start.table[b][:2, 3])
        assert d > 0.024


def test_run_writes_the_same_shape_of_parts(tmp_path: Path) -> None:
    got = se.play((3, "rule", "cut", 1))
    se.write_part(tmp_path / "part-0000003.npz", [got])
    with np.load(tmp_path / "part-0000003.npz") as z:
        assert {"rows", "reads", "poses", "hands", "first", "meta", "cols"} <= set(z.files)
        meta = json.loads(str(z["meta"]))
        assert len(meta) == len(z["first"]) - 1
        assert z["rows"].shape[1] == len(se.COLS)
        assert z["reads"].shape == (len(z["rows"]), len(se.READ))
        assert meta[0]["result"] in se.RESULTS


def test_reading_again_gives_another_reading_of_the_same_try(cut: se.Start) -> None:
    at = se.Placement.fresh(cut, np.random.default_rng(5))
    at.step(1)
    at.step(se.DOWN1)
    rows = np.asarray(at.rows)
    one, two = (se.Looks(np.random.default_rng(k)).read(rows) for k in (0, 1))
    c = se.READ.index("off_out")
    assert one[-1, c] != two[-1, c]
    x = se.features(one)
    assert x.shape == (se.SIZE,)
    assert np.isfinite(x).all()


def test_picking_a_lone_block_by_its_grooves_lifts_it() -> None:
    start = se.scatter_start(4, layers=1)
    assert start.table is not None
    s = next(iter(start.table))
    table = {s: start.table[s]}
    traces = ex.Traces.load()
    result, grasp, others = se.pick(table, s, start.tower, np.random.default_rng(0), traces)
    assert result == "got"
    assert grasp is not None
    assert grasp.groove
    assert others == 0.0
    assert not table


def test_block_held_by_its_grooves_does_not_drop_before_it_is_lowered() -> None:
    """홈으로 든 블록은 자리 위에 떠 있어야 한다. 한 번은 손가락이 벌어지기 전에 책상에 떨어져 있었다."""
    start = se.scatter_start(4, layers=1)
    at = se.Placement(
        start.tower,
        (90, 0),
        se.groove_grasp(),
        np.random.default_rng(0),
        start.world,
        ex.Traces.load(),
    )
    at.step(int(np.flatnonzero(at.mask())[0]))
    assert at.truth("gap") > se.LIFT_MM / 2


def test_building_a_layer_from_scattered_blocks() -> None:
    got = se.build((70, "rule+look", "rule", 1))
    assert got["tower"]["end"] == "built"
    assert got["tower"]["laid"] == 3
    assert {p["result"] for p in got["picks"]} <= set(se.PICK_SCORE)


def test_spot_where_the_hand_does_not_fit_is_not_offered(cut: se.Start) -> None:
    """가운데 블록이 손 쪽으로 나와 있으면 그 너머 자리에는 손이 못 들어간다: 실물 프로그램처럼 미리 셈해 뺀다."""
    start = cut.copy()
    first = se.Placement.fresh(start, np.random.default_rng(1))
    T = np.eye(4)
    out, _ = first.ways(0)
    T[:3, 0], T[:3, 1], T[:3, 2] = out, np.cross([0.0, 0.0, 1.0], out), (0.0, 0.0, 1.0)
    T[:3, 3] = first.centre + out * 0.029 + np.array([0.0, 0.0, first.support + se.tw.THICK / 2])
    start.tower.poses[(14, 0)] = T
    start.tower.thick[(14, 0)] = se.tw.THICK
    at = se.Placement.fresh(start, np.random.default_rng(1))
    assert at.mask()[0]
    assert not at.mask()[2]


def test_guide_does_not_let_go_when_the_gap_was_not_read(cut: se.Start) -> None:
    """첫 읽기가 안 나왔을 때 틈을 0으로 알고 20 mm 위에서 놓은 적이 있다."""
    at = se.Placement.fresh(cut, np.random.default_rng(1))
    at.step(0)
    at.reads[-1][se.READ.index("gap")] = np.nan
    assert se.GUIDE(at, np.random.default_rng(0)) != se.RELEASE


def test_pressing_on_after_it_stopped_is_not_offered(cut: se.Start) -> None:
    """탑이 버티는 씨앗이다. 씨앗 1처럼 탑이 눌려 밀려나면 틈이 계속 줄어 멈춘 것으로 안 보이고, 이 막기는 듣지 않는다."""
    at = se.Placement.fresh(cut, np.random.default_rng(3))
    at.step(0)
    for _ in range(40):
        if not at.mask()[se.DOWN1]:
            break
        at.step(se.DOWN1)
    assert not at.done
    assert not at.mask()[se.DOWN1]
    assert at.sent[2] > -(se.LIFT_MM + 6.0)


def test_a_block_pushed_aside_is_not_overwritten(cut: se.Start) -> None:
    """제자리에서 14 mm 넘게 밀린 블록의 이름을 새 블록이 덮어써 탑에서 블록이 사라진 적이 있다."""
    start = cut.copy()
    first = se.Placement.fresh(start, np.random.default_rng(1))
    out, v = first.ways(0)
    T = np.eye(4)
    T[:3, 0], T[:3, 1] = out, np.cross([0.0, 0.0, 1.0], out)
    T[:3, 3] = first.centre + v * 0.046 + np.array([0.0, 0.0, first.support + se.tw.THICK / 2])
    name = (14, first._sign(v))
    start.tower.poses[name], start.tower.thick[name] = T, se.tw.THICK
    at = se.Placement.fresh(start, np.random.default_rng(1))
    assert not at.mask()[2]
    assert at.mask()[:3].any()


def test_written_mask_is_the_one_that_was_chosen_from() -> None:
    """마스크가 그 걸음의 읽기보다 먼저 적혀, 고른 손짓이 고를 수 없던 것으로 남은 적이 있다."""
    got = se.play((5, "near", "cut", 2))
    for at in got["attempts"]:
        rows = at["rows"]
        for before, after in itertools.pairwise(rows):
            action = int(after[se.COLS.index("action")])
            if action >= 0 and before[se.COLS.index("action")] >= 0:
                assert int(before[se.COLS.index("mask")]) >> action & 1


def test_after_uses_the_net_only_once_the_block_is_let_go(cut: se.Start, tmp_path: Path) -> None:
    """after 정책은 들고 있는 동안 바탕 버릇 그대로이고, 놓은 뒤에는 망의 값을 따른다 (여기서는 늘 2 mm 밀기가 좋다는 망)."""
    n = len(se.ACTIONS)
    likes = np.zeros(n)
    likes[se.TUCK2] = 1.0
    np.savez(
        tmp_path / "q.npz",
        nets=1,
        layers=1,
        mean=np.zeros(se.SIZE),
        scale=np.ones(se.SIZE),
        clip=5.0,
        w0_0=np.zeros((n, se.SIZE)),
        b0_0=likes,
    )
    choose = se.chooser(f"after|{tmp_path / 'q.npz'}|0.05", np.random.default_rng(0))
    at = se.Placement.fresh(cut, np.random.default_rng(10))
    while at.phase != se.AFTER and not at.done:
        action = choose(at, np.random.default_rng(0))
        assert action == se.GUIDE(at, np.random.default_rng(0))
        at.step(action)
    assert not at.done
    assert choose(at, np.random.default_rng(0)) == se.TUCK2
