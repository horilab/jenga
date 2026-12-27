"""톡 쳐 보고 고르기의 시험 (`extract.py`의 `tapped`, `Taps`).

사용자가 두는 법: 톡 치고 이웃을 본다. 판은 아무 블록이나 집지 않고, 밀어 볼 수 있는 블록마다 닿은 뒤 조금만 밀어 보고 값 망이 가장
높게 본 블록부터 손댄다. 물리를 돌리지 않는 부분(톡이 끝나는 때, 고르는 차례)을 지킨다."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import relive as rl  # noqa: E402
import senses as sn  # noqa: E402
import tower_world as tw  # noqa: E402


def reads(flex: list[float], block: list[float] | None = None) -> NDArray[np.float64]:
    """밀기 걸음들의 읽기: 휨과 블록이 간 양만 채운다 (처음 줄은 밀기 전이다)."""
    a = np.zeros((len(flex), len(sn.READ)))
    a[:, sn.READ.index("flex")] = flex
    if block is not None:
        a[:, sn.READ.index("block")] = block
    return a


def bare(
    seen: dict[ex.Slot, tuple[float, float]],
    done: set[ex.Slot],
    again: bool,
    most: int = 0,
    seed: int = 0,
) -> ex.Taps:
    """값 망 파일 없이, 쳐 본 것만 채운 것."""
    taps = ex.Taps.__new__(ex.Taps)
    taps.seen, taps.done, taps.again = dict(seen), set(done), again
    taps.most, taps.dice = most, np.random.default_rng([seed, 11])
    taps.turns, taps.outs, taps.pair, taps.stop = False, 0, False, {}
    taps.middle, taps.prior = False, False
    return taps


def test_a_tap_ends_two_steps_after_the_touch() -> None:
    # 닿기 전(휨이 읽기 잡음뿐)에는 몇 걸음을 가도 톡이 끝나지 않는다
    assert not ex.tapped(reads([0.0, 0.02, 0.05, 0.03]))
    # 닿은 걸음 뒤로 TAP_MM걸음을 더 가야 끝난다
    assert not ex.tapped(reads([0.0, 0.02, 0.3]))
    assert not ex.tapped(reads([0.0, 0.02, 0.3, 0.4]))
    assert ex.tapped(reads([0.0, 0.02, 0.3, 0.4, 0.35]))
    # 휨이 안 읽힌 걸음은 닿지 않은 것으로 둔다
    assert not ex.tapped(reads([0.0, float("nan"), float("nan"), float("nan")]))


def test_a_loose_block_that_never_bends_the_tool_ends_the_tap_by_what_is_seen() -> None:
    # 헐거운 블록은 밀려도 휨이 닿음 문턱을 넘지 않는다: 블록이 간 것이 보이면 거기서 물러난다 (끝없이 밀어 넣지 않는다)
    calm = [0.0, 0.02, 0.05, 0.06, 0.05]
    assert not ex.tapped(reads(calm, [0.0, 0.1, 0.4, 1.1, 1.7]))
    assert ex.tapped(reads(calm, [0.0, 0.1, 0.4, 1.1, 2.1]))
    # 블록이 안 읽힌 걸음은 간 것으로 보지 않는다
    assert not ex.tapped(reads(calm, [0.0, 0.1, 0.4, 1.1, float("nan")]))


def test_the_best_tapped_block_is_taken_first_and_never_twice() -> None:
    taps = bare({(9, 0): (0.4, 1.0), (7, -1): (0.7, -1.0), (11, 1): (-0.2, 1.0)}, set(), False)
    spots: list[ex.Slot] = [(7, -1), (9, 0), (11, 1)]
    assert taps.best(spots) == ((7, -1), -1.0)
    # 손댄 블록은 밀어 볼 자리에 남아 있어도 다시 고르지 않는다
    assert taps.best(spots) == ((9, 0), 1.0)
    # 밀어 볼 수 없게 된 블록(빠졌거나 삐져나왔다)은 건너뛴다
    assert taps.best([(11, 1)]) == ((11, 1), 1.0)
    assert taps.best([(11, 1)]) is None


def test_only_untapped_blocks_are_tapped_unless_asked_again() -> None:
    spots: list[ex.Slot] = [(7, -1), (9, 0), (11, 1)]
    taps = bare({(9, 0): (0.4, 1.0)}, {(7, -1)}, False)
    assert taps.todo(spots) == [(11, 1)]
    # 다시 쳐 보기: 손댄 블록만 빼고 모두
    assert bare({(9, 0): (0.4, 1.0)}, {(7, -1)}, True).todo(spots) == [(9, 0), (11, 1)]


def test_with_a_cap_only_that_many_untried_blocks_are_kept_tapped() -> None:
    """실물 판 프로그램은 도구 차례마다 후보 여섯까지만 쳐 본다 (갈래 007의 --tap 6). 트윈도 그만큼만 쳐 본 채로 견줄 수 있어야 한다
    (`tap|<값 망>|6`): 쳐 보고 아직 손대지 않은 블록이 그 수가 되게, 모자란 만큼만 새로 친다."""
    spots: list[ex.Slot] = [(k, 0) for k in range(5, 13)]
    taps = bare({}, set(), False, most=3, seed=7)
    first = taps.todo(spots)
    assert len(first) == 3 and set(first) <= set(spots)
    # 씨앗이 같으면 같은 블록을 친다
    assert bare({}, set(), False, most=3, seed=7).todo(spots) == first
    for slot in first:
        taps.seen[slot] = (0.1, 1.0)
    assert taps.todo(spots) == []
    # 하나에 손댔으면 하나만 더 친다
    taps.done.add(first[0])
    more = taps.todo(spots)
    assert len(more) == 1 and more[0] not in first
    taps.seen[more[0]] = (0.3, 1.0)
    # 쳐 본 블록이 밀어 볼 자리에서 빠졌으면 (앞의 밀기에 밀려났다) 그만큼 더 친다
    left = [slot for slot in spots if slot != first[1]]
    again = taps.todo(left)
    assert len(again) == 1 and again[0] not in {*first, *more}
    # 남은 블록이 모자라면 있는 만큼만
    assert len(bare({}, set(), False, most=6).todo(spots[:2])) == 2


def test_blocks_are_tapped_in_the_order_the_run_program_taps_them() -> None:
    """실물 판 프로그램은 아무 블록이나 치지 않는다 (갈래 007 `push_tower.py`의 candidates): 가운데 블록부터, 위에 넷 넘게 얹힌 층의
    위층부터. 그만큼 쳤어도 밀 만한 것이 하나도 없으면 더 쳐 본다 (`tap_some`). 12-27까지 트윈은 아무 여섯이나 쳐서, 가장자리 블록을
    실물보다 자주 밀었다."""
    spots: list[ex.Slot] = [(k, i) for k in range(4, 13) for i in (-1, 0, 1)]
    taps = bare({}, set(), False, most=6)
    taps.middle = True
    order = taps.todo(spots)
    assert order[:9] == [(9, 0), (8, 0), (7, 0), (6, 0), (5, 0), (4, 0), (10, 0), (11, 0), (12, 0)]
    assert {i for _, i in order[9:]} == {-1, 1} and len(order) == len(spots)
    # 여섯을 쳤고 그 가운데 밀 만한 것이 있으면 그친다
    for slot in order[:6]:
        assert not taps.full(spots)
        taps.seen[slot], taps.stop[slot] = (-0.4, 1.0), -0.2
    assert not taps.full(spots)  # 여섯 다 그만두는 쪽이 낫다
    taps.seen[(10, 0)], taps.stop[(10, 0)] = (0.3, 1.0), -0.2
    assert taps.full(spots)
    # 손댄 블록은 세지 않는다: 밀 때마다 모자란 만큼 더 친다
    taps.done |= {(10, 0), (9, 0)}
    assert not taps.full(spots) and taps.todo(spots)[0] == (11, 0)
    # 아무 여섯이나 치는 판은 고른 것을 다 친다
    assert not bare({}, set(), False, most=6).full(spots)


def test_the_learned_value_can_say_what_to_tap_first() -> None:
    """칠 차례를 손으로 적지 않고, 아무것도 안 건드린 블록에 값 망이 매기는 값이 높은 것부터 친다 (`tap|<값 망>|6|middle|prior`). 값이 같으면 실물 판
    프로그램의 차례다. 언제 그치는지는 그대로다."""
    spots: list[ex.Slot] = [(k, i) for k in range(4, 13) for i in (-1, 0, 1)]
    taps = bare({}, set(), False, most=6)
    taps.middle = taps.prior = True

    class Low:
        """아래층일수록, 그 층에서는 가장자리일수록 높게 본다."""

        def values(self, x: Any) -> Any:
            layer, side = x[LAYER_AT] * 13.0, 1.0 - x[MIDDLE_AT]
            q = np.full((1, 9), -9.0)
            q[0, ex.PUSH4] = 1.0 - 0.1 * layer + 0.01 * side
            return q

    base = sn.features(np.zeros((1, len(sn.READ))), 0, 0)
    LAYER_AT = int(np.flatnonzero(sn.features(np.zeros((1, len(sn.READ))), 13, 0) != base)[0])
    MIDDLE_AT = int(np.flatnonzero(sn.features(np.zeros((1, len(sn.READ))), 0, 1) != base)[0])
    taps.policy = Low()  # type: ignore[assignment]
    order = taps.todo(spots)
    assert order[:6] == [(4, -1), (4, 1), (4, 0), (5, -1), (5, 1), (5, 0)] and len(order) == 27
    for slot in order[:6]:
        assert not taps.full(spots)
        taps.seen[slot], taps.stop[slot] = (0.4, 1.0), -0.2
    assert taps.full(spots)
    assert ex.reach_of("tap|D:/v7/q.npz|6|push|middle|prior|program") == ex.RUN_LAYERS


def test_the_run_program_reaches_one_layer_lower_than_the_practice_games() -> None:
    """실물 판 프로그램은 4층도 민다 (12-27 리허설의 첫 밀기). 트윈의 연습 판은 5층부터라, 그 차례로 두는 판은 4층도 후보에 넣는다."""
    t = tw.draw_real(np.random.default_rng(0), rl.WORLDS["shape"][0])
    assert min(k for k, _ in ex.candidates(t)) == 5
    assert min(k for k, _ in ex.candidates(t, layers=ex.RUN_LAYERS)) == 4
    assert ex.reach_of("tap|D:/v7/q.npz|6|push|middle|program") == ex.RUN_LAYERS
    assert ex.reach_of("tap|D:/v7/q.npz|6|push|program") == ex.LAYERS
    # 돌림판이 로봇에 가까이 놓이면 팔이 아래층을 밀 자세가 없다 (12-28의 자리에서는 6층부터): 견줌도 그 층부터 둔다
    assert ex.reach_of("tap|D:/v7/q.npz|6|push|middle|from=6|program") == (6, ex.RUN_LAYERS[1])


def test_the_rule_can_take_blocks_in_the_run_programs_order_too() -> None:
    """배운 것이 규칙보다 나은지는 고르는 것 말고는 같은 판끼리 견준다: 규칙이 두는 판(`rule|middle|program`)도 같은 층에서 같은 차례로,
    톡 없이 앞에서부터 손댄다 (12-23 실물 판의 규칙 프로그램). 한 번 손댄 블록은 다시 고르지 않는다."""
    spots: list[ex.Slot] = [(k, i) for k in (12, 9, 4) for i in (-1, 0, 1)]
    assert ex.run_order(spots)[:3] == [(9, 0), (4, 0), (12, 0)]
    dice = np.random.default_rng(3)
    first = ex.untapped("rule|middle|program", spots, set(), dice)
    assert first == (9, 0) and ex.untapped("rule|middle|program", spots, {(9, 0)}, dice) == (4, 0)
    assert ex.untapped("rule|middle|program", [(9, 0)], {(9, 0)}, dice) is None
    # 그 말이 없으면 전처럼 아무 블록이나 고른다 (난수의 차례도 그대로다)
    old = spots[int(np.random.default_rng(5).integers(len(spots)))]
    assert ex.untapped("rule", spots, {old}, np.random.default_rng(5)) == old
    assert ex.reach_of("rule|middle|program") == ex.RUN_LAYERS and ex.reach_of("rule") == ex.LAYERS


def test_tool_turns_do_not_fill_up_the_tapped_blocks_until_the_tool_is_given_back() -> None:
    """12-27까지의 실물 판 프로그램은 도구를 받을 때 한 번만 쳐 보고, 둘이 나오거나 쳐 본 것이 떨어질 때까지 그 안에서 차례대로 밀었다
    (`tap|<값 망>|6|push|turns`). 밀기 앞마다 채우는 차례가 얼마나 나은지 같은 탑에서 견주려고 그 차례도 둘 수 있어야 한다."""
    spots: list[ex.Slot] = [(k, 0) for k in range(5, 13)]
    taps = bare({}, set(), False, most=3, seed=7)
    taps.turns = True
    first = taps.todo(spots)
    assert len(first) == 3
    for k, slot in enumerate(first):
        taps.seen[slot] = (0.1 * k, 1.0)
    # 하나를 밀었어도 쳐 본 것이 남아 있으면 더 치지 않는다
    assert taps.best(spots) == (first[2], 1.0)
    taps.ended("left")
    assert taps.todo(spots) == []
    # 둘이 나오면 도구를 돌려준다: 다음에 받을 때 모자란 만큼 채운다
    taps.best(spots)
    taps.ended("out")
    assert taps.todo(spots) == []
    taps.ended("let-go")  # 끝까지 밀려 나왔지만 빼다 놓친 것도 밀기로는 나온 것이다
    assert len(taps.todo(spots)) == 2
    # 쳐 본 것이 다 떨어져도 새 도구 차례다
    empty = bare({(9, 0): (0.4, 1.0)}, {(9, 0)}, False, most=3)
    empty.turns = True
    assert len(empty.todo(spots)) == 3


def test_a_block_beside_one_that_came_out_waits_its_turn() -> None:
    """둘을 밀어 놓고 빼는 차례(`pair`, 갈래 007의 --per-tool 2)에서는, 나와 있는 블록의 바로 위아래층을 뒤로 미루고 같은 층은 그 블록이 빠진
    것으로 보고 고른다. 남은 것이 다 그만두는 쪽이 나으면 더 밀지 않고 뺀다."""
    seen = {(9, 0): (0.2, 1.0), (8, 0): (0.7, 1.0), (6, 0): (0.4, -1.0), (11, 0): (-0.5, 1.0)}
    taps = bare(seen, set(), False)
    taps.stop = {(9, 0): -0.2, (8, 0): -0.2, (6, 0): -0.2, (11, 0): -0.3}
    spots: list[ex.Slot] = [(9, 0), (8, 0), (6, 0), (11, 0)]
    out: list[ex.Slot] = [(7, 1)]
    assert taps.best(spots, out) == ((9, 0), 1.0)
    # 떨어진 층에 밀 만한 것이 없으면 그만 밀고 뺀다: 손댄 것으로 치지 않아, 빼고 나면 바로 위아래층도 다시 후보다
    assert taps.best(spots, out) is None and taps.done == {(9, 0)}
    assert taps.best(spots) == ((8, 0), 1.0)


def test_a_layer_with_a_block_out_is_judged_without_it() -> None:
    poses = {(9, i): np.eye(4) for i in (-1, 0, 1)}

    class Tower:
        pass

    t: Any = Tower()
    t.poses = poses
    assert set(ex.candidates(t)) == {(9, -1), (9, 0), (9, 1)}
    # 가운데가 나와 있으면 양옆은 남겨야 하고, 옆이 나와 있으면 다른 옆만 뺄 수 있다
    assert ex.candidates(t, out=[(9, 0)]) == []
    assert ex.candidates(t, out=[(9, 1)]) == [(9, -1)]


def test_a_block_left_out_is_gripped_later_from_where_the_tower_stands_then() -> None:
    """밀어 놓은 블록은 다른 블록을 민 뒤에 문다: 그동안 딴 시도가 옮겨 놓은 양은 이 블록이 끈 것으로 세지 않는다."""
    at = object.__new__(ex.Attempt)
    poses = {(9, 0): np.eye(4), (10, 0): np.eye(4), (6, 0): np.eye(4)}

    class Tower:
        pass

    class World:
        def __init__(self, t: Any, **_: Any) -> None:
            self.poses = {s: T.copy() for s, T in t.poses.items()}
            self.free = list(self.poses)

        def run(self, seconds: float) -> None:
            pass

        def snapshot(self) -> dict[ex.Slot, NDArray[np.float64]]:
            return {s: T.copy() for s, T in self.poses.items()}

    t: Any = Tower()
    t.poses = poses
    at.t, at.slot, at.frozen, at.contact_s = t, (9, 0), [(6, 0)], 0.01
    at.start = {s: T.copy() for s, T in poses.items()}
    at.w = w = World(t)  # type: ignore[assignment]
    w.poses[(9, 0)][0, 3] = 0.035  # 밀려 나왔고, 위 블록을 2 mm 끌었다
    w.poses[(10, 0)][0, 3] = 0.002
    at.park()
    assert t.poses[(9, 0)][0, 3] == 0.035 and t.poses[(10, 0)][0, 3] == 0.002
    t.poses[(10, 0)][0, 3] += 0.005  # 다른 시도가 위 블록을 5 mm 더 옮기고 제 블록을 뺐다
    del t.poses[(6, 0)]
    at.resume(World)  # type: ignore[arg-type]
    assert set(at.start) == set(at.w.free) == {(9, 0), (10, 0)} and at.frozen == []
    now = at.w.snapshot()
    assert now[(10, 0)][0, 3] - at.start[(10, 0)][0, 3] == pytest.approx(0.002)
    assert now[(9, 0)][0, 3] - at.start[(9, 0)][0, 3] == pytest.approx(0.035)


def test_a_tap_spec_can_leave_the_other_phases_to_the_rule(tmp_path: Path) -> None:
    """실물 판 프로그램은 밀기만 값 망이 고르고 보기와 당기기는 규칙이 한다: 트윈에서도 그 조합으로 견줄 수 있어야 한다."""
    path = tmp_path / "q.npz"
    size = sn.SIZE
    np.savez(
        path,
        nets=1,
        layers=1,
        w0_0=np.zeros((9, size)),
        b0_0=np.zeros(9),
        mean=np.zeros(size),
        scale=np.ones(size),
    )
    rng = np.random.default_rng(0)
    assert isinstance(ex.chooser(f"tap|{path}|6", rng), ex.Learned)
    part = ex.chooser(f"tap|{path}|6|push", rng)
    assert isinstance(part, ex.Parts) and part.mine == {ex.PUSHING}
    taps = ex.Taps(f"tap|{path}|6|push")
    assert taps.most == 6 and not taps.again and not taps.turns
    turns = f"tap|{path}|6|push|turns"
    assert ex.Taps(turns).turns
    part = ex.chooser(turns, rng)
    assert isinstance(part, ex.Parts) and part.mine == {ex.PUSHING}
    pair = f"tap|{path}|6|push|pair"
    assert ex.Taps(pair).pair and not taps.pair
    part = ex.chooser(pair, rng)
    assert isinstance(part, ex.Parts) and part.mine == {ex.PUSHING}


# ---- 옆에서 보지 않고 바로 물기 (실물 판 프로그램의 차례) ----


def taking(look_first: bool) -> tuple[ex.Attempt, list[str]]:
    """물기를 고르는 자리의 차례만 본다: 물리를 돌리지 않게 보는 일과 무는 일을 적어 두는 것으로 바꾼 시도."""
    at = object.__new__(ex.Attempt)
    at.phase, at.look_first = ex.PUSHING, look_first
    did: list[str] = []

    def look() -> None:
        did.append("look")
        at.phase = ex.LOOKING

    def grip() -> None:
        did.append("grip")
        at.phase = ex.PULLING

    at._look, at._grip = look, grip  # type: ignore[method-assign]
    return at, did


def test_grip_looks_from_the_side_first_unless_told_to_go_straight() -> None:
    """트윈은 물기 전에 판을 90° 돌려 옆에서 본다. 실물 판 프로그램에는 그 걸음이 없다: `run --straight`은 판을 돌려 바로 문다
    (값 망이 옆에서 본 읽기 없이 당기는 것도 배우게 하려는 것). 돌리는 양과 그 사이의 물리는 같다."""
    at, did = taking(look_first=True)
    at._take()
    assert did == ["look"] and at.phase == ex.LOOKING
    at._take()
    assert did == ["look", "grip"] and at.phase == ex.PULLING
    at, did = taking(look_first=False)
    at._take()
    assert did == ["look", "grip"] and at.phase == ex.PULLING
