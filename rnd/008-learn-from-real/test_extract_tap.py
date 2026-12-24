"""톡 쳐 보고 고르기의 시험 (`extract.py`의 `tapped`, `Taps`).

사용자가 두는 법: 톡 치고 이웃을 본다. 판은 아무 블록이나 집지 않고, 밀어 볼 수 있는 블록마다 닿은 뒤 조금만 밀어 보고 값 망이 가장
높게 본 블록부터 손댄다. 물리를 돌리지 않는 부분(톡이 끝나는 때, 고르는 차례)을 지킨다."""

import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import senses as sn  # noqa: E402


def reads(flex: list[float], block: list[float] | None = None) -> NDArray[np.float64]:
    """밀기 걸음들의 읽기: 휨과 블록이 간 양만 채운다 (처음 줄은 밀기 전이다)."""
    a = np.zeros((len(flex), len(sn.READ)))
    a[:, sn.READ.index("flex")] = flex
    if block is not None:
        a[:, sn.READ.index("block")] = block
    return a


def bare(seen: dict[ex.Slot, tuple[float, float]], done: set[ex.Slot], again: bool) -> ex.Taps:
    """값 망 파일 없이, 쳐 본 것만 채운 것."""
    taps = ex.Taps.__new__(ex.Taps)
    taps.seen, taps.done, taps.again = dict(seen), set(done), again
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
