"""본 것 연습(`vla_twin.py write --see`)의 지어낸 끌림 (갈래 008).

트윈의 가운데 블록 밀기에서는 위층이 끌려오면 거의 블록과 같이 가서, 그림에서 양을 읽지 않고 깊이로 짐작해도 맞는다. 본 것
연습은 안 끌려온 밀기의 위층과 옆 블록을 깊이와 따로 노는 양만큼 옮겨 그린다. 여기서는 옮기는 셈만 본다 (그림은 안 그린다).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vla_twin as vt  # noqa: E402


def tower(gone: tuple[int, int] | None = None) -> np.ndarray:
    """13층 탑의 블록 자세 39칸 (자리는 칸 번호로 알아보게 적고, 방향은 단위 사원수). gone의 블록은 치운 것이다."""
    poses = np.zeros((39, 7), np.float32)
    for j, slot in enumerate(vt.ORDER):
        if slot == gone:
            continue
        poses[j] = (j * 0.01, j * 0.02, slot[0] * 0.018, 1, 0, 0, 0)
    return poses


def test_only_the_layers_above_and_the_neighbours_move() -> None:
    before = tower()
    u = np.array([0.0, -1.0, 0.0])
    after = vt.shifted(before, u, 10, 0, 0.007, 0.004)
    for j, (layer, i) in enumerate(vt.ORDER):
        went = after[j, :3] - before[j, :3]
        if layer > 10:
            assert np.allclose(went, u * 0.007, atol=1e-6), (layer, i)
        elif layer == 10 and i != 0:
            assert np.allclose(went, u * 0.004, atol=1e-6), (layer, i)
        else:
            assert np.allclose(went, 0.0), (layer, i)
        assert np.array_equal(after[j, 3:], before[j, 3:])
    # 받은 자세는 고치지 않는다
    assert np.array_equal(before, tower())


def test_a_block_taken_out_stays_out() -> None:
    before = tower(gone=(12, 1))
    after = vt.shifted(before, np.array([1.0, 0.0, 0.0]), 10, -1, 0.01, 0.0)
    j = vt.ORDER.index((12, 1))
    assert not after[j].any()
    assert np.allclose(after[vt.ORDER.index((12, 0)), 0] - before[vt.ORDER.index((12, 0)), 0], 0.01)


def test_the_made_drag_does_not_follow_the_depth() -> None:
    """밀기마다 뽑는 몫이 고르게 퍼져 있어, 같은 깊이에서 위층이 간 양이 0부터 블록만큼까지 나온다. 끌림은 시작 깊이 뒤에만
    생기고 블록보다 더 가지는 않는다."""
    plans = [vt.see_plan(np.random.default_rng([0, 4, seed, 0])) for seed in range(400)]
    ratio = np.array([p[0] for p in plans])
    assert vt.SEE_RATIO[0] <= ratio.min() and ratio.max() <= vt.SEE_RATIO[1]
    assert np.percentile(ratio, 25) < 0.35 and np.percentile(ratio, 75) > 0.7
    with_side = np.mean([p[2] > 0 for p in plans])
    assert abs(with_side - vt.SEE_BESIDE[0]) < 0.08
    at20 = np.array([vt.see_gone(20.0, p)[0] for p in plans])
    assert at20.min() < 2.0 and at20.max() > 15.0
    for p in plans:
        for block in (0.0, 3.0, 12.0, 20.0, 40.0):
            above, beside = vt.see_gone(block, p)
            assert 0.0 <= above <= max(block, 0.0)
            assert 0.0 <= beside <= above
            if block <= p[1]:
                assert above == 0.0


def test_the_same_push_gets_the_same_plan() -> None:
    a = vt.see_plan(np.random.default_rng([0, 4, 5000020, 1]))
    b = vt.see_plan(np.random.default_rng([0, 4, 5000020, 1]))
    c = vt.see_plan(np.random.default_rng([0, 4, 5000020, 2]))
    assert a == b and a != c
