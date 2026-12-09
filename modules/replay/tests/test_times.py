"""판 뒤 숫자 (times.block_times): 탑에 뗄 때마다 블록 하나로 자르고, 물음마다의 ask·reply 시각 차를 몫에 더한다."""

import pytest

from horilab_msgs import StepRecord
from jenga_replay.times import block_times


def records(*steps: tuple[str, int, int], placed_at: list[int]) -> list[StepRecord]:
    """(물음, ask 시각, reply 시각) 차례와, 놓은 시도 기록을 남기는 시각들 [ms]. 물음은 하나씩 차례로 돈다. 떼기는
    steps에 준다."""
    attempt = {"outcome": "placed", "measured": {"rise_mm": 0.2}}
    items = [(t0, t1, kind, None) for kind, t0, t1 in steps]
    items += [(t, t, "Attempt", attempt) for t in placed_at]
    out: list[StepRecord] = []
    for n, (t0, t1, kind, body) in enumerate(sorted(items, key=lambda i: i[0]), start=1):
        out.append(StepRecord(n=n, phase="ask", type=kind, body=body, t=t0))
        out.append(StepRecord(n=n, phase="reply", type="Done", t=t1))
    return out


def test_each_placed_attempt_closes_a_block_and_its_parts_add_up() -> None:
    rows = block_times(
        records(
            ("JudgeRequest", 0, 100),
            ("PathTo", 100, 2100),
            ("Look", 2200, 2400),
            ("GuardedLine", 2400, 3400),
            ("Detach", 3400, 3500),
            ("PathTo", 4000, 5000),
            ("Detach", 5000, 5500),
            placed_at=[3600],
        )
    )
    first, second = rows
    assert first["total_s"] == pytest.approx(3.5)
    assert (first["판단"], first["관절 이동"], first["보기"], first["직선"]) == (0.1, 2.0, 0.2, 1.0)
    assert first["물음 사이"] == pytest.approx(0.1)
    assert first["measured"] == {"rise_mm": 0.2}
    # 막혀 든 채 다시 놓은 블록은 시도 기록이 없어도 센다
    assert second["total_s"] == pytest.approx(2.0) and second["관절 이동"] == pytest.approx(1.0)
    assert second["measured"] == {}
