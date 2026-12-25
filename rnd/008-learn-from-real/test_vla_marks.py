"""SmolVLA가 그림에서 읽는지 재는 셈의 시험 (`vla_marks.py`).

재는 것은 셋이다: 본 것(위층·옆 블록이 간 양)을 맞게 말하는가, 그림을 바꾸면 말이 그 그림을 따라가는가, 교사와 같은 손짓을 고르는가.
앞의 둘은 "그림을 안 보고도 낼 수 있는 답"(늘 평균, 밀대가 간 깊이만 알고 말하기)과 견줘야 뜻이 있다: 깊이 밀수록 더 끌려가므로
깊이만 알아도 꽤 맞힌다."""

import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import vla_marks as vm  # noqa: E402


def row(push: str, k: int, **cells: Any) -> dict[str, Any]:
    return {"data": "t1", "push": push, "k": k, **cells}


def test_the_tower_seed_is_read_from_the_name_of_a_twin_push() -> None:
    assert vm.tower_seed("laptop-7400003-0") == 7400003
    assert vm.tower_seed("desktop-b-5200010-12") == 5200010
    assert vm.tower_seed("run2-10") is None
    assert vm.tower_seed("hold") is None


def test_every_fifth_tower_is_kept_out_with_all_its_pushes() -> None:
    names = [f"desktop-{5200000 + seed}-{attempt}" for seed in range(10) for attempt in range(3)]
    out = [n for n in names if vm.kept_out(n, 5)]
    assert out == [f"desktop-{s}-{a}" for s in (5200000, 5200005) for a in range(3)]
    # 같은 탑은 기록 폴더가 달라도 같이 빠진다 (같은 씨앗의 탑을 다른 정책이 민 기록)
    assert vm.kept_out("desktop-b-5200005-7", 5)
    assert not vm.kept_out("run2-10", 5)  # 트윈의 이름 꼴이 아니면 빼지 않는다
    assert not any(vm.kept_out(n, 0) for n in names)  # 0이면 아무것도 빼지 않는다


def test_knowing_only_the_depth_says_the_mean_of_the_steps_at_that_depth() -> None:
    at = np.array([1.0, 1.5, 9.0, 9.5, 9.9, 30.0])
    seen = np.array([0.0, 0.2, 4.0, 5.0, np.nan, 7.0])
    by = vm.ByDepth.of(at, seen, width=2.0)
    assert by(np.array([1.2]))[0] == pytest.approx(0.1)
    assert by(np.array([9.1]))[0] == pytest.approx(4.5)  # 못 읽은 걸음은 세지 않는다
    assert (
        by(np.array([5.0]))[0] == pytest.approx(0.1)
    )  # 배운 걸음이 없는 깊이는 가장 가까운 깊이의 것 (4 ~ 6: 0 ~ 2 쪽이 2 칸, 8 ~ 10 쪽이 2 칸 → 앞의 것)
    assert by(np.array([99.0]))[0] == pytest.approx(7.0)
    assert by(np.array([-3.0]))[0] == pytest.approx(0.1)


def test_with_nothing_learned_knowing_the_depth_says_nothing() -> None:
    by = vm.ByDepth.of(np.array([1.0]), np.array([np.nan]))
    assert np.isnan(by(np.array([1.0]))[0])


def reading(follow: float, noise: float = 0.0) -> list[dict[str, Any]]:
    """밀기 하나 12걸음의 표. 위층이 걸음 7부터 1 mm씩 끌려간다. 말한 값은 follow가 1이면 그 그림의 참값이고 0이면 깊이로만 낸 값이다
    (깊이의 반). 그림을 바꾼 짝은 차례를 뒤집은 걸음이다."""
    rng = np.random.default_rng(0)
    seen = [0.0] * 6 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    rows = []
    for t in range(12):
        s = 11 - t
        blind = 0.5 * (t + 1)
        rows.append(
            row(
                "a",
                t + 1,
                at_mm=float(t + 1),
                seen_above_mm=seen[t],
                say_above_mm=follow * seen[t] + (1 - follow) * blind + noise * rng.normal(),
                swapped_seen_above_mm=seen[s],
                swapped_say_above_mm=follow * seen[s] + (1 - follow) * blind + noise * rng.normal(),
            )
        )
    return rows


def test_a_model_that_reads_the_picture_follows_the_swapped_picture() -> None:
    got = vm.said_score(reading(1.0), "above_mm", usual=1.75)
    assert got["mae_mm"] == pytest.approx(0.0)
    assert got["usual_mae_mm"] == pytest.approx(
        np.abs(np.array([0.0] * 6 + [1, 2, 3, 4, 5, 6]) - 1.75).mean()
    )
    assert got["follows"] == pytest.approx(1.0)
    assert got["slope"] == pytest.approx(1.0)
    # 짝의 참값이 1 mm 넘게 다른 걸음만 센다: 걸음 1 ~ 5는 짝(12 ~ 8)과 2 ~ 6 mm 다르고, 6은 짝(7)과 1 mm라 빠진다
    assert got["follows_of"] == 10


def test_a_model_that_goes_by_the_depth_alone_does_not_follow_the_picture() -> None:
    got = vm.said_score(reading(0.0), "above_mm", usual=1.75)
    assert got["follows"] == pytest.approx(0.0)
    assert got["slope"] == pytest.approx(0.0)
    assert got["mae_mm"] > 1.0


def test_half_following_gives_half_the_slope() -> None:
    got = vm.said_score(reading(0.5, noise=0.05), "above_mm", usual=1.75)
    assert got["slope"] == pytest.approx(0.5, abs=0.05)
    assert got["follows"] > 0.9  # 반만 따라가도 바꾼 그림 쪽으로는 간다


def test_knowing_the_depth_is_scored_next_to_the_model() -> None:
    rows = reading(1.0)
    by = vm.ByDepth.of(
        np.array([r["at_mm"] for r in rows]),
        np.array([r["seen_above_mm"] for r in rows]),
        width=4.0,
    )
    got = vm.said_score(rows, "above_mm", usual=1.75, by_depth=by)
    # 깊이 4 mm 칸마다의 평균: (0, 0, 0 | 0, 0, 0, 1 | 2, 3, 4, 5 | 6) → 칸 안에서 벌어진 만큼 틀린다
    assert 0.3 < got["depth_mae_mm"] < got["usual_mae_mm"]


def test_steps_without_the_truth_are_not_scored() -> None:
    rows = reading(1.0)
    rows[0]["seen_above_mm"] = float("nan")
    rows[11]["swapped_seen_above_mm"] = float("nan")
    rows[3]["say_above_mm"] = 99.0
    rows[3]["seen_above_mm"] = float("nan")
    got = vm.said_score(rows, "above_mm", usual=1.75)
    assert got["steps"] == 10
    assert got["mae_mm"] == pytest.approx(0.0)
    assert vm.said_score([], "above_mm", usual=0.0)["steps"] == 0
    assert vm.said_score([], "above_mm", usual=0.0)["mae_mm"] is None


def judged(right: list[bool]) -> list[dict[str, Any]]:
    """걸음마다 답은 밀기(real_stop 0)이고, 맞힌 걸음은 그만의 몫 0, 틀린 걸음은 1인 표."""
    return [
        row("a", k + 1, real_stop=0, stop_share=0.0 if ok else 1.0) for k, ok in enumerate(right)
    ]


def test_two_models_are_compared_on_the_same_steps() -> None:
    a = judged([True] * 10 + [False] * 2 + [True] * 5)
    b = judged([False] * 10 + [True] * 2 + [True] * 5)
    got = vm.paired(a, b)
    assert (got["steps"], got["only_a"], got["only_b"]) == (17, 10, 2)
    # 한쪽만 맞힌 12걸음 가운데 2걸음 아래가 한쪽에 몰릴 몫의 두 배: 2 × (1 + 12 + 66) / 4096
    assert got["p"] == pytest.approx(2 * 79 / 4096)
    assert vm.paired(a, a)["p"] == 1.0


def test_tables_of_different_steps_are_not_compared() -> None:
    a = judged([True, False, True])
    with pytest.raises(ValueError, match="걸음"):
        vm.paired(a, a[:2])
    other = [dict(r, data="t2") for r in a]
    with pytest.raises(ValueError, match="걸음"):
        vm.paired(a, other)  # 이름이 같아도 다른 데이터셋의 밀기다


def test_a_written_table_is_read_back_as_numbers(tmp_path: Path) -> None:
    rows = [
        row("laptop-7400003-0", 1, at_mm=1.5, real_stop=0, say_above_mm=float("nan")),
        row("laptop-7400003-0", 2, at_mm=2.5, real_stop=1, say_above_mm=0.25),
    ]
    file = tmp_path / "held.csv"
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    back = vm.read_table(file)
    assert [r["push"] for r in back] == ["laptop-7400003-0"] * 2
    assert [r["k"] for r in back] == [1, 2]
    assert back[1]["at_mm"] == 2.5 and back[1]["real_stop"] == 1
    assert np.isnan(back[0]["say_above_mm"]) and back[1]["say_above_mm"] == 0.25
