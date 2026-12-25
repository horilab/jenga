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


def test_knowing_the_state_says_the_mean_of_the_nearest_learned_steps() -> None:
    # 칸 둘(밀대 깊이, 휨): 깊이가 같아도 휨이 다르면 먼 걸음이다
    state = np.array([[1.0, 0.0], [1.2, 0.0], [9.0, 0.0], [9.2, 0.0], [9.1, 5.0]])
    seen = np.array([0.0, 0.2, 4.0, 5.0, 100.0])
    by = vm.ByState.of(state, seen, near=2)
    assert by(np.array([[1.1, 0.0]]))[0] == pytest.approx(0.1)
    assert by(np.array([[9.1, 0.0]]))[0] == pytest.approx(4.5)
    assert by(np.array([[9.02, 5.0]]))[0] == pytest.approx((100.0 + 4.0) / 2)  # 가장 가까운 둘
    assert np.isnan(by(np.array([[np.nan, 0.0]]))[0])  # 상태를 모르면 말하지 못한다


def test_knowing_the_state_weighs_each_cell_by_its_spread() -> None:
    # 깊이는 0 ~ 40 mm, 휨은 0 ~ 1 mm로 벌어져 있다: 휨 0.5 mm 차이는 깊이 2 mm 차이보다 멀다
    rng = np.random.default_rng(0)
    state = np.column_stack([rng.uniform(0, 40, 400), rng.uniform(0, 1, 400)])
    seen = np.where(state[:, 1] > 0.5, 6.0, 0.0)  # 휨이 큰 걸음에서만 위층이 끌려간다
    by = vm.ByState.of(state, seen, near=10)
    assert by(np.array([[20.0, 0.9]]))[0] == pytest.approx(6.0)
    assert by(np.array([[20.0, 0.1]]))[0] == pytest.approx(0.0)


def test_steps_not_learned_from_and_cells_that_never_change_are_left_out() -> None:
    state = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [np.nan, 7.0]])
    seen = np.array(
        [1.0, np.nan, 3.0, 9.0]
    )  # 참값을 모르는 걸음과 상태를 모르는 걸음은 배운 걸음이 아니다
    by = vm.ByState.of(state, seen, near=10)
    assert by(np.array([[2.0, 7.0]]))[0] == pytest.approx(2.0)  # 이웃이 모자라면 있는 만큼
    assert np.isnan(vm.ByState.of(state[:0], seen[:0])(np.array([[2.0, 7.0]]))[0])


def with_state(seen: list[float], say: list[float], flex: list[float]) -> list[dict[str, Any]]:
    """같은 깊이의 걸음들: 휨, 위층의 참값, 모델이 말한 값."""
    return [
        row("a", k + 1, at_mm=10.0, flex_mm=f, layer=7, index=0, seen_above_mm=v, say_above_mm=w)
        for k, (v, w, f) in enumerate(zip(seen, say, flex, strict=True))
    ]


CELLS = ("at_mm", "flex_mm", "layer", "index")


def learned_by_flex() -> Any:
    """배운 걸음: 휨이 0이면 위층이 가만히 있고, 휨이 1이면 2 mm나 6 mm 끌려간다 (휨만으로는 둘을 못 가른다: 평균 4)."""
    state = np.array([[10.0, f, 7.0, 0.0] for f in [0.0] * 10 + [1.0] * 10])
    seen = np.array([0.0] * 10 + [2.0, 6.0] * 5)
    return vm.ByState.of(state, seen, near=10)


def test_the_model_is_scored_against_knowing_the_state() -> None:
    # 휨이 1인 걸음에서 그림을 읽는 모델은 2와 6을 가르고, 상태만 아는 셈은 늘 4를 말한다
    seen = [0.0] * 20 + [2.0, 6.0] * 10
    rows = with_state(seen, seen, [0.0] * 20 + [1.0] * 20)
    got = vm.said_score(rows, "above_mm", usual=2.0, by_state=learned_by_flex(), state_cells=CELLS)
    assert got["mae_mm"] == pytest.approx(0.0)
    assert got["state_mae_mm"] == pytest.approx(1.0)  # 40걸음 가운데 20걸음에서 2 mm씩 틀린다
    assert got["state_gain_mm"] == pytest.approx(1.0)
    assert got["state_gain_low_mm"] > 0.5  # 다시 뽑아도 모델이 낫다
    # 위층이 1 mm 넘게 끌려간 걸음만: 판단이 갈리는 걸음이다
    assert got["moved_steps"] == 20
    assert got["moved_mae_mm"] == pytest.approx(0.0)
    assert got["moved_state_mae_mm"] == pytest.approx(2.0)


def test_a_model_no_better_than_the_state_gains_nothing() -> None:
    seen = [0.0] * 20 + [2.0, 6.0] * 10
    say = [0.0] * 20 + [4.0] * 20  # 모델도 휨만 보고 말한다
    rows = with_state(seen, say, [0.0] * 20 + [1.0] * 20)
    got = vm.said_score(rows, "above_mm", usual=2.0, by_state=learned_by_flex(), state_cells=CELLS)
    assert got["state_gain_mm"] == pytest.approx(0.0)
    assert got["state_gain_low_mm"] <= 0.0
    # 두 걸음에서만 낫고 나머지에서 조금씩 못하면, 평균은 나아도 다시 뽑으면 뒤집힌다
    say = [0.05] * 20 + [4.0] * 18 + [2.0, 6.0]
    rows = with_state(seen, say, [0.0] * 20 + [1.0] * 20)
    got = vm.said_score(rows, "above_mm", usual=2.0, by_state=learned_by_flex(), state_cells=CELLS)
    assert got["state_gain_mm"] == pytest.approx((2 * 2.0 - 20 * 0.05) / 40)
    assert got["state_gain_low_mm"] < 0.0


def test_a_table_without_the_state_is_not_scored_against_it() -> None:
    got = vm.said_score(
        reading(1.0), "above_mm", usual=1.75, by_state=learned_by_flex(), state_cells=CELLS
    )
    assert got["state_mae_mm"] is None and got["state_gain_mm"] is None
    assert got["mae_mm"] == pytest.approx(0.0)
    assert vm.said_score(reading(1.0), "above_mm", usual=1.75)["state_mae_mm"] is None


def stepped(push: list[str], kind: list[int], at: list[float], seen: list[float]) -> Any:
    """걸음마다의 밀기, 꼴(층과 칸), 밀대 깊이, 참값에서 짝을 찾는다."""
    return vm.partners(np.array(push), np.array(kind), np.array(at), np.array(seen)).tolist()


def test_a_partner_is_a_step_of_another_push_of_the_same_kind_at_the_same_depth() -> None:
    #       걸음 0   1(같은 밀기) 2(참값이 같다) 3(깊이가 멀다) 4(다른 층)  5(짝)
    push = ["a", "a", "b", "b", "c", "b"]
    kind = [71, 71, 71, 71, 81, 71]
    at = [5.0, 5.2, 5.1, 7.0, 5.0, 5.4]
    seen = [0.0, 4.0, 0.5, 9.0, 8.0, 6.0]
    got = stepped(push, kind, at, seen)
    assert got[0] == 5
    assert got[5] == 1  # 밀기 a의 두 걸음(깊이 5.0과 5.2) 가운데 깊이가 가까운 쪽
    assert got[4] == -1  # 같은 층의 다른 밀기가 없다


def test_the_partner_is_the_nearest_in_depth_then_the_most_different() -> None:
    push = ["a", "b", "b", "c", "c"]
    kind = [0] * 5
    at = [10.0, 10.75, 10.25, 9.75, 10.25]
    seen = [0.0, 12.0, 2.0, 3.0, 2.0]
    assert stepped(push, kind, at, seen)[0] == 3  # 깊이 차 0.25가 셋 → 참값이 가장 다른 것
    seen[3] = 2.0
    assert stepped(push, kind, at, seen)[0] == 2  # 다 같으면 앞선 것
    at[1] = 10.0
    assert stepped(push, kind, at, seen)[0] == 1  # 깊이가 더 가까운 것이 먼저다


def test_a_step_without_the_truth_has_no_partner_and_is_no_partner() -> None:
    push = ["a", "b", "c"]
    kind = [0, 0, 0]
    at = [5.0, 5.0, 5.3]
    seen = [0.0, float("nan"), 3.0]
    assert stepped(push, kind, at, seen) == [2, -1, 0]
    assert stepped(push, kind, [5.0, 5.0, float("nan")], [0.0, 2.0, 3.0]) == [1, 0, -1]
    assert stepped([], [], [], []) == []


def two_pushes(model: Any) -> list[dict[str, Any]]:
    """같은 층을 민 두 밀기 12걸음씩의 표. 깊이는 둘 다 1 ~ 12 mm이고, a는 위층이 가만히 있고 b는 깊이 6 mm 뒤로 1 mm씩 끌려간다.
    model(깊이, 그림의 참값)이 말한 값이다. 그림을 바꾼 짝은 둘이다: 같은 밀기의 차례를 뒤집은 걸음(swapped)과, 다른 밀기의 깊이가
    같은 걸음(across)."""
    seen = {"a": [0.0] * 12, "b": [max(0.0, t + 1 - 6.0) for t in range(12)]}
    rows = []
    for push, other in (("a", "b"), ("b", "a")):
        for t in range(12):
            s = 11 - t
            at = float(t + 1)
            rows.append(
                row(
                    push,
                    t + 1,
                    at_mm=at,
                    seen_above_mm=seen[push][t],
                    say_above_mm=model(at, seen[push][t]),
                    swapped_seen_above_mm=seen[push][s],
                    swapped_say_above_mm=model(at, seen[push][s]),
                    across_push=other,
                    across_k=t + 1,
                    across_seen_above_mm=seen[other][t],
                    across_say_above_mm=model(at, seen[other][t]),
                )
            )
    return rows


def test_a_model_that_reads_the_picture_follows_the_picture_of_another_push() -> None:
    got = vm.said_score(two_pushes(lambda at, seen: seen), "above_mm", usual=1.0)
    assert got["across_follows"] == pytest.approx(1.0)
    assert got["across_slope"] == pytest.approx(1.0)
    # 두 밀기의 참값이 1 mm 넘게 다른 걸음만: 깊이 8 ~ 12 mm의 다섯 걸음씩
    assert got["across_follows_of"] == 10


def test_a_model_that_goes_by_the_depth_alone_does_not_follow_another_push() -> None:
    got = vm.said_score(two_pushes(lambda at, seen: 0.25 * at), "above_mm", usual=1.0)
    assert got["across_follows"] == pytest.approx(0.0)
    assert got["across_slope"] == pytest.approx(0.0)


def test_knowing_the_tool_has_not_reached_yet_is_not_held_against_the_model() -> None:
    """위층은 미는 블록보다 더 갈 수 없다. 그것을 아는 모델은 그림을 다 읽어도, 밀대가 아직 얕은 상태에 깊이 민 걸음의 그림을
    넣으면 그 그림을 따라가지 않는다 (같은 밀기의 걸음끼리 바꾸면 상태의 깊이와 그림이 어긋난다). 깊이가 같은 다른 밀기의
    그림으로 바꾸면 어긋나지 않는다."""

    def model(at: float, seen: float) -> float:
        return min(seen, max(0.0, at - 4.0))

    got = vm.said_score(two_pushes(model), "above_mm", usual=1.0)
    assert got["mae_mm"] == pytest.approx(0.0)
    assert got["slope"] < 0.7
    assert got["across_slope"] == pytest.approx(1.0)
    assert got["across_follows"] == pytest.approx(1.0)


def test_a_table_without_another_push_has_no_across_score() -> None:
    got = vm.said_score(reading(1.0), "above_mm", usual=1.75)
    assert got["across_follows"] is None
    assert got["across_slope"] is None
    assert got["across_follows_of"] == 0
    rows = two_pushes(lambda at, seen: seen)
    for r in rows[12:]:  # 밀기 b의 걸음은 짝이 없다 (표에는 빈 칸으로 적힌다)
        r["across_push"] = ""
        r["across_seen_above_mm"] = r["across_say_above_mm"] = float("nan")
    assert vm.said_score(rows, "above_mm", usual=1.0)["across_follows_of"] == 5


def test_an_empty_cell_is_an_unknown_one() -> None:
    # 표를 쓰기 전의 줄(`vla_fit.table_of`)은 짝이 없는 걸음의 칸을 빈 글로 둔다: 그 줄로 바로 점수를 낸다
    got = vm.column([{"a": ""}, {"a": "1.5"}, {}, {"a": None}, {"a": 2}], "a")
    assert np.isnan(got[[0, 2, 3]]).all()
    assert got[[1, 4]].tolist() == [1.5, 2.0]
    rows = two_pushes(lambda at, seen: seen)
    for r in rows[12:]:
        r["across_push"] = ""
        r["across_seen_above_mm"] = r["across_say_above_mm"] = ""
    assert vm.said_score(rows, "above_mm", usual=1.0)["across_follows_of"] == 5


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
    rows[0] |= {"across_data": "", "across_push": "", "across_k": ""}
    rows[1] |= {"across_data": "t1", "across_push": "7400008", "across_k": 3}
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
    # 짝의 이름은 숫자처럼 보여도 글이고, 짝이 없으면 빈 글이다
    assert (back[1]["across_data"], back[1]["across_push"], back[1]["across_k"]) == (
        "t1",
        "7400008",
        3,
    )
    assert back[0]["across_push"] == "" and np.isnan(back[0]["across_k"])
