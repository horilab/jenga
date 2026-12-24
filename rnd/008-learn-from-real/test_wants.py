"""다음 실물 판에서 얻을 것을 기록에서 뽑는 셈의 시험 (`wants.py`).

사용자 (12-24): "아 이건 진짜 실물데이터가 필요한데 싶으면 그것만 나한테 … 실물데이터좀 모아보자". 목록은 손으로 적지 않고 기록에서
세고 셈한다: 없는 종류가 맨 위에 오고, 트윈이 한 번도 내지 않은 실물 걸음을 가려내야 한다."""

import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import wants  # noqa: E402


def attempt(steps: int, result: str, who: str = "real-rule") -> dict[str, Any]:
    """`real_judge.py tries`가 쓰는 꼴의 시도 하나. 끝이 "cut"이면 손짓이 읽기보다 하나 적다 (물기에서 자른 것)."""
    return {
        "who": who,
        "result": result,
        "reads": [[0.0] * 11] * steps,
        "actions": [0] * (steps - 1 if result == "cut" else steps),
    }


def test_kinds_count_what_the_real_record_holds_and_what_it_never_held() -> None:
    have = wants.kinds([attempt(20, "cut"), attempt(11, "left"), attempt(14, "left")])
    assert have["밀기 걸음"] == 19 + 11 + 14
    assert have["그만둔 끝을 아는 밀기"] == 2
    # 물기에서 자른 시도는 끝을 모른다: 물기 뒤의 끝을 아는 시도는 없다
    assert have["물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"] == 0
    assert have["배운 정책이 둔 시도"] == 0
    assert have["당기기 걸음"] == 0
    more = wants.kinds([attempt(20, "out", who="real-q"), attempt(9, "fell")])
    assert more["물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"] == 2
    assert more["배운 정책이 둔 시도"] == 1


def test_real_steps_the_twin_never_made_are_told_apart_and_the_cell_is_named() -> None:
    rng = np.random.default_rng(0)
    twin = rng.normal(size=(800, 4))
    group = np.repeat(np.arange(80), 10)
    like = rng.normal(size=(30, 4))
    unlike = rng.normal(size=(30, 4))
    unlike[:, 2] += 12.0
    out = wants.outside(np.concatenate([like, unlike]), twin, group, rng)
    # 트윈과 같은 데서 온 걸음은 거의 안이고(문턱이 트윈끼리의 95 % 자리다), 셋째 칸이 멀리 간 걸음은 모두 밖이다
    assert out["far"][30:].all()
    assert out["far"][:30].mean() < 0.3
    assert 0.5 <= out["share"] < 0.65
    assert out["unlike"][0][0] == 2
    assert out["unlike"][0][1] > 0.8


def test_missing_kinds_come_first_and_unrecorded_steps_are_work_on_the_code() -> None:
    have = wants.kinds([attempt(20, "cut"), attempt(11, "left")])
    out = {"share": 0.25, "unlike": [(16, 0.4), (17, 0.05), (11, 0.05)]}
    got = wants.wanted(have, out, {5: 0.2, 9: 0.8}, {9}, (0.05, 0.05))
    run = [w["what"] for w in got if w["from"] == "run"]
    code = [w["what"] for w in got if w["from"] == "code"]
    assert run[0] == "물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"
    assert "5층의 밀기" in run
    assert any("트윈에 없는" in w for w in run)
    assert code == list(wants.PHASELESS)
    # 값 망들이 실물 걸음에서 트윈에서만큼만 갈리면 그 줄은 없다
    assert not any("여러 번" in w for w in run)


def test_what_came_back_from_the_real_run_is_kept() -> None:
    before = {"fit": "v3", "have": {"밀기 걸음": 114, "당기기 걸음": 0}, "gained": []}
    got = wants.gained(before, {"밀기 걸음": 150, "당기기 걸음": 0}, 1.0)
    assert [(g["what"], g["was"], g["now"], g["asked_with"]) for g in got] == [
        ("밀기 걸음", 114, 150, "v3")
    ]
    # 새 데이터 없이 다시 셈해도 앞서 돌아온 것은 남는다
    again = wants.gained(
        {"fit": "v4", "have": {"밀기 걸음": 150}, "gained": got}, {"밀기 걸음": 150}, 2.0
    )
    assert again == got
    assert wants.gained(None, {"밀기 걸음": 150}, 3.0) == []
