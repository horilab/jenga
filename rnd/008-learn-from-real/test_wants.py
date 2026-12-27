"""다음 실물 판에서 얻을 것을 기록에서 뽑는 셈의 시험 (`wants.py`).

사용자 (12-24): "아 이건 진짜 실물데이터가 필요한데 싶으면 그것만 나한테 … 실물데이터좀 모아보자". 목록은 손으로 적지 않고 기록에서
세고 셈한다: 없는 종류가 맨 위에 오고, 트윈이 한 번도 내지 않은 실물 걸음을 가려내야 한다."""

import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import senses as sn  # noqa: E402
import wants  # noqa: E402


def attempt(steps: int, result: str, who: str = "real-rule", game: str = "g1") -> dict[str, Any]:
    """`real_judge.py tries`가 쓰는 꼴의 시도 하나. 끝이 "cut"이면 손짓이 읽기보다 하나 적다 (물기에서 자른 것)."""
    return {
        "game": game,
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
    assert have["당기기 걸음"] == 0 and have["탑 위에 놓기"] == 0 and have["옆에서 본 걸음"] == 0
    # 판의 글 기록에서 되읽은 당기기와 놓기가 있으면 센다
    pulls = [{"steps": [{}, {}, {}]}, {"steps": [{}]}]
    with_notes = wants.kinds([attempt(20, "cut")], pulls, [{"end": "placed"}])
    assert (with_notes["당기기 걸음"], with_notes["탑 위에 놓기"]) == (4, 1)
    more = wants.kinds([attempt(20, "out", who="real-q"), attempt(9, "fell")])
    assert more["물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"] == 2
    assert more["배운 정책이 둔 시도"] == 1


def test_pull_gestures_in_a_try_are_not_counted_as_push_steps() -> None:
    """12-25부터 시도에 당기기 단계가 붙는다 (`real_judge.tries_of`): 그 손짓은 밀기 걸음이 아니다."""
    pulled = {**attempt(9, "out"), "actions": [0, 1, 1, 2, 4, 4, 5, 7, 7]}
    have = wants.kinds([pulled, attempt(11, "left")])
    assert have["밀기 걸음"] == 4 + 11
    assert have["물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"] == 1


def test_taps_are_real_push_steps_but_not_pushes_the_policy_gave_up() -> None:
    """톡 쳐 본 것은 실물 밀기 걸음이다. 그만둔 것은 톡의 차례라서, "그만둔 끝을 아는 밀기"에는 세지 않고 따로 센다."""
    tap = {**attempt(4, "left", who="real-tap"), "tap": True}
    have = wants.kinds([attempt(11, "left"), tap, tap])
    assert have["밀기 걸음"] == 11 + 4 + 4
    assert have["그만둔 끝을 아는 밀기"] == 1
    assert have["톡 쳐 본 블록"] == 2
    # 톡이 없던 기록에는 그 줄이 없다: "하나도 없는 종류"로 청하지 않는다 (톡은 켜고 끄는 것이다)
    assert "톡 쳐 본 블록" not in wants.kinds([attempt(11, "left")])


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


def test_steps_the_net_was_taught_on_are_steps_the_twin_makes() -> None:
    """12-27: 무너진 실물 밀기(블록이 위층을 통째로 업고 감)가 "트윈 밖"으로 세어졌다. 값 망이 둔 판에는 없지만(일찍 그만둔다) 그 값 망이
    배운 트윈 기록에는 있는 밀기다: 트윈이 못 내는 실물이 아니다."""
    rng = np.random.default_rng(0)

    def played(n: int, tries: int, far: float = 0.0) -> dict[str, Any]:
        x = rng.normal(size=(n, sn.SIZE))
        x[:, 11] += far  # 위층이 간 양
        pulls = np.arange(n) % 10 == 9
        return {
            "x": x,
            "a": np.where(pulls, 4, 0),
            "group": np.repeat(np.arange(tries), n // tries),
        }

    own, taught = played(800, 80), played(800, 80, far=12.0)
    real = played(40, 4, far=12.0)["x"][:, wants.PUSH]
    x, group = wants.push_steps(own)
    assert len(x) == 720 and wants.outside(real, x, group, rng)["share"] > 0.9
    x, group = wants.push_steps(own, taught)
    assert len(x) == 1440 and len(np.unique(group)) == 160  # 시도의 번호가 겹치지 않는다
    assert wants.outside(real, x, group, rng)["share"] < 0.3


def test_what_the_twin_can_do_is_counted_over_everything_the_net_was_taught_on() -> None:
    """실물 판 프로그램이 당긴 판은 물기에서 잘려 당기기 걸음이 없다 (`extract_fit.dataset`): 배운 기록에 당기기가 있으면 트윈에 없는 일이
    아니다."""
    games = {"a": np.array([0, 1, 2]), "meta": [{"result": "out"}]}
    learned = {"a": np.array([0, 2, 5, 6]), "meta": [{"result": "fell"}, {}]}
    assert wants.twin_kinds(games)["당기기 걸음"] == 0
    both = wants.twin_kinds(games, learned)
    assert (both["밀기 걸음"], both["당기기 걸음"], both["탑 위에 놓기"]) == (5, 2, 0)


def test_missing_kinds_come_first_and_unrecorded_steps_are_work_on_the_code() -> None:
    have = wants.kinds([attempt(20, "cut"), attempt(11, "left")])
    out = {"share": 0.25, "unlike": [(16, 0.4), (17, 0.05), (11, 0.05)]}
    twin_have = {"밀기 걸음": 9000, "당기기 걸음": 2000, "탑 위에 놓기": 0}
    got = wants.wanted(have, out, {5: 0.2, 9: 0.8}, {9}, (0.05, 0.05), twin_have)
    run = [w["what"] for w in got if w["from"] == "run"]
    code = [w["what"] for w in got if w["from"] == "code"]
    assert run[0] == "물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도"
    assert "5층의 밀기" in run
    assert any("트윈에 없는" in w for w in run)
    # 당기기는 지금 프로그램으로 판을 하면 글 기록에 남는다: 실물 판에서 얻을 것이다
    assert "당기기 걸음" in run
    # 옆에서 보기는 실물 프로그램에 없는 걸음이고, 놓기는 트윈에 없는 일이다: 둘 다 실물 판으로는 못 얻는다
    assert code == list(wants.PHASELESS) == ["옆에서 본 걸음"]
    assert [w["what"] for w in got if w["from"] == "twin"] == ["탑 위에 놓기"]
    assert "탑 위에 놓기" not in run
    # 값 망들이 실물 걸음에서 트윈에서만큼만 갈리면 그 줄은 없다
    assert not any("여러 번" in w for w in run)


def test_what_came_back_from_the_real_run_is_kept() -> None:
    old = [attempt(20, "cut", game="g1"), attempt(11, "left", game="g1")]
    before = {"fit": "v3", "games": ["g1"], "gained": []}
    new = [attempt(8, "out", who="real-q", game="g2")]
    pulls = [{"game": "g2", "steps": [{}, {}]}]
    got = wants.gained(before, (old + new, pulls, []), 1.0)
    assert [(g["what"], g["was"], g["now"], g["asked_with"]) for g in got] == [
        ("밀기 걸음", 30, 38, "v3"),
        ("물기 뒤의 끝(빼냄, 무너짐, 놓음)을 아는 시도", 0, 1, "v3"),
        ("배운 정책이 둔 시도", 0, 1, "v3"),
        ("당기기 걸음", 0, 2, "v3"),
    ]
    assert got[0]["games"] == ["g2"]
    # 새 판 없이 다시 셈하면 앞서 돌아온 것만 남는다
    again = wants.gained(
        {"fit": "v4", "games": ["g1", "g2"], "gained": got}, (old + new, pulls, []), 2.0
    )
    assert again == got
    # 같은 판을 세는 법이 달라져 수가 늘어난 것은 들어온 것이 아니다 (옛 판의 글 기록에서 놓기를 새로 읽었다)
    recount = wants.gained(before, (old, [], [{"game": "g1", "end": "placed"}]), 3.0)
    assert recount == []
    # 본 판이 안 적힌 옛 목록은 바탕으로만 삼는다
    assert wants.gained({"fit": "v3", "have": {"밀기 걸음": 5}}, (old + new, pulls, []), 4.0) == []
    assert wants.gained(None, (old, [], []), 5.0) == []


def test_real_pull_steps_are_compared_with_the_twin_pull_steps() -> None:
    """실물 당기기 걸음이 트윈의 당기기 걸음 범위 안인지는 당기기 걸음끼리, 당기기 칸으로만 견준다: 트윈이 내지 않는 걸음(여기서는 손을
    훨씬 많이 낮춘 것)이 몇이고 어느 칸이 다른지 낸다. 그런 걸음에서는 값 망의 당기기 판단을 믿을 수 없다."""
    rng = np.random.default_rng(0)

    def steps(n: int, pull: bool, low: float = 0.0) -> dict[str, Any]:
        x = rng.normal(size=(n, sn.SIZE))
        x[:, sn.SIZE - 1] += low  # 마지막 칸: 손을 낮춘 양
        return {"x": x, "a": np.full(n, 4 if pull else 0)}

    twin = [steps(400, True), steps(400, False)]
    d = {
        "x": np.concatenate([t["x"] for t in twin]),
        "a": np.concatenate([t["a"] for t in twin]),
        "group": np.repeat(np.arange(80), 10),
    }
    pushes = steps(30, False, low=12.0)  # 밀기 걸음은 견주지 않는다
    out = wants.pull_outside([steps(20, True), steps(20, True, low=12.0), pushes], d, rng)
    assert out is not None and (out["steps"], out["twin_steps"]) == (40, 400)
    assert 0.45 <= out["share"] <= 0.65
    assert out["unlike"][0][0] == "손을 낮춘 양" and out["unlike"][0][1] > 0.8
    assert wants.pull_outside([pushes], d, rng) is None  # 실물 당기기 걸음이 없다


def test_real_pulls_are_laid_beside_straight_twin_pulls_read_through_real_eyes(
    tmp_path: Path,
) -> None:
    """실물 판 프로그램은 옆에서 보지 않고 바로 물고, 당기는 동안 걸음마다 위아래 층이 따라온 양만 읽는다. 그렇게 돈 트윈의 판이
    있으면 실물 당기기 걸음은 그 판을 실물 눈으로 읽은 것과 견준다. 없으면 견줄 탑의 판(옆에서 보고 문 것) 그대로다."""
    import json

    import extract as ex
    from test_senses_eyes import tried

    d = {"x": np.zeros((0, sn.SIZE)), "a": np.zeros(0, dtype=np.int64)}
    got, kind = wants.pull_twin([str(tmp_path / "none")], d, 1, sn.Reward())
    assert got is d and kind == "looked"
    rows, meta = tried(straight=True)
    np.savez(
        tmp_path / "part-0000001.npz",
        rows=rows.astype(np.float32),
        first=np.array([0, len(rows)]),
        cols=json.dumps(ex.COLS),
        meta=json.dumps([meta]),
    )
    got, kind = wants.pull_twin([str(tmp_path / "none"), str(tmp_path)], d, 1, sn.Reward())
    assert kind == "straight"
    pulling = got["a"] >= wants.PUSH_ACTIONS
    assert pulling.sum() == 4
    assert (got["x"][pulling][:, 36] == 0.0).all()  # 옆 블록 칸: 실물 눈은 당기는 동안 재지 않는다
