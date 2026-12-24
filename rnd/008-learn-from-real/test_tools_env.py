"""도구 골라 쓰기 환경의 시험 (`tools_env.py`).

가장 중요한 것은 첫째다: 실물 밀대를 골라 민 시도가 `extract.py`의 같은 씨앗 시도와 숫자까지 같아야, 도구를 넣으면서 앞서 재고 배운
환경을 바꾸지 않은 것이다. 같은 프로세스에서 둘 다 돌려 견주므로 mujoco의 판이 달라도 지켜진다."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import relive as rl  # noqa: E402
import senses as sn  # noqa: E402
import tools_env as te  # noqa: E402
import tools_fit as tf  # noqa: E402
import tower_world as tw  # noqa: E402

SLOT, WORLD = (8, 0), "ends-grip"


def tower(seed: int = 900001) -> tw.Tower:
    return tw.draw_real(np.random.default_rng(seed), rl.WORLDS[WORLD][0])


def attempt(seed: int = 900001) -> te.ToolAttempt:
    return te.ToolAttempt(
        tower(seed),
        SLOT,
        1.0,
        np.random.default_rng([seed, 8]),
        WORLD,
        ex.Traces.load(),
        spare=np.random.default_rng([seed, 11]),
    )


def test_the_real_stick_gives_the_same_attempt_as_extract() -> None:
    seed = 900001
    old = ex.Attempt(
        tower(seed), SLOT, 1.0, np.random.default_rng([seed, 8]), WORLD, ex.Traces.load()
    )
    new = attempt(seed)
    new.step(te.TAKE[te.REAL])
    for action in (ex.PUSH1, ex.PUSH4, ex.PUSH1, ex.PUSH4, ex.PUSH1, ex.LEAVE):
        old.step(action)
        new.step(action)
    a, b = old.pack(), new.pack()
    # 도구를 고르는 줄 하나가 앞에 더 있고, 손짓과 고를 수 있는 손짓의 칸만 다르다
    keep = [i for i, c in enumerate(ex.COLS) if c not in ("action", "mask")]
    np.testing.assert_array_equal(a["rows"][:, keep], b["rows"][1:][:, keep])
    np.testing.assert_array_equal(a["reads"], b["reads"][1:])
    np.testing.assert_array_equal(a["poses"], b["poses"][1:])
    assert a["meta"]["result"] == b["meta"]["result"] == "left"
    assert a["meta"]["hidden"] == b["meta"]["hidden"]
    assert b["meta"]["tool"] == te.REAL


def test_the_stiffness_comes_from_the_shape_of_the_leaves() -> None:
    # 실물 밀대(판 0.8 × 8 × 44, PLA 3 GPa)의 셈은 0.29 N/mm다 (갈래 007 spec)
    assert te.TOOLS[te.REAL].stiffness == pytest.approx(290.0, rel=0.02)
    assert te.TOOLS[te.REAL].ratio == pytest.approx(1.0)
    # 판이 길면 무르고, 두껍고 짧으면 굳다
    assert te.TOOLS["feeler"].stiffness < 150.0
    assert te.TOOLS["stiff"].stiffness > 2000.0


def test_an_attempt_begins_by_choosing_a_tool_and_nothing_else() -> None:
    at = attempt()
    m = at.mask()
    assert len(m) == te.ACTIONS
    assert set(np.flatnonzero(m)) == set(te.TAKE.values())
    at.step(te.TAKE["wide"])
    m = at.mask()
    assert m[ex.PUSH1] and m[ex.LEAVE] and not m[ex.GRIP]
    assert not m[te.TAKE["wide"]], "든 도구를 다시 집지 않는다"
    assert at.pack()["meta"]["tool"] == "wide"


@pytest.mark.parametrize("name", list(te.TOOLS))
def test_a_tool_enters_the_physics_only_by_its_shape_stiffness_and_friction(name: str) -> None:
    at = attempt()
    at.step(te.TAKE[name])
    spec, model = te.TOOLS[name], at.w.model
    tip = model.geom("tip")
    assert tip.size[1] == pytest.approx(spec.wide_mm / 2e3)
    assert tip.size[2] == pytest.approx(spec.high_mm / 2e3)
    flex = model.joint("flex")
    assert flex.stiffness[0] == pytest.approx(at.t.spring * spec.ratio, rel=1e-4)
    assert float(np.ptp(flex.range)) == pytest.approx(2e-3 * spec.stop_mm)
    want = at.t.friction if spec.rub is None else spec.rub
    assert tip.friction[0] == pytest.approx(want, rel=1e-4)


def test_changing_the_tool_midway_goes_on_with_the_same_block() -> None:
    at = attempt()
    at.step(te.TAKE[te.REAL])
    for action in (ex.PUSH4, ex.PUSH4, ex.PUSH4):
        at.step(action)
    out, start = at.value("block"), at.start
    assert out > 3.0
    at.step(te.TAKE["stiff"])
    assert at.start is start and at.phase == ex.PUSHING
    # 물러났다 다시 다가가는 동안 블록은 제자리에 있고, 보낸 자리는 블록이 나온 만큼에서 다시 센다
    assert at.value("block") == pytest.approx(out, abs=0.7)
    assert at.sent == pytest.approx(out, abs=1.0)
    at.step(ex.PUSH4)
    at.step(ex.PUSH4)
    assert at.value("block") > out + 2.0
    meta = at.pack()["meta"]
    assert meta["tools"] == [te.REAL, "stiff"] and meta["tool"] == te.REAL
    assert meta["pushes"] == 5


def test_the_plate_pushes_dragged_layers_back() -> None:
    at = attempt()
    at.step(te.TAKE[te.REAL])
    # 위층들이 6 mm 끌려 나온 것으로 둔다: 처음 자리를 그만큼 뒤로 적는다
    for s in at.start:
        if s[0] > at.layer:
            at.start[s] = at.start[s].copy()
            at.start[s][:3, 3] -= at.u * 0.006
    at.phase = ex.LOOKING
    at.w = tw.World(at.t, frozen=at.frozen, contact_s=at.contact_s)
    at._note(ex.GRIP)
    assert at.value("over") == pytest.approx(6.0, abs=0.3)
    assert at.mask()[te.TUCK]
    at.step(te.TUCK)
    assert at.phase == ex.LOOKING and not at.done
    # 판의 자리 틀림과 팔의 무름만큼은 남는다: 다 돌아오지는 않아도 끌려 나온 양이 뚜렷이 준다
    assert at.value("over") < 4.0
    assert at.value("down") == 0


def test_features_tell_the_tool_and_keep_the_old_cells() -> None:
    at = attempt()
    x = te.features(np.asarray(at.reads), at.acts, at.layer, at.slot[1], at.scene)
    assert x.shape == (te.SIZE,) and x[sn.SIZE] == 1.0
    at.step(te.TAKE["feeler"])
    for _ in range(4):
        at.step(ex.PUSH1)
    reads = np.asarray(at.reads)
    x = te.features(reads, at.acts, at.layer, at.slot[1], at.scene)
    np.testing.assert_array_equal(x[: sn.SIZE], sn.features(reads[1:], at.layer, at.slot[1]))
    held = x[sn.SIZE + 1 : sn.SIZE + 1 + len(te.TOOLS)]
    assert held.tolist() == [1.0 if n == "feeler" else 0.0 for n in te.TOOLS]
    # 힘 칸은 휨에 단단함을 곱한 것이다: 무른 도구는 같은 휨이 더 작은 힘이다
    ratio = te.TOOLS["feeler"].ratio
    flex = float(reads[-1, sn.READ.index("flex")])
    assert x[te.FORCE] == pytest.approx(flex * ratio, abs=1e-5)


def test_the_scene_sees_missing_and_shifted_blocks() -> None:
    t = tower()
    whole = te.scene_of(te.pose_row(t), SLOT, np.array([0.0, 1.0, 0.0]))
    ex.take(t, (8, 1))
    ex.take(t, (9, 0))
    less = te.scene_of(te.pose_row(t), SLOT, np.array([0.0, 1.0, 0.0]))
    assert whole[0] == 1.0 and less[0] == 0.5
    assert whole[1] == 1.0 and less[1] == pytest.approx(2 / 3)
    assert whole[3] == 0.0 and less[3] > 0.0


def test_old_records_teach_the_strokes_but_not_the_choice_of_the_tool() -> None:
    seed = 900001
    old = ex.Attempt(
        tower(seed), SLOT, 1.0, np.random.default_rng([seed, 8]), WORLD, ex.Traces.load()
    )
    new = attempt(seed)
    new.step(te.TAKE["wide"])
    for action in (ex.PUSH1, ex.PUSH1, ex.LEAVE):
        old.step(action)
        new.step(action)
    books = []
    for at in (old, new):
        got = at.pack()
        books.append(
            {"rows": got["rows"].astype(float), "pose": got["poses"][0], "meta": got["meta"]}
        )
    a, b = (tf.one((book, 2, 0)) for book in books)
    # 앞 기록: 실물 밀대를 든 걸음 셋만 (읽기 둘씩). 도구를 고르는 결정은 배우지 않는다
    assert a["a"].tolist() == [ex.PUSH1, ex.PUSH1, ex.LEAVE] * 2
    assert (a["x"][:, sn.SIZE] == 0.0).all() and (a["x"][:, sn.SIZE + 1] == 1.0).all()
    # 도구 판: 고르는 결정이 맨 앞에 있고 벌점이 없다. 끝 점수는 마지막 걸음에 든다
    assert b["a"].tolist() == [te.TAKE["wide"], ex.PUSH1, ex.PUSH1, ex.LEAVE] * 2
    assert b["x"][0, sn.SIZE] == 1.0 and b["r"][0] == 0.0
    assert b["r"][3] == pytest.approx(sn.Reward().end("left", new.value("over")) - 0.005, abs=1e-4)
