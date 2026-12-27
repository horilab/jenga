"""뜬 만큼 손을 맞추며 당기는 규칙(`extract.Level`)과, 그것을 판에 끼우는 이름의 시험."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract as ex  # noqa: E402
import senses as sn  # noqa: E402


def pulling(end_up: list[float], above: list[float], can: tuple[int, ...] = ()) -> SimpleNamespace:
    """밀기 세 걸음 뒤에 당기는 중인 시도의 읽기만 있는 것. 물기 전의 끝 높이는 0.1, 위층은 0이다. can은 못 하는 손짓이다."""
    r = sn.READ.index
    a = np.zeros((3 + len(end_up), len(sn.READ)))
    a[:3, r("phase")], a[3:, r("phase")] = ex.PUSHING, ex.PULLING
    a[:3, r("end_up")], a[3:, r("end_up")] = 0.1, end_up
    a[3:, r("above")] = above
    mask = np.zeros(len(ex.ACTIONS), np.bool_)
    mask[[ex.PULL, ex.PULL_DOWN, ex.PULL_UP, ex.PULL_FAR, ex.RELEASE]] = True
    mask[list(can)] = False
    return SimpleNamespace(phase=ex.PULLING, reads=list(a), mask=lambda: mask)


@pytest.mark.parametrize(
    "at, want",
    [
        (pulling([0.7], [0.0]), ex.PULL_DOWN),
        (pulling([-0.4], [0.0]), ex.PULL_UP),
        (pulling([0.2], [0.0]), ex.PULL),
        (pulling([0.7, 0.2], [0.0, 0.3]), ex.PULL),  # 낮춰서 제 높이로 돌아왔다
        (pulling([0.7], [0.0], can=(ex.PULL_DOWN,)), ex.PULL),  # 더 못 낮춘다
        (pulling([0.7] * 3, [6.0] * 3), ex.RELEASE),  # 규칙처럼, 위층이 끌려오면 놓는다
    ],
)
def test_the_hand_follows_the_height_the_block_had(at: SimpleNamespace, want: int) -> None:
    dice = np.random.default_rng(0)
    assert ex.Level()(at, dice) == want  # type: ignore[arg-type]
    if want != ex.RELEASE:
        assert ex.Rule()(at, dice) == ex.PULL  # type: ignore[arg-type]


def test_games_can_pull_by_level_behind_a_net_that_pushes(monkeypatch: pytest.MonkeyPatch) -> None:
    """실물 판과 같은 조합의 견줌(`tap|<값 망>|6|push`)에서 당기기만 바꾼다."""
    monkeypatch.setattr(ex, "Learned", lambda *_: "net")
    monkeypatch.setattr(ex, "_CHOOSERS", {})
    dice = np.random.default_rng(0)
    plain = ex.chooser("tap|D:/fits/v7/q.npz|6|push", dice)
    level = ex.chooser("tap|D:/fits/v7/q.npz|6|push|level", dice)
    assert isinstance(plain, ex.Parts) and isinstance(level, ex.Parts)
    assert plain.mine == level.mine == {ex.PUSHING}
    assert type(plain.rule) is ex.Rule and type(level.rule) is ex.Level


def test_games_can_pull_the_way_the_run_program_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """실물 판 프로그램의 당기기는 손짓 하나로 적히지 않아(제자리에서 낮추기, 도로 넣기) 스스로 움직이고 고르지 않는다. 기억(몇 번 도로
    넣었나)은 시도마다 새것이다."""
    monkeypatch.setattr(ex, "Learned", lambda *_: "net")
    monkeypatch.setattr(ex, "_CHOOSERS", {})
    made: list[ex.Program] = []

    class Way(ex.Program):
        def __init__(self) -> None:
            super().__init__()
            made.append(self)

        def __call__(self, at: object, dice: object) -> None:
            self.tries += 1

    monkeypatch.setattr(ex, "Program", Way)
    dice = np.random.default_rng(0)
    pick = ex.chooser("tap|D:/fits/v7/q.npz|6|push|program", dice)
    one, two = pulling([0.0], [0.0]), pulling([0.0], [0.0])
    assert [pick(at, dice) for at in (one, one, two)] == [ex.DID] * 3  # type: ignore[arg-type]
    assert [w.tries for w in made] == [2, 1]
    # 배운 것이 규칙보다 나은지는 당기기가 같은 판끼리 견준다: 배운 것 없이 규칙이 밀고 같은 법으로 당긴다
    plain = ex.chooser("rule|middle|program", dice)
    assert isinstance(plain, ex.Parts) and plain.learned is None and not plain.mine
    three = pulling([0.0], [0.0])
    assert plain(three, dice) == ex.DID and [w.tries for w in made] == [2, 1, 1]  # type: ignore[arg-type]
    three.phase = ex.PUSHING
    monkeypatch.setattr(plain, "rule", lambda *_: ex.PUSH4)
    assert plain(three, dice) == ex.PUSH4  # type: ignore[arg-type]


def test_practice_can_follow_the_run_program_and_still_try_other_pushes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """실물 판과 같은 차례·층·당기기로 연습 판을 모으되, 값 망이 고르는 밀기의 얼마는 아무 손짓이나 해 본다 (`eps=<몫>`): 4층처럼 배운 적
    없는 자리의 끝을 값 망이 배우려면, 제 버릇 밖의 손짓도 기록에 있어야 한다."""
    monkeypatch.setattr(ex, "_CHOOSERS", {})
    monkeypatch.setattr(ex, "Learned", lambda path, eps, doubt: (path, eps, doubt))
    dice = np.random.default_rng(0)
    path = "D:/fits/v7/q.npz"
    pick = ex.chooser(f"tap|{path}|6|push|middle|program|eps=0.05", dice)
    assert isinstance(pick, ex.Parts)
    assert pick.learned == (path, 0.05, 0.0) and pick.mine == {ex.PUSHING}
    pick = ex.chooser(f"tap|{path}|6|push|middle|program", dice)
    assert isinstance(pick, ex.Parts) and pick.learned == (path, 0.0, 0.0)
