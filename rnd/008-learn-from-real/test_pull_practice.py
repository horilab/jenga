"""빼기 전에 해 보는 연습 (`pull_practice.py`)의 시험: 물리 없이, 시키는 차례와 고르는 손과 그만두는 때가 맞는지."""

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pull_cells as pc  # noqa: E402
import pull_practice as pp  # noqa: E402

Lead = Callable[[float, float, pc.Order, int], float | None]
"""가짜 탑: (손의 높이, 각, 나가는 움직임, 몇 번째 나감) → 위층이 아래층보다 더 따라온 양. None이면 둘레가 안 읽힌다"""


class Tower:
    """시킨 움직임을 받아 적고, 나가면 lead만큼 위층이 따라오고 돌아오면 returns 몫만큼 돌아가는 가짜 탑."""

    def __init__(self, lead: Lead, returns: float = 1.0, short: float = 1.2) -> None:
        self.lead, self.returns, self.short = lead, returns, short
        self.high, self.nose, self.at, self.outs = 0.0, 0.0, 0.0, 0
        self.went: float | None = None
        self.log: list[tuple[str, pc.Order]] = []

    def do(self, name: str, o: pc.Order) -> dict[str, float] | None:
        """움직인 뒤에 판 프로그램이 넣어 줄 면 (당기지 않았으면 None)."""
        self.log.append((name, o))
        self.high += o.lift + o.climb
        self.nose += o.roll
        self.at += o.run
        if not o.run:
            return None
        if o.run > 0.0:
            self.outs += 1
            self.went = self.lead(self.high - o.climb, self.nose, o, self.outs)
            if self.went is None:
                return {}
            return {
                "+1 out": self.short + self.went,
                "+1 mid": self.short + self.went,
                "-1 out": self.short,
            }
        if self.went is None:
            return {}
        back = -self.returns * self.went
        return {"+1 out": back - self.short, "+1 mid": back - self.short, "-1 out": -self.short}


def played(p: pp.Practice, tower: Tower) -> Tower:
    """판 프로그램이 하듯 넘길 때까지 돌린다."""
    p.saw(None, 0.0, 0.0)
    for _ in range(200):
        name, o = p.next()
        if o.hand_back:
            tower.log.append((name, o))
            return tower
        p.saw(tower.do(name, o), 0.1, 0.0)
    raise AssertionError("넘기지 않는다")


def hands(n: int = 12, seed: int = 3) -> list[pp.Hand]:
    return pp.plan(n, np.random.default_rng(seed))


def test_the_plan_starts_small_and_repeats_the_plain_hand() -> None:
    got = hands(12)
    assert len(got) == 12 and got[0] == got[-1] == pp.BASE and got.count(pp.BASE) == 3
    middle = got.index(pp.BASE, 1)
    assert set(got[1:middle]) == set(pp.SMALL)  # 작은 것을 다 한 뒤에 바탕을 다시 본다
    assert set(got[middle + 1 : -1]) <= set(pp.LARGE)
    assert (
        hands(12) == got and hands(12, seed=4) != got
    )  # 씨앗마다 같고, 씨앗이 다르면 차례가 다르다


@pytest.mark.parametrize("n", range(0, 25))
def test_any_number_of_trials_makes_a_plan(n) -> None:
    got = hands(n)
    assert len(got) == min(n, pp.MOST_TRIALS)
    if n:
        assert got[0] == pp.BASE
    if n >= 3:
        assert got[-1] == pp.BASE
    others = [h for h in got if h != pp.BASE]
    assert len(set(others)) == len(others)  # 같은 손을 두 번 하지 않는다 (바탕만 되풀이한다)


def test_what_goes_out_comes_back_the_same_way() -> None:
    """나간 만큼 도로 넣고, 당기며 오르내린 것도 되돌린다: 끝나면 블록은 처음 문 자리에, 손은 고른 높이와 각에 있다."""
    tower = played(pp.Practice(30.0, hands(19)), Tower(lambda *_: 1.0))
    moves = [o for _, o in tower.log if not o.hand_back]
    runs = [o for o in moves if o.run]
    assert len(runs) == 2 * 19
    for out, back in zip(runs[::2], runs[1::2], strict=True):
        assert out.run > 0.0 and back.run == -out.run and back.climb == -out.climb
        assert back.shake == 0.0 and not out.back and not back.back  # 도로 넣은 횟수로 세지 않는다
    assert all(0.0 < o.run <= pp.RUN_MM for o in runs[::2])
    assert tower.at == pytest.approx(0.0)
    last = tower.log[-1][1]
    chosen = dict(last.more)["hand"]
    assert (tower.high, tower.nose) == pytest.approx((chosen["high"], chosen["nose"]))
    assert not last.run and not last.lift and not last.roll  # 넘길 때는 다른 움직임을 싣지 않는다


def test_the_hand_stays_within_what_it_can_bear() -> None:
    tower = Tower(lambda *_: 1.0)
    high, nose = [0.0], [0.0]
    for _, o in played(pp.Practice(30.0, hands(19)), tower).log:
        high.append(high[-1] + o.lift + o.climb)
        nose.append(nose[-1] + o.roll)
    assert -pc.DEEPEST_MM <= min(high) and max(high) <= pc.HIGHEST_MM
    assert max(abs(v) for v in nose) <= pc.ROLLED_MOST_DEG


def test_every_move_says_what_it_is() -> None:
    """기록 줄마다 연습인 것, 몇 번째인지, 어느 길인지, 그 손이 남는다. 장의 꼬리표도 그것으로 가른다."""
    tower = played(pp.Practice(30.0, hands(6)), Tower(lambda *_: 1.0))
    told = [dict(o.more) for _, o in tower.log]
    assert all(m["mode"] == "practice" for m in told)
    outs = [m for m in told if m["part"] == "out"]
    assert [m["trial"] for m in outs] == [1, 2, 3, 4, 5, 6]
    assert [pp.Hand(**m["hand"]) for m in outs] == hands(6)
    tags = [m["tag"] for m in told if "tag" in m]
    assert len(set(tags)) == len(tags) and "연습03-out" in tags and "연습03-back" in tags
    assert told[-1]["part"] == "handed" and told[-1]["tried"] == 6
    json.dumps(told, ensure_ascii=False)  # 기록 파일에 그대로 적힌다


def test_it_goes_on_with_the_hand_that_dragged_least() -> None:
    """손을 0.5 mm 낮추면 위층이 훨씬 덜 따라오는 탑: 그 손으로 돌아가 넘긴다."""

    def lead(high: float, nose: float, o: pc.Order, n: int) -> float:
        return 0.3 if high == -0.5 and nose == 0.0 else 2.5 + 0.05 * (n % 3)

    p = pp.Practice(30.0, hands(12))
    tower = played(p, Tower(lead))
    assert p.chosen == pp.Hand(high=-0.5) and "덜 따라왔다" in p.told
    assert (tower.high, tower.nose) == pytest.approx((-0.5, 0.0))
    assert p.why == "다 해 봤다" and len(p.tried) == 12


def test_a_hand_no_better_than_the_plain_one_is_not_taken() -> None:
    """바탕을 되풀이한 것끼리의 차보다 조금 나은 손은 고르지 않는다: 그 차는 재는 흔들림일 수 있다."""

    def lead(high: float, nose: float, o: pc.Order, n: int) -> float:
        if (high, nose) == (0.0, 0.0) and o.climb == 0.0 and o.shake == 0.0 and o.run == pp.RUN_MM:
            return (2.0, 2.6, 2.3)[min(n // 6, 2)]  # 바탕이 0.6 mm 흩어진다
        return 1.9 if high == 0.5 else 2.4

    p = pp.Practice(30.0, hands(12))
    tower = played(p, Tower(lead))
    assert p.chosen == pp.BASE and "흩어짐" in p.told
    assert (tower.high, tower.nose) == pytest.approx((0.0, 0.0))


def test_only_plain_hands_are_handed_on() -> None:
    """당기며 오르거나 흔든 것이 가장 덜 따라왔어도 넘길 손은 높이와 각뿐이다: 판 프로그램의 당기기는 그렇게 당기지 않는다."""

    def lead(high: float, nose: float, o: pc.Order, n: int) -> float:
        return 0.1 if o.climb or o.shake else 2.0 + 0.01 * n

    p = pp.Practice(30.0, hands(19))
    played(p, Tower(lead))
    assert p.chosen is not None and p.chosen.plain


def test_it_stops_when_the_layer_above_does_not_come_back() -> None:
    """위층이 따라 나왔다가 안 돌아가는 탑: 벗어난 양이 쌓이면 그만두고 넘긴다."""
    p = pp.Practice(30.0, hands(12))
    tower = played(p, Tower(lambda *_: 1.5, returns=0.0))
    assert "벗어나" in p.why and len(p.tried) == 2
    assert p.drift() == pytest.approx(3.0)
    assert tower.at == pytest.approx(0.0)  # 그만둘 때도 블록은 도로 넣은 뒤다


def test_it_stops_when_nothing_around_can_be_read() -> None:
    p = pp.Practice(30.0, hands(12))
    tower = played(p, Tower(lambda *_: None))
    assert "안 읽혔다" in p.why and len(p.tried) == pp.BLIND_MOST
    assert p.chosen == pp.BASE and tower.at == pytest.approx(0.0)


def test_one_unread_trial_is_not_the_end() -> None:
    p = pp.Practice(30.0, hands(8))
    played(p, Tower(lambda high, nose, o, n: None if n == 2 else 1.0))
    assert (
        p.why == "다 해 봤다" and p.tried[1].lead is None and p.tried[2].lead == pytest.approx(1.0)
    )


def test_it_stops_when_told_to_and_still_puts_the_block_back() -> None:
    """팔이 뜨거워지면 판 프로그램이 그만하라고 한다: 나가 있던 것은 도로 넣고 넘긴다."""
    asked = [0]

    def ok() -> bool:
        asked[0] += 1
        return asked[0] <= 3

    p = pp.Practice(30.0, hands(12), ok)
    tower = played(p, Tower(lambda *_: 1.0))
    assert "그만하라고" in p.why and len(p.tried) == 3
    assert tower.at == pytest.approx(0.0) and tower.outs == 3


def test_no_trials_hands_straight_back() -> None:
    p = pp.Practice(30.0, [])
    tower = played(p, Tower(lambda *_: 1.0))
    assert [o.hand_back for _, o in tower.log] == [True] and p.chosen == pp.BASE


def test_the_force_is_read_from_the_layer_below() -> None:
    """아래층이 같이 간 것처럼 읽힌 양은 팔이 못 간 길이다. 위층이 따라온 양에서는 그것을 뺀다."""
    p = pp.Practice(30.0, hands(3))
    played(p, Tower(lambda *_: 0.7, short=1.8))
    assert [t.short for t in p.tried] == pytest.approx([1.8] * 3)
    assert [t.lead for t in p.tried] == pytest.approx([0.7] * 3)


def test_each_block_gets_its_own_order_and_the_same_one_with_the_same_seed() -> None:
    make = pp.practice(12, seed=5)
    a, b = make(7, 0, 42.0), make(10, 0, 35.0)
    assert a.hands != b.hands and pp.practice(12, seed=5)(7, 0, 42.0).hands == a.hands
    assert pp.practice(12, seed=6)(7, 0, 42.0).hands != a.hands  # 판마다 차례가 다르다
    assert a.total == pytest.approx(pc.Pull(7, 0.0, 42.0, 0.0, float("nan")).total)
    assert b.total == pytest.approx(36.0)


def test_a_block_is_practised_once_in_a_run() -> None:
    """놓치거나 걸려서 다시 문 블록은 또 해 보지 않고 바로 당기기에 넘긴다: 한 블록에서 연습이 되풀이되어 차례가 끝나지 않는 일이 없다."""
    make = pp.practice(12, seed=5)
    first, again = make(7, 0, 42.0), make(7, 0, 42.0)
    assert len(first.hands) == 12 and again.hands == []
    tower = played(again, Tower(lambda *_: 1.0))
    assert [o.hand_back for _, o in tower.log] == [True] and "앞에서 해 봤다" in again.why
    assert len(make(7, 1, 42.0).hands) == 12  # 같은 층의 다른 블록은 한다


def test_a_block_with_little_left_in_the_tower_is_not_practised() -> None:
    """탑 안에 남은 길이가 짧은 블록은 규칙도 서서 보지 않고 두 걸음에 뺀다 (`pull_cells.HALF_WAY_MM`): 도로 넣어 볼 것이 아니다."""
    make = pp.practice(12, seed=5)
    short = make(9, 0, pc.LENGTH_MM - pc.HALF_WAY_MM + 1.0)
    assert short.hands == [] and "남은 길이" in short.why
    assert len(make(9, 1, pc.LENGTH_MM - pc.HALF_WAY_MM - 1.0).hands) == 12


# ---- 지킴이에 섰을 때 ----


def until(p: pp.Practice, part: str, trial: int | None, tower: Tower) -> pc.Order:
    """그 번호의 그 길을 (번호가 없으면 그 길을 처음) 시킬 때까지 돌리고, 그 움직임을 낸다 (아직 하지 않았다)."""
    p.saw(None, 0.0, 0.0)
    for _ in range(200):
        name, o = p.next()
        more = dict(o.more)
        if more.get("part") == part and trial in (None, more.get("trial")):
            return o
        assert not o.hand_back, "거기까지 가지 않고 넘겼다"
        p.saw(tower.do(name, o), 0.1, 0.0)
    raise AssertionError("그 길이 없다")


def rest(p: pp.Practice) -> list[tuple[str, pc.Order]]:
    """넘길 때까지 시키는 것들 (움직임마다 당기지 않은 것으로 본다)."""
    got = []
    for _ in range(20):
        name, o = p.next()
        got.append((name, o))
        if o.hand_back:
            return got
        p.saw(None, 0.1, 0.0)
    raise AssertionError("넘기지 않는다")


def test_a_trip_on_the_way_out_is_undone_and_ends_the_practice() -> None:
    """당기다 지킴이에 서면 블록을 놓지 않고, 처음 문 자리로 되돌린 뒤 연습을 그만두고 넘긴다. 걸린 손은 고르지 않는다."""
    p = pp.Practice(30.0, hands(12))
    tower = Tower(lambda *_: 1.0)
    until(p, "out", 3, tower)
    assert p.held_up(1.8) is True and p.part  # 아직 연습이 손을 부린다
    after = rest(p)
    name, undo = after[0]
    assert undo.back and not undo.run and dict(undo.more)["part"] == "undo" and "되돌림" in name
    assert dict(undo.more)["trial"] == 3
    last = after[-1][1]
    told = dict(last.more)
    assert last.hand_back and "지킴이" in told["why"] and told["tried"] == 3
    assert told["trips"] == [{"trial": 3, "part": "out", "reached": 1.8}]
    assert p.tried[2].tripped and p.chosen is not None and p.chosen != p.tried[2].hand
    assert not p.part  # 넘긴 뒤에는 연습이 아니다
    assert all(not o.run for _, o in after)  # 더 당겨 보지 않는다


def test_a_trip_while_setting_the_hand_goes_back_to_the_hand_before() -> None:
    p = pp.Practice(30.0, hands(12))
    tower = Tower(lambda *_: 1.0)
    was = (p.high, p.nose)
    moved = until(p, "set", None, tower)  # 처음으로 손을 옮기는 움직임
    trial = dict(moved.more)["trial"]
    assert (moved.lift, moved.roll) != (0.0, 0.0) and (p.high, p.nose) != was
    assert p.held_up(0.0) is True
    assert (p.high, p.nose) == was  # 판 프로그램도 손의 높이와 각을 없던 것으로 한다
    after = rest(p)
    assert after[0][1].back and dict(after[0][1].more)["part"] == "undo"
    assert after[-1][1].hand_back and len(p.tried) == trial - 1 and p.chosen == pp.BASE
    assert dict(after[-1][1].more)["trips"] == [{"trial": trial, "part": "set", "reached": 0.0}]


@pytest.mark.parametrize("part", ["back", "undo"])
def test_a_trip_on_the_way_back_hands_over_right_there(part) -> None:
    """도로 넣다가 (또는 되돌리다가) 서면 억지로 밀어 넣지 않는다: 더 움직이지 않고 손과 블록을 그 자리에 둔 채 당기기에 넘긴다."""
    p = pp.Practice(30.0, hands(12))
    tower = Tower(lambda *_: 1.0)
    if part == "back":
        until(p, "back", 2, tower)
    else:
        until(p, "out", 2, tower)
        assert p.held_up(2.0) and dict(p.next()[1].more)["part"] == "undo"
    hand = (p.high, p.nose)
    assert p.held_up(1.1) is True
    o = p.next()[1]
    assert o.hand_back and not (o.run or o.lift or o.roll or o.back)
    told = dict(o.more)
    assert (told["hand"]["high"], told["hand"]["nose"]) == hand and "그 자리" in told["told"]
    assert told["trips"][-1] == {"trial": 2, "part": part, "reached": 1.1}
    assert not p.part


def test_a_trip_while_going_to_the_chosen_hand_hands_over_right_there() -> None:
    def lead(high: float, nose: float, o: pc.Order, n: int) -> float:
        return 0.3 if high == -0.5 and nose == 0.0 else 2.5 + 0.05 * (n % 3)

    p = pp.Practice(30.0, hands(12))
    tower = Tower(lead)
    p.saw(None, 0.0, 0.0)
    for _ in range(200):
        name, o = p.next()
        if dict(o.more)["part"] == "chosen":
            break
        p.saw(tower.do(name, o), 0.1, 0.0)
    assert p.chosen == pp.Hand(high=-0.5) and (p.high, p.nose) == (-0.5, 0.0)
    assert p.held_up(0.0) is True
    name, o = p.next()
    assert o.hand_back and dict(o.more)["hand"]["high"] == 0.0 and (p.high, p.nose) == (0.0, 0.0)


# ---- 기록을 표로 ----


def rows_of(p: pp.Practice, tower: Tower, layer: int = 7) -> list[dict[str, object]]:
    """판 프로그램이 적었을 줄들 (`tower_grip.pull_out`의 `tell`): 물기 한 줄, 움직임마다 한 줄."""
    rows: list[dict[str, object]] = [{"what": "grip", "layer": layer, "index": 0, "at": 0.0}]
    p.saw(None, 0.0, 0.0)
    at = 0.0
    for _ in range(200):
        name, o = p.next()
        more = dict(o.more)
        if o.hand_back:
            rows.append(
                {"what": "handed", "layer": layer, "index": 0, "at": at, "act": name, **more}
            )
            break
        faces = tower.do(name, o)
        p.saw(faces, 0.1, 0.0)
        at += o.run
        what = "step" if o.run else "square"
        told = {"run": o.run, "faces": faces or {}, "raised": 0.0, "rise": 0.1, "tilt": 0.0}
        rows.append(
            {"what": what, "layer": layer, "index": 0, "at": at, "act": name, **told, **more}
        )
    rows.append({"what": "step", "layer": layer, "index": 0, "at": 3.0, "run": 3.0, "faces": {}})
    rows.append({"what": "end", "layer": layer, "index": 0, "at": 30.0, "end": "held"})
    return rows


def test_the_record_reads_back_as_a_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def lead(high: float, nose: float, o: pc.Order, n: int) -> float:
        return 0.3 if high == -0.5 and nose == 0.0 else 2.5 + 0.05 * (n % 3)

    p = pp.Practice(30.0, hands(12))
    file = tmp_path / "pulls.jsonl"
    rows = rows_of(p, Tower(lead, short=1.5))
    file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    got = pp.table([file])
    trials = [r for r in got if r["trial"] is not None]
    assert [r["trial"] for r in trials] == list(range(1, 13))
    assert [pp.Hand(**r["hand"]) for r in trials] == p.hands
    assert [r["out_lead"] for r in trials] == pytest.approx([t.lead for t in p.tried])
    assert all(r["out_short"] == pytest.approx(1.5) for r in trials)
    assert all(r["back_lead"] == pytest.approx(-r["out_lead"]) for r in trials)
    end = got[-1]
    assert end["trial"] is None and pp.Hand(**end["hand"]) == pp.Hand(high=-0.5)
    assert end["tried"] == 12 and end["why"] == "다 해 봤다"
    pp.main(["table", str(file)])
    shown = capsys.readouterr().out
    assert "7층 +0" in shown and "높이 -0.5" in shown and "고른 손" in shown


def test_trips_and_lost_blocks_show_in_the_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """지킴이에 선 것과, 연습하다 놓친 것도 표에 남는다: 어느 손에서 어느 길에 그랬는지가 배울 것이다."""
    hand = {"high": 0.5, "nose": 0.0, "climb": 0.0, "shake": 0.0, "run": 3.0}
    base = {"high": 0.0, "nose": 0.0, "climb": 0.0, "shake": 0.0, "run": 3.0}
    block = {"layer": 7, "index": 0}

    def row(what: str, trial: int, part: str, h: dict[str, float], **more: object) -> dict:
        return {
            "what": what,
            **block,
            "mode": "practice",
            "trial": trial,
            "part": part,
            "hand": h,
        } | more

    faces = {"+1 out": 2.0, "-1 out": 1.0}
    rows = [
        {"what": "grip", **block, "at": 0.0},
        row("step", 1, "out", base, run=3.0, faces=faces, rise=0.1, tilt=0.0),
        row("step", 1, "back", base, run=-3.0, faces={k: -v for k, v in faces.items()}),
        row("tripped", 2, "set", hand, reached=0.0, to=0.0),
        row("back", 2, "undo", hand, faces={}),
        {"what": "handed", **block, "mode": "practice", "part": "handed", "tried": 1}
        | {"why": "연습 2의 맞춤에서 지킴이에 섰다", "hand": base, "told": "", "drift": 0.0}
        | {"trips": [{"trial": 2, "part": "set", "reached": 0.0}]},
        {"what": "end", **block, "end": "held"},
        {"what": "grip", "layer": 10, "index": 0, "at": 0.0},
        row("step", 1, "out", base, run=3.0, faces=faces, rise=0.1, tilt=0.0) | {"layer": 10},
        row("tripped", 1, "back", base, reached=1.1, to=0.0) | {"layer": 10},
        row("end", 2, "out", hand, end="missed", tripped=False, reached=2.0) | {"layer": 10},
    ]
    file = tmp_path / "pulls.jsonl"
    file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    got = pp.table([file])
    first = [r for r in got if r["grip"] == 0]
    assert [(r["trial"], r.get("tripped")) for r in first] == [(1, None), (2, "set"), (None, None)]
    assert first[0]["out_lead"] == pytest.approx(1.0) and first[1]["name"] == "높이 +0.5"
    second = [r for r in got if r["grip"] == 1]
    assert [(r["trial"], r.get("tripped"), r.get("ended")) for r in second] == [
        (1, "back", None),
        (2, None, "missed"),
    ]
    assert second[0]["reached"] == 1.1 and second[1]["part"] == "out"
    pp.main(["table", str(file)])
    shown = capsys.readouterr().out
    assert "지킴이" in shown and "놓쳤다" in shown
