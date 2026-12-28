"""`twin_again.py`: 실물 판의 시도를 트윈에서 같은 명령으로 다시 한다."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import episode as ep  # noqa: E402
import twin_again as ta  # noqa: E402

RUN = "2026-12-27_22-48-10_real-push-tower"


def step(k: int, action: ep.Action, **more: float | None) -> ep.Step:
    did = {n: v for n, v in more.items() if n in ("sent_mm", "step_mm", "went_mm", "low_mm")}
    read = {n: v for n, v in more.items() if n not in did}
    return ep.Step(k=k, did=ep.Did(action=action, **did), read=read)


def pushed(n: int, kind: ep.Kind, layer: int, upto: int, touch: float | None = 0.5) -> ep.Episode:
    """밀기나 톡: 믿는 끝면의 3 mm 앞에서 떠나 1 mm씩 upto걸음. 밑동은 보낸 것보다 0.2 mm 덜 갔다."""
    steps = [step(1, "push", sent_mm=-3.0, went_mm=-3.0)]
    steps += [
        step(k + 2, "push", sent_mm=-2.0 + k, step_mm=1.0, went_mm=round(-2.2 + k, 3))
        for k in range(upto)
    ]
    return ep.Episode(
        id=f"{RUN}#{n:02d}-{kind}",
        run=RUN,
        source="real",
        kind=kind,
        n=n,
        layer=layer,
        index=0,
        sign=1,
        steps=steps,
        measured={"touch_mm": touch},
    )


def pulled(layer: int) -> ep.Episode:
    """당기기: 물고, 3 mm와 4 mm를 당기고, 도로 넣고, 0.5 mm 낮추고, 다시 3 mm."""
    steps = [
        ep.Step(k=0, did=ep.Did(action="grip", sent_mm=0.0, low_mm=0.0, width_mm=16.5)),
        step(
            1,
            "pull",
            sent_mm=3.0,
            step_mm=3.0,
            low_mm=0.0,
            upper_mm=2.0,
            lower_mm=1.8,
            raised_mm=-0.4,
        ),
        step(
            2,
            "pull",
            sent_mm=7.0,
            step_mm=4.0,
            low_mm=0.0,
            upper_mm=4.8,
            lower_mm=1.1,
            raised_mm=-0.3,
        ),
        step(3, "back", sent_mm=0.0, step_mm=-7.0, low_mm=0.0, raised_mm=0.0),
        step(4, "lower", sent_mm=0.0, step_mm=0.0, low_mm=0.5, lower_mm=0.0, raised_mm=-0.1),
        step(5, "pull", sent_mm=3.0, step_mm=3.0, low_mm=0.5, lower_mm=2.0, raised_mm=-0.6),
    ]
    return ep.Episode(
        id=f"{RUN}#pull-{layer:02d}+0-1",
        run=RUN,
        source="real",
        kind="pull",
        layer=layer,
        index=0,
        steps=steps,
        end="left",
    )


def test_real_steps_become_the_orders_the_twin_is_given() -> None:
    got = ta.orders(pushed(3, "tap", 9, upto=3))
    # 떠나는 자리(영점)는 명령이 아니다. 밑동이 실제로 간 자리는 실물의 것을 그대로 준다
    assert [(o.what, o.mm, o.went, o.k) for o in got] == [
        ("push", 1.0, -2.2, 2),
        ("push", 1.0, -1.2, 3),
        ("push", 1.0, -0.2, 4),
    ]
    got = ta.orders(pulled(9))
    # 물기는 명령이 아니다(그 자리에서 한 번 한다). 낮춘 양은 앞 걸음과의 차다
    assert [(o.what, o.mm, o.k) for o in got] == [
        ("pull", 3.0, 1),
        ("pull", 4.0, 2),
        ("back", -7.0, 3),
        ("lower", 0.5, 4),
        ("pull", 3.0, 5),
    ]


def test_the_height_the_real_hand_went_is_carried_with_each_pull() -> None:
    todo = ta.orders(pulled(9))
    # 당긴 걸음과 낮춘 걸음에는 실물이 장에서 읽은 "손이 탑에 견줘 올라간 양"이 실린다. 도로 넣는 걸음은 면을 읽지 않아 잰 것이 없다
    assert [o.up for o in todo] == [-0.4, -0.3, None, -0.1, -0.6]
    # 그 길을 후보 탑의 손에 줄 때: 걸음 뒤마다 손이 문 자리보다 올라가 있는 양. 재지 않은 도로 넣기는 두 가지로 둔다
    stay, back = ta.heights(todo, "stay"), ta.heights(todo, "back")
    assert stay == [-0.4, -0.7, -0.7, -0.8, -1.4]  # 내려간 채로 있다
    assert back == [-0.4, -0.7, 0.0, -0.1, -0.7]  # 당기며 내려간 만큼 도로 올라온다


def test_an_action_the_twin_cannot_do_is_refused_by_name() -> None:
    e = pulled(9)
    e.steps.append(ep.Step(k=6, did=ep.Did(action="turn")))
    with pytest.raises(ValueError, match="turn"):
        ta.orders(e)


def test_faces_are_summed_the_way_the_real_program_does() -> None:
    # 위층은 가운데 값, 둘뿐이면 덜 온 쪽. 아래층은 가운데 값. 가장 많이 온 것과 읽힌 위층 면의 수
    got = ta.summed({"+1 out": 4.8, "+1 mid": 2.0, "-1 out": 1.0, "-1 mid": 1.4})
    assert got == {"upper_mm": 2.0, "lower_mm": 1.2, "most_mm": 4.8, "seen": 2.0}
    assert ta.summed({"-1 mid": 0.3}) == {
        "upper_mm": None,
        "lower_mm": 0.3,
        "most_mm": 0.0,
        "seen": 0.0,
    }


def test_run_is_cut_at_the_pull_and_keeps_the_order_of_the_evening() -> None:
    episodes = [
        pushed(1, "tap", 9, upto=3),
        pushed(2, "tap", 5, upto=0),  # 길이 막혀 걸음이 없던 톡: 떠나는 자리뿐이다
        pushed(3, "push", 8, upto=20),
        pulled(8),
        pushed(4, "tap", 11, upto=3),  # 당기기 뒤의 시도는 다시 하지 않는다
    ]
    plan = ta.planned(episodes, "pull-08+0-1")
    assert [(name, len(todo)) for name, _, todo in plan] == [
        ("01-tap", 3),
        ("03-push", 20),
        ("pull-08+0-1", 5),
    ]
    with pytest.raises(ValueError, match="밀어 둔 시도가 없다"):
        ta.planned([pushed(1, "tap", 9, upto=3), pulled(8)], "pull-08+0-1")


def test_one_candidate_tower_goes_through_the_same_orders_and_says_what_it_read() -> None:
    episodes = [pushed(1, "tap", 9, upto=4), pushed(2, "push", 7, upto=39), pulled(7)]
    got = ta.again(episodes, "pull-07+0-1", seed=3)

    assert got["seed"] == 3 and got["world"] in dict(ta.ex.WORLD_MIX)
    # 앞선 시도마다 그 후보 탑에서 끝이 어땠나 (톡은 물러났고, 밀기는 물기를 기다렸다)
    assert [(a["name"], a["end"]) for a in got["before"]] == [
        ("01-tap", "left"),
        ("02-push", "parked"),
    ]
    assert got["before"][1]["block_mm"] > 30.0  # 실물처럼 블록이 나와 있어야 문다
    # 문 자리: 실물이 오므린 폭까지 오므리라고 시키고, 블록에 막혀 손가락이 선 폭을 적는다
    assert 16.5 <= got["grip"]["width_mm"] < 20.0
    steps = got["steps"]
    assert got["end"] == "held"
    assert [(s["k"], s["what"]) for s in steps] == [
        (1, "pull"),
        (2, "pull"),
        (3, "back"),
        (4, "lower"),
        (5, "pull"),
    ]
    first = steps[0]
    assert first["sent_mm"] == 3.0 and 0.0 < first["block_mm"] < 6.0
    # 참값(블록마다 간 양, 손이 간 양과 올라간 양)과, 실물처럼 읽은 값(읽힌 면만, 잡음과 손이 덜 간 양이 섞인다)을 둘 다 적는다
    assert {
        "upper_true_mm",
        "lower_true_mm",
        "most_true_mm",
        "hand_mm",
        "raised_mm",
        "faces",
    } <= set(first)
    assert set(first["faces"]) <= set(ta.FACES)
    # 멀리 물러난 걸음은 실물처럼 면을 읽지 않는다
    assert steps[2]["faces"] == {} and steps[2]["upper_mm"] is None
    # 낮추는 걸음: 실물 프로그램처럼 그 자리에서 손을 0.5 mm 낮추라고 시킨다 (앞뒤로는 가지 않는다)
    assert steps[3]["low_mm"] == 0.5 and abs(steps[3]["hand_mm"]) < 0.3
    assert -0.6 <= steps[3]["raised_mm"] <= 0.05
    assert (steps[4]["low_mm"], steps[4]["sent_mm"]) == (0.5, 3.0)


def test_the_table_sets_like_against_like(tmp_path: Path) -> None:
    real = {
        "run": RUN,
        "pull": "pull-07+0-1",
        "layer": 7,
        "index": 0,
        "real_end": "left",
        "real": [
            {"k": 0, "what": "grip", "width_mm": 16.5},
            {
                "k": 1,
                "what": "pull",
                "step_mm": 4.0,
                "low_mm": 0.0,
                "run_mm": 3.8,
                "upper_mm": 4.8,
                "lower_mm": 1.0,
                "most_mm": 4.9,
                "seen": 3.0,
                "raised_mm": -0.4,
            },
            {
                "k": 2,
                "what": "back",
                "step_mm": -7.0,
                "low_mm": 0.0,
                "run_mm": -7.1,
                "upper_mm": None,
                "lower_mm": None,
                "most_mm": 0.0,
                "seen": 0.0,
                "raised_mm": 0.0,
            },
        ],
        "before": [
            {
                "name": "03-tap",
                "kind": "tap",
                "layer": 7,
                "index": 0,
                "block_mm": 2.4,
                "above_mm": 0.2,
            },
            {
                "name": "04-tap",
                "kind": "tap",
                "layer": 6,
                "index": 0,
                "block_mm": 2.7,
                "above_mm": 2.1,
            },
        ],
    }

    def twin(
        seed: int, end: str, read: tuple[float, float], true: float, hand: float, above: float
    ) -> dict:
        steps = [
            {
                "k": 1,
                "what": "pull",
                "mm": 4.0,
                "upper_mm": read[0],
                "lower_mm": read[1],
                "most_mm": read[0],
                "seen": 2.0,
                "upper_true_mm": true,
                "lower_true_mm": 0.0,
                "most_true_mm": true,
                "hand_mm": hand,
                "raised_mm": -0.1,
            },
            {
                "k": 2,
                "what": "back",
                "mm": -7.0,
                "upper_mm": None,
                "lower_mm": None,
                "most_mm": 0.0,
                "seen": 0.0,
                "upper_true_mm": -1.0,
                "lower_true_mm": 0.0,
                "most_true_mm": -0.5,
                "hand_mm": -6.0,
                "raised_mm": 0.1,
            },
        ]
        before = [{"name": "03-tap", "end": "left", "block_mm": 2.0, "above_mm": above}]
        held = end == "held"
        return {
            "seed": seed,
            "world": "slope",
            "end": end,
            "before": before,
            "grip": {"width_mm": 18.0} if held else None,
            "steps": steps if held else [],
        }

    twins = [
        twin(0, "held", (2.0, 1.5), 0.4, 3.4, 0.0),
        twin(1, "held", (3.0, 0.5), 2.6, 3.6, 0.1),
        twin(2, "fell before", (0.0, 0.0), 0.0, 0.0, 1.9),
    ]
    (tmp_path / "real.json").write_text(json.dumps(real), encoding="utf-8")
    (tmp_path / "twin.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in twins), encoding="utf-8"
    )

    text = "\n".join(ta.shown(tmp_path))
    # 후보 탑을 끝마다 나눠, 그 블록의 앞선 톡에서 위층이 같이 갔는지를 실물과 나란히 적는다 (다른 블록의 톡은 적지 않는다)
    assert "실물의 끝: left. 후보 탑의 끝: held 2, fell before 1" in text
    assert (
        "그 블록의 톡 03-tap: 실물은 블록 +2.4 mm에 위층 +0.2 mm" in text and "04-tap" not in text
    )
    assert (
        "끝이 fell before인 후보 탑 1개: 블록 +2.0 [+2.0 ~ +2.0] mm, 위층 +1.9 [+1.9 ~ +1.9] mm"
        in text
    )
    assert "문 폭: 실물은 16.5 mm에서 섰다" in text and "+18.0 [+18.0 ~ +18.0] mm에서 섰다" in text
    # 위층이 아래층보다 더 따라온 양: 실물 4.8 - 1.0 = 3.8은 후보 탑이 읽은 0.5와 2.5의 띠 위에 있다
    assert "| 1 | pull +4 mm | +3.8 | +1.5 [+0.5 ~ +2.5] | 띠 위 | +1.5 [+0.4 ~ +2.6] |" in text
    # 손이 실제로 간 양: 실물 3.8 - 1.0 = 2.8은 후보 탑이 읽은 4 - 1.5와 4 - 0.5의 띠 안에 있다
    assert "| 1 | pull +4 mm | +2.8 | +3.0 [+2.5 ~ +3.5] | 띠 안 | +3.5 [+3.4 ~ +3.6] |" in text
    # 손이 올라간 양은 후보 탑에 읽은 값이 없어 참값의 띠에 견준다
    assert "| 1 | pull +4 mm | -0.4 | - | 띠 아래 | -0.1 [-0.1 ~ -0.1] |" in text
    # 멀리 물러난 걸음은 실물이 면을 읽지 않아 어느 표에도 없다
    assert "| 2 | back" not in text
    # 후보 탑마다 읽은 값 (참값)
    assert "| 실물 | left | +3.8 |" in text
    assert "| 씨앗 1 (slope) | held | +2.5 (+2.6) |" in text
    assert "씨앗 2" not in text
