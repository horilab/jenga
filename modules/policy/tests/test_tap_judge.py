"""톡 판단 v0: 끝면 자리를 모르면 미는 쪽이 잡힐 다시 보기를 고르고, 알면 톡을 치고, 같은 장면에서 실패한 톡과 이미 본
보기는 되풀이하지 않는다. 12-10 톡 판의 장면(톡 자세 83 mm에서 깊이가 안 읽힘)을 본뜬다."""

from pathlib import Path

import numpy as np

from horilab_msgs import Pose
from horilab_policy import decide, load_spec, make_policy, seeded
from jenga_msgs import (
    JudgeAnswer,
    SceneBlock,
    SceneState,
    Slot,
    TapJudgeRequest,
    Tried,
    TwinFix,
    ViewOption,
)
from jenga_scene import fingerprint

ROOT = Path(__file__).resolve().parents[3]
JUDGE = make_policy(load_spec(ROOT / "params" / "policies" / "tap-judge-0.toml"))
PUSH = [1.0, 0.0, 0.0]
SLOT = Slot(layer=8, index=-1)


def scene(dx_mm: float = 0.0) -> SceneState:
    """8층 세 블록 (길이가 x 쪽). dx_mm는 트윈 옮김을 받은 뒤의 장면."""
    blocks = []
    for k, i in enumerate((-1, 0, 1)):
        T = np.eye(4)
        T[:3, 3] = [0.3 + dx_mm / 1000, i * 0.025, 0.0075 + 0.015 * 7]
        blocks.append(
            SceneBlock(
                id=k,
                pose=Pose.from_matrix(T),
                sigma_mm=1.4,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
                slot=Slot(layer=8, index=i),
            )
        )
    return SceneState(t_ms=0, blocks=blocks)


VIEWS = [
    ViewOption(name="frames", kind="frames", distance_mm=83.0, push_held=0.0),
    ViewOption(name="back80", kind="back", distance_mm=163.0, push_held=0.03),
    ViewOption(name="end", kind="end", distance_mm=123.0, push_held=0.9),
    ViewOption(name="corner", kind="corner", distance_mm=210.0, push_held=0.4),
]


def fix(held_x: float, rms: float = 1.0) -> TwinFix:
    rest = (1.0 - held_x) / 2
    return TwinFix(
        shift_mm=[6.0, 0.0, 0.0],
        normals=[[held_x, 0.0, 0.0], [0.0, rest, 0.0], [0.0, 0.0, rest]],
        rms_mm=rms,
        points=20000,
    )


def ask(
    state: SceneState,
    *,
    twin: TwinFix | None = None,
    kind: str | None = None,
    tried: list[Tried] | None = None,
    views: list[ViewOption] | None = None,
    seed: int = 0,
    probe: float | None = None,
) -> JudgeAnswer:
    request = TapJudgeRequest(
        target=0,
        slot=SLOT,
        push=PUSH,
        scene=state,
        fix=twin,
        fix_kind=kind,  # type: ignore[arg-type]
        views=VIEWS if views is None else views,
        tried=tried or [],
        probe_mm=probe,
    )
    answer, _ = decide(JUDGE, request, seeded(seed, "tap-judge"), n=1)
    assert isinstance(answer, JudgeAnswer)
    return answer


def test_unknown_face_picks_a_view_that_holds_the_push_axis() -> None:
    """12-10: 톡 자세 앞 장은 depth_sparse라 트윈 옮김이 없다. 같은 자리 장 더 받기(83 mm, 미는 쪽 안 잡힘)나 그
    축으로 물러나기가 아니라, 미는 쪽이 잡히는 끝면 앞이나 모서리 보기를 고른다. 모르는 채 치는 톡은 뽑기로도 고르지
    않는다 (12-09·12-10에 두 번 다 못 닿았다). 씨앗이 달라도 그렇다."""
    for seed in range(40):
        answer = ask(scene(), seed=seed)
        assert not answer.cannot
        assert answer.ranked[0].kind == "view", seed
        assert answer.ranked[0].view in ("end", "corner"), seed
        frames = next(c for c in answer.ranked if c.view == "frames")
        assert frames.blocked  # 미는 쪽이 안 잡혀 얻을 것이 없다


def test_a_blind_tap_is_the_last_thing_tried() -> None:
    """볼 길이 다 막혔으면(이미 봤거나 후보가 없으면) 끝면 자리를 모르는 톡을 마지막으로 해 본다 (닿으면 그것도 재기다)."""
    answer = ask(scene(), views=[])
    assert not answer.cannot and answer.ranked[0].kind == "tap"
    assert answer.ranked[0].situation == "nofix"


def test_a_side_only_fix_does_not_count_as_knowing_the_face() -> None:
    """톡 자세에서 깊이가 읽혀도 탑 옆면(미는 쪽에 수직)만 보면 끝면 자리를 모른다 (미는 쪽을 잡은 점이 모자람)."""
    answer = ask(scene(), twin=fix(0.005), kind="tap_view")  # 미는 쪽을 잡은 점 100
    tap = next(c for c in answer.ranked if c.kind == "tap")
    assert tap.situation == "nofix" and answer.ranked[0].kind == "view"


def test_known_face_taps_and_views_have_nothing_to_add() -> None:
    answer = ask(scene(6.0), twin=fix(0.9), kind="end")
    assert answer.ranked[0].kind == "tap" and answer.ranked[0].situation == "end"
    assert all(c.blocked for c in answer.ranked if c.kind == "view")


def test_a_failed_tap_is_not_repeated_in_the_same_scene_and_reopens_views() -> None:
    """끝면 앞으로 고친 트윈으로 쳤는데 못 닿았다: 같은 장면에서는 톡을 막고, 그 보기도 이미 봤으니 다른 보기를 고른다."""
    state = scene(6.0)
    wide = fingerprint(state, None)
    tried = [
        Tried(
            key="view:end",
            fingerprint=fingerprint(scene(), None),
            situation="end|2",
            ok=True,
            outcome="good",
            t_ms=1,
        ),
        Tried(
            key="view:end",
            fingerprint=wide,
            situation="end|2",
            ok=True,
            outcome="good",
            t_ms=2,
        ),
        Tried(
            key="tap:0",
            fingerprint=fingerprint(state, 0),
            situation="end",
            ok=False,
            outcome="no_contact",
            t_ms=3,
        ),
    ]
    answer = ask(state, twin=fix(0.9), kind="end", tried=tried)
    tap = next(c for c in answer.ranked if c.kind == "tap")
    end = next(c for c in answer.ranked if c.view == "end")
    assert tap.blocked and end.blocked and "이미 봤다" in end.why
    assert answer.ranked[0].kind == "view" and answer.ranked[0].view == "corner"


def test_views_that_keep_failing_lose_to_ones_that_work() -> None:
    """이 판에서 모서리 보기가 세 번 잘 안 보였고(장면은 그때마다 달랐다) 끝면 앞 보기는 잘 보였다: 끝면 앞을 더
    고른다. 처음 값만으로는 모서리(먼 거리)가 앞선다 (앞 시험)."""
    bad = [
        Tried(
            key="view:corner",
            fingerprint=fingerprint(scene(10.0 + 5 * k), None),
            situation="corner|4",
            ok=False,
            outcome="depth_sparse",
            t_ms=k,
        )
        for k in range(3)
    ]
    good = [
        Tried(
            key="view:end",
            fingerprint=fingerprint(scene(30.0 + 5 * k), None),
            situation="end|2",
            ok=True,
            outcome="good",
            t_ms=10 + k,
        )
        for k in range(3)
    ]
    before = [ask(scene(), seed=s).ranked[0].view for s in range(30)]
    after = [ask(scene(), tried=bad + good, seed=s).ranked[0].view for s in range(30)]
    assert before.count("corner") > before.count("end")
    assert after.count("end") > after.count("corner")


def test_nothing_left_skips_with_reasons() -> None:
    state = scene()
    tried = [
        Tried(
            key="tap:0",
            fingerprint=fingerprint(state, 0),
            situation="nofix",
            ok=False,
            outcome="no_contact",
            t_ms=1,
        )
    ]
    answer = ask(state, tried=tried, views=[])
    assert answer.cannot and answer.ranked[0].kind == "skip"
    assert any("이미 실패" in r for r in answer.reasons)
    assert any("다시 보기가 없다" in r for r in answer.reasons)


def no_contact(state: SceneState, key: str = "tap:0", situation: str = "end") -> Tried:
    return Tried(
        key=key,
        fingerprint=fingerprint(state, 0),
        situation=situation,
        ok=False,
        outcome="no_contact",
        t_ms=5,
    )


def test_after_a_no_contact_tap_probing_deeper_is_offered() -> None:
    """고친 트윈으로 쳤는데 손가락이 끝까지 가도 못 닿았다: 같은 톡은 막고, 출발을 더 보내 치는 더듬기 후보가 열린다.
    볼 길이 없으면 더듬기를 고른다."""
    state = scene(6.0)
    answer = ask(state, twin=fix(0.9), kind="end", tried=[no_contact(state)], views=[], probe=6.0)
    assert not answer.cannot
    first = answer.ranked[0]
    assert first.kind == "tap" and first.situation == "probe" and first.key == "tap:0:더듬기6"
    plain = next(c for c in answer.ranked if c.key == "tap:0")
    assert plain.blocked


def test_a_failed_probe_depth_is_not_repeated_but_a_deeper_one_is_open() -> None:
    state = scene(6.0)
    tried = [no_contact(state), no_contact(state, "tap:0:더듬기6", "probe")]
    again = ask(state, twin=fix(0.9), kind="end", tried=tried, views=[], probe=6.0)
    assert again.cannot  # 같은 깊이는 막혔고 볼 길도 없다
    deeper = ask(state, twin=fix(0.9), kind="end", tried=tried, views=[], probe=12.0)
    assert deeper.ranked[0].key == "tap:0:더듬기12"


def test_no_probe_without_the_flow_offering_it() -> None:
    state = scene(6.0)
    answer = ask(state, twin=fix(0.9), kind="end", tried=[no_contact(state)], views=[])
    assert all(c.situation != "probe" for c in answer.ranked)
    assert answer.cannot
