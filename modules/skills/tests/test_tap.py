"""톡을 가짜 셋으로 돌린다: 끝면 앞에서 앞 장, 걸음마다 조금 더 밀고 같은 자세에서 장, 과녁이 정한 만큼 가면 그친다."""

import itertools
import math
from collections.abc import Sequence
from pathlib import Path

import pytest

from horilab_msgs import Pose, run
from horilab_robot import Grip, GuardedLine, Line, Margin, Moved, Named, PathTo, ToPose
from jenga_msgs import (
    BlockMove,
    Look,
    PushStepAnswer,
    PushStepRequest,
    SceneBlock,
    SceneState,
    Seen,
    TapRecord,
)
from jenga_skills import (
    TOWER,
    LookFailed,
    Pusher,
    Reach,
    push_steps,
    push_watched,
    scene_layers,
    slot_name,
    tap_arm,
    tap_gripper,
    tap_view,
    watch,
    watch_stop,
    watched_stand,
)
from jenga_skills.fake import Fakes, fake_table
from jenga_tower import TowerGeometry, load_params, place_target

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
_, POSES = fake_table(P)
LAYER, INDEX, SIGN = 6, 0, 1


def test_the_pose_table_names_gripper_taps() -> None:
    reach = Reach.from_names(["jenga/대기", tap_view(8, -1, 1), tap_view(10, 1, -1)])
    assert reach.taps == {(8, -1, 1), (10, 1, -1)}


def test_a_gripper_tap_widens_by_expanding_watching_then_moves_back() -> None:
    """가짜 세상은 그리퍼를 벌려도 블록이 안 밀린다: 과녁이 안 움직여 다 벌린 데까지 가고, 막히지 않았으니 옮기기로
    처음 폭에 되돌린다."""
    f = Fakes(P, poses=POSES)
    scene = SceneState(t_ms=0, blocks=[])
    record = run(tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 0.0, 1.0), f.answer)
    view = tap_view(8, -1, 1)
    path = next(q for q in f.robot.log if isinstance(q, PathTo))
    assert path.to == Named(name=view) and path.precise
    grips = [(q.action, q.width_mm) for q in f.robot.log if isinstance(q, Grip)]
    assert grips[0] == ("move", 32.0) and grips[-1] == ("move", 32.0)
    assert [w for a, w in grips[1:-1]] == [34.0 + 2 * k for k in range(9)]
    assert {a for a, _ in grips[1:-1]} == {"expand"}
    looks = [q.what for q in f.robot.log if isinstance(q, Look)]
    assert looks == ["before"] + ["change"] * 10
    assert record.method == "gripper" and record.gap_mm == 6.0
    assert [s.finger_mm for s in record.steps] == [1.0 * k for k in range(1, 10)]
    assert record.finger_mm == 9.0 and not any(s.blocked for s in record.steps)


def test_a_gripper_tap_stands_off_by_the_twin_fix() -> None:
    """다시 본 장들로 과녁 자리를 6 mm 고쳤으면, 자세 표의 톡 자세에 선 뒤 끝점을 그만큼 옮겨 서고 기록에 남긴다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = SceneState(t_ms=0, blocks=[])
    shift = (6.0, -1.0, 0.5)
    record = run(
        tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 0.0, 1.0, shift_mm=shift),
        f.answer,
    )
    paths = [q for q in f.robot.log if isinstance(q, PathTo)]
    assert paths[0].to == Named(name=view)
    assert isinstance(paths[1].to, ToPose) and paths[1].precise
    named = poses[view].xyz_mm
    assert paths[1].to.pose.xyz_mm == pytest.approx(
        [a + b for a, b in zip(named, shift, strict=True)]
    )
    assert paths[1].to.pose.quat_xyzw == poses[view].quat_xyzw
    assert record.shift_mm == list(shift)
    assert record.probe_mm is None and not any(isinstance(q, Line) for q in f.robot.log)


def test_a_probing_tap_goes_in_and_out_straight_with_the_given_tower_margin() -> None:
    """더듬어 치기: 고친 톡 자세에 선 뒤 미는 쪽으로 6 mm 곧게 들어가 치고, 뗀 뒤 장까지 찍고 곧게 나온다. 두 직선만
    준 탑 묶음 여유로 간다 (2026-12-11: 장면의 여유 3 mm로는 손가락이 아래층 블록에 막힌다)."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = SceneState(t_ms=0, blocks=[])
    shift, probe = (1.0, -1.0, 0.5), (6.0, 0.0, 0.0)
    margins = [Margin(other=TOWER, mm=0.5)]
    record = run(
        tap_gripper(
            8,
            -1,
            1,
            1,
            5,
            scene,
            1.5,
            6.0,
            32.0,
            50.0,
            0.0,
            1.0,
            shift_mm=shift,
            probe_mm=probe,
            probe_margins=margins,
        ),
        f.answer,
    )
    start = [a + b for a, b in zip(poses[view].xyz_mm, shift, strict=True)]
    deep = [a + b for a, b in zip(start, probe, strict=True)]
    paths = [q for q in f.robot.log if isinstance(q, PathTo)]
    assert isinstance(paths[-1].to, ToPose) and paths[-1].to.pose.xyz_mm == pytest.approx(start)
    lines = [q for q in f.robot.log if isinstance(q, Line)]
    assert len(lines) == 2
    assert lines[0].to.xyz_mm == pytest.approx(deep) and lines[1].to.xyz_mm == pytest.approx(start)
    for line in lines:
        assert line.margins == margins and line.allowed == []
        assert line.exit_to is not None and line.exit_to.xyz_mm == pytest.approx(start)
    # 앞 장, 넓히기 9걸음, 뗀 뒤 장은 다 깊은 자리에서
    order = [type(q).__name__ for q in f.robot.log if isinstance(q, Line | Look)]
    assert order == ["Line", *["Look"] * 11, "Line"]
    assert record.shift_mm == list(shift) and record.probe_mm == list(probe)


def test_a_probing_tap_whose_look_fails_lets_go_and_backs_out_before_raising() -> None:
    """더듬기 중 셋째 넓히기 뒤 장을 못 받았다 (12-11 리허설: 카메라가 장을 안 보냄): 손가락을 처음 폭으로 되돌리고
    곧게 나온 뒤 오류를 올린다. 벌린 손가락이 블록을 누른 채나 깊은 자리에서 다음 길을 떠나지 않는다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    changes = 0

    def answer(q: object) -> object:
        nonlocal changes
        if isinstance(q, Look) and q.what == "change":
            changes += 1
            if changes == 3:
                f.robot.log.append(q)
                raise RuntimeError("기다림 상한 안에 맞는 장이 0장뿐이다")
        return f.answer(q)  # type: ignore[arg-type]

    shift, probe = (1.0, -1.0, 0.5), (6.0, 0.0, 0.0)
    margins = [Margin(other=TOWER, mm=0.5)]
    scene = SceneState(t_ms=0, blocks=[])
    tap = tap_gripper(
        8,
        -1,
        1,
        1,
        5,
        scene,
        1.5,
        6.0,
        32.0,
        50.0,
        0.0,
        1.0,
        shift_mm=shift,
        probe_mm=probe,
        probe_margins=margins,
    )
    with pytest.raises(RuntimeError, match="0장"):
        run(tap, answer)
    start = [a + b for a, b in zip(poses[view].xyz_mm, shift, strict=True)]
    failed, grip, out = [q for q in f.robot.log if isinstance(q, Grip | Line | Look)][-3:]
    assert isinstance(failed, Look) and failed.what == "change"
    assert isinstance(grip, Grip) and (grip.action, grip.width_mm) == ("move", 32.0)
    assert isinstance(out, Line) and out.to.xyz_mm == pytest.approx(start)
    assert out.margins == margins


def test_a_gripper_tap_that_gets_blocked_stops_and_releases() -> None:
    """셋째 넓히기에서 손가락이 막혀 선다 (아주 빡빡한 블록): 그 걸음에서 그치고, 쥔 것 풀기로 처음 폭에 되돌린다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(
        iter(POSES.values())
    )  # 끝점이 있기만 하면 된다 (가짜 세상의 잡기를 바꿔 끼운다)
    f = Fakes(P, poses=poses)
    calls: list[float] = []

    def grasp(tcp: object, action: str, width: float) -> float | None:
        calls.append(width)
        return 0.037 if len(calls) == 3 else None  # 37 mm에서 막힌다

    f.world.grasp = grasp  # type: ignore[method-assign]
    scene = SceneState(t_ms=0, blocks=[])
    record = run(tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 0.0, 1.0), f.answer)
    grips = [(q.action, q.width_mm) for q in f.robot.log if isinstance(q, Grip)]
    assert grips == [
        ("move", 32.0),
        ("expand", 34.0),
        ("expand", 36.0),
        ("expand", 38.0),
        ("release", 32.0),
    ]
    assert [s.blocked for s in record.steps] == [False, False, True]
    assert record.steps[-1].finger_mm == pytest.approx(2.5) and record.finger_mm == pytest.approx(
        2.5
    )


def test_an_arm_tap_steps_in_from_the_gap_until_the_target_moves() -> None:
    """가짜 세상의 끝면은 트윈과 같은 자리다: 끝면 5 mm 앞에서 앞 장, 첫 걸음 2 mm(닿지 않는다)는 지킴이 없이, 그 뒤
    0.5 mm씩 가서 닿고, 과녁이 1.25 mm를 넘게 간 걸음(끝면 너머 1.5 mm)에서 그친다. 걸음마다 앞 걸음의 깊이까지 지킴이
    없이 → 지킴이 직선으로 새 0.5 mm만 → 출발 자리로 돌아오기 → 장이다 (지킴이 직선이 길면 헛걸린다, 12-09)."""
    f = Fakes(P, poses=POSES)
    for layer, index in GEOM.slots():
        f.world.add(place_target(GEOM, P, layer, index))
    i = f.world.block_at(LAYER, INDEX)
    assert i is not None
    pusher = Pusher(P, GEOM, LAYER, INDEX, SIGN, slot_name(LAYER, INDEX))
    scene = SceneState(t_ms=0, blocks=[])
    record = run(
        tap_arm(
            pusher, f.world.blocks[i].copy(), 1, i, scene, 1.25, 5.0, 4.0, 2.0, 0.5, 5.0, 3.0, 25.0
        ),
        f.answer,
    )
    view = tap_view(LAYER, INDEX, SIGN)
    looks = [q for q in f.robot.log if isinstance(q, Look)]
    assert {q.view for q in looks} == {view}
    assert [q.what for q in looks] == ["before"] + ["change"] * 10
    moves = [q for q in f.robot.log if isinstance(q, Look | GuardedLine | Line)]
    order = [type(q).__name__ for q in moves]
    after_before = order[order.index("Look") + 1 :]
    assert after_before == ["Line", "Line", "Look"] + [
        "Line",
        "GuardedLine",
        "Line",
        "Look",
    ] * 9 + ["Line"]
    guarded = [
        math.dist(a.to.to_matrix()[:3, 3], b.to.to_matrix()[:3, 3]) * 1e3
        for a, b in itertools.pairwise(moves)
        if isinstance(a, Line) and isinstance(b, GuardedLine)
    ]
    assert guarded == pytest.approx([0.5] * 9)  # 지킴이 직선은 새로 미는 0.5 mm만
    assert isinstance(record, TapRecord) and record.method == "arm" and record.gap_mm == 5.0
    assert record in f.robot.log  # 수 기록에 남긴다
    assert [s.finger_mm for s in record.steps] == pytest.approx([2.0 + 0.5 * k for k in range(10)])
    first = next(
        k
        for k, s in enumerate(record.steps)
        if any(m.block == i and m.u_mm**2 + m.v_mm**2 > 1e-6 for m in s.moves)
    )
    assert record.steps[first].finger_mm == pytest.approx(5.5)  # 닿은 걸음: 끝면 너머 0.5 mm
    moved = {m.block: math.hypot(m.u_mm, m.v_mm) for m in record.after}
    assert moved[i] == pytest.approx(1.5, abs=0.05)
    assert max(v for b, v in moved.items() if b != i) < 1e-6


def test_a_gripper_tap_stops_when_a_neighbor_moves_instead_of_the_target() -> None:
    """첫 넓히기에서 과녁(5)이 아니라 이웃(7)이 2 mm 밀렸다: 손가락이 이웃을 미는 중이라 그 걸음에서 그친다 (2026-12-11,
    더듬어 치기의 안전)."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)

    def answer(q: object) -> object:
        if isinstance(q, Look) and q.what == "change":
            f.robot.log.append(q)
            return Seen(
                t_ms=2,
                still=True,
                moves=[BlockMove(block=7, u_mm=2.0, v_mm=0.0, spread_mm=0.1, pixels=5000)],
            )
        return f.answer(q)  # type: ignore[arg-type]

    scene = SceneState(t_ms=0, blocks=[])
    # 첫 걸음에 손가락 3 mm (free 3): 이웃 2 mm는 손가락이 간 거리 안이라 믿는다
    record = run(tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 3.0, 1.0), answer)
    assert len(record.steps) == 1


def test_a_gripper_tap_stops_after_a_step_it_cannot_see() -> None:
    """못 본 걸음(장을 못 맞춤) 뒤에는 더 가지 않는다 (걸음 0 검토: 12-11 판 중에 "못 맞춰도 끝까지"로 바꿨는데, 못 맞춘
    까닭이 실제로는 팔이 밀려 카메라가 돈 것, 곧 닿음이었다)."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    looks = iter(
        [
            Seen(t_ms=2, still=True, warnings=["unaligned"]),
            Seen(
                t_ms=2,
                still=True,
                moves=[BlockMove(block=5, u_mm=2.5, v_mm=0.0, spread_mm=1.3, pixels=255)],
            ),
            Seen(
                t_ms=2,
                still=True,
                moves=[BlockMove(block=7, u_mm=9.0, v_mm=0.0, spread_mm=0.1, pixels=5000)],
            ),
        ]
    )

    def answer(q: object) -> object:
        if isinstance(q, Look) and q.what == "change":
            f.robot.log.append(q)
            return next(looks, Seen(t_ms=2, still=True))
        return f.answer(q)  # type: ignore[arg-type]

    scene = SceneState(t_ms=0, blocks=[])
    record = run(tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 3.0, 0.5), answer)
    assert record.finger_mm == pytest.approx(3.0)  # 첫 걸음(free)에서 그쳤다
    assert len(record.steps) == 1
    assert not record.steps[0].aligned


def _scene_of_layers(layers: dict[int, int]) -> SceneState:
    return SceneState(
        t_ms=0,
        blocks=[
            SceneBlock(
                id=i,
                pose=Pose(xyz_mm=[0.0, 0.0, 9.0 + 18.17 * (L - 1)], quat_xyzw=[0, 0, 0, 1]),
                sigma_mm=1.0,
                sigma_deg=1.0,
                shape="up",
                shape_from="pose",
                seen=1,
                last_seen_ms=0,
            )
            for i, L in layers.items()
        ],
    )


def test_watch_reads_the_push_against_far_layers() -> None:
    """출발 자리로 돌아와 본 장: 기준 층(과녁에서 두 층 넘게)은 팔이 돌아온 흔들림만큼(0.1 mm) 움직였고, 과녁은 1.6 mm
    밀렸다. 기준을 빼면 과녁 1.5, 이웃 0이고, 그칠 까닭은 pushed다."""
    layers = scene_layers(_scene_of_layers({1: 4, 2: 5, 3: 6, 4: 7, 5: 8}))
    assert layers == {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    moves = [BlockMove(block=3, u_mm=1.6, v_mm=0.0, spread_mm=0.1, pixels=5000)] + [
        BlockMove(block=b, u_mm=0.1, v_mm=0.0, spread_mm=0.1, pixels=5000) for b in (1, 2, 4, 5)
    ]
    w = watch(moves, layers, 3)
    assert w is not None
    assert w.target == pytest.approx(1.5) and w.neighbor == pytest.approx(0.0)
    assert w.reference == pytest.approx(0.1) and w.references == 2
    assert watch_stop(w, 1.5) == "pushed"
    assert watch_stop(w, 2.0) == ""


def test_watch_stop_says_unsure_when_the_lower_layers_moved_too() -> None:
    """아래층까지 다 같이 2 mm 움직였으면 카메라가 비켜 섰는지 탑이 통째로 미끄러졌는지 모른다(unsure). 위층만 과녁과 같이
    움직였으면 resisted다. 과녁이나 기준을 못 보면 unseen, 이웃이 끌리면 dragged다."""
    layers = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    moves = [
        BlockMove(block=b, u_mm=2.0, v_mm=0.0, spread_mm=0.1, pixels=5000) for b in (1, 2, 3, 4, 5)
    ]
    assert watch_stop(watch(moves, layers, 3), 1.5) == "unsure"
    assert watch_stop(watch(moves[:1], layers, 3), 1.5) == "unseen"
    upper = [m if m.block > 2 else m.model_copy(update={"u_mm": 0.0}) for m in moves]
    assert watch_stop(watch(upper, layers, 3), 1.5) == "resisted"
    still = [m.model_copy(update={"u_mm": 0.0}) for m in moves]
    dragged = [m if m.block != 4 else m.model_copy(update={"u_mm": 1.0}) for m in still]
    w = watch(
        [*dragged, BlockMove(block=6, u_mm=0.0, v_mm=0.0, spread_mm=0.1, pixels=5000)],
        {**layers, 6: 4},
        3,
    )
    assert watch_stop(w, 1.5) == "dragged"


# 12-12 판 1 뗀 뒤 장의 층 띠 옮김 [mm] (`build/run1-2026-12-12/steps_replay.py`): 과녁 층(긴 옆면)과 보인 층들. 사용자
# 사진에서는 8층 −1만 눈에 띄었다. 층끼리 견주면 과녁만 밀린 톡(11·8층), 위층이 같이 밀린 톡(12·10·7층), 보인 층이 다 같이
# 움직인 톡(9·5층: 카메라가 비켜 섰거나 탑이 통째로 미끄러짐, 이 장으로는 못 가린다)으로 갈린다.
RUN1_AFTER = {
    "12/-1": (12, {13: 1.56, 12: 2.09, 11: 0.15}, "resisted"),
    "11/-1": (11, {12: -0.05, 11: -2.34, 10: 0.16}, "pushed"),
    "10/-1": (10, {12: 1.62, 11: 1.80, 10: 1.66, 9: 0.52, 8: 0.60}, "resisted"),
    "9/-1": (9, {10: -0.96, 9: -1.29, 8: -1.02}, "unsure"),
    "8/-1": (8, {10: 0.33, 9: 0.24, 8: 2.72, 7: 0.24, 6: 0.29}, "pushed"),
    "7/-1": (7, {8: -1.47, 7: -1.35, 6: -0.54}, "resisted"),
    "5/-1": (5, {6: -1.16, 5: -1.49, 4: -1.20, 3: -1.47}, "unsure"),
}


@pytest.mark.parametrize("slot", sorted(RUN1_AFTER))
def test_watch_reads_the_run1_taps_against_the_lower_layers(slot: str) -> None:
    """12-12 판 1의 일곱 톡: 아래층을 기준으로 읽으면 카메라가 비켜 선 장(보인 층이 다 같이 움직임)을 탑이 밀린 것으로 읽지
    않고 unsure로, 위층이 같이 밀린 장을 resisted로, 과녁만 밀린 장을 pushed로 읽는다 (판 중 고리는 9·7·5층을 "탑 통째
    밀림"으로, 10층을 "닿음"으로 셌다)."""
    target, bands, want = RUN1_AFTER[slot]
    moves = [
        BlockMove(block=layer, u_mm=mm, v_mm=0.0, spread_mm=0.1, pixels=5000)
        for layer, mm in bands.items()
    ]
    layers = {layer: layer for layer in bands}
    assert watch_stop(watch(moves, layers, target), 1.5) == want


def test_watch_drops_reads_whose_windows_disagree() -> None:
    """12-12 판 1 톡 1의 첫 걸음 장: 13·11층 창이 1.1 mm 갈렸다. 갈린 읽기를 버리면 기준(아래층)이 없어 모름(None)이다."""
    moves = [
        BlockMove(block=13, u_mm=0.64, v_mm=0.0, spread_mm=1.1, pixels=5000),
        BlockMove(block=12, u_mm=1.76, v_mm=0.0, spread_mm=0.0, pixels=5000),
        BlockMove(block=11, u_mm=-0.75, v_mm=0.0, spread_mm=1.1, pixels=5000),
    ]
    assert watch(moves, {13: 13, 12: 12, 11: 11}, 12) is None


def test_an_asked_push_takes_the_steps_the_policy_answers_and_reads_each_against_the_first_frame() -> (
    None
):
    """정책에 묻는 보며 밀기 (0007의 1, 걸음 2): 첫 걸음(free 3 mm)은 묻지 않고 간 뒤 걸음마다 묻는다. 물음에는 그때까지의
    읽기(처음 장 대비, 아래층 기준)와 걸음 깊이, 믿은 끝면에서 간 깊이가 실린다. 답한 깊이만큼 지킴이 직선으로 더 밀고
    출발 자리로 돌아와 보며, 정책이 그만이라 하면 그친다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3, 4: 4, 5: 5})
    targets = iter([0.2, 1.8, 11.9])
    asked: list[PushStepRequest] = []
    answers = iter(
        [
            PushStepAnswer(action="push", step_mm=2.0),
            PushStepAnswer(action="push", step_mm=2.0),
            PushStepAnswer(action="push", step_mm=10.0),
            PushStepAnswer(action="stop"),
        ]
    )

    def answer(q: object) -> object:
        if isinstance(q, PushStepRequest):
            asked.append(q)
            return next(answers)
        if isinstance(q, Look) and q.what == "change":
            f.robot.log.append(q)
            t = next(targets, 11.9)
            below = [
                BlockMove(block=b, u_mm=0.3, v_mm=0.0, spread_mm=0.1, pixels=5000) for b in (1, 2)
            ]
            return Seen(
                t_ms=2,
                still=True,
                moves=[
                    BlockMove(block=3, u_mm=0.3 + t, v_mm=0.0, spread_mm=0.1, pixels=5000),
                    *below,
                ],
            )
        return f.answer(q)  # type: ignore[arg-type]

    margins = [Margin(other=TOWER, mm=0.5)]

    def asked_push():
        stand = yield from watched_stand(8, -1, 1, scene, 32.0)
        return (
            yield from push_steps(
                stand, 8, -1, 1, 1, 3, scene, (1.0, 0.0, 0.0), 6.0, 38.0, 3.0, 10.0, 3.0, 15.0,
                margins, rules="normal@1", must_extract=False,
            )
        )  # fmt: skip

    pushed = run(asked_push(), answer)
    record = pushed.record
    assert pushed.end == "stopped"
    assert [len(q.readings) for q in asked] == [0, 1, 2, 3]
    assert [q.pushed_mm for q in asked] == pytest.approx([-3.0, -1.0, 1.0, 11.0])
    assert asked[-1].steps_mm == pytest.approx([2.0, 2.0, 10.0])
    last = asked[-1].readings[-1]
    assert last.seen and last.target_seen and last.target_mm == pytest.approx(11.9)
    assert last.reference_mm == pytest.approx(0.3), (
        "아래층이 같이 움직인 만큼(카메라 비킴)은 기준에만 남는다"
    )
    order = [type(q).__name__ for q in f.robot.log if isinstance(q, Line | GuardedLine | Look)]
    assert order == [
        "Look", "Line",  # 앞 장, 첫 걸음 (묻지 않음)
        "GuardedLine", "Line", "Look",  # 첫 물음: 끝면 1 mm 앞까지 지킴이 직선, 돌아와 장
        "Line", "GuardedLine", "Line", "Look",  # 앞 깊이까지 지킴이 없이 → 새 2 mm만 지킴이
        "Line", "GuardedLine", "Line", "Look",
        "Look",  # 뗀 뒤 장
    ]  # fmt: skip
    assert [s.finger_mm for s in record.steps] == pytest.approx([5.0, 7.0, 17.0])
    assert record.command_mm == 10.0


def _motion_before_each_change(log: Sequence[object]) -> list[object]:
    """걸음 장·뗀 뒤 장(Look change)마다 바로 앞의 움직임 물음."""
    out: list[object] = []
    last: object = None
    for q in log:
        if isinstance(q, Line | GuardedLine | PathTo):
            last = q
        elif isinstance(q, Look) and q.what == "change":
            out.append(last)
    return out


def _asked_push_log(script: list[str]) -> tuple[str, int, list[object], Pose]:
    """정책이 script("push"는 2 mm, "stop"은 그만)대로 답하는 보며 밀기: (그친 까닭, 걸음 수, 로봇 물음, 톡 자세)."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3})
    answers = iter(
        PushStepAnswer(action="push", step_mm=2.0) if a == "push" else PushStepAnswer(action="stop")
        for a in script
    )

    def answer(q: object) -> object:
        if isinstance(q, PushStepRequest):
            return next(answers)
        return f.answer(q)  # type: ignore[arg-type]

    def asked_push():
        stand = yield from watched_stand(8, -1, 1, scene, 32.0)
        return (
            yield from push_steps(
                stand, 8, -1, 1, 1, 3, scene, (1.0, 0.0, 0.0), 6.0, 10.0, 3.0, 10.0, 3.0, 15.0, [],
                rules="normal@1", must_extract=False,
            )
        )  # fmt: skip

    pushed = run(asked_push(), answer)
    return pushed.end, len(pushed.record.steps), list(f.robot.log), poses[view]


@pytest.mark.parametrize("script", [["push", "push", "stop"], ["stop"]])
def test_every_frame_of_an_asked_push_is_taken_after_standing_again_like_the_first(
    script: list[str],
) -> None:
    """앞 장은 정밀하게 서서 찍는다. 걸음 장도 곧게 돌아온 뒤 같은 마지막 움직임으로 출발 자리에 다시 서서 찍는다: 직선으로만
    돌아오면 카메라가 관절 헐거움만큼 비켜 서 기준(아래층)이 움직인 것으로 읽힌다 (12-12 실물 톡 18걸음 가운데 넷이
    0.5 mm 넘음). 정책이 첫 물음에 그만이라 해도 뗀 뒤 장은 다시 서서 찍는다."""
    end, steps, log, stand = _asked_push_log(script)
    assert end == "stopped" and steps == script.count("push")
    first = next(q for q in log if isinstance(q, PathTo))
    assert first.precise and first.to == Named(name=tap_view(8, -1, 1))
    before = _motion_before_each_change(log)
    assert len(before) == steps + 1  # 걸음 장들과 뗀 뒤 장
    for q in before:
        assert isinstance(q, PathTo) and q.precise, "장 앞의 마지막 움직임은 정밀하게 서기다"
        assert isinstance(q.to, ToPose)
        assert q.to.pose.xyz_mm == pytest.approx(stand.xyz_mm)
        assert q.to.pose.quat_xyzw == stand.quat_xyzw


def test_every_step_frame_of_a_watched_push_is_taken_after_standing_again_like_the_first() -> None:
    """톡 판 도구의 보며 밀기(`push_watched`)도 걸음마다 곧게 돌아온 뒤 출발 자리에 정밀하게 다시 서서 찍는다. 가짜 장은
    과녁이 0.2 mm만 가고 아래층은 그대로라 끝(끝면 너머 2 mm)까지 간다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3})

    def answer(q: object) -> object:
        if isinstance(q, Look) and q.what == "change":
            f.robot.log.append(q)
            return Seen(
                t_ms=2,
                still=True,
                moves=[
                    BlockMove(
                        block=b, u_mm=0.2 if b == 3 else 0.0, v_mm=0.0, spread_mm=0.1, pixels=5000
                    )
                    for b in (1, 2, 3)
                ],
            )
        return f.answer(q)  # type: ignore[arg-type]

    record = run(
        push_watched(
            8, -1, 1, 1, 3, scene, (1.0, 0.0, 0.0), 1.5, 6.0, 2.0, 32.0, 3.0, 2.0, 3.0, 15.0, []
        ),
        answer,
    )
    assert [s.finger_mm for s in record.steps] == pytest.approx([3.0, 5.0, 7.0, 8.0])
    before = _motion_before_each_change(f.robot.log)
    assert len(before) == len(record.steps) + 1
    for q in before:
        assert isinstance(q, PathTo) and q.precise and isinstance(q.to, ToPose)
        assert q.to.pose.xyz_mm == pytest.approx(poses[view].xyz_mm)


def test_an_asked_push_of_a_block_that_must_come_out_does_not_take_stop_and_keeps_to_the_reach() -> (
    None
):
    """꼭 빼야 하는 블록은 정책이 그만이라 해도 가장 작은 걸음을 민다. 한 걸음은 max_step으로, 깊이는 끝면 너머 reach로
    자른다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3})
    answers = iter([PushStepAnswer(action="stop"), PushStepAnswer(action="push", step_mm=50.0)])

    def answer(q: object) -> object:
        if isinstance(q, PushStepRequest):
            return next(answers, PushStepAnswer(action="push", step_mm=50.0))
        return f.answer(q)  # type: ignore[arg-type]

    def asked_push():
        stand = yield from watched_stand(8, -1, 1, scene, 32.0)
        return (
            yield from push_steps(
                stand, 8, -1, 1, 1, 3, scene, (1.0, 0.0, 0.0), 6.0, 4.0, 3.0, 5.0, 3.0, 15.0, [],
                rules="normal@1", must_extract=True,
            )
        )  # fmt: skip

    pushed = run(asked_push(), answer)
    record = pushed.record
    assert pushed.end == "reached"
    assert [s.finger_mm for s in record.steps] == pytest.approx([3.5, 8.5, 10.0])


def test_a_watched_stand_shifts_from_the_table_pose_not_from_where_the_arm_was_measured() -> None:
    """옮겨 서기는 자세 표 톡 자세의 끝점(로봇 모듈 FK)에서 셈한다: 섰을 때 잰 끝점은 팔이 다 서기 전이면 어긋난다 (12-12
    리허설 2: 2.5 mm 낮게 받아 옮겨 선 자리에서 손가락이 아래층 블록과 0.4 mm)."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    base = next(iter(POSES.values()))
    poses[view] = base
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3})
    x, y, z = base.xyz_mm

    def answer(q: object) -> object:
        if isinstance(q, PathTo) and isinstance(q.to, Named):
            f.answer(q)
            return Moved(tcp=Pose(xyz_mm=[x, y, z - 2.5], quat_xyzw=base.quat_xyzw))  # 덜 선 팔
        return f.answer(q)  # type: ignore[arg-type]

    stand = run(watched_stand(8, -1, 1, scene, 32.0, (0.0, -1.0, 0.0), base=base), answer)
    assert stand.start.xyz_mm == pytest.approx([x, y - 1.0, z])
    shifted = [q.to for q in f.robot.log if isinstance(q, PathTo) and isinstance(q.to, ToPose)]
    assert isinstance(shifted[-1], ToPose)
    assert shifted[-1].pose.xyz_mm == pytest.approx([x, y - 1.0, z])


@pytest.mark.parametrize("fail", [None, "change", "before"])
def test_a_watched_push_leaves_the_tap_stand_before_another_skill_can_open_the_gripper(
    fail: str | None,
) -> None:
    """그리퍼 톡 자세는 그리퍼가 미는 쪽으로 벌어진다: 그 자리에서 밀기 열림(58 mm)으로 벌리면 미는 손가락이 과녁 안으로
    들어간다 (12-12 리허설). 보며 밀기는 끝날 때, 걸음 장을 못 받아 올릴 때, 앞 장을 못 받아 올릴 때 다 미는 쪽 반대로
    leave_mm 곧게 물러난다."""
    view = tap_view(8, -1, 1)
    poses = dict(POSES)
    poses[view] = next(iter(POSES.values()))
    f = Fakes(P, poses=poses)
    scene = _scene_of_layers({1: 1, 2: 2, 3: 3})
    margins = [Margin(other=TOWER, mm=0.5)]

    def answer(q: object) -> object:
        if isinstance(q, PushStepRequest):
            return PushStepAnswer(action="stop")
        if isinstance(q, Look) and q.what == fail:
            raise LookFailed(f"{q.view}: 장을 못 받음 (시험)")
        return f.answer(q)  # type: ignore[arg-type]

    def asked_push():
        stand = yield from watched_stand(
            8, -1, 1, scene, 32.0, push_mm=(1.0, 0.0, 0.0), leave_mm=12.0, margins=margins
        )
        return (
            yield from push_steps(
                stand, 8, -1, 1, 1, 3, scene, (1.0, 0.0, 0.0), 6.0, 10.0, 3.0, 10.0, 3.0, 15.0,
                margins, rules="normal@1", must_extract=False, leave_mm=12.0,
            )
        )  # fmt: skip

    if fail is None:
        assert run(asked_push(), answer).end == "stopped"
    else:
        with pytest.raises(LookFailed):
            run(asked_push(), answer)
    moves = [q for q in f.robot.log if isinstance(q, Line | GuardedLine | PathTo | Grip)]
    start = next(iter(POSES.values())).xyz_mm
    last = moves[-1]
    assert isinstance(last, Line), "마지막 움직임은 물러나는 직선이다"
    assert last.to.xyz_mm == pytest.approx([start[0] - 12.0, start[1], start[2]])
