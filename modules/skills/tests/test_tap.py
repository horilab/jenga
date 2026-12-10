"""톡을 가짜 셋으로 돌린다: 끝면 앞에서 앞 장, 걸음마다 조금 더 밀고 같은 자세에서 장, 과녁이 정한 만큼 가면 그친다."""

import itertools
import math
from pathlib import Path

import pytest

from horilab_msgs import run
from horilab_robot import Grip, GuardedLine, Line, Named, PathTo, ToPose
from jenga_msgs import BlockMove, Look, SceneState, Seen, TapRecord
from jenga_skills import Pusher, Reach, slot_name, tap_arm, tap_gripper, tap_view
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
                moves=[BlockMove(block=7, u_mm=2.0, v_mm=0.0, spread_mm=0.1, pixels=500)],
            )
        return f.answer(q)  # type: ignore[arg-type]

    scene = SceneState(t_ms=0, blocks=[])
    record = run(tap_gripper(8, -1, 1, 1, 5, scene, 1.5, 6.0, 32.0, 50.0, 0.0, 1.0), answer)
    assert len(record.steps) == 1
