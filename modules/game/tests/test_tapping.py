"""톡 고리 흐름을 가짜 셋으로 돌린다. 실제 탑은 트윈에서 E만큼 비켜 있고(12-10의 7 ~ 10 mm 가설처럼), 톡 자세에서는
깊이가 안 읽힌다(12-10 그리퍼 톡 자세 1 ~ 2 %). 끝면 앞과 먼 보기는 잘 보여 트윈 옮김이 나온다. 톡은 보며 밀기다: 팔이
미는 쪽으로 가며 카메라도 같이 가서, 가만있는 블록은 팔이 간 만큼 반대로 옮겨 보이고, 손가락이 실제 끝면을 지나면 과녁이
손가락과 같이 간다."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from horilab_msgs import Ask, Noted, Pose
from horilab_policy import decide, load_spec, make_policy, seeded
from horilab_robot import Blocked, GuardedLine, Line, Margin, Named, PathTo, ToPose
from horilab_robot.fake import FakeRobot
from jenga_game.tapping import LOOK_FAILS_END, TapLoop, TapReport
from jenga_msgs import (
    BlockMove,
    Look,
    Seen,
    SeenQuality,
    TapJudgeRequest,
    TapRecord,
    TwinFix,
)
from jenga_skills import TOWER as SCENE_TOWER
from jenga_skills import push_start, slot_name, tap_view
from jenga_tower import TowerGeometry, load_params, place_target

ROOT = Path(__file__).resolve().parents[3]
P = load_params(ROOT / "params" / "jenga.toml")
GEOM = TowerGeometry(P)
JUDGE = make_policy(load_spec(ROOT / "params" / "policies" / "tap-judge-0.toml"))
TOWER = {slot_name(k, i): place_target(GEOM, P, k, i) for k in range(1, 10) for i in (-1, 0, 1)}
NAMES = sorted(TOWER)
TAPS = [(8, -1, 1), (7, 1, 1)]
FAR = ["jenga/보기/위/13/v1", "jenga/보기/위/13/v2"]
E = np.array([6.0, -4.0, 0.0])
"""실제 탑이 트윈에서 비킨 양 (셀) [mm]"""


def pose_at(x_mm: float) -> Pose:
    T = np.eye(4)
    T[:3, 3] = [x_mm / 1000, 0.1, 0.2]
    return Pose.from_matrix(T)


POSES = {
    **{tap_view(*t): pose_at(300 + 10 * k) for k, t in enumerate(TAPS)},
    **{push_start(*t): pose_at(400 + 10 * k) for k, t in enumerate(TAPS)},
    **{v: pose_at(500 + 10 * k) for k, v in enumerate(FAR)},
}


def held_along(push: np.ndarray, along: float) -> list[list[float]]:
    """미는 쪽 잡힘이 along이고 나머지를 고르게 나눈 n nᵀ 평균."""
    pp = np.outer(push, push)
    N = along * pp + (1.0 - along) / 2 * (np.eye(3) - pp)
    return N.tolist()


def parse(view: str) -> tuple[int, int, int]:
    """`jenga/톡/08/-1/+`·`jenga/밀기/08/-1/+` → (층, 자리, sign)."""
    _, _, layer, index, sign = view.split("#")[0].split("/")
    return int(layer), int(index), 1 if sign == "+" else -1


class World:
    """가짜 세상: 로봇 물음은 가짜 로봇이, 보기는 실제 탑(트윈 + E)대로, 판단은 톡 판단 0판이 답한다."""

    def __init__(
        self,
        blocked: Callable[[str], bool] = lambda name: False,
        sparse_all: bool = False,
        tap_bias: float = 0.0,
    ):
        self.robot = FakeRobot(poses=POSES)
        self.blocked = blocked
        self.sparse_all = sparse_all
        self.tap_bias = tap_bias
        """톡 자세에서만 끝면이 미는 쪽으로 더 먼 양 [mm]: 보는 자세와 톡 자세의 팔 틀어짐이 다를 때 (12-10 가설)"""
        self.asks: list[Ask] = []
        self.judged = 0
        self.records: list[TapRecord] = []
        self.taps: list[str] = []
        """서 본 톡 자세 이름 (마지막 것이 지금 톡)"""
        self.start: np.ndarray | None = None
        """지금 톡의 앞 장을 찍은 끝점 자세"""
        self.pushed = 0.0
        """지금 톡에서 과녁이 밀린 양 [mm]"""
        self.rigid = False
        """참이면 손가락에 닿은 뒤 보이는 탑이 통째로 같이 밀린다 (12-11 9층 −1)"""
        self.blind_after: int | None = None
        """참이면 이 걸음(1부터) 뒤의 장은 맞추지 못한다 (unaligned)"""
        self.changes = 0
        self.reached = 0.0
        """지금 톡에서 손가락이 출발에서 가장 멀리 간 거리 [mm] (팔이 미는 쪽으로 간 만큼)"""

    def answer(self, q: Ask) -> object:
        self.asks.append(q)
        assert len(self.asks) < 2000, "흐름이 끝나지 않는다"
        if isinstance(q, TapJudgeRequest):
            self.judged += 1
            answer, _ = decide(JUDGE, q, seeded(self.judged, "tap-judge"), n=1)
            return answer
        if isinstance(q, Look):
            return self.look(q)
        if isinstance(q, TapRecord):
            self.records.append(q)
            return Noted()
        if isinstance(q, PathTo) and isinstance(q.to, Named):
            if self.blocked(q.to.name):
                raise Blocked(q, "가짜: 길이 없다")
            if q.to.name.startswith("jenga/톡/"):
                self.taps.append(q.to.name)
        answer = self.robot.answer(q)
        if isinstance(q, (Line, GuardedLine)) and self.start is not None and self.taps:
            layer, _, sign = parse(self.taps[-1])
            assert self.robot.tcp is not None
            depth = (
                float((self.robot.tcp[:3, 3] - self.start[:3, 3]) @ (GEOM.axis(layer) * sign))
                * 1000
            )
            self.reached = max(self.reached, depth)
        return answer

    def offset(self, q: Look) -> np.ndarray:
        """물음의 장면이 트윈에서 옮겨진 양 [mm] (흐름이 더한 트윈 옮김)."""
        assert q.scene is not None
        b = q.scene.blocks[0]
        return np.asarray(b.pose.xyz_mm) - TOWER[NAMES[b.id]][:3, 3] * 1000

    def look(self, q: Look) -> Seen:
        if q.what == "before":
            assert self.robot.tcp is not None
            self.start, self.pushed, self.changes, self.reached = self.robot.tcp.copy(), 0.0, 0, 0.0
            return Seen(t_ms=1, still=True)
        if q.what == "change":
            self.changes += 1
            if self.blind_after is not None and self.changes > self.blind_after:
                return Seen(t_ms=2, still=True, warnings=["unaligned"])
            return Seen(t_ms=2, still=True, moves=self.moves())
        assert q.what == "twin" and q.scene is not None
        sparse = SeenQuality(pixels=40000, depth_read=0.1, depth_match=0.01, washed=0.2)
        if self.sparse_all or q.view.startswith("jenga/톡/"):
            return Seen(t_ms=1, warnings=["depth_sparse"], quality=sparse)
        good = SeenQuality(pixels=40000, depth_read=0.95, depth_match=0.9, washed=0.4)
        rest = E - self.offset(q)
        if q.view.startswith("jenga/밀기/"):
            layer, _, sign = parse(q.view)
            normals = held_along(GEOM.axis(layer) * sign, 0.8)
        else:
            normals = held_along(np.array([1.0, 0.0, 0.0]), 0.3)
        fix = TwinFix(shift_mm=rest.tolist(), normals=normals, rms_mm=1.0, points=20000)
        return Seen(t_ms=1, quality=good, fix=fix)

    def moves(self) -> list[BlockMove]:
        """앞 장 대비 블록 움직임 (장 가로 = 미는 쪽 [mm]). 손가락은 고친 트윈 끝면 gap(6 mm) 앞에서 출발해 가장 멀리 reached
        갔고, 실제 끝면은 셈한 끝면에서 미는 쪽으로 face에 있다 (트윈 + E + tap_bias). 장은 팔(카메라)이 지금 자리(보며
        밀기는 출발 자리로 돌아와 본다)에서 본 것이다."""
        view = self.taps[-1]
        layer, index, sign = parse(view)
        assert self.robot.tcp is not None and self.start is not None
        push = GEOM.axis(layer) * sign
        depth = float((self.robot.tcp[:3, 3] - self.start[:3, 3]) @ push) * 1000
        shift = (self.start[:3, 3] - POSES[view].to_matrix()[:3, 3]) * 1000
        face = float(E @ push) + self.tap_bias - float(shift @ push)
        self.pushed = max(self.pushed, self.reached - P.tap.gap / 1e-3 - face)
        target = NAMES.index(slot_name(layer, index))
        out = [
            BlockMove(block=target, u_mm=-depth + self.pushed, v_mm=0.0, spread_mm=0.1, pixels=5000)
        ]
        for k in (-2, -1, 1, 2):
            if 1 <= layer + k <= 9:
                moved = self.pushed if self.rigid else 0.0
                block = NAMES.index(slot_name(layer + k, 0))
                out.append(
                    BlockMove(
                        block=block, u_mm=-depth + moved, v_mm=0.0, spread_mm=0.1, pixels=5000
                    )
                )
        return out


def loop(goal: int = 2) -> TapLoop:
    return TapLoop(P, GEOM, TAPS, POSES, TOWER, FAR, goal=goal)


def run(world: World, flow: TapLoop) -> TapReport:
    steps = flow.run()
    q = next(steps)
    try:
        while True:
            try:
                a = world.answer(q)
            except (
                Exception
            ) as error:  # 실행기처럼 물음에서 난 예외를 그 자리에서 흐름 안으로 던진다
                q = steps.throw(error)
                continue
            q = steps.send(a)
    except StopIteration as stop:
        return stop.value


def test_blind_tap_poses_are_seen_again_another_way_then_tapped_at_the_fixed_spot() -> None:
    """12-10처럼 톡 자세에서 안 보이면 멈추지 않고, 미는 쪽이 잡히는 다른 보기로 트윈을 고친 뒤 고친 자리에서 친다."""
    world = World()
    flow = loop()
    report = run(world, flow)
    assert report.touched == [slot_name(8, -1), slot_name(7, 1)]
    assert report.skipped == []
    # 톡 자세 앞 장은 잘 안 보였고, 그다음 다시 본 것은 같은 자리 장 더 받기가 아니었다
    looks = [q for q in world.asks if isinstance(q, Look) and q.what == "twin"]
    assert looks[0].view == tap_view(8, -1, 1)
    assert not any(q.frames for q in looks)
    # 친 톡은 실제 탑 자리(E)만큼 옮겨 섰다
    assert world.records and all(r.shift_mm is not None for r in world.records)
    for r in world.records:
        assert r.shift_mm is not None
        assert np.linalg.norm(np.asarray(r.shift_mm)[:2] - E[:2]) < 2.5
    to_poses = [q for q in world.asks if isinstance(q, PathTo) and isinstance(q.to, ToPose)]
    assert to_poses


def test_a_blocked_view_is_recorded_and_another_way_is_tried() -> None:
    """먼 보기 자세로 가는 길이 다 막히면 그 시도들을 실패로 남기고, 끝면 앞 보기로 고쳐 친다."""
    world = World(blocked=lambda name: name.startswith("jenga/보기/"))
    flow = loop(goal=1)
    report = run(world, flow)
    assert report.touched == [slot_name(8, -1)]
    blocked = [t for t in flow.tried if t.outcome == "blocked"]
    assert blocked and all(t.key.startswith("view:jenga/보기/") for t in blocked)
    assert all(t.situation == "" for t in blocked)  # 잘 보였나의 어림에는 넣지 않는다
    end = [t for t in flow.tried if t.key == f"view:{push_start(8, -1, 1)}"]
    assert end and end[-1].ok


def test_when_nothing_can_be_seen_it_ends_with_reasons_instead_of_looping() -> None:
    """어디서도 깊이가 안 읽히고 끝면이 더듬기로도 닿지 않는 곳(30 mm 더 멀리)에 있으면, 볼 길·모르는 톡·더듬기를 다
    해 보고 과녁마다 까닭을 남기고 넘긴다."""
    world = World(sparse_all=True, tap_bias=30.0)
    flow = loop()
    report = run(world, flow)
    assert report.touched == []
    assert set(report.skipped) == {slot_name(8, -1), slot_name(7, 1)}
    assert all(report.reasons[n] for n in report.skipped)
    assert len(world.asks) < 2000
    assert not any(":더듬기" in t.key for t in flow.tried)  # 지킴이 없는 더듬기는 쓰지 않는다


def test_when_the_fixed_twin_still_misses_the_watched_push_reaches_on_by_itself() -> None:
    """보는 자세들은 실제 탑 자리(E)를 보지만 톡 자세에서는 끝면이 미는 쪽으로 6 mm 더 멀다 (팔 틀어짐이 자세마다 다름).
    보며 밀기는 걸음마다 민 채로 보며 트윈 끝면 너머 reach까지 가므로 더듬기 없이 첫 톡에서 닿는다. 첫 걸음 뒤는 지킴이
    직선이고, 탑 묶음 여유는 0.5 mm다."""
    world = World(tap_bias=6.0)
    flow = loop(goal=1)
    report = run(world, flow)
    assert report.touched == [slot_name(8, -1)]
    taps = [t for t in flow.tried if t.key.startswith("tap:")]
    assert [t.outcome for t in taps] == ["touched"]
    assert not any(":더듬기" in t.key for t in flow.tried)
    record = world.records[-1]
    assert record.method == "arm" and record.probe_mm is None
    assert record.finger_mm >= P.tap.gap / 1e-3 + 6.0  # 셈한 끝면보다 6 mm 먼 실제 끝면까지 갔다
    guarded = [q for q in world.asks if isinstance(q, GuardedLine)]
    assert guarded and all(q.load_change_percent == P.tap.guard_percent for q in guarded)
    want = Margin(other=SCENE_TOWER, mm=P.tap.probe_tower_margin / 1e-3)
    assert want.mm == pytest.approx(0.5) and all(q.margins == [want] for q in guarded)


def test_when_the_whole_visible_tower_comes_along_it_stops_unsure() -> None:
    """닿은 뒤 보이는 탑이 아래층까지 통째로 손가락과 같이 밀리면(12-11 9층 −1) 카메라가 비켜 선 것과 장에서 같아 보인다
    (12-12 판 1의 9·5층 −1). unsure로 바로 그치고, 닿음으로도 탑이 밀린 것으로도 세지 않고, 다시 치지 않는다."""
    world = World()
    world.rigid = True
    flow = loop(goal=1)
    run(world, flow)
    taps = [t for t in flow.tried if t.key.startswith("tap:")]
    assert taps and all(t.outcome == "unsure" for t in taps)
    assert len({t.key for t in taps}) == len(taps)  # 같은 과녁을 다시 치지 않는다
    assert flow.report.skipped[0] == slot_name(8, -1)
    assert "아래층까지" in flow.report.reasons[slot_name(8, -1)][0]
    first = world.records[0]
    contact = P.tap.gap / 1e-3  # 이 세상에서 실제 끝면은 고친 트윈 끝면 자리다
    assert first.finger_mm <= contact + 1.0 + 0.2 * contact + 2 * P.tap.step / 1e-3


def test_after_a_step_it_cannot_see_it_goes_no_further() -> None:
    """걸음 장을 못 맞추면(unaligned) 그 걸음 뒤로는 더 가지 않고 출발 자리로 나온다 (12-11: 못 보면 더 갔다)."""
    world = World(tap_bias=6.0)
    world.blind_after = 2
    flow = loop(goal=1)
    run(world, flow)
    first = world.records[0]
    assert len(first.steps) == 3 and not first.steps[-1].aligned
    taps = [t for t in flow.tried if t.key.startswith("tap:")]
    assert taps[0].outcome == "stopped"


def test_a_look_that_fails_is_recorded_and_the_loop_goes_on() -> None:
    """카메라가 장을 다 못 보내 보기가 오류를 내도(12-11 리허설) 판은 멈추지 않고 그 보기를 실패로 남기고 이어 간다."""
    world = World()
    plain = world.look

    def look(q: Look) -> Seen:
        if q.what == "twin" and q.view == FAR[0]:
            raise RuntimeError("기다림 상한 안에 맞는 장이 3장뿐이다")
        return plain(q)

    world.look = look  # type: ignore[method-assign]
    flow = loop(goal=1)
    report = run(world, flow)
    assert report.touched == [slot_name(8, -1)]
    assert report.look_errors == [] or report.look_errors[0].startswith(FAR[0])


def test_a_tap_whose_look_fails_is_recorded_and_the_loop_goes_on() -> None:
    """첫 톡의 앞 장에서 카메라가 장을 못 보내도(12-11 리허설) 판은 멈추지 않는다: 보기 오류로 남기고, 시도로는 남기지
    않아 같은 톡을 다시 쳐 닿는다 (한 번 끊긴 카메라 때문에 과녁을 잃지 않는다)."""
    world = World()
    plain = world.look
    failed: list[str] = []

    def look(q: Look) -> Seen:
        if q.what == "before" and not failed:
            failed.append(q.view)
            raise RuntimeError("기다림 상한 안에 맞는 장이 0장뿐이다")
        return plain(q)

    world.look = look  # type: ignore[method-assign]
    flow = loop(goal=1)
    report = run(world, flow)
    assert report.touched == [slot_name(8, -1)] and report.ended is None
    assert failed == [tap_view(8, -1, 1)]
    assert len(report.look_errors) == 1 and " 톡: RuntimeError" in report.look_errors[0]
    assert not any(t.outcome == "look_error" for t in flow.tried)


def test_when_the_camera_sends_nothing_the_run_ends_with_the_reason() -> None:
    """카메라가 아무 장도 안 보내면(12-11 리허설: 다시 트는 기록이 바닥남) 자리를 바꿔 다시 보다가, 잇달아
    LOOK_FAILS_END번 못 받으면 까닭을 남기고 판을 끝낸다 (흐름이 예외로 죽지 않는다)."""
    world = World()

    def look(q: Look) -> Seen:
        raise RuntimeError("기다림 상한 안에 맞는 장이 0장뿐이다")

    world.look = look  # type: ignore[method-assign]
    flow = loop()
    report = run(world, flow)
    assert report.touched == []
    assert report.ended is not None and "카메라가 장을 보내지 않는다" in report.ended
    assert len(report.look_errors) == LOOK_FAILS_END
    assert len({e.split(":")[0] for e in report.look_errors}) > 1  # 한 자리만 되풀이하지 않았다
