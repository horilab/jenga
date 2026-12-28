"""통 위에 걸쳐 둔 도구를 스스로 집고 도로 두기의 시험 (갈래 007, 2026-12-28): 실물처럼 못 읽는 깊이 장에서 걸친 도구를 찾고, 가짜 손
(`real_hand`의 통)으로 집고 두는 흐름과 안 될 때 사람 손으로 내려가는 길을 본다. 물리는 흉내 내지 않는다: 실물에서 되는지는 실물 판이 답한다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-pull/rnd/007-tools/test_tool_stand.py
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Space
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import push_tower as pt  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tool_sight as ts  # pyright: ignore[reportMissingImports]
import tool_stand as st  # pyright: ignore[reportMissingImports]
import tower_depth as td  # pyright: ignore[reportMissingImports]
import tower_table as tb  # pyright: ignore[reportMissingImports]
from real_hand import GRIPPED, RACK, RealHand  # pyright: ignore[reportMissingImports]
from test_tower_near import K  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import (
    Attach,
    Blocked,
    Chain,
    Checked,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    Lock,
    Moved,
    PathTo,
    Rest,
    SceneSet,
    StepChecked,
    Unlocked,
    WaitUnlock,
)
from horilab_vision.depth import median_depth
from jenga_tower import load_params

P = load_params(Path(__file__).resolve().parents[2] / "params" / "jenga.toml")
AT = (170.0, -165.0)
SHAPE = (720, 1280)
HANGS = [(0.0, 22.0, 11.0), (90.0, 16.0, 0.0), (200.0, 26.0, 5.0), (310.0, 18.0, 17.0)]
"""걸친 꼴 (비킨 쪽 [°], 비킨 양 [mm], 기울기 [°]): 곧게 선 것에서 끝이 안벽에 기댄 것까지"""


STEEP = [(310.0, 10.0, 24.0, 34.0), (20.0, 6.0, 28.0, 33.0), (250.0, 2.0, 35.0, 32.0)]
"""더 기운 꼴 (비킨 쪽 [°], 비킨 양 [mm], 기울기 [°], 통의 바깥 반지름 [mm]): 발이 통의 가운데 가까이에 걸려 가는 끝이 안벽에 기댔다.
통이 작을수록 더 기운다 (반지름 34 mm에서 24°, 32 mm에서 35°). 발의 양 끝은 테두리 밖으로 4 mm 넘게 나와 있다: 그보다 덜 나온
꼴은 둘 때 1 mm만 밀려도 빠진다"""
BARELY = (300.0, 0.5, 39.0, 34.5)
"""발이 통의 한가운데를 가로질러 양 끝이 테두리에 2 mm씩만 걸린 꼴: 가장 기운다. 찾기만 본다 (조금만 밀려도 빠진다)"""


def rack(
    side: float = 0.0, off: float = 22.0, lean: float = 11.0, at=AT, radius: float = st.CUP_R_MM
) -> st.Rack:
    out = st.Rack(at, radius_mm=radius)
    out.hang(side, off, lean)
    return out


def cloud(
    r: st.Rack, tcp: np.ndarray, seed: int = 1, more: tuple = ()
) -> tuple[np.ndarray, np.ndarray]:
    """끝점 tcp에 선 손목 카메라가 본 통(과 more: 그 밖의 상자들)의 점들 [mm]과 카메라 자리 [mm]: 실물처럼 망친 장 넉 장의 가운데
    값이다."""
    T_cam = tcp @ hand_eye()
    label = np.full(SHAPE, -1, np.int32)
    clean = ts.render_depth([*r.cuboids(), *more], K, T_cam, SHAPE, label)
    r.faces(label)
    depths = ts.like_real(clean, label, np.random.default_rng(seed), 4)
    return td.cell_points(median_depth(depths), K, T_cam), T_cam[:3, 3] * 1e3


def far_tcp(dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    return st.down_pose(AT[0] + dx, AT[1] + dy, st.FAR_MM[0], st.HAND_YAW_DEG)


# ---- 찾기 ----


@pytest.mark.parametrize(("side", "off", "lean"), HANGS)
@pytest.mark.parametrize("shift", [(0.0, 0.0), (45.0, -30.0), (-50.0, 40.0)])
def test_hung_tool_is_found_from_far(side, off, lean, shift) -> None:
    """통이 건네받던 자리에서 50 mm쯤 벗어나 있어도, 위에서 한 번 보고 걸친 도구의 머리와 넓은 쪽을 찾는다."""
    r = rack(side, off, lean, (AT[0] + shift[0], AT[1] + shift[1]))
    points, eye = cloud(r, far_tcp())
    seen = st.find(points, eye, range_mm=st.FAR_RANGE_MM)
    assert seen is not None and seen.sure
    assert r.hung is not None
    far, turn = st.apart(seen.T, r.hung)
    assert far < 3.0 and turn < 7.0, (far, turn, seen.told())


@pytest.mark.parametrize(("side", "off", "lean"), HANGS)
@pytest.mark.parametrize("wrong", [(0.0, 0.0, 0.0), (4.0, -3.0, 6.0)])
def test_head_is_measured_closely_from_its_axis(side, off, lean, wrong) -> None:
    """도구 축 위 45 mm에 서서 재면 (선 자리가 4 mm, 6° 틀려 있어도) 머리를 1.5 mm, 4° 안으로 잰다: 손가락이 홈에 드는 한계는
    3 mm, 8°다 (`Rack.bites`)."""
    r = rack(side, off, lean)
    assert r.hung is not None
    guess = r.hung.copy()
    guess[:3, 3] += np.array([wrong[0], wrong[1], 0.0]) * 1e-3
    a = math.radians(wrong[2])
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    guess[:3, :3] = turn @ guess[:3, :3]
    points, eye = cloud(r, st.grip_pose(guess, st.PRE_MM))
    seen = st.find(points, eye, guess)
    assert seen is not None
    far, angle = st.apart(seen.T, r.hung)
    assert far < 1.5 and angle < 4.0, (far, angle, seen.told())


@pytest.mark.parametrize(("side", "off", "lean", "radius"), [*STEEP, BARELY])
def test_steeply_leaning_tool_is_found_and_measured(side, off, lean, radius) -> None:
    """가는 끝이 안벽에 기댈 때까지 기운 도구도 (39°까지) 멀리서 찾고, 그 축 위에 서서 가까이 잰다. 많이 기운 머리는 옆면(막힌 면)이
    윗면보다 넓게 보인다: 홈이 뚫려 보이는 면을 윗면으로 고른다. 12-28에는 30°를 넘으면 못 찾거나 옆면을 윗면으로 냈다."""
    r = rack(side, off, lean, (AT[0] + 20.0, AT[1] - 15.0), radius)
    assert r.hung is not None and r.rests(r.hung) is not None
    points, eye = cloud(r, far_tcp())
    seen = st.find(points, eye, range_mm=st.FAR_RANGE_MM)
    assert seen is not None and seen.sure and seen.open, None if seen is None else seen.told()
    far, turn = st.apart(seen.T, r.hung)
    assert far < 3.0 and turn < 7.0, (far, turn, seen.told())
    points, eye = cloud(r, st.grip_pose(seen.T, st.PRE_MM))
    near = st.find(points, eye, seen.T)
    assert near is not None and near.open
    far, turn = st.apart(near.T, r.hung)
    assert far < 1.5 and turn < 4.0, (far, turn, near.told())


@pytest.mark.parametrize("side", [0.0, 130.0, 250.0])
def test_side_of_a_head_that_leans_too_far_is_not_taken_for_its_top(side) -> None:
    """55° 기운 도구는 윗면이 덜 보이고 옆면이 위를 본다. 옆면을 윗면으로 내더라도 홈이 없고 턱이 없다고 적는다: 그런 것에는 손가락을
    넣지 않는다 (`Stand.pick`)."""
    r = rack(side, 0.5, 55.0, (AT[0] + 20.0, AT[1] - 15.0), 30.0)
    assert r.hung is not None
    points, eye = cloud(r, far_tcp())
    seen = st.find(points, eye, range_mm=st.FAR_RANGE_MM)
    if seen is not None and seen.open and seen.sure:
        far, turn = st.apart(seen.T, r.hung)
        assert far < 3.0 and turn < 7.0, (far, turn, seen.told())


def test_stray_points_above_the_tool_do_not_use_up_the_search() -> None:
    """도구 위에 뜬 헛점 몇 개가 있어도 (실물 깊이 장의 빈 곳에 생긴다) 머리를 찾는다: 12-28에 손끝 280 mm 높이에서 본 장은 90 mm 위의
    헛점 하나 때문에, 내려 가며 보는 띠를 빈 띠로 다 쓰고 머리에 닿기 전에 그만두었다."""
    r = rack(0.0, 22.0, 11.0)
    assert r.hung is not None
    points, eye = cloud(r, far_tcp())
    head = r.hung[:3, 3] * 1e3
    stray = head + np.array([[4.0, -3.0, 90.0], [-6.0, 5.0, 61.0], [2.0, 8.0, 38.0]])
    seen = st.find(np.vstack([points, stray]), eye, range_mm=st.FAR_RANGE_MM)
    assert seen is not None and seen.sure
    far, turn = st.apart(seen.T, r.hung)
    assert far < 3.0 and turn < 7.0, (far, turn)


def test_nothing_is_found_when_the_tool_is_not_on_the_cup() -> None:
    """빈 통, 책상에 누운 블록, 통 옆에 선 다른 물건은 도구가 아니다."""
    r = st.Rack(AT)
    block = np.eye(4)
    block[:3, 3] = (0.24, -0.10, 0.0075)
    post = np.eye(4)  # 통 옆의 병: 윗면이 도구의 머리보다 크다
    post[:3, 3] = (0.10, -0.20, 0.09)
    more = ((block, np.array([0.0375, 0.0125, 0.0075])), (post, np.array([0.03, 0.03, 0.09])))
    points, eye = cloud(r, far_tcp(), more=more)
    assert st.find(points, eye, range_mm=st.FAR_RANGE_MM) is None


def test_taller_things_in_the_cup_do_not_hide_the_tool() -> None:
    """통에 꽂힌 연필이 도구보다 높아도 도구를 찾는다: 맨 위의 띠에서 못 찾으면 내려 가며 본다."""
    r = rack(40.0, 24.0, 4.0)
    assert r.hung is not None
    pencil = np.eye(4)
    pencil[:3, 3] = (AT[0] * 1e-3 - 0.020, AT[1] * 1e-3 - 0.018, 0.105)  # 도구의 건너편에 꽂혔다
    points, eye = cloud(r, far_tcp(), more=((pencil, np.array([0.004, 0.004, 0.105])),))
    seen = st.find(points, eye, range_mm=st.FAR_RANGE_MM)
    assert seen is not None
    far, turn = st.apart(seen.T, r.hung)
    assert far < 3.0 and turn < 7.0, (far, turn)


# ---- 가짜 통의 꼴 ----


def test_fingers_bite_only_inside_the_slot() -> None:
    r = rack(30.0, 20.0, 8.0)
    assert r.hung is not None
    held = st.grip_pose(r.hung)
    assert r.bites(held)
    for dx, dy, ok in ((3.0, 0.0, True), (0.0, 2.5, True), (5.0, 0.0, False), (0.0, 4.0, False)):
        off = held.copy()
        off[:3, 3] += (r.hung[:3, 0] * dx + r.hung[:3, 1] * dy) * 1e-3
        assert r.bites(off) is ok, (dx, dy)
    above = st.grip_pose(r.hung, 6.0)  # 덜 들어갔다
    assert not r.bites(above)


def test_fingers_stop_on_the_head() -> None:
    """홈으로 들어가면 손가락 어깨가 머리 윗면에 닿는 깊이에서 서고, 홈을 벗어나면 손가락 끝이 윗면에 닿아 선다."""
    r = rack(120.0, 22.0, 10.0)
    assert r.hung is not None
    start, end = st.grip_pose(r.hung, st.PRE_MM), st.grip_pose(r.hung, -st.PRESS_MM)
    s = r.struck(start, end)
    assert s is not None
    assert (st.PRE_MM + st.PRESS_MM) * s == pytest.approx(st.PRE_MM, abs=0.01)
    beside = [T.copy() for T in (start, end)]
    for T in beside:
        T[:3, 3] += r.hung[:3, 0] * 7e-3
    s = r.struck(*beside)
    assert s is not None
    assert (st.PRE_MM + st.PRESS_MM) * s == pytest.approx(
        st.PRE_MM - st.TCP_IN_MM - st.TIP_PAST_MM, abs=0.01
    )
    away = [T.copy() for T in (start, end)]
    for T in away:
        T[:3, 3] += r.hung[:3, 0] * 30e-3
    assert r.struck(*away) is None


@pytest.mark.parametrize(("side", "off", "lean"), HANGS)
def test_released_tool_rests_only_where_it_can_hang(side, off, lean) -> None:
    r = rack(side, off, lean)
    assert r.hung is not None
    hung = r.hung
    rest = r.rests(hung)
    assert rest is not None and st.apart(rest, hung)[0] < 0.01
    high = hung.copy()
    high[2, 3] += 0.02  # 테두리에서 20 mm 뜬 채 놓았다
    assert r.rests(high) is None
    out = hung.copy()
    out[:3, 3] += hung[:3, 0] * 0.012  # 넓은 쪽으로 12 mm: 한쪽 발이 테두리 안으로 빠진다
    assert r.rests(out) is None
    # 내려오는 도구는 발이 테두리에 앉는 데서 선다
    start = hung.copy()
    start[:3, 3] -= hung[:3, 2] * st.OUTS_MM[0] * 1e-3
    below = hung.copy()
    below[:3, 3] += hung[:3, 2] * 10e-3
    s = r.lands(start, below)
    assert s is not None
    assert (st.OUTS_MM[0] + 10.0) * s == pytest.approx(st.OUTS_MM[0], abs=1.0)


def test_drawn_racks_hold_their_tool() -> None:
    """사람이 대충 걸쳐 둔 꼴은 모두 걸려 있는 꼴이고, 곧게 선 것에서 가는 끝이 안벽에 기댄 것(25°쯤)까지 고루 있다."""
    leans = []
    for seed in range(60):
        r = st.Rack.drawn(seed, AT)
        assert r.hung is not None
        assert r.rests(r.hung) is not None, seed
        assert abs(r.center_mm[0] - AT[0]) <= 35.0 and abs(r.center_mm[1] - AT[1]) <= 35.0
        assert abs(r.radius_mm - st.CUP_R_MM) <= 1.5
        assert 150.0 < r.hung[2, 3] * 1e3 < 166.0
        leans.append(math.degrees(math.acos(-r.hung[2, 2])))
    assert min(leans) < 4.0 and max(leans) > 20.0 and max(leans) < 27.0, (min(leans), max(leans))
    assert sum(a > 12.0 for a in leans) >= 15


# ---- 집고 두기 ----


WRIST_MM, SHOULDER_MM, REACH_MM = 193.3, 160.0, 407.0
"""실물 팔의 닿는 한계 (어림): 끝점에서 도구 축 뒤로 193 mm인 손목이 책상에서 160 mm 높이의 어깨에서 407 mm 안에 있어야 풀이가 있다.
12-28 리허설에서 손끝 300 mm 높이로 건네받던 자리 위에 서려다 풀이가 없었다 (280 mm는 있다)"""


J5 = st.HAND_NEAR_DEG[4]
"""풀이의 번호를 얹어 적는 J5"""


def spun(T: np.ndarray, deg: float) -> np.ndarray:
    """제 축 둘레로 돌린 손."""
    a = math.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T @ R


def wrist_deg(T: np.ndarray) -> float:
    """손목 각: 손가락이 벌어지는 쪽이 건네받는 자세의 쪽에서 제 축 둘레로 돌아간 만큼."""
    a = math.radians(st.HAND_YAW_DEG)
    way = T[:3, :3].T @ np.array([math.cos(a), math.sin(a), 0.0])
    return -math.degrees(math.atan2(way[1], way[0]))


class PoseArm:
    """끝점 자세를 그대로 가는 팔: 풀이마다 번호를 매겨 J5 자리에 적어 두고, 그 관절 각으로 가라고 하면 그 자세에 선다. 손목(J6)만 따로
    돌고, 카메라는 손목 앞의 링크에 붙어 있어 손목을 돌려도 그 자리다. 닿지 않는 자세는 풀이가 없다."""

    def __init__(self) -> None:
        self.T = st.down_pose(60.0, -80.0, 260.0, st.HAND_YAW_DEG)
        self.q = [*st.HAND_NEAR_DEG[:5], 0.0]
        self.poses: list[np.ndarray] = []
        self.asked: list[Any] = []
        self.scene: dict[str, dict[str, Any]] = {}
        self.blocked: tuple[type, ...] = ()
        self.rest_mm = 140.0
        """쉬는 팔이 밑동 축에서 차지하는 반지름: 통의 상자가 이 안으로 들어오면 쉬는 자세의 길이 막힌다 (실물의 선반 끝은 128 mm)"""
        self.sag_mm = (0.0, 0.0)
        """시킨 자리보다 처져 서는 양: 빈 손일 때와 도구를 쥐었을 때 (12-28 리허설: 쥔 뒤에 2.9 mm 더 처져, 집은 자리로 되돌아가라고
        시킨 손이 도구를 테두리 밑으로 눌렀다)"""
        self.loaded = False
        self.shut = 0
        """앞으로 이만큼의 길 찾기(PathTo)는 막힌다"""
        self.short: Callable[[Chain], bool] = lambda q: False
        """이 물음(넣고 뽑을 길)은 길이 끊긴다고 답한다"""

    def kept(self, T: np.ndarray) -> list[float]:
        """그 자세에 선 관절 각: 번호를 매겨 적어 둔다."""
        self.poses.append(T)
        return [*st.HAND_NEAR_DEG[:4], J5 + len(self.poses) * 1e-3, wrist_deg(T)]

    def camera(self) -> np.ndarray:
        """손목 카메라의 자리."""
        return spun(self.T, -self.q[5]) @ hand_eye()

    def stood(self, asked: np.ndarray) -> np.ndarray:
        """시킨 자세에 가서 선 자세."""
        out = asked.copy()
        out[2, 3] -= self.sag_mm[self.loaded] * 1e-3
        return out

    def rest_way(self) -> Checked:
        """쉬는 자세에서 그 위까지의 길을 장면에 대 본 답."""
        for name, box in self.scene.get(st.SCENE, {}).items():
            at, half = np.array(box.pose.xyz_mm[:2]), np.array(box.size_mm[:2]) / 2
            if np.linalg.norm(np.clip(0.0, at - half, at + half)) < self.rest_mm:
                why = f"시작 자세가 막혔다: 아래팔 ↔ {name} (겹쳤다)"
                return Checked(passed=False, steps=[StepChecked(ok=False, why=why)])
        return Checked(passed=True, steps=[StepChecked(ok=True)])

    @property
    def state(self):
        pose = Pose.from_matrix(self.T)
        tcp = Space(xyz_mm=pose.xyz_mm, quat_xyzw=pose.quat_xyzw)
        return Space(controller=Space(tcp=tcp, q_deg=list(self.q), lock=None, gripper=None))

    @staticmethod
    def near(pose) -> bool:
        """팔이 닿는 자세다."""
        T = Pose(xyz_mm=list(pose.xyz_mm), quat_xyzw=list(pose.quat_xyzw)).to_matrix()
        wrist = T[:3, 3] - T[:3, 2] * WRIST_MM * 1e-3
        far = np.linalg.norm(wrist - np.array([0.0, 0.0, SHOULDER_MM * 1e-3]))
        return bool(far <= REACH_MM * 1e-3)

    def ik(self, pose, *, near_deg=None, every=False):
        T = Pose(xyz_mm=list(pose.xyz_mm), quat_xyzw=list(pose.quat_xyzw)).to_matrix()
        return [self.kept(T)] if self.near(pose) else []

    def answer(self, q):
        self.asked.append(q)
        if isinstance(q, PathTo):
            assert isinstance(q.to, Joints)
            if self.shut:
                self.shut -= 1
                raise Blocked(q, "끝 자세가 막혔다: 아래팔 타이 ↔ 그리퍼 몸통")
            n = round((q.to.q_deg[4] - J5) * 1e3)
            self.q = list(q.to.q_deg)
            if 0 < n <= len(self.poses):
                T = self.poses[n - 1]
                self.T = self.stood(spun(T, self.q[5] - wrist_deg(T)))
            return Moved(tcp=Pose.from_matrix(self.T))
        if isinstance(q, Line):
            self.T = self.stood(q.to.to_matrix())
            self.q = self.kept(self.T.copy())
            return Moved(tcp=Pose.from_matrix(self.T))
        if isinstance(q, GuardedLine):
            self.T = self.stood(q.to.to_matrix())
            self.q = self.kept(self.T.copy())
            return Guarded(tcp=Pose.from_matrix(self.T), tripped=False, load_change_percent=2.0)
        if isinstance(q, Attach | Detach):
            self.loaded = isinstance(q, Attach)
        if isinstance(q, Grip):
            return Gripped(holding=False, width_mm=q.width_mm)
        if isinstance(q, SceneSet):
            self.scene[q.group] = dict(q.boxes)
        if isinstance(q, Chain) and isinstance(q.start, Joints):
            if self.short(q) or not all(self.near(s.to) for s in q.steps if isinstance(s, Line)):
                steps = [StepChecked(ok=True), StepChecked(ok=False, why="풀이가 이어지지 않는다")]
                return Checked(passed=False, steps=steps)
            return Checked(passed=True, steps=[StepChecked(ok=True) for _ in q.steps])
        if isinstance(q, Chain):
            return self.rest_way()
        return Unlocked(t_ms=0) if isinstance(q, WaitUnlock) else Done()


class TurnedArm:
    """돌림판을 쓰는 판의 팔 (`tower_table.TurnedRobot`처럼): 끝점과 직선의 자세를 탑에 붙은 좌표로 말한다 (판이 돈 만큼 돌고, 판의
    윗면이 높이 0이다). 풀이(`raw.ik`)와 책상에 붙은 묶음(`fixed`)의 장면은 셀 좌표 그대로다."""

    def __init__(self, raw: PoseArm, turn: tb.Turn) -> None:
        self.raw, self.turn = raw, turn
        self.table: Any = Space(at=lambda deg=None: self.turn)
        self.fixed: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)

    def out(self, pose: Pose) -> Pose:
        return Pose.from_matrix(self.turn.matrix() @ pose.to_matrix())

    def back(self, pose: Pose) -> Pose:
        return Pose.from_matrix(np.linalg.inv(self.turn.matrix()) @ pose.to_matrix())

    @property
    def state(self):
        c = self.raw.state.controller
        pose = self.back(Pose(xyz_mm=list(c.tcp.xyz_mm), quat_xyzw=list(c.tcp.quat_xyzw)))
        c.tcp = Space(xyz_mm=pose.xyz_mm, quat_xyzw=pose.quat_xyzw)
        return Space(controller=c)

    def answer(self, q):
        if isinstance(q, Line | GuardedLine):
            more = {"to": self.out(q.to)}
            if isinstance(q, GuardedLine) and q.exit_to is not None:
                more["exit_to"] = self.out(q.exit_to)
            q = q.model_copy(update=more)
        if isinstance(q, Chain):
            steps = [
                s.model_copy(update={"to": self.out(s.to)}) if isinstance(s, Line) else s
                for s in q.steps
            ]
            q = q.model_copy(update={"steps": steps})
        if isinstance(q, SceneSet) and q.group not in self.fixed:
            boxes = {
                name: box.model_copy(update={"pose": self.out(box.pose)})
                for name, box in q.boxes.items()
            }
            q = q.model_copy(update={"boxes": boxes})
        reply = self.raw.answer(q)
        if isinstance(reply, Moved | Guarded) and reply.tcp is not None:
            reply = reply.model_copy(update={"tcp": self.back(reply.tcp)})
        return reply


class Eye:
    """통과 걸친 도구를 실물처럼 못 읽는 손목 카메라. turned가 있으면 장의 카메라 자리를 그 팔이 말하는 좌표(탑 좌표)로 낸다."""

    def __init__(self, arm: PoseArm, rack: st.Rack, turned: TurnedArm | None = None) -> None:
        self.arm, self.rack, self.taken, self.turned = arm, rack, 0, turned

    def shots(self, count: int, tag: str) -> ts.Shots:
        T_cam = self.arm.camera()
        label = np.full(SHAPE, -1, np.int32)
        clean = ts.render_depth(self.rack.cuboids(), K, T_cam, SHAPE, label)
        self.rack.faces(label)
        self.taken += 1
        depths = ts.like_real(clean, label, np.random.default_rng(self.taken), count)
        image = ts.paint_rack(np.full(SHAPE, 70, np.uint8), self.rack, K, T_cam, clean)
        if self.turned is not None:
            T_cam = np.linalg.inv(self.turned.turn.matrix()) @ T_cam
        return ts.Shots(tuple([image] * count), tuple(depths), K, T_cam, 0)

    def exposure(self, us: float, gain: float = 16.0) -> None:
        pass


class Rig:
    """통 위의 도구를 집는 팔과 그 손. off_mm: 손가락이 카메라로 잰 자리에서 벗어나 가는 양 (손의 끝점 축): 카메라와 손 사이의
    틀림이다."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch,
        r: st.Rack,
        off_mm=(0.0, 0.0, 0.0),
        turn: tb.Turn | None = None,
        arm: PoseArm | None = None,
    ) -> None:
        """turn을 주면 돌림판을 쓰는 판이다: 팔과 카메라는 탑에 붙은 좌표로 말하고, 통은 책상(셀)에 그대로 있다."""
        raw = PoseArm() if arm is None else arm
        turned = None if turn is None else TurnedArm(raw, turn)
        self.bot: Any = raw if turned is None else turned
        self.rack, self.said = r, []
        self.hand = RealHand(self.bot.answer, self.said.append)

        def now() -> np.ndarray:
            c = self.bot.state.controller.tcp
            return Pose(xyz_mm=list(c.xyz_mm), quat_xyzw=list(c.quat_xyzw)).to_matrix()

        def true(T: np.ndarray) -> np.ndarray:
            out = T.copy() if turned is None else turned.turn.matrix() @ T
            out[:3, 3] += out[:3, :3] @ np.asarray(off_mm) * 1e-3
            return out

        self.hand.put_rack(r, now, true)
        self.bot.answer = self.hand
        eye = Eye(raw, r, turned)
        self.arm = pt.ToolArm(self.bot, self.bot, eye, P, {}, tmp_path, lambda: False)
        self.bot.answer = self.arm.careful(self.bot.answer)
        table = None if turned is None else turned.table
        self.stand = st.Stand(self.arm, AT, tmp_path, table)
        self.arm.holder = self.stand
        self.looks: list[float] = []
        monkeypatch.setattr(self.arm, "settle", lambda *a, **k: True)
        monkeypatch.setattr(self.arm, "tune", self.tune)
        monkeypatch.setattr(self.arm, "hand_joints", lambda: [0.0] * 6)
        monkeypatch.setattr(pt, "HAND_WAIT_S", 0.0)

    def tune(self, j6: float) -> bool:
        self.looks.append(j6)
        reader: Any = Space()
        self.arm.reader = reader
        return True

    def asks(self, kind: type) -> list[Any]:
        return [q for q in self.bot.asked if isinstance(q, kind)]

    def rows(self, tmp_path: Path) -> list[dict[str, Any]]:
        text = (tmp_path / "stand.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]


@pytest.mark.parametrize(("side", "off", "lean"), HANGS)
def test_tool_is_picked_and_put_back_without_a_person(
    tmp_path, monkeypatch, side, off, lean
) -> None:
    """걸쳐 둔 도구를 찾아 물고, 쓰고 나서 그 자리에 도로 건다: 사람을 한 번도 부르지 않고, 떨어뜨리지 않는다."""
    r = rack(side, off, lean, (AT[0] + 30.0, AT[1] - 25.0))
    assert r.hung is not None
    was = r.hung.copy()
    rig = Rig(tmp_path, monkeypatch, r)
    rig.arm.take()
    assert rig.arm.holding and rig.arm.on and rig.hand.tool == GRIPPED and r.hung is None
    assert rig.arm.found is not None and len(rig.looks) == 1  # 표식도 읽었다
    assert rig.stand.told() == {"picked": 1, "put_back": 0, "failed": 0}
    # 뽑은 뒤의 통은 장면에 낮게 남는다: 쥔 도구가 걸리지 않는다
    assert rig.bot.scene[st.SCENE][st.CUP].size_mm[2] < 100.0
    rig.arm.give_back()
    assert not rig.arm.holding and not rig.arm.on and rig.hand.tool == RACK
    assert r.hung is not None
    far, turn = st.apart(r.hung, was)
    assert far < 4.0 and turn < 8.0, (far, turn)
    assert rig.stand.told() == {"picked": 1, "put_back": 1, "failed": 0}
    assert not rig.asks(Lock) and not rig.hand.drops
    # 두고 난 뒤에는 걸친 도구도 장면에 있다 (본 자세대로 따로 덮는다): 빈 손이 그 위를 지나가다 치지 않는다
    assert st.HUNG in rig.bot.scene[st.SCENE]
    whats = [row["what"] for row in rig.rows(tmp_path)]
    assert whats.count("pick") == 1 and whats.count("insert") == 1 and "put" in whats
    assert list((tmp_path / "stand").glob("*.jpg"))  # 본 장마다 그림을 남긴다


@pytest.mark.parametrize(("side", "off", "lean", "radius"), STEEP)
def test_steeply_leaning_tool_is_picked_and_put_back(
    tmp_path, monkeypatch, side, off, lean, radius
) -> None:
    """많이 기운 도구도 그 축에 손을 맞춰 기울여 집고, 그 자리에 도로 둔다."""
    r = rack(side, off, lean, (AT[0] - 20.0, AT[1] - 20.0), radius)
    assert r.hung is not None
    was = r.hung.copy()
    rig = Rig(tmp_path, monkeypatch, r)
    for n in (1, 2):
        rig.arm.take()
        assert rig.hand.tool == GRIPPED and rig.stand.picked == n, rig.stand.told()
        rig.arm.give_back()
        assert rig.hand.tool == RACK and rig.stand.put_back == n and not rig.hand.drops
    assert r.hung is not None and not rig.asks(Lock)
    far, turn = st.apart(r.hung, was)
    assert far < 4.0 and turn < 8.0, (far, turn)


def test_tool_leaning_away_beyond_reach_is_left_alone(tmp_path, monkeypatch) -> None:
    """머리가 로봇에서 먼 쪽으로 24° 기운 도구는, 그 축 위에 손을 맞춰 세우면 손목이 팔이 닿는 곳을 벗어난다 (시험의 팔 모형으로:
    확인 필요, 실물 팔의 풀이는 리허설이 답한다). 지금은 건드리지 않고 사람에게 건네받는다. 닿는 자세로 비스듬히 보고, 곧게 위로
    뽑는 길은 아직 없다."""
    r = rack(130.0, 12.0, 24.0, (AT[0] - 20.0, AT[1] - 20.0))
    rig = Rig(tmp_path, monkeypatch, r)
    assert rig.stand.pick() is False
    assert not rig.asks(GuardedLine) and rig.hand.tool == RACK and r.hung is not None
    whys = [row["why"] for row in rig.rows(tmp_path) if row["what"] == "pick"]
    assert len(whys) == 1 and "풀이가 없다" in whys[0]


def test_fingers_stay_out_when_the_slot_is_not_seen(tmp_path, monkeypatch) -> None:
    """가까이서 잰 것에 홈이 뚫려 보이지 않으면 손가락을 넣지 않는다 (많이 기운 도구는 머리의 옆면이 윗면처럼 읽힌다: 거기에 손가락을
    대면 도구를 통에서 밀어 떨어뜨린다). 도구는 건드리지 않고, 판에서는 사람에게 건네받는다."""
    r = rack(0.0, 22.0, 6.0)
    rig = Rig(tmp_path, monkeypatch, r)
    over = rig.stand.stand_over
    monkeypatch.setattr(rig.stand, "stand_over", lambda seen: replace(over(seen), slot=0.05))
    assert rig.stand.pick() is False
    assert not [row for row in rig.rows(tmp_path) if row["what"] == "insert"]
    assert not rig.asks(GuardedLine) and rig.hand.tool == RACK and r.hung is not None
    assert rig.stand.told() == {"picked": 0, "put_back": 0, "failed": 1}


def test_cup_on_the_desk_is_found_while_the_game_speaks_in_tower_coordinates(
    tmp_path, monkeypatch
) -> None:
    """돌림판을 쓰는 판은 탑에 붙은 좌표로 말하지만 (판이 돈 만큼 돌고 판의 윗면이 높이 0), 통은 책상에 붙어 있다: 판이 돌아 있어도 책상의
    그 자리에서 찾아 집고, 그 사이에 판이 더 돌아도 집은 자리에 도로 둔다. 통의 상자도 책상의 그 자리에 넣는다. 12-28 리허설 넷에서 팔이
    통이 없는 곳을 보고 한 번도 못 찾았다: 시험의 팔에는 돌림판이 없었다."""
    at = (AT[0] - 33.0, AT[1] - 32.0)
    r = rack(40.0, 20.0, 9.0, at)
    assert r.hung is not None
    was = r.hung.copy()
    rig = Rig(tmp_path, monkeypatch, r, turn=tb.Turn((146.4, 187.2), 42.4, 70.0))
    rig.arm.take()
    assert rig.stand.told() == {"picked": 1, "put_back": 0, "failed": 0}
    assert rig.hand.tool == GRIPPED and r.hung is None
    box = rig.bot.scene[st.SCENE][st.CUP]
    assert np.linalg.norm(np.array(box.pose.xyz_mm[:2]) - at) < st.KEEP_OFF_MM / 2
    rig.bot.turn = tb.Turn((146.4, 187.2), 42.4, -115.0)  # 그 사이에 판이 돌았다
    rig.arm.give_back()
    assert rig.stand.told() == {"picked": 1, "put_back": 1, "failed": 0}
    assert rig.hand.tool == RACK and r.hung is not None
    far, turn = st.apart(r.hung, was)
    assert far < 4.0 and turn < 8.0, (far, turn)
    assert not rig.asks(Lock) and not rig.hand.drops


@pytest.mark.parametrize(("side", "off", "lean"), [HANGS[0], HANGS[3]])
def test_tool_goes_back_onto_the_rim_with_an_arm_that_sags(
    tmp_path, monkeypatch, side, off, lean
) -> None:
    """팔은 시킨 자리보다 처져 서고, 도구를 쥐면 더 처진다 (빈 손 1 mm, 쥐고 4 mm). 집은 자리로 되돌아가라고 그대로 시키면 손이 그만큼
    더 내려가 도구를 테두리 밑으로 누른다: 선 자리를 재서 그만큼 고쳐 시킨다. 도구는 집은 자리에 걸리고 떨어지지 않는다."""
    r = rack(side, off, lean, (AT[0] + 10.0, AT[1] - 20.0))
    assert r.hung is not None
    was = r.hung.copy()
    rig = Rig(tmp_path, monkeypatch, r)
    rig.bot.sag_mm = (1.0, 4.0)
    for n in (1, 2):
        rig.arm.take()
        assert rig.hand.tool == GRIPPED and rig.stand.picked == n
        rig.arm.give_back()
        assert rig.hand.tool == RACK and rig.stand.put_back == n and not rig.hand.drops
    assert st.apart(r.hung, was)[0] < 3.0, st.apart(r.hung, was)
    puts = [row for row in rig.rows(tmp_path) if row["what"] == "put" and "short_mm" in row]
    assert all(abs(row["short_mm"]) < 1.0 for row in puts), puts  # 집은 자리에서 1 mm 안에 놓았다


def test_tool_is_picked_again_after_it_was_put_back(tmp_path, monkeypatch) -> None:
    """한 판에 여러 번 받는다: 둔 자리를 기억해 거기부터 찾는다."""
    r = rack(250.0, 20.0, 9.0, (AT[0] - 20.0, AT[1] + 30.0))
    rig = Rig(tmp_path, monkeypatch, r)
    assert r.hung is not None
    was = r.hung.copy()
    for n in (1, 2, 3, 4, 5):
        rig.arm.take()
        assert rig.hand.tool == GRIPPED
        rig.arm.give_back()
        assert rig.hand.tool == RACK and rig.stand.put_back == n
    assert not rig.asks(Lock) and not rig.hand.drops
    # 여러 번 집고 두어도 도구가 테두리 위에서 옮겨 가지 않는다
    assert st.apart(r.hung, was)[0] < 3.0, st.apart(r.hung, was)


def test_tool_goes_back_to_where_it_hung_when_the_hand_is_off_the_eye(
    tmp_path, monkeypatch
) -> None:
    """카메라와 손 사이가 3 mm 틀려 있으면 물 때마다 도구가 손에 맞춰 그만큼 끌린다. 문 자리에 그대로 두면 집고 둘 때마다 테두리 위에서 옮겨
    가, 끝내 발이 테두리에서 빠진다 (12-28 리허설: 처음에 3.7 mm 옮겨 앉고 둘째에 떨어졌다. 그 꼴은 옆으로 3.7 mm까지만 밀려도 됐다).
    두고 나서 본 것으로 끌린 양을 알아, 다음부터는 끌리지 않게 물고 처음 걸려 있던 자리로 돌려 둔다."""
    r = rack(200.0, 19.0, 5.0, (AT[0] - 30.0, AT[1] - 26.0))
    assert r.hung is not None
    was = r.hung.copy()
    rig = Rig(tmp_path, monkeypatch, r, off_mm=(3.0, 1.0, 0.0))
    for n in (1, 2, 3, 4, 5):
        rig.arm.take()
        assert rig.hand.tool == GRIPPED
        rig.arm.give_back()
        assert rig.hand.tool == RACK and rig.stand.put_back == n and not rig.hand.drops, n
    assert r.hung is not None
    assert st.apart(r.hung, was)[0] < 2.0, st.apart(r.hung, was)
    drags = [row["drag"] for row in rig.rows(tmp_path) if row["what"] == "walk"]
    assert np.abs(drags[0]).max() > 2.0  # 처음에는 끌렸다
    assert np.abs(drags[1:]).max() < 1.5, (
        drags
    )  # 그 뒤로는 끌리지 않게 문다 (재는 값이 1 mm쯤 흔들린다)
    assert rig.stand.shift == pytest.approx(
        [-3.0, -1.0], abs=1.0
    )  # 카메라와 손 사이의 틀림을 알았다


class Drill(pt.Play):
    """통에서 집고 두기 연습만 보는 판: 일어나기, 판 시작, 물러나기, 판 두기는 했는지만 적는다. 판이 시작되기 전에는 판의 길로 움직이지
    못한다: 리허설의 가짜 로봇은 판 시작 누름까지 잠겨 있다 (12-28 리허설 둘이 연습 끝의 물러나기에서 깨졌다)."""

    def __init__(self, rig: Rig, drills: int) -> None:
        g: Any = Space(pending=None, hand=None, held=None)
        super().__init__(g, rig.arm, self.ran)
        self.drills = drills
        self.did: list[str] = []
        self.last = self.game

    def ran(self, steps: Any) -> None:
        if getattr(steps, "__name__", "") == "start":
            self.did.append("판 시작")
        steps.close()

    def rise(self) -> None:
        self.did.append("일어남")

    def back_off(self) -> None:
        assert "판 시작" in self.did, "잠금 중에 움직이라고 했다"
        self.did.append("물러남")

    def cool(self) -> None:
        pass

    def game(self) -> bool:
        self.did.append("판")
        return True


def test_drill_picks_and_puts_the_tool_before_the_game_without_a_person(
    tmp_path, monkeypatch
) -> None:
    """판 앞의 연습 (--stand-drill): 통 위의 도구를 집고 도로 두기만 되풀이한다. 사람을 부르지 않고, 물 때 끌린 양을 여기서 알아 판에서는
    끌리지 않게 문다. 끊겼다 이어 가도 한 번 한 것은 다시 하지 않는다."""
    r = rack(200.0, 19.0, 5.0, (AT[0] - 30.0, AT[1] - 26.0))
    rig = Rig(tmp_path, monkeypatch, r, off_mm=(2.5, 0.5, 0.0))
    play = Drill(rig, 3)
    play.go_on(5, 2)
    assert play.did == ["일어남", "판 시작", "물러남", "판"]
    assert rig.stand.told() == {"picked": 3, "put_back": 3, "failed": 0}
    assert rig.hand.tool == RACK and not rig.asks(Lock) and not rig.hand.drops
    assert rig.stand.shift == pytest.approx([-2.5, -0.5], abs=1.0)
    play.drill()  # 팔이 섰다가 이어 간다
    assert rig.stand.picked == 3


def test_drill_alone_ends_the_run_when_no_block_is_asked_for(tmp_path, monkeypatch) -> None:
    """--tries 0 --blocks 0이면 연습만 하고 끝낸다: 통에서 집고 두기만 여러 꼴로 돌려 볼 때 쓴다."""
    rig = Rig(tmp_path, monkeypatch, rack(60.0, 22.0, 8.0))
    play = Drill(rig, 2)
    play.go_on(0, 0)
    assert play.did == ["일어남", "판 시작", "물러남"]
    assert rig.stand.told() == {"picked": 2, "put_back": 2, "failed": 0}


def test_drill_stops_without_a_person_when_the_tool_cannot_be_picked(tmp_path, monkeypatch) -> None:
    """통 위에 도구가 안 보이면 연습은 한 번 해 보고 그친다: 사람을 부르지 않는다 (판에서 도구가 필요할 때 다시 해 본다)."""
    rig = Rig(tmp_path, monkeypatch, st.Rack(AT))
    play = Drill(rig, 3)
    play.go_on(5, 2)
    assert rig.stand.told() == {"picked": 0, "put_back": 0, "failed": 1}
    assert not rig.asks(Lock) and play.did[-1] == "판"
    assert not rig.arm.on and not rig.arm.holding


def test_person_hands_the_tool_only_when_the_fingers_miss(tmp_path, monkeypatch) -> None:
    """카메라와 손 사이가 6 mm 틀려 손가락이 홈을 벗어나면: 벌리지 않고 물러나 한 번 더 해 보고, 그래도 안 되면 사람에게 건네받는다.
    도구는 떨어뜨리지 않는다."""
    r = rack(0.0, 22.0, 6.0)
    rig = Rig(tmp_path, monkeypatch, r, off_mm=(6.0, 0.0, 0.0))
    rig.arm.take()
    assert rig.arm.holding and rig.hand.tool == GRIPPED
    assert rig.stand.told() == {"picked": 0, "put_back": 0, "failed": 1}
    assert [q.action for q in rig.asks(Grip)].count("expand") == 1  # 사람이 끼운 뒤에만 벌렸다
    locks = [q.reason for q in rig.asks(Lock)]
    assert len(locks) == 1 and locks[0].startswith(pt.PUT_ON)
    inserts = [row for row in rig.rows(tmp_path) if row["what"] == "insert"]
    assert len(inserts) == st.TRIES and all(row["deep_mm"] < st.SHALLOW_MM for row in inserts)
    assert not rig.bot.scene[st.SCENE]  # 사람이 통 둘레에서 끼운다: 통의 상자를 뺐다
    # 사람이 끼워 준 도구는 사람에게 돌려준다. 사람은 받은 도구를 통 위에 도로 걸쳐 둔다
    rig.arm.give_back()
    assert rig.hand.tool == RACK and rig.hand.hung == 1 and not rig.hand.drops
    assert len(rig.asks(Lock)) == 3
    assert rig.bot.scene[st.SCENE][st.CUP].size_mm[2] > 160.0


def test_nudge_from_the_desk_brings_the_fingers_into_the_slot(tmp_path, monkeypatch) -> None:
    """처음 잰 머리는 넣기 전에 그림으로 묻는다. 곁이 옮겨 주면 그만큼 옮겨 넣고, 그렇게 물리면 그 양을 다음에도 쓰고 더 묻지 않는다."""
    r = rack(0.0, 22.0, 6.0)
    rig = Rig(tmp_path, monkeypatch, r, off_mm=(6.0, 0.0, 0.0))
    rig.arm.desk.script.append("nudge -6 0")
    rig.arm.take()
    assert rig.hand.tool == GRIPPED and not rig.asks(Lock)
    assert len(rig.arm.desk.asked) == 1 and list((tmp_path / "ask").glob("01*.jpg"))
    assert st.SCENE in rig.arm.proven
    assert rig.stand.shift == pytest.approx([-6.0, 0.0])
    rig.arm.give_back()
    rig.arm.take()
    assert rig.hand.tool == GRIPPED and not rig.asks(Lock) and not rig.hand.drops
    assert len(rig.arm.desk.asked) == 1  # 곁에서 정한 대로 물린 뒤로는 묻지 않는다
    assert np.abs(rig.stand.shift - [-6.0, 0.0]).max() < 1.5  # 옮겨 앉은 것을 보고 조금 고칠 뿐이다


def test_answer_nobody_gave_is_asked_again(tmp_path, monkeypatch) -> None:
    """곁에서 답이 없어 로봇이 정한 대로 넣었으면 다음에도 그림을 남기고 묻는다: 맞았는지 본 사람이 없다."""
    rig = Rig(tmp_path, monkeypatch, rack(0.0, 22.0, 6.0))
    for n in (1, 2):
        rig.arm.take()
        rig.arm.give_back()
        assert len(rig.arm.desk.asked) == n and st.SCENE not in rig.arm.proven


def test_tool_goes_back_on_the_cup_before_the_arm_rests(tmp_path, monkeypatch) -> None:
    """도구를 쥔 채 쉬러 가거나 손가락을 모으게 되면 (판이 틀어져 끝날 때) 통에 도로 둔 뒤에 한다: 사람을 부르지 않는다."""
    rig = Rig(tmp_path, monkeypatch, rack(60.0, 24.0, 3.0))
    rig.arm.take()
    rig.bot.answer(Rest())
    assert rig.hand.tool == RACK and not rig.arm.on and not rig.arm.holding
    assert not rig.asks(Lock) and not rig.hand.drops
    assert isinstance(rig.bot.asked[-1], Rest)


def test_tool_is_handed_to_the_person_when_the_cup_was_moved(tmp_path, monkeypatch) -> None:
    """쥐고 있는 사이에 통이 옮겨져 도구의 끝이 테두리에 걸리면 도구를 놓지 않는다: 도로 올라와 사람에게 돌려준다. (통이 더 멀리 옮겨져
    아무 데도 안 걸리면 알 길이 없다: 집은 자리에서 놓는다. 한계다.)"""
    r = rack(0.0, 22.0, 6.0)
    rig = Rig(tmp_path, monkeypatch, r)
    rig.arm.take()
    r.center_mm = (
        r.center_mm[0] - 9.0,
        r.center_mm[1],
    )  # 가는 끝(가운데에서 26.7 mm)이 테두리 위로 온다
    rig.arm.give_back()
    assert rig.stand.told() == {"picked": 1, "put_back": 0, "failed": 1}
    assert [q.reason for q in rig.asks(Lock)] == [pt.CATCH, pt.TAKE_OFF]
    assert not rig.hand.drops and not rig.arm.on


def test_search_moves_over_when_the_tool_is_out_of_the_first_view(tmp_path, monkeypatch) -> None:
    """통이 건네받던 자리에서 손가락이 벌어지는 쪽으로 130 mm 떨어져 있으면 (한 장에 다 들어오지 않는다) 옮겨 서서 찾는다."""
    a = math.radians(st.HAND_YAW_DEG)
    at = (AT[0] + 130.0 * math.cos(a), AT[1] + 130.0 * math.sin(a))
    rig = Rig(tmp_path, monkeypatch, rack(45.0, 22.0, 5.0, at))
    rig.bot.rest_mm = 0.0  # 이 시험은 찾기만 본다
    rig.arm.take()
    assert rig.hand.tool == GRIPPED and not rig.asks(Lock)
    looks = [row["tag"] for row in rig.rows(tmp_path) if row["what"] == "look"]
    assert any("far1" in tag for tag in looks)


def test_person_is_asked_when_no_tool_is_on_the_cup(tmp_path, monkeypatch) -> None:
    """통 위에 도구가 없으면 (사람이 아직 걸쳐 두지 않았다) 찾다가 사람에게 건네받는다."""
    r = st.Rack(AT)
    rig = Rig(tmp_path, monkeypatch, r)
    rig.arm.take()
    assert rig.arm.holding and rig.hand.tool == GRIPPED
    assert rig.stand.told() == {"picked": 0, "put_back": 0, "failed": 1}
    assert len(rig.asks(Lock)) == 1


def test_arm_looks_from_the_highest_place_it_can_reach(tmp_path, monkeypatch) -> None:
    """멀리서 찾으러 서는 높이는 팔이 닿는 데서 고른다: 건네받던 자리 위 300 mm에는 팔이 닿지 않는다."""
    rig = Rig(tmp_path, monkeypatch, rack())
    assert rig.bot.ik(Pose.from_matrix(st.down_pose(*AT, 300.0, st.HAND_YAW_DEG))) == []
    rig.stand.search()
    assert rig.bot.T[2, 3] * 1e3 == pytest.approx(st.FAR_MM[0]) and rig.stand.looks == 1


def test_cup_box_keeps_out_of_where_the_arm_rests(tmp_path, monkeypatch) -> None:
    """통을 보기 전에 넣는 넉넉한 상자도 본 뒤의 상자도, 쉬는 팔의 자리로는 들어가지 않는다: 쉬는 자세의 길을 로봇에게 물어 막히지 않을
    때까지 밑동 쪽 변을 물린다. 12-28 리허설 둘은 처음 넣은 상자가 선반과, 묶인 선과 겹쳐 팔이 깨어나지 못했다. 통이 있는 쪽은 그대로 덮는다."""
    r = rack(at=(AT[0] - 27.0, AT[1] - 17.0))
    rig = Rig(tmp_path, monkeypatch, r)

    def corners() -> tuple[np.ndarray, np.ndarray]:
        box = rig.bot.scene[st.SCENE][st.CUP]
        at, half = np.array(box.pose.xyz_mm[:2]), np.array(box.size_mm[:2]) / 2
        return at - half, at + half

    rig.stand.cover()  # 아직 못 봤다
    lo, hi = corners()
    assert rig.bot.rest_way().passed
    # 막히지 않게 된 데서 한 번 더 물렸다: 길 찾기는 검사보다 여유를 더 둔다
    assert np.linalg.norm(np.clip(0.0, lo, hi)) >= rig.bot.rest_mm + 0.7 * st.FIT_STEP_MM
    assert hi[0] >= AT[0] + 99.0 and lo[1] <= AT[1] - 99.0  # 로봇에서 먼 쪽은 줄이지 않았다
    asked = len(rig.asks(Chain))
    rig.stand.cover()
    assert len(rig.asks(Chain)) == asked  # 한 번 맞춘 상자는 다시 묻지 않는다
    rig.arm.take()
    rig.arm.give_back()  # 본 뒤다
    lo, hi = corners()
    assert rig.bot.rest_way().passed
    cup = np.array(r.center_mm)
    assert (lo < cup - r.radius_mm).all() and (hi > cup + r.radius_mm).all()  # 통은 다 덮는다
    assert not rig.asks(Lock)


def test_cup_box_gives_way_only_on_the_side_that_is_in_the_way(tmp_path, monkeypatch) -> None:
    """쉬는 팔이 상자의 한 변으로만 들어와 있으면 그 변만 물린다: 다른 쪽은 통이 있을 만한 곳을 그대로 덮는다."""
    rig = Rig(tmp_path, monkeypatch, rack())

    def way() -> Checked:  # 팔이 x 110 mm 안쪽, y -150 mm 위쪽을 차지한다
        box = rig.bot.scene[st.SCENE][st.CUP]
        at, half = np.array(box.pose.xyz_mm[:2]), np.array(box.size_mm[:2]) / 2
        free = at[0] - half[0] >= 110.0 or at[1] + half[1] <= -150.0
        why = None if free else f"시작 자세가 막혔다: 선반 ↔ {st.CUP} (겹쳤다)"
        return Checked(passed=free, steps=[StepChecked(ok=free, why=why)])

    rig.bot.rest_way = way
    rig.stand.cover()
    box = rig.bot.scene[st.SCENE][st.CUP]
    at, half = np.array(box.pose.xyz_mm[:2]), np.array(box.size_mm[:2]) / 2
    assert at[0] - half[0] == 115.0 and at[1] + half[1] == AT[1] + 100.0  # x 쪽 변만, 한 걸음 더


def test_cup_box_far_from_the_arm_is_left_as_it_is(tmp_path, monkeypatch) -> None:
    rig = Rig(tmp_path, monkeypatch, rack(at=(300.0, -300.0)))
    rig.stand.near_mm = (300.0, -300.0)
    rig.stand.cover()
    box = rig.bot.scene[st.SCENE][st.CUP]
    assert list(box.size_mm) == list(st.GUESS_MM) and len(rig.asks(Chain)) == 1


def test_cup_box_is_put_even_when_the_arm_cannot_be_asked(tmp_path, monkeypatch) -> None:
    """쉬는 자세의 길을 못 물으면 (옛 로봇 모듈, 끊긴 답) 상자를 그대로 넣고 간다."""
    rig = Rig(tmp_path, monkeypatch, rack())

    def broken() -> Checked:
        raise RuntimeError("답이 없다")

    rig.bot.rest_way = broken
    rig.stand.cover()
    assert list(rig.bot.scene[st.SCENE][st.CUP].size_mm) == list(st.GUESS_MM)


@pytest.mark.parametrize(
    ("side", "off", "lean", "radius"),
    [(200.0, 19.0, 5.0, st.CUP_R_MM), (60.0, 24.0, 3.0, st.CUP_R_MM), *STEEP],
)
def test_seen_tool_gets_a_slim_box_of_its_own_over_a_low_cup_box(
    tmp_path, monkeypatch, side, off, lean, radius
) -> None:
    """걸친 도구를 본 뒤에는 통을 테두리까지만 덮고, 도구는 본 자세대로 좁은 상자로 따로 덮는다. 통 둘레를 걸친 도구의 높이까지 다 막아 두면
    기운 도구나 책상 끝의 통 위에 설 팔의 길이 막힌다 (12-28 리허설 둘: 위팔이 통의 상자에 3 mm 걸렸다). 두 상자는 걸친 도구를 다 덮는다.
    못 봤거나 사람이 도로 걸쳐 둔 뒤에는 (어디에 어떻게 걸렸는지 모른다) 통 둘레를 그 높이까지 덮는다."""
    r = rack(side, off, lean, radius=radius)
    rig = Rig(tmp_path, monkeypatch, r)
    rig.stand.cover()
    boxes = rig.bot.scene[st.SCENE]
    assert st.HUNG not in boxes and boxes[st.CUP].size_mm[2] == st.GUESS_MM[2]
    rig.arm.take()
    rig.arm.give_back()
    assert rig.hand.tool == RACK and r.hung is not None
    boxes = rig.bot.scene[st.SCENE]
    cup, hung = boxes[st.CUP], boxes[st.HUNG]
    assert r.height_mm - 3.0 <= cup.size_mm[2] < r.height_mm + 16.0  # 통은 테두리까지만
    assert max(hung.size_mm) < 110.0 and min(hung.size_mm) < 60.0
    T, half = hung.pose.to_matrix(), np.array(hung.size_mm) / 2
    at, wide = np.array(cup.pose.xyz_mm), np.array(cup.size_mm) / 2
    grid = np.array(np.meshgrid(*[np.linspace(-1.0, 1.0, 5)] * 3)).reshape(3, -1).T
    for P, h in st.cuboids(r.hung, st.parts()):
        points = (P[:3, 3] + (grid * h) @ P[:3, :3].T) * 1e3
        in_cup = (np.abs(points - at) <= wide + 1e-6).all(axis=1)
        local = (points - T[:3, 3] * 1e3) @ T[:3, :3]
        in_hung = (np.abs(local) <= half - 3.0).all(axis=1)  # 3 mm 넘게 안쪽이다
        assert (in_cup | in_hung).all()
    rig.stand.handed()
    boxes = rig.bot.scene[st.SCENE]
    assert st.HUNG not in boxes and boxes[st.CUP].size_mm[2] > 160.0


def test_slim_box_of_the_tool_shrinks_when_it_is_in_the_way_of_the_resting_arm(
    tmp_path, monkeypatch
) -> None:
    """걸친 도구의 상자는 본 도구보다 넉넉해서 쉬는 팔의 길을 막을 수 있다: 막히지 않을 때까지 넉넉한 몫을 줄인다. 통의 상자는 그 때문에
    줄이지 않는다."""
    rig = Rig(tmp_path, monkeypatch, rack(200.0, 19.0, 5.0))

    def way() -> Checked:  # 걸친 도구의 상자가 9 mm 넘게 넉넉하면 쉬는 팔에 걸린다
        hung = rig.bot.scene[st.SCENE].get(st.HUNG)
        free = hung is None or hung.size_mm[1] <= st.HEAD_MM[1] + 2 * 9.0
        why = None if free else f"시작 자세가 막혔다: 아래팔 ↔ {st.HUNG} (겹쳤다)"
        return Checked(passed=free, steps=[StepChecked(ok=free, why=why)])

    rig.bot.rest_way = way
    rig.arm.take()
    rig.arm.give_back()
    boxes = rig.bot.scene[st.SCENE]
    assert boxes[st.HUNG].size_mm[1] == st.HEAD_MM[1] + 2 * 9.0 and rig.bot.rest_way().passed
    assert list(boxes[st.CUP].size_mm[:2]) == [st.KEEP_OFF_MM, st.KEEP_OFF_MM]
    assert not rig.asks(Lock)


def test_arm_goes_over_the_tool_another_way_when_the_nearest_way_is_blocked(
    tmp_path, monkeypatch
) -> None:
    """도구 축 위에 설 풀이는 여럿이다 (손가락을 반 바퀴 돌려 넣을 수도 있다). 가장 가까운 풀이로 가는 길이 막히면 다음 풀이로 가서 집는다
    (12-28 리허설: 풀이 하나만 해 보다가, 그 꼴에서 아래팔의 선과 그리퍼가 겹쳐 서지 못하고 사람을 불렀다)."""
    rig = Rig(tmp_path, monkeypatch, rack(200.0, 19.0, 5.0))
    rig.stand.search()
    rig.bot.shut = 1
    rig.arm.take()
    assert rig.hand.tool == GRIPPED and not rig.asks(Lock)
    assert rig.stand.told() == {"picked": 1, "put_back": 0, "failed": 0}
    rig.arm.give_back()
    assert rig.hand.tool == RACK and not rig.hand.drops


@pytest.mark.parametrize("at", [(240.0, -238.0), (110.0, -235.0), (-20.0, -235.0)])
def test_tool_is_found_and_picked_wherever_the_cup_stands_on_the_left_of_the_desk(
    tmp_path, monkeypatch, at
) -> None:
    """통은 사람이 두고 싶은 데 둔다: 책상 왼쪽 변의 앞 모서리, 가운데, 뒤 모서리 (책상은 x -60 ~ 280, y -275 ~ 275 mm). 건네받던 자리
    둘레에서 못 찾으면 책상 왼쪽을 훑어 찾고, 집고 도로 둔다. 도구는 집기 편하게 걸쳐 두었다 (머리가 로봇 쪽으로 기운다)."""
    away = math.degrees(math.atan2(at[1], at[0]))
    r = rack(away, 20.0, 12.0, at)
    rig = Rig(tmp_path, monkeypatch, r)
    rig.arm.take()
    assert rig.hand.tool == GRIPPED and not rig.asks(Lock)
    rig.arm.give_back()
    assert rig.hand.tool == RACK and not rig.hand.drops and not rig.asks(Lock)
    assert rig.stand.told() == {"picked": 1, "put_back": 1, "failed": 0}


@pytest.mark.parametrize("seed", [105, 113, 119, 122])
def test_tool_hung_anyhow_is_put_back_every_time(tmp_path, monkeypatch, seed: int) -> None:
    """사람이 대충 걸쳐 둔 도구를 네 번 집고 두어도 처음 걸린 꼴 그대로 들어간다: 가는 끝이 안벽에 먼저 닿아 위에서 서지 않고, 팔이 닿는
    끝에 둔 통에서도 돌아갈 자리를 찾는다 (12-29: 119와 122는 집고 나서 통 위로 돌아갈 풀이가 없었다)."""
    r = st.Rack.drawn(seed, AT)
    rig = Rig(tmp_path, monkeypatch, r)
    for n in (1, 2, 3, 4):
        assert rig.stand.pick() and rig.stand.put(), (n, rig.stand.told())
        assert r.hung is not None and not rig.hand.drops
    puts = [row for row in rig.rows(tmp_path) if row["what"] == "put" and "short_mm" in row]
    assert max(row["short_mm"] for row in puts) < 2.0, puts


def lifts(q, T: np.ndarray) -> float | None:
    """물음 q가 T에서 곧게 위로 올리는 직선이면 그 양 [mm]."""
    if not isinstance(q, Line):
        return None
    way = (q.to.to_matrix()[:3, 3] - T[:3, 3]) * 1e3
    return float(way[2]) if way[2] > 5.0 and np.hypot(way[0], way[1]) < 1.0 else None


def test_tool_is_lifted_less_when_the_full_lift_is_out_of_reach(tmp_path, monkeypatch) -> None:
    """미리 물을 때는 닿던 높이가 뽑고 나서는 안 닿기도 한다 (팔이 닿는 끝, 처짐): 덜 올리고 이어 간다 (12-29 리허설 stand12)."""
    rig = Rig(tmp_path, monkeypatch, rack(0.0, 22.0, 11.0))
    answer = rig.bot.answer

    def cut(q):
        if rig.arm.on and (lifts(q, rig.bot.T) or 0.0) > 30.0:
            raise Blocked(q, "직선의 100% 자리에서 IK 해가 끊긴다")
        return answer(q)

    monkeypatch.setattr(rig.bot, "answer", cut)
    assert rig.stand.pick() and rig.stand.up_mm == st.UPS_MM[1]
    assert rig.stand.put() and rig.hand.tool == RACK and not rig.hand.drops


def test_tool_is_lowered_with_a_guard_when_it_cannot_be_lifted_out(tmp_path, monkeypatch) -> None:
    """뽑고 나서 어디로도 못 올리면 도로 내려 두는데, 닿으면 서는 직선으로 내린다: 그냥 내리면 가는 끝이 통을 밀거나 도구가 떨어진다."""
    rig = Rig(tmp_path, monkeypatch, rack(0.0, 22.0, 11.0))
    answer = rig.bot.answer

    def cut(q):
        if rig.arm.on and lifts(q, rig.bot.T) is not None:
            raise Blocked(q, "직선의 100% 자리에서 IK 해가 끊긴다")
        return answer(q)

    monkeypatch.setattr(rig.bot, "answer", cut)
    assert rig.stand.pick() is False
    assert rig.hand.tool == RACK and not rig.hand.drops and not rig.arm.on
    assert len(rig.asks(GuardedLine)) == 2  # 넣을 때와 도로 내릴 때


def test_a_tool_that_slid_in_teaches_nothing_about_the_hand(tmp_path, monkeypatch) -> None:
    """위에서 걸려 놓은 도구는 미끄러져 들어가며 옮겨 앉는다. 그 양을 카메라와 손의 틀림으로 배우면 무는 자리가 되풀이할 때마다 밀려간다."""
    r = rack(0.0, 22.0, 11.0)
    rig = Rig(tmp_path, monkeypatch, r)
    answer = rig.bot.answer

    def stuck(q):
        """둘 때의 직선은 9 mm 위에서 선다 (넣을 때는 그대로다)."""
        if isinstance(q, GuardedLine) and rig.arm.on:
            T = q.to.to_matrix()
            T[:3, 3] -= T[:3, 2] * 9e-3
            done = answer(q.model_copy(update={"to": Pose.from_matrix(T)}))
            return done.model_copy(update={"tripped": True})
        return answer(q)

    monkeypatch.setattr(rig.bot, "answer", stuck)
    assert rig.stand.pick() and rig.stand.put()
    rows = rig.rows(tmp_path)
    assert [row["short_mm"] for row in rows if "short_mm" in row] == [9.0]
    assert [row for row in rows if row["what"] == "walk"]
    assert not rig.stand.pulls and np.allclose(rig.stand.shift, 0.0)


@pytest.mark.parametrize("color", [False, True])
def test_cup_is_painted_on_gray_and_color_pictures(color: bool) -> None:
    """리허설의 가짜 장은 회색일 때도 색일 때도 있다: 12-28 첫 리허설은 색 장에 회색 값을 넣다 죽어 곁에 물을 그림이 남지 않았다."""
    r = rack()
    T_cam = far_tcp() @ hand_eye()
    clean = ts.render_depth(r.cuboids(), K, T_cam, SHAPE).astype(np.float32)
    image = np.zeros((*SHAPE, 3) if color else SHAPE, np.uint8)
    out = ts.paint_rack(image, r, K, T_cam, clean)
    assert out.shape == image.shape and (clean > 0.0).sum() > 1000
    assert out[clean > 0.0].min() > 0 and not out[clean == 0.0].any()


def test_constants_follow_the_game_program() -> None:
    """판 프로그램과 따로 적은 값이 같다."""
    assert st.TCP_IN_MM == pt.TCP_BELOW_TOP_MM
    assert st.LENGTH_MM == pt.TOOL_LEN_MM == pt.TIP_BELOW_TCP_MM + pt.TCP_BELOW_TOP_MM
    assert st.HAND_NEAR_DEG == tuple(pt.HAND_NEAR_DEG) and st.HAND_YAW_DEG == pt.HAND_YAW_DEG
    assert st.MARKS_TIP_MM == pt.HAND_TIP_MM and st.MARKS_J6_DEG == pt.J6_OK_DEG
    assert st.BODY_MM[0] == pt.TOOL_BOX_MM[0]
    assert np.allclose(st.down_pose(10.0, 20.0, 30.0, 40.0), pt.down_pose(10.0, 20.0, 30.0, 40.0))
