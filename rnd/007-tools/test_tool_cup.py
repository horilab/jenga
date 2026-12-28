"""깊은 통 속의 도구를 스스로 집고 도로 두기의 시험 (갈래 007, 2026-12-28 저녁): 통 속에 기댄 도구를 장 하나로 읽고, 가려지지 않게 다시 보고,
통 가운데로 세워 뽑고, 거꾸로 둔다. 걸리면 비켜 다시 하는 길과, 안 될 때 도구를 통 속에 두고 물러나는 길도 본다. 물리는 흉내 내지 않는다.

uv run python -X utf8 -m pytest -n 0 build/wt/007-tools/rnd/007-tools/test_tool_cup.py
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import cup_sight as cs  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tool_cup as tc  # pyright: ignore[reportMissingImports]
import tool_sight as ts  # pyright: ignore[reportMissingImports]
import tool_stand as st  # pyright: ignore[reportMissingImports]
from real_hand import GRIPPED, RACK  # pyright: ignore[reportMissingImports]
from test_tool_stand import (  # pyright: ignore[reportMissingImports]
    AT,
    SHAPE,
    PoseArm,
    Rig,
    far_tcp,
)
from test_tower_near import K  # pyright: ignore[reportMissingImports]
from tower_aim import hand_eye  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import (
    Attach,
    Blocked,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    Lock,
    Moved,
    PathTo,
)
from horilab_vision.depth import median_depth

LEANS = [(-50.0, 26.0), (-20.0, 23.0), (-85.0, 27.0)]
"""가는 끝이 선 쪽 [°]과 기울기 [°]: 첫 것이 12-28 저녁 실물이다"""


def deep(toward: float = -50.0, tilt: float = 26.0, at=AT) -> tc.DeepRack:
    out = tc.DeepRack(at)
    out.lean_in(toward, tilt)
    return out


def view(r: tc.DeepRack, tcp: np.ndarray, seed: int = 1) -> cs.View:
    T_cam = tcp @ hand_eye()
    label = np.full(SHAPE, -1, np.int32)
    clean = ts.render_depth(r.cuboids(), K, T_cam, SHAPE, label)
    r.faces(label)
    depths = ts.like_real(clean, label, np.random.default_rng(seed), 4)
    image = ts.paint_rack(np.full(SHAPE, 70, np.uint8), r, K, T_cam, clean)
    return cs.View(image, median_depth(depths), K, T_cam)


@pytest.mark.parametrize(("toward", "tilt"), LEANS)
def test_tool_inside_a_deep_cup_is_read_from_one_look(toward: float, tilt: float) -> None:
    """위에서 한 번 보고 통의 테두리와 그 속에 기댄 도구의 자세를 읽는다."""
    r = deep(toward, tilt)
    v = view(r, far_tcp())
    assert abs(v.rim.x - AT[0]) < 3.0 and abs(v.rim.y - AT[1]) < 3.0
    seen = v.tool()
    assert seen.sure and r.hung is not None
    far, turn = st.apart(seen.T, r.hung)
    assert far < 5.0 and turn < 5.0, (far, turn, seen.told())


def test_nothing_is_read_where_there_is_no_cup() -> None:
    """통이 없는 장에서는 통도 도구도 지어내지 않는다."""
    far = np.zeros(SHAPE, np.float32)
    with pytest.raises(cs.Unseen):
        cs.View(np.full(SHAPE, 70, np.uint8), far, K, far_tcp() @ hand_eye())


@pytest.mark.parametrize(("toward", "tilt"), LEANS)
def test_way_out_goes_through_the_middle_of_the_rim(toward: float, tilt: float) -> None:
    """뽑는 길: 가는 끝은 거의 제자리에 두고 세워, 틀이 테두리를 지나는 내내 구멍 안에 있다. 기댄 축 그대로 뽑으면 걸린다."""
    r = deep(toward, tilt)
    assert r.hung is not None
    rim = cs.Rim(*r.center_mm, r.height_mm, r.radius_mm, r.radius_mm - r.inner_mm, 1.0)
    T1, T2 = tc.out_way(r.hung, rim)
    tip0 = r.hung[:3, 3] + r.hung[:3, 2] * st.LENGTH_MM * 1e-3
    tip1 = T1[:3, 3] + T1[:3, 2] * st.LENGTH_MM * 1e-3
    assert np.linalg.norm(tip0 - tip1) * 1e3 < 3.0
    assert r.lands(T1, T2) is None
    straight = tc.shifted(r.hung, -r.hung[:3, 2] * 0.12)
    assert r.lands(r.hung, straight) is not None
    end = T2[:3, 3] / tc.MM + T2[:3, 2] * st.LENGTH_MM
    assert end[2] > r.height_mm + 10.0  # 다 나왔다


J5 = st.HAND_NEAR_DEG[4]


def spun(T: np.ndarray, deg: float) -> np.ndarray:
    """손을 제 축 둘레로 돌린 자세."""
    a = math.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T @ R


def wrist_deg(T: np.ndarray) -> float:
    """손목 각: 손가락이 벌어지는 쪽이 건네받는 자세의 쪽에서 제 축 둘레로 돌아간 만큼."""
    a = math.radians(st.HAND_YAW_DEG)
    way = T[:3, :3].T @ np.array([math.cos(a), math.sin(a), 0.0])
    return -math.degrees(math.atan2(way[1], way[0]))


class WristArm(PoseArm):
    """손목(J6)만 따로 도는 팔: 카메라는 손목 앞의 링크에 붙어 있어 손목을 돌려도 그 자리다. 자세의 번호는 J5에 적어 둔다."""

    def kept(self, T: np.ndarray) -> list[float]:
        self.poses.append(T)
        return [*st.HAND_NEAR_DEG[:4], J5 + len(self.poses) * 1e-3, wrist_deg(T)]

    def ik(self, pose, *, near_deg=None, every=False):
        found = super().ik(pose, near_deg=near_deg, every=every)
        return [self.kept(self.poses.pop())] if found else []

    def camera(self) -> np.ndarray:
        return spun(self.T, -self.q[5]) @ hand_eye()

    def answer(self, q):
        if isinstance(q, PathTo):
            self.asked.append(q)
            if self.shut:
                self.shut -= 1
                raise Blocked(q, "끝 자세가 막혔다: 아래팔 타이 ↔ 그리퍼 몸통")
            assert isinstance(q.to, Joints)
            n = round((q.to.q_deg[4] - J5) * 1e3)
            T = self.poses[n - 1]
            self.q = list(q.to.q_deg)
            self.T = self.stood(spun(T, self.q[5] - wrist_deg(T)))
            return Moved(tcp=Pose.from_matrix(self.T))
        reply = super().answer(q)
        if isinstance(q, Line | GuardedLine):
            self.q = self.kept(self.T.copy())
        return reply


class CupRig(Rig):
    """깊은 통의 손을 끼운 팔."""

    def __init__(self, tmp_path: Path, monkeypatch, r: tc.DeepRack, off_mm=(0.0, 0.0, 0.0)) -> None:
        super().__init__(tmp_path, monkeypatch, r, off_mm, arm=WristArm())
        self.stand = tc.Cup(self.arm, AT, tmp_path)
        self.arm.holder = self.stand
        self.stand.reads = False


@pytest.mark.parametrize(("toward", "tilt"), LEANS)
def test_tool_is_taken_out_of_a_deep_cup_and_put_back(
    tmp_path, monkeypatch, toward: float, tilt: float
) -> None:
    """통 속의 도구를 찾아 물어 뽑고, 도로 넣는다: 사람을 부르지 않고 떨어뜨리지 않는다. 두고 나서 다시 보고, 그 자리에서 한 번 더 한다."""
    r = deep(toward, tilt, (AT[0] + 20.0, AT[1] - 15.0))
    rig = CupRig(tmp_path, monkeypatch, r)
    for k in range(2):
        rig.arm.take()
        assert rig.arm.holding and rig.arm.on and rig.hand.tool == GRIPPED and r.hung is None
        tip = rig.stand.tcp()[:3, 3] + rig.stand.tcp()[:3, 2] * (st.LENGTH_MM - st.TCP_IN_MM) * 1e-3
        assert tip[2] * 1e3 > r.height_mm + 8.0  # 통에서 다 나왔다
        rig.arm.give_back()
        assert not rig.arm.holding and not rig.arm.on and rig.hand.tool == RACK
        assert rig.stand.told() == {"picked": k + 1, "put_back": k + 1, "failed": 0}
        assert rig.stand.seen is not None and r.hung is not None
        far, turn = st.apart(rig.stand.seen.T, r.hung)
        assert far < 6.0 and turn < 8.0  # 두고 나서 본 것이 참과 맞다
    assert not rig.asks(Lock) and not rig.hand.drops and len(rig.asks(Attach)) == 2


def test_wrist_is_turned_away_while_looking_from_above(tmp_path, monkeypatch) -> None:
    """바로 위에서 볼 때는 손목이 0°다 (물 각의 그리퍼는 머리를 가린다). 본 뒤에 손목만 돌리고 넣는다."""
    rig = CupRig(tmp_path, monkeypatch, deep())
    rig.arm.take()
    goals = [q.to.q_deg[5] for q in rig.asks(PathTo) if isinstance(q.to, Joints)]
    assert 0.0 in goals and goals[-1] != 0.0
    tags = [row["tag"] for row in rig.rows(tmp_path) if row["what"] == "look"]
    assert any("near" in t for t in tags)


def test_cup_that_rises_with_the_tool_is_let_down_and_tried_beside(tmp_path, monkeypatch) -> None:
    """뽑는데 통이 딸려 올라오면 도로 내려놓고 조금 비켜 다시 뽑는다."""
    rig = CupRig(tmp_path, monkeypatch, deep())
    here = rig.stand.rim_here
    lifts = iter([20.0, 12.0])

    def rises(tag: str):
        got = here(tag)
        up = next(lifts, 0.0) if tag.startswith("pull") else 0.0
        if got is None:
            return None
        L, rim = got
        return L, cs.Rim(rim.x, rim.y, rim.z + up, rim.r, rim.fat, rim.share)

    monkeypatch.setattr(rig.stand, "rim_here", rises)
    rig.arm.take()
    assert rig.arm.holding
    rows = [row for row in rig.rows(tmp_path) if row["what"] == "draw"]
    assert [row["sway"] for row in rows] == [list(s) for s in tc.SWAYS[:3]]


def test_tool_that_never_comes_out_is_left_in_the_cup(tmp_path, monkeypatch) -> None:
    """몇 번 비켜도 걸리면 손가락을 모아 통 속에 두고 손을 뺀다: 떨어뜨리지도 들고 가지도 않는다."""
    r = deep()
    rig = CupRig(tmp_path, monkeypatch, r)
    answer = rig.bot.answer

    def stuck(q):
        if isinstance(q, GuardedLine) and q.load_change_percent == tc.PULL_PERCENT:
            return Guarded(tcp=rig.bot.answer_tcp(), tripped=True, load_change_percent=40.0)
        return answer(q)

    rig.bot.answer_tcp = lambda: Pose.from_matrix(rig.bot.T)
    rig.bot.answer = stuck
    assert not rig.stand.pick()
    assert not rig.arm.on and rig.hand.tool == RACK and r.hung is not None and not rig.hand.drops
    assert rig.stand.told()["failed"] == 1


def test_foot_that_lands_on_the_rim_is_lifted_and_moved(tmp_path, monkeypatch) -> None:
    """둘 때 통이 밀려 있어 발이 테두리에 걸리면, 조금 들어 비켜 다시 내린다."""
    r = deep()
    rig = CupRig(tmp_path, monkeypatch, r)
    rig.arm.take()
    monkeypatch.setattr(
        rig.stand, "cup_moved", lambda way, here: np.zeros(3)
    )  # 옮겨진 것을 못 봤다
    a = math.radians(-50.0 + 90.0)
    r.center_mm = (r.center_mm[0] + 4.5 * math.cos(a), r.center_mm[1] + 4.5 * math.sin(a))
    rig.arm.give_back()
    rows = [row for row in rig.rows(tmp_path) if row["what"] == "lower"]
    assert len(rows) > 1 and rows[0]["tripped"] and rig.hand.tool == RACK and not rig.hand.drops


RUN6 = (
    Path(__file__).resolve().parents[5]
    / "records/games/2026-12-28_21-16-11_real-push-tower/tool/stand.jsonl"
)
LOOKS6 = Path(__file__).resolve().parents[5] / "build/008/cup/run6-looks.pkl"
LOOKS8 = LOOKS6.with_name("run8-looks.pkl")


@pytest.mark.skipif(not LOOKS6.exists(), reason="12-28 저녁 실물 장이 이 PC에 없다")
def test_three_real_looks_agree_about_the_tool_in_the_cup() -> None:
    """실물 장 셋(카메라 자리가 80 mm까지 다르다)이 통에 견준 도구의 자세를 9 mm(대부분 보는 쪽이다), 4° 안에서 같게 읽는다."""
    kept = pickle.loads(LOOKS6.read_bytes())
    told = []
    for look in kept["looks"]:
        v = cs.View(look["image"], look["depth_m"], kept["K"], look["T_cam"])
        seen = v.tool()
        assert seen.sure, (look["tag"], seen.told())
        T = seen.flat.copy()
        T[:3, 3] -= v.rim.at * tc.MM
        told.append(T)
    for other in told[1:]:
        far, turn = st.apart(told[0], other)
        assert far < 9.0 and turn < 4.0, (far, turn)


@pytest.mark.skipif(not LOOKS8.exists(), reason="12-28 저녁 실물 장이 이 PC에 없다")
@pytest.mark.parametrize("pair", [(1, 2), (3, 4)])
def test_real_looks_from_right_above_agree_when_fitted_with_the_first_look(pair) -> None:
    """바로 위에서 본 실물 장 넷은 철망 너머로 흰 책이 비치고 도구를 축 쪽으로 본다: 한 장씩 맞추면 5 ~ 20 mm씩 달랐다. 먼저 비스듬히 본 장과
    같이 맞추면 통에 견준 자세가 2 mm, 2° 안에서 같다."""
    kept = pickle.loads(LOOKS8.read_bytes())

    def view(k: int, like: cs.Rim | None) -> cs.View:
        look = kept["looks"][k]
        hide = cs.HAND_PX if k else 0
        return cs.View(
            look["image"], look["depth_m"], kept["K"], look["T_cam"], (224.0, -212.0), hide, like
        )

    first = view(0, None)
    seen = first.tool()
    assert seen.sure, seen.told()
    told = []
    for k in pair:
        v = view(k, first.rim)
        again = v.tool(seen, also=[first])
        assert again.sure, (kept["looks"][k]["tag"], again.told())
        T = again.flat.copy()
        T[:3, 3] -= v.rim.at * tc.MM
        told.append(T)
    far, turn = st.apart(*told)
    assert far < 2.0 and turn < 2.0, (far, turn)
