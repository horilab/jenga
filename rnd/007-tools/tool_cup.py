"""깊은 통 속에 든 도구를 스스로 집고 도로 두기 (갈래 007, 2026-12-28 저녁).

`tool_stand.Stand`는 발이 테두리에 앉은(걸쳐 둔) 도구만 알았다. 실물의 통은 도구가 통째로 들어간다: 머리만 테두리 위로 15 mm쯤 나오고, 틀은
테두리 밑에 있고, 26°쯤 기대어 있다. 12-28 저녁 첫 실물에서 두 번 못 집은 까닭은 둘이다: 머리 위에 물 각으로 돌려 선 그리퍼가 머리를 가려
가까이서 다시 재지 못했고, 깊이의 평면만으로는 통 속의 도구가 장마다 다르게 읽혔다.

- 보기 (`cup_sight`): 사진의 윤곽과 깊이로 통의 테두리와 도구의 자세를 같이 읽는다. 답은 팔 셈의 좌표로 내고, 손은 그 자리에서 본 것에 견준
  만큼만 움직인다.
- 집기: 머리 바로 위에 손목(J6)만 0°로 두고 서서 가리지 않은 채 다시 본다 → 손목을 물 각으로 돌린다 → 축을 따라 넣어 벌려 문다.
- 뽑기: 틀(73 × 8 mm)은 안쪽 반지름 38 mm의 테두리를 한가운데로만 지난다. 가는 끝을 제자리에 둔 채 도구를 세워 축이 테두리 한가운데를 지나게
  하고, 그 축으로 뽑는다. 뽑는 도중에 테두리를 다시 보아 통이 딸려 올라오면 도로 내려 조금 비켜 다시 뽑는다 (`SWAYS`).
- 두기: 뽑은 길을 거꾸로 간다. 같은 관절 자세에서 테두리가 옮겨 보인 만큼 옮기고, 발이 테두리에 걸리면 조금 들어 비켜 다시 내린다. 손을 뺀 뒤
  다시 보아 도구가 통 속에 있는지 확인한다: 그 장이 다음 집기의 시작이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cup_sight as cs  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import numpy as np
import overlay  # pyright: ignore[reportMissingImports]
import tool_stand as st  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray
from tool_stand import Lost  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import (
    Blocked,
    Contact,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    PathTo,
    Refused,
    Stopped,
)
from horilab_robot.asks import DESK
from horilab_robot.bus import to_bus_pose
from horilab_runtime import Interrupted
from horilab_vision.depth import median_depth

F = NDArray[np.float64]
MM = 1e-3
EXPOSURES_US = (20000.0, 10000.0, 45848.0)
"""20 ms에서 통 속의 도구가 가장 또렷했다 (12-28 저녁 장 스물셋)"""
SAME_MM, SAME_DEG = 4.0, 6.0
"""바로 위에서 본 것이, 거기 서려고 쓴 자세와 이 안이면 더 고쳐 서지 않는다: 넣을 때는 새로 본 것을 쓴다"""
CUP_PAD_MM = 8.0
"""장면에 넣는 통의 상자가 테두리보다 둘레로 넉넉한 양"""
HEAD_PAD_MM = 8.0
HOVER_MM = 14.0
"""곧게 넣기 전에 축 위에 정확히 서는 데 (머리 윗면에서 손가락 어깨까지)"""
PRESS_MM = 3.0
"""어깨가 머리 윗면에 닿을 자리보다 더 가라고 하는 양: 본 높이가 이만큼 틀려도 닿는다. 닿으면 지킴이가 세운다"""
NEAR_ENOUGH_MM = 0.8
"""가려던 끝점에서 이보다 멀리 서면 그만큼 고쳐 다시 시킨다 (`steer`)"""
STEER = 3
CLEAR_MM = 18.0
"""다 뽑은 자리: 가는 끝이 테두리 위로 이만큼 나온다"""
PEEK_MM = 35.0
"""여기까지 뽑고 테두리를 다시 본다: 틀의 위쪽이 테두리를 지난 뒤다"""
LIFTED_MM = 5.0
"""테두리가 이보다 높아 보이면 통이 도구에 딸려 올라온 것이다"""
PULL_MM_S = 12.0
PULL_PERCENT = 25.0
CAUGHT_MM = 4.0
"""지킴이가 세운 데가 가려던 데서 이보다 멀면 걸린 것이다"""
SWAYS = (
    (0.0, 0.0),
    (2.0, 0.0),
    (-2.0, 0.0),
    (0.0, 3.0),
    (0.0, -3.0),
    (3.5, 0.0),
    (-3.5, 0.0),
)
"""걸리면 옮겨 보는 차례 [mm]: (넓은 쪽, 그 옆). 틀은 넓은 쪽으로 1 mm쯤만 남기고 지난다"""
DROP_MM = 3.0
"""둘 때는 바닥에서 이만큼 위에서 놓는다"""
SHORT_MM = 10.0
"""둘 때 놓을 자리에서 이 안까지 내려갔으면 틀이 테두리를 지난 것이다"""
HOP_MM = 6.0
"""둘 때 걸리면 이만큼 들어 비킨다"""
ON_DESK = [Contact(part="held", other=DESK)]
"""통 속으로 내린 도구의 끝은 책상 3 mm 위에 온다: 장면의 도구 상자(실물보다 두껍다)가 책상에 닿아도 간다. 닿으면 지킴이가 세운다"""


def shifted(T: F, way: F) -> F:
    """자세 T를 way [m]만큼 옮긴 것."""
    out = T.copy()
    out[:3, 3] += way
    return out


def out_way(flat: F, rim: cs.Rim) -> tuple[F, F]:
    """통 속에 기댄 도구(책상으로 바로잡은 자세)를, 가는 끝은 제자리에 둔 채 축이 테두리 한가운데를 지나게 세운 자세와, 그 축으로 다 뽑은
    자세. 넓은 쪽은 수평으로 편다: 틀이 테두리를 지나는 단면이 늘 한가운데에 있다."""
    tip = flat[:3, 3] / MM + flat[:3, 2] * st.LENGTH_MM
    x = np.array([flat[0, 0], flat[1, 0], 0.0])
    x /= np.linalg.norm(x)
    foot = tip - x * float((tip - rim.at) @ x)
    way = foot - rim.at
    long = float(np.linalg.norm(way))
    z = way / long
    T1 = np.eye(4)
    T1[:3, 0], T1[:3, 1], T1[:3, 2] = x, np.cross(z, x), z
    T1[:3, 3] = (foot - z * st.LENGTH_MM) * MM
    return T1, shifted(T1, -z * (long + CLEAR_MM) * MM)


@dataclass
class Way:
    """도구를 뽑은 길: 손의 끝점 자세들 [m, 팔 셈의 책상 좌표]."""

    inside: F
    """세운 자세 (가는 끝이 통의 바닥 가까이에 있다)"""
    outside: F
    """다 뽑은 자세"""
    joints: list[float] | None = None
    """다 뽑고 선 관절 각"""
    rim: F | None = None
    """거기서 본 테두리의 가운데 [m]"""


class Cup(st.Stand):
    """깊은 통 속의 도구를 집고(`pick`) 도로 둔다(`put`)."""

    def __init__(
        self, tool: Any, near_mm: tuple[float, float], out: Path, table: Any = None
    ) -> None:
        super().__init__(tool, near_mm, out, table)
        self.wide = 0.0
        """테두리의 바깥 반지름 [mm]"""
        self.like: cs.Rim | None = None
        """가리지 않고 본 테두리: 손과 도구가 고리의 한쪽을 가린 장에서도 이 크기의 통을 찾는다"""
        self.view: cs.View | None = None
        """마지막 장에서 읽은 책상과 테두리"""
        self.first: cs.View | None = None
        """도구가 지금 꼴로 든 뒤에 처음 잘 읽은 장: 다음 장들은 이것과 같이 맞춘다. 도구를 건드리면 비운다"""
        self.cam: F | None = None
        """마지막 장의 카메라 자리 (책상 좌표)"""
        self.off = np.zeros(3)
        """곁이 정한, 본 자리에서 더 옮겨 넣을 양 [m, 책상 좌표]"""
        self.turned: list[float] | None = None
        """물 각으로 손목을 돌린 관절 각"""
        self.over: F | None = None
        """그 관절 각의 끝점 자세"""
        self.way: Way | None = None
        self.leveled = self.level = False
        """도구를 본 장과 테두리만 본 장에 책상이 보였다: 둘 다 보였을 때만 테두리의 높이를 견준다"""

    # ---- 장면 ----

    def found(self, seen: st.Seen) -> None:
        assert isinstance(seen, cs.Inside) and seen.rim is not None and seen.L is not None
        self.seen = seen
        at = (np.linalg.inv(seen.L) @ np.r_[seen.rim.at * MM, 1.0])[:3] / MM
        self.cup = (float(at[0]), float(at[1]), float(at[2]) + seen.rim.fat)
        self.wide = seen.rim.r + seen.rim.fat
        self.like = seen.rim

    def scene(self, tall: bool) -> None:
        """통을 본 크기대로 장면에 넣는다. tall이면 테두리 위로 나온 머리까지 덮는다."""
        if self.cup is None:
            super().scene(tall)
            return
        x, y, rim = self.cup
        half = self.wide + CUP_PAD_MM
        high = rim + 3.0
        if tall:
            head = rim + 30.0 if self.seen is None else float(self.seen.T[2, 3]) / MM
            high = max(high, head + HEAD_PAD_MM)
        at = np.array([x, y])
        key = (round(x / 10), round(y / 10), round(2 * half))
        known = self.fits.get(key)
        lo, hi = (at - half, at + half) if known is None else known
        self.box(lo, hi, high)
        if known is not None or not tall or self.tool.holding:
            return
        why = self.rest_blocked()
        if why is not None:
            fit = self.fit(lo, hi, high, at)
            if fit is None:
                self.tool.note(f"거치대: 통의 상자를 물려도 쉬는 자세가 막힌다 ({why})")
            else:
                lo, hi = fit
            self.box(lo, hi, high)
        self.fits[key] = (lo, hi)

    def handed(self) -> None:
        self.way = None
        super().handed()

    # ---- 보기 ----

    def shoot(self, name: str, us: float) -> tuple[Any, F, NDArray[np.uint8]]:
        """장을 찍어 (장들, 카메라 자리, 장들의 평균 그림)을 낸다."""
        tool = self.tool
        tool.expose(us)
        shots = tool.sight.shots(st.SHOTS, f"tool/stand/{name}")
        self.cam = self.desk(shots.T_cam)
        mean = np.mean(np.stack([np.asarray(i, np.float32) for i in shots.images]), axis=0)
        return shots, self.cam, mean.round().astype(np.uint8)

    def look(
        self,
        tag: str,
        hint: F | None,
        aim: F | None = None,
        range_mm: float = st.RANGE_MM,
    ) -> cs.Inside | None:
        """선 자리에서 통과 도구를 읽는다. 못 믿을 답이면 노출을 바꿔 다시 찍는다. hint가 있으면 앞에서 본 도구(`seen`)에서도 시작한다."""
        tool = self.tool
        tool.settle()
        before = self.seen if hint is not None and isinstance(self.seen, cs.Inside) else None
        near = None if self.cup is None else self.cup[:2]
        hide = cs.HAND_PX if abs(self.now_deg()[5]) < 20.0 else 0
        best: cs.Inside | None = None
        self.view = found = None
        if hint is None:
            self.first = None
        also = [] if before is None or self.first is None else [self.first]
        for us in EXPOSURES_US:
            self.looks += 1
            name = f"{self.looks:03d}-{tag}-{us / 1e3:.0f}ms"
            shots, T_cam, image = self.shoot(name, us)
            view, seen, why = None, None, ""
            try:
                like = None if before is None else self.like
                view = cs.View(image, median_depth(shots.depths), shots.K, T_cam, near, hide, like)
                self.view = self.view or view
                self.leveled = view.desk > 0.0
                seen = view.tool(before, also=also)
            except cs.Unseen as error:
                why = str(error)
            self.row(
                "look",
                tag=name,
                desk=None if view is None else round(view.desk, 2),
                rim=None if view is None else view.rim.told(),
                seen=None if seen is None else seen.told(),
                T=None if seen is None else np.round(seen.T, 5).tolist(),
                sure=seen is not None and seen.sure,
                why=why,
            )
            try:
                goal = None if seen is None else st.grip_pose(seen.T)
                picture = cs.draw(view, image, shots.K, T_cam, seen, goal, self.tcp())
                overlay.save(self.out / "stand" / f"{name}.jpg", picture)
            except Exception as error:  # 그림이 없어도 판은 이어 간다
                tool.note(f"거치대: 그림을 못 남겼다 ({type(error).__name__} {error})")
            if seen is not None and (
                best is None or (seen.sure, -seen.cost) > (best.sure, -best.cost)
            ):
                best, found = seen, view
            if best is not None and best.sure:
                self.first = self.first or found
                break
        if best is not None:
            self.check(tag, best)
        return best

    def rim_here(self, tag: str) -> tuple[F, cs.Rim] | None:
        """선 자리에서 통의 테두리만 읽는다: (팔 셈 → 바로잡은 좌표, 테두리)."""
        self.tool.settle()
        self.looks += 1
        name = f"{self.looks:03d}-{tag}"
        shots, T_cam, _ = self.shoot(name, EXPOSURES_US[0])
        near = None if self.cup is None else self.cup[:2]
        L, desk, _, rim = cs.read_rim(median_depth(shots.depths), shots.K, T_cam, near, self.like)
        self.level = desk > 0.0
        self.row("rim", tag=name, desk=round(desk, 2), rim=None if rim is None else rim.told())
        return None if rim is None else (L, rim)

    def picture(self, file: Path, us: float | None = None) -> None:
        """곁에 물을 때의 그림."""
        shots = self.tool.sight.shots(1, f"tool/ask/{file.stem}")
        seen = self.seen if isinstance(self.seen, cs.Inside) else None
        aim = None if seen is None else self.aim(seen)
        T_cam = self.desk(shots.T_cam)
        overlay.save(file, cs.draw(None, shots.images[-1], shots.K, T_cam, seen, aim, self.tcp()))

    # ---- 집기 ----

    def steer(self, T: F, speed_mm_s: float, allowed: list[Contact] | None = None) -> float:
        """끝점을 자세 T에 곧게 가져간다: 덜 갔거나 처졌으면 그만큼 고쳐 다시 시킨다. 남은 틀림 [mm]을 낸다."""
        far = 0.0
        for _ in range(STEER):
            self.tool.ask(Line(to=self.said(T), speed_mm_s=speed_mm_s, allowed=allowed or []))
            self.tool.settle()
            off = T[:3, 3] - self.tcp()[:3, 3]
            far = float(np.linalg.norm(off)) / MM
            if far <= NEAR_ENOUGH_MM or far > st.SAG_MM:
                break
            self.sag = self.sag + off
        return far

    def go_over(self, seen: st.Seen) -> bool:
        """머리 위(축을 따라 PRE_MM)에 손목(J6)만 0°로 두고 선다: 물 각으로 돌리면 그리퍼가 머리를 가린다. 카메라는 J6보다 앞의 링크에 붙어
        있어, 나중에 손목만 돌려도 본 자리는 그대로다. 물 각의 관절은 `turned`에 둔다."""
        robot = getattr(self.tool.robot, "raw", self.tool.robot)
        now = self.now_deg()
        ways: list[tuple[float, bool, list[float], F]] = []
        for flip in (False, True):
            T = st.grip_pose(seen.T, st.PRE_MM, flip)
            for q in robot.ik(to_bus_pose(Pose.from_matrix(T)), near_deg=list(now), every=True):
                far = max(abs(a - b) for a, b in zip(q[:5], now[:5], strict=True))
                ways.append((far + 0.3 * abs(q[5]), flip, [float(v) for v in q], T))
        if not ways:
            raise Lost("머리 위에 설 풀이가 없다")
        why: Blocked | None = None
        for _, flip, q, T in sorted(ways, key=lambda w: w[0])[: st.WAYS]:
            try:
                self.tool.ask(PathTo(to=Joints(q_deg=[*q[:5], 0.0])))
            except Blocked as error:
                why = error
                continue
            self.turned, self.over, self.flip = q, T, flip
            return flip
        assert why is not None
        raise why

    def stand_over(self, seen: st.Seen) -> cs.Inside:
        """머리 바로 위에서 가리지 않은 채 다시 본다. 거기 서려고 쓴 자세와 많이 다르면 고쳐 서서 다시 본다."""
        assert isinstance(seen, cs.Inside)
        for k in range(st.LOOKS):
            self.found(seen)
            self.scene(tall=True)
            self.go_over(seen)
            again = self.look(f"near{k}", seen.T)
            if again is None or not again.sure:
                again = self.carried(seen)
            far, turn = st.apart(seen.T, again.T)
            self.tool.note(
                f"거치대: 바로 위에서 다시 봤다 ({k + 1}번째): 앞과 {far:.1f} mm, {turn:.1f}° 다르다"
                f" {again.told()}"
            )
            seen = again
            self.found(seen)
            if far <= SAME_MM and turn <= SAME_DEG:
                return seen
        raise Lost("다시 볼 때마다 자리가 달라진다")

    def carried(self, before: cs.Inside) -> cs.Inside:
        """이 장에서 도구는 덜 읽혔지만 테두리는 읽혔다: 도구는 통에 견주어 그대로 있으므로, 앞에서 본 자세를 테두리가 옮겨 보인 만큼 옮겨 쓴다."""
        view = self.view
        if view is None:
            raise Lost("바로 위에서 보니 통도 도구도 안 보인다")
        T = np.linalg.inv(view.L) @ cs.pose_of(view.moved(before))
        self.tool.note(
            "거치대: 바로 위의 장에서는 도구가 덜 읽혔다: 앞에서 본 자세를 테두리에 맞춰 옮긴다"
        )
        return replace(before, T=T, L=view.L, rim=view.rim)

    def aim(self, seen: st.Seen, back_mm: float = 0.0) -> F:
        return shifted(super().aim(seen, back_mm), self.off)

    def confirm(self) -> bool:
        """처음 한 번은 곁에 그림으로 묻는다. 옮기라고 하면 그림의 위쪽, 오른쪽을 책상 좌표로 바꿔 둔다."""
        given = super().confirm()
        if self.cam is not None and bool(np.any(self.shift)):
            up, right = self.shift.tolist()
            self.off = self.off + (self.cam[:3, 0] * right - self.cam[:3, 1] * up) * MM
            self.shift = np.zeros(2)
        return given

    def turn_in(self) -> None:
        """머리 위에서 손목만 물 각으로 돌린다."""
        assert self.turned is not None and self.over is not None
        self.uncover()  # 손가락이 테두리 가까이 들어간다
        self.tool.ask(PathTo(to=Joints(q_deg=self.turned)))
        self.stood(self.over, "over")

    def insert(self, seen: st.Seen) -> bool:
        """축을 따라 넣어 벌려 문다. 물었는지는 벌린 손가락이 홈의 벽에 막히는지로 안다. 못 물었으면 모아서 물러난다."""
        tool = self.tool
        self.first = None  # 손가락이 닿으면 도구가 통 속에서 움직일 수 있다
        off = self.steer(self.aim(seen, HOVER_MM), st.OUT_MM_S)
        back = self.said(self.aim(seen, st.PRE_MM))
        g = tool.ask(
            GuardedLine(
                to=self.said(self.aim(seen, -PRESS_MM)),
                speed_mm_s=st.IN_MM_S,
                load_change_percent=st.GUARD_PERCENT,
                exit_to=back,
            )
        )
        assert isinstance(g, Guarded)
        aim = self.aim(seen)
        rel = (np.linalg.inv(aim) @ np.r_[self.desk(g.tcp.to_matrix())[:3, 3], 1.0])[:3] / MM
        self.row(
            "insert",
            at_mm=np.round(rel, 1).tolist(),
            tripped=g.tripped,
            load=g.load_change_percent,
            hover_off_mm=round(off, 1),
        )
        tool.note(
            f"거치대: 넣었다: 물 자리에서 ({rel[0]:+.1f}, {rel[1]:+.1f}) mm 옆, {-rel[2]:.1f} mm 위, 지킴이 {g.tripped}"
        )
        tool.on = True
        grip = tool.ask(Grip(action="expand", width_mm=20.0))
        assert isinstance(grip, Gripped)
        self.row("grip", holding=grip.holding, width_mm=round(grip.width_mm, 1))
        tool.note(f"거치대: 벌려 잡기: 쥠 {grip.holding}, 폭 {grip.width_mm:.1f} mm")
        if grip.holding:
            return True
        self.close()
        tool.ask(Line(to=back, speed_mm_s=st.OUT_MM_S))
        return False

    def draw_out(self, seen: cs.Inside) -> None:
        """문 도구를 통에서 뽑는다: 세워서 축을 테두리 한가운데에 맞추고, 그 축으로 뽑는다. 걸리면 도로 내려 조금 비켜 다시 한다."""
        tool = self.tool
        assert seen.L is not None and seen.rim is not None
        back = np.linalg.inv(seen.L)
        held = self.tcp()
        self.held_at = held
        T1, T2 = (back @ T for T in out_way(seen.L @ st.tool_of(held), seen.rim))
        up1, up2 = st.grip_pose(T1), st.grip_pose(T2)
        axis = up1[:3, 2]
        total = float((up1[:3, 3] - up2[:3, 3]) @ axis) / MM
        for k, (wide, side) in enumerate(SWAYS):
            d = (up1[:3, 0] * wide + up1[:3, 1] * side) * MM
            off = self.steer(shifted(up1, d), PULL_MM_S)
            top = shifted(up1, d - axis * PEEK_MM * MM)
            g = tool.ask(
                GuardedLine(
                    to=self.said(top),
                    speed_mm_s=PULL_MM_S,
                    load_change_percent=PULL_PERCENT,
                    exit_to=self.said(shifted(up1, d)),
                )
            )
            assert isinstance(g, Guarded)
            left = float((self.desk(g.tcp.to_matrix())[:3, 3] - top[:3, 3]) @ axis) / MM
            here = None if left > CAUGHT_MM else self.rim_here(f"pull{k}")
            level = here is not None and self.level and self.leveled
            rose = here[1].top - seen.rim.top if here is not None and level else None
            self.row(
                "draw",
                k=k,
                sway=[wide, side],
                stood_off_mm=round(off, 1),
                left_mm=round(left, 1),
                tripped=g.tripped,
                load=g.load_change_percent,
                rose_mm=None if rose is None else round(rose, 1),
            )
            tool.note(
                f"거치대: 뽑기 {k + 1}번째 (비킨 양 {wide:+.1f}, {side:+.1f} mm): {PEEK_MM - left:.0f} mm 올렸다, 지킴이"
                f" {g.tripped}, 테두리가 올라온 양 {'못 봤다' if rose is None else f'{rose:+.1f} mm'}"
            )
            if left <= CAUGHT_MM and (rose is None or rose < LIFTED_MM):
                self.way = Way(shifted(up1, d), shifted(up2, d))
                self.steer(shifted(up1, d - axis * total * MM), st.OUT_MM_S)
                self.way.joints = self.now_deg()
                return
            tool.ask(Line(to=self.said(shifted(up1, d)), speed_mm_s=PULL_MM_S))
        raise Lost(f"{len(SWAYS)}번 비켜 가며 뽑았지만 통에 걸린다")

    def pick(self) -> bool:
        """통 속의 도구를 집는다. 참이면 도구를 쥐고 통 위에 있고 장면에도 붙였다."""
        tool = self.tool
        self.held_at = self.joints = self.way = None
        try:
            tool.ask(Grip(action="move", width_mm=0.0))
            seen = self.start()
            for attempt in range(st.TRIES + 1):
                told = self.confirm()
                self.turn_in()
                if self.insert(seen):
                    if told:
                        tool.proven.add(st.SCENE)
                    break
                tool.note(f"거치대: 못 물었다 ({attempt + 1}번째): 다시 보고 넣는다")
                seen = self.stand_over(seen)
            else:
                raise Lost(f"{st.TRIES + 1}번 넣었지만 물지 못했다")
            self.draw_out(seen)
            tool.attach()
            here = self.rim_here("out")
            if self.way is not None and here is not None:
                L, rim = here
                self.way.rim = (np.linalg.inv(L) @ np.r_[rim.at * MM, 1.0])[:3]
            self.scene(tall=False)
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            self.failed += 1
            self.row("pick", ok=False, why=f"{type(error).__name__} {error}")
            tool.note(f"거치대: 스스로 집지 못했다 ({type(error).__name__} {error})")
            self.give_up()
            return False
        self.picked += 1
        assert self.held_at is not None
        self.joints = self.now_deg()
        self.row("pick", ok=True, held_at=np.round(self.held_at, 4).tolist(), joints=self.joints)
        tool.note("거치대: 통 속의 도구를 스스로 집어 뽑았다")
        self.read_marks()
        return True

    def start(self) -> cs.Inside:
        """도구를 찾아 머리 바로 위에 서서 본다. 두고 나서 본 것이 있으면 거기서 시작하고, 어긋나면 멀리서 다시 찾는다."""
        if isinstance(self.seen, cs.Inside):
            try:
                return self.stand_over(self.seen)
            except (Lost, Blocked) as error:
                self.tool.note(
                    f"거치대: 앞에서 본 자리에 도구가 없다: 멀리서 다시 찾는다 ({error})"
                )
                self.seen = None
        return self.stand_over(self.search())

    def give_up(self) -> None:
        """집다가 그만둔다. 통 속에서 물고 있으면 모아서 통 속에 두고 손을 뺀다. 벌써 뽑기 시작한 뒤면 도구는 손에 남는다 (`way`)."""
        tool = self.tool
        try:
            if tool.on and self.way is not None:
                return
            if tool.on:
                self.close()
                tool.forget()
            self.held_at = self.joints = None
            if self.seen is not None:
                tcp = self.tcp()
                above = float((self.seen.T[:3, 3] - tcp[:3, 3]) @ tcp[:3, 2]) / MM
                beside = float(np.linalg.norm((tcp[:3, 3] - self.seen.T[:3, 3])[:2])) / MM
                if above < st.PRE_MM - st.TCP_IN_MM - 1.0 and beside < st.HINT_MM:
                    tcp[:3, 3] -= tcp[:3, 2] * (st.PRE_MM - st.TCP_IN_MM - above) * MM
                    tool.ask(Line(to=self.said(tcp), speed_mm_s=st.OUT_MM_S))
            self.scene(tall=True)
        except (Stopped, Interrupted):
            raise
        except (Blocked, Refused) as error:
            tool.note(f"거치대: 손을 빼지 못했다 ({error})")

    # ---- 두기 ----

    def cup_moved(self, way: Way, here: tuple[F, cs.Rim] | None) -> F:
        """뽑고 나서 본 테두리가, 같은 관절 자세로 돌아온 지금(here) 옮겨 보이는 양 [m] (책상 위에서만). 그 사이에 통이 밀렸거나 사람이
        옮겼다."""
        if here is None or way.rim is None:
            return np.zeros(3)
        L, rim = here
        out = (np.linalg.inv(L) @ np.r_[rim.at * MM, 1.0])[:3] - way.rim
        out[2] = 0.0
        self.tool.note(f"거치대: 통이 {np.round(out[:2] / MM, 1).tolist()} mm 옮겨 보인다")
        return out

    def lower(self, way: Way, moved: F) -> None:
        """뽑은 길을 거꾸로 내린다. 발이 테두리에 걸리면 조금 들어 비켜 다시 내린다."""
        tool = self.tool
        axis = way.inside[:3, 2]
        to = shifted(way.inside, moved - axis * DROP_MM * MM)
        start = shifted(way.outside, moved)
        for k, (wide, side) in enumerate(SWAYS):
            d = (to[:3, 0] * wide + to[:3, 1] * side) * MM
            self.steer(shifted(start, d), st.OUT_MM_S, ON_DESK)
            g = tool.ask(
                GuardedLine(
                    to=self.said(shifted(to, d)),
                    speed_mm_s=PULL_MM_S,
                    load_change_percent=st.GUARD_PERCENT,
                    allowed=ON_DESK,
                    exit_to=self.said(shifted(way.outside, moved)),
                )
            )
            assert isinstance(g, Guarded)
            at = self.desk(g.tcp.to_matrix())
            short = float((shifted(to, d)[:3, 3] - at[:3, 3]) @ axis) / MM
            self.row(
                "lower",
                k=k,
                sway=[wide, side],
                short_mm=round(short, 1),
                tripped=g.tripped,
                load=g.load_change_percent,
            )
            tool.note(
                f"거치대: 내리기 {k + 1}번째 (비킨 양 {wide:+.1f}, {side:+.1f} mm): 놓을 자리의 {short:.0f} mm 위, 지킴이"
                f" {g.tripped}"
            )
            if short <= SHORT_MM:
                return
            start = shifted(to, -axis * (short + HOP_MM) * MM)
            up = self.said(shifted(start, d))
            tool.ask(Line(to=up, speed_mm_s=PULL_MM_S, allowed=ON_DESK))
        out = self.said(shifted(way.outside, moved))
        tool.ask(Line(to=out, speed_mm_s=st.OUT_MM_S, allowed=ON_DESK))
        self.scene(tall=False)
        raise Lost(f"{len(SWAYS)}번 비켜 가며 내렸지만 통에 걸린다")

    def put(self) -> bool:
        """뽑은 도구를 통 속에 도로 둔다. 참이면 도구는 통에 있고 손은 비어 그 위에 있다. 거짓이면 도구는 아직 손에 있다."""
        tool = self.tool
        way = self.way
        if way is None or not tool.on:
            return False
        try:
            q = way.joints or self.joints_for(way.outside, self.now_deg())
            if q is None:
                raise Lost("통 위로 돌아갈 풀이가 없다")
            self.scene(tall=False)
            tool.path_to(q)
            self.stood(way.outside, "put")
            here = self.rim_here("put")
            moved = self.cup_moved(way, here)
            self.uncover()  # 도구가 통 속으로 들어간다
            self.lower(way, moved)
            left = st.tool_of(self.tcp())
            self.close()
            tool.forget()
            away = self.tcp()
            away[:3, 3] -= away[:3, 2] * st.PRE_MM * MM
            tool.ask(Line(to=self.said(away), speed_mm_s=st.OUT_MM_S))
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            self.failed += 1
            self.row("put", ok=False, why=f"{type(error).__name__} {error}")
            tool.note(f"거치대: 스스로 두지 못했다 ({type(error).__name__} {error})")
            return False
        self.held_at = self.joints = self.way = None
        guess = self.seen
        self.seen = self.first = None
        try:
            # 손목을 되돌려 가리지 않은 채 본다: 도구가 정말 통 속에 있는지, 다음에는 어디서 집을지. 놓은 자리 둘레부터 찾는다
            tool.ask(PathTo(to=Joints(q_deg=[*self.now_deg()[:5], 0.0])))
            if isinstance(guess, cs.Inside) and here is not None:
                self.seen = replace(guess, T=left, L=here[0], rim=here[1])
            again = self.look("put", None if self.seen is None else left)
            self.seen = None
            if again is not None and again.sure:
                self.found(again)
            self.scene(tall=True)
        except (Stopped, Interrupted):
            raise
        except Exception as error:  # 도구는 이미 손을 떠났다
            tool.note(f"거치대: 두고 나서 다시 보지 못했다 ({type(error).__name__} {error})")
        self.put_back += 1
        self.row("put", ok=True, seen=None if self.seen is None else self.seen.told())
        told = "통 속에 보인다" if self.seen is not None else "두고 나서 보니 잘 안 보인다"
        tool.note(f"거치대: 도구를 스스로 도로 두었다: {told}")
        return True


# ---- 리허설의 깊은 통 ----


@dataclass
class DeepRack(st.Rack):
    """도구가 통째로 들어가는 통 (참값). 크기와 기댄 꼴은 12-28 저녁 실물의 장에서 읽은 것이다."""

    radius_mm: float = 42.5
    height_mm: float = 101.0
    walls: int = 37
    """통을 그리는 조각 수: 테두리 스물넷과 철망의 기둥 열둘, 그리고 통이 선 책상"""
    inner_mm: float = 38.0
    """테두리의 안쪽 반지름: 틀이 지날 수 있는 구멍"""

    def cuboids(self) -> list[tuple[F, F]]:
        """테두리의 굵은 살과, 성긴 철망을 대신하는 가는 기둥들, 책상, 그 뒤에 도구의 상자들: 가짜 장에 그린다."""
        out = []
        fat = self.radius_mm - self.inner_mm
        posts = (self.walls - 1) // 3
        rims = self.walls - 1 - posts
        for k in range(rims + posts):
            rim = k < rims
            a = 2 * math.pi * (k / rims if rim else (k - rims) / posts)
            P = np.eye(4)
            P[:3, 0], P[:3, 1] = (math.cos(a), math.sin(a), 0.0), (-math.sin(a), math.cos(a), 0.0)
            P[:3, 3] = np.array([*self.center_mm, 0.0]) * MM + P[:3, 0] * self.radius_mm * MM
            high = self.height_mm - fat
            P[2, 3] = (high if rim else high / 2) * MM
            wide = self.radius_mm * math.tan(math.pi / rims)
            half = [fat, wide, fat] if rim else [0.8, 0.8, high / 2]
            out.append((P, np.array(half) * MM))
        desk = np.eye(4)
        desk[:3, 3] = np.array([*self.center_mm, -2.0]) * MM
        out.append((desk, np.array([160.0, 160.0, 2.0]) * MM))
        if self.hung is not None:
            out += st.cuboids(self.hung, st.parts())
        return out

    def lean_in(self, toward_deg: float, tilt_deg: float, tip_mm: float = 30.0) -> F:
        """가는 끝이 통 가운데에서 toward_deg 쪽 tip_mm에 서고, 머리가 그 반대쪽으로 tilt_deg 기운 자세."""
        a, t = math.radians(toward_deg), math.radians(tilt_deg)
        n = np.array([math.cos(a), math.sin(a), 0.0])
        z = math.sin(t) * n - math.cos(t) * st.UP
        tip = np.array([*self.center_mm, 4.0]) + tip_mm * n
        T = np.eye(4)
        T[:3, 0] = (-math.sin(a), math.cos(a), 0.0)
        T[:3, 1], T[:3, 2] = np.cross(z, T[:3, 0]), z
        T[:3, 3] = (tip - z * st.LENGTH_MM) * MM
        self.hung = T
        return T

    def hang_anyhow(self, rng: np.random.Generator) -> F:
        """사람이 대충 넣어 둔다: 실물에서 본 꼴(끝이 −50° 쪽, 26° 기움) 둘레."""
        return self.lean_in(
            float(rng.uniform(-90.0, -10.0)),
            float(rng.uniform(22.0, 28.0)),
            float(rng.uniform(27.0, 32.0)),
        )

    @staticmethod
    def drawn(seed: int, near_mm: tuple[float, float]) -> DeepRack:
        rng = np.random.default_rng(seed + 7000)
        x, y = (v + float(rng.uniform(-20.0, 20.0)) for v in near_mm)
        rack = DeepRack((x, y))
        rack.hang_anyhow(rng)
        return rack

    def across(self, T: F) -> list[F]:
        """자세 T의 도구 틀이 테두리 높이를 지나는 단면의 구석들 [mm]."""
        out = []
        z = T[:3, 2]
        if abs(float(z[2])) < 0.2:
            return out
        for x in (-st.BODY_MM[0] / 2, st.BODY_MM[0] / 2):
            for y in (-st.BODY_MM[1] / 2, st.BODY_MM[1] / 2):
                p = T[:3, 3] / MM + T[:3, 0] * x + T[:3, 1] * y
                s = (self.height_mm - float(p[2])) / float(z[2])
                if st.LEDGE_MM[0] <= s <= st.FOOT_MM:
                    out.append(p + z * s)
        return out

    def touches(self, T: F) -> bool:
        """틀이 테두리의 구멍보다 넓게 걸렸거나, 가는 끝이 바닥에 닿았다. 팔이 무르므로 1.5 mm까지는 밀려 들어간다고 본다."""
        tip = T[:3, 3] / MM + T[:3, 2] * st.LENGTH_MM
        if tip[2] <= 1.0:
            return True
        center = np.array(self.center_mm)
        return any(
            float(np.linalg.norm(p[:2] - center)) > self.inner_mm + 1.5 for p in self.across(T)
        )

    def rests(self, T: F) -> F | None:
        """자세 T에서 놓은 도구가 자리 잡은 꼴: 틀의 발이 테두리를 지나 들어가 있으면 통 속에 기대고, 아니면 떨어진다."""
        foot = T[:3, 3] / MM + T[:3, 2] * st.FOOT_MM
        tip = T[:3, 3] / MM + T[:3, 2] * st.LENGTH_MM
        center = np.array(self.center_mm)
        if foot[2] > self.height_mm or np.linalg.norm(foot[:2] - center) > self.radius_mm:
            return None
        n = tip[:2] - center
        toward = math.degrees(math.atan2(n[1], n[0]))
        return self.lean_in(toward, 25.0, min(30.0, max(20.0, float(np.linalg.norm(n)))))
