"""휘는 손끝 책상 시험 (갈래 007, 2026-12-15): 로봇이 도구를 쥐고 끝을 책상에 조금씩 누르며 D405 장에서 휨을 읽는다.

사용자 2026-12-15: "오늘 저녁에 뽑을 수 있으면 오늘 저녁에 테스트 해보고 만약 안되면 내일 저녁에 테스트 해보자". 손 시험
(흔들림, 눌렀다 떼기와 3 mm 멈춤, 블록 매달기)이 괜찮을 때, 사용자 곁에서 시작 말을 들은 뒤에만 띄운다. 묻는 것은
spec.md 통과 기준 1의 "읽기 흔들림"과, 휨이 누른 깊이를 따라가는지(눈금의 앞 단계)다. 힘(N)은 재지 않는다.

1. 건네받기: 시험 자리(--at, 처음 쌓기의 집는 자리 가운데) 위에서 손가락을 닫고 잠금을 건다. 사람이 도구 머리 홈을 닫은
   손가락 끝에 끝까지(머리 윗면이 손가락 어깨에 닿게) 밀어 끼운 채 잠금을 푼다 → 홈 안에서 벌려 잡는다 (블록 집기와 같은
   폭). 잡은 폭이 다르면 손가락을 모으고 다시 잠금을 건다.
2. 가만히 보기: 도구가 아래를 보고 J6가 0° 둘레인 자세(도구 끝이 셈으로 책상에서 START_ABOVE 위)에서 고정 노출 몇을 견줘
   여섯 줄이 가장 어둡게 갈리는 것을 고르고, STILL_FRAMES장으로 표식 찾기, 읽기 흔들림, 영점을 잰다. J6 -155°(나 155°)
   둘레에서도 같은 수 (도구가 반 바퀴 돌아도 읽는지. J6 한계가 ±160°라 180°에는 못 간다).
3. 누르기 (J6 0°, SERIES번): 출발 자리에서 영점 ZERO_FRAMES장 → 1 mm씩 내려가다 휨이 TOUCH_MM을 넘으면(닿음) 0.5 mm씩
   → 휨이 PRESS_TO_MM에 이르면 0.5 mm씩 올라와 출발 자리에서 영점을 다시 본다. 걸음마다 STEP_FRAMES장. 마지막 판은
   PRESS_TO_MM에서 HOLD_S 버티며 처짐을 본다.
   - 지킴이: 셈으로 닿는 높이(도구가 손가락 어깨까지 끼워졌을 때. 덜 끼우면 더 일찍 닿는다)보다 LIMIT_BELOW_MM 넘게는
     내려가지 않는다. 내려가는 걸음마다 서보 부하 지킴이(GUARD_PERCENT %)를 건다. 장이 읽히지 않으면 더 내려가지 않는다.
4. 돌려주기: 건네받은 자리로 가서 잠금을 건다. 사람이 도구를 잡고 잠금을 풀면 손가락을 모은다. 사람이 도구를 빼고 다시
   잠금을 풀면 쉬는 자세로 간다.

기록: 판 폴더의 flex/ (걸음마다의 읽기 steps.jsonl, 걸음마다 찾은 줄의 그림, 요약 summary.json). 카메라 모듈이 물은 장을
camera/wrist에 남긴다.

    uv run horilab-launch build/wt/007-tools/rnd/007-tools/flex-check.toml       # 실물 (사용자 곁, 시작 말 뒤)
    uv run horilab-launch build/wt/007-tools/rnd/007-tools/flex-check-sim.toml   # 시뮬레이션 로봇 + 가짜 장 (미리 돌려 보기)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).parent))

import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)

# ---- 도구와 자리 (horibot parts/jenga_tools.py, parts/gripper.py, data/installation.toml) ----
TCP_BELOW_TOP_MM = 4.5
"""머리 윗면에서 도구 끝점까지 (jenga params [grip] tcp_below_top_mm: 손가락 어깨가 머리 윗면에 얹힌다)"""
TOOL_LEN_MM = 119.0
"""머리 윗면에서 끝까지 (jenga_tools.length(44))"""
TIP_BELOW_TCP_MM = TOOL_LEN_MM - TCP_BELOW_TOP_MM
"""도구 끝점에서 끝까지 (도구 축으로)"""
TOOL_BOX_MM = (73.0, 25.0, TOOL_LEN_MM)
"""장면에 붙이는 상자: 도구 x(덩이 바깥 기둥 ±36.5), y(머리 폭), z"""
TOOL_G = 33.0
"""도구 무게 [g]: 출력 31.1 g + M3 × 8 볼트와 너트 (저울로 재지 않았다)"""
INSERT_MM, EXPAND_MM, GRASP_MM, GRASP_TOL_MM = 0.0, 14.0, 10.0, 1.0
"""홈 잡기 폭 (jenga params [grip]: 넣을 때, 벌려 향하는 폭, 잡은 폭, 받는 틀림)"""
DESK_Z_MM = 0.0
"""책상 면 (베이스를 놓은 면, horibot installation의 책상 평면)"""

# ---- 시험 ----
AT_MM = (170.0, -165.0)
"""시험 자리 (셀 x, y): 처음 쌓기의 집는 자리 가운데 (jenga params [pick]). 탑 자리(170, 180)의 반대쪽이다"""
START_ABOVE_MM = 12.0
"""출발 자리에서 도구 끝과 책상 사이 (셈). 덜 끼운 도구는 더 낮다: 손가락 끝이 홈에 9.5 mm까지 들어간다"""
HANDOVER_UP_MM = 80.0
"""건네받는 자리: 출발 자리보다 이만큼 위 (도구를 밑에서 끼울 틈)"""
STILL_FRAMES = 30
ZERO_FRAMES = 10
STEP_FRAMES = 5
SERIES = 3
TOUCH_MM = 0.15
"""휨이 이만큼 넘으면 닿았다"""
PRESS_TO_MM = 2.0
"""휨이 여기 이르면 올라온다 (멈춤턱 3 mm 앞)"""
LIMIT_BELOW_MM = 2.5
"""셈으로 닿는 높이보다 이만큼 넘게는 내려가지 않는다"""
GUARD_PERCENT = 10.0
"""내려가는 걸음의 지킴이: 서보 부하가 걸음 처음보다 이만큼 넘게 바뀌면 선다 (jenga params [stack]과 같다)"""
STEP_SPEED_MM_S = 2.0
HOLD_S = 60.0
"""마지막 판에서 PRESS_TO_MM에 버티는 시간 (처짐)"""
SETTLE_S = 0.4
"""이동 뒤 장을 묻기 전에 기다리는 시간 (손목의 떨림)"""
EXPOSURES_US = (5000.0, 10000.0, 20000.0, 40000.0, 80000.0)
"""견줘 볼 고정 노출 [µs] (게인 16), 짧은 것부터 (같으면 짧은 것을 쓴다). 12-07·12-09 먼 보기는 45848 µs였다. 저녁
불빛이 어두울 수 있어 80 ms까지 (초당 5장이라 200 ms 안)"""
GAIN = 16.0
J6_OK_DEG = 10.0
"""J6 0° 자세로 칠 틀림 (marks_px.json은 0, ±5, ±10, ±20°)"""
OTHER_UP_MM = 30.0
"""반대쪽 벌은 출발 자리보다 이만큼 위에서 본다: 책상 가까이에서 도구를 반 바퀴 돌리지 않는다"""
OTHER_J6 = (-155.0, 155.0)
"""반대쪽 벌을 읽는 J6 (차례로 찾는다): 읽히는 140 ~ 220°(설계 검사) 가운데 한계 ±160° 안. 0° 자세와 같은 자리에서
도구 x만 반 바퀴 돈 꼴이다"""
TOOL = "flex_tool"


def down_pose(x: float, y: float, z: float, yaw_deg: float) -> NDArray[np.float64]:
    """도구 끝점 자세 [m]: 도구 축(z)이 아래, 도구 x가 셀 xy 평면에서 yaw_deg."""
    a = math.radians(yaw_deg)
    xa = np.array([math.cos(a), math.sin(a), 0.0])
    za = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = xa, np.cross(za, xa), za
    T[:3, 3] = np.array([x, y, z]) * 1e-3
    return T


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


class Frames(Protocol):
    """장 받기: 실물(카메라 모듈)이나 가짜."""

    def grab(self, count: int, tag: str) -> list[NDArray[np.uint8]]: ...

    def exposure(self, us: float, gain: float) -> None: ...


class BusFrames:
    """카메라 모듈의 왼쪽 눈 장 (모듈이 물은 장을 판 폴더에 남긴다)."""

    def __init__(self, camera: object) -> None:
        self.camera = camera

    def grab(self, count: int, tag: str) -> list[NDArray[np.uint8]]:
        from horibot_bus.camera import Camera

        from jenga_perception.hold import image_of

        assert isinstance(self.camera, Camera)
        frames = self.camera.frames(count, streams=["left"], tag=tag)
        return [image_of(f.planes["left"]) for f in frames if "left" in f.planes]

    def exposure(self, us: float, gain: float) -> None:
        from horibot_bus import bus
        from horibot_bus.camera import Camera

        assert isinstance(self.camera, Camera)
        self.camera.control(exposure=bus.ExposureFixed(exposure_us=us, gain=gain))


class FakeFrames:
    """미리 돌려 보기 (시뮬레이션 로봇): 끝점 높이로 휨을 셈해 가짜 장을 그린다. 도구는 SIT_MM 덜 끼워져 있다고 친다."""

    SIT_MM = 1.0

    def __init__(self, tcp_z: Callable[[], float], j6: Callable[[], float]) -> None:
        self.tcp_z = tcp_z
        self.j6 = j6
        self.seed = 0

    def grab(self, count: int, tag: str) -> list[NDArray[np.uint8]]:
        contact = DESK_Z_MM + TIP_BELOW_TCP_MM + self.SIT_MM
        d = min(max(contact - self.tcp_z(), 0.0), 3.0)
        priors = fr.load_priors(self.j6())
        out = []
        for _ in range(count):
            self.seed += 1
            out.append(fr.synth(priors, deflection_mm=d, shift=(11.0, -7.0), seed=self.seed))
        return out

    def exposure(self, us: float, gain: float) -> None:
        pass


@dataclass
class Step:
    """누르기 걸음 하나의 기록."""

    series: int
    k: int
    phase: str
    depth_mm: float
    """출발 자리에서 내려간 깊이 (명령)"""
    tcp_z_mm: float
    tripped: bool = False
    load_change_percent: float | None = None
    mm: dict[str, list[float]] = field(default_factory=dict)
    """벌마다 장마다의 휨"""
    mean_mm: float | None = None
    std_mm: float | None = None
    whys: list[str] = field(default_factory=list)
    t: float = 0.0


class FlexTest:
    def __init__(
        self,
        answer: Callable[[object], object],
        frames: Frames,
        out: Path,
        at: tuple[float, float],
        stopping: Callable[[], bool],
        sim: bool = False,
    ) -> None:
        self.answer = answer
        self.frames = frames
        self.out = out
        self.at = at
        self.stopping = stopping
        self.sim = sim
        """시뮬레이션 로봇: 손가락 사이에 도구가 없어 벌려 잡기를 보지 않는다"""
        self.notes: list[str] = []
        self.summary: dict[str, object] = {}
        self.q0: list[float] | None = None
        self.q_other: list[float] | None = None
        """반대쪽 벌을 읽는 자세 (J6 ±140 ~ 160°: 한계가 ±160°라 180°에는 못 간다)"""
        self.yaw = 0.0
        self.tcp_z = math.nan
        self.j6 = 0.0
        self.holding = False
        """장면에 도구를 붙였다"""
        self.gripped = False
        """그리퍼가 잡았다고 했다"""
        self.steps_file = (out / "steps.jsonl").open("a", encoding="utf-8")
        self.t0 = time.monotonic()

    # ---- 로봇 ----

    def ask(self, q: object) -> object:
        r = self.answer(q)
        tcp = getattr(r, "tcp", None)
        if tcp is not None:
            self.tcp_z = float(tcp.xyz_mm[2])
        return r

    def note(self, text: str) -> None:
        line = f"[{time.monotonic() - self.t0:6.1f} s] {text}"
        self.notes.append(line)
        print(line, flush=True)

    def start_xyz(self) -> tuple[float, float, float]:
        return (self.at[0], self.at[1], DESK_Z_MM + TIP_BELOW_TCP_MM + START_ABOVE_MM)

    def find_joints(self, target_j6: float, up_mm: float = 0.0) -> tuple[float, list[float]]:
        """출발 자리(보다 up_mm 위)에서 J6가 target_j6 둘레인 도구 x 방향(yaw)과 그 관절 각: 사슬 물음(움직이지
        않음)으로 yaw를 15°씩 돌려 J6를 보고, 가장 가까운 것에서 J6 차만큼 다시 돌려 본다."""
        from horilab_msgs import Pose
        from horilab_robot import Chain, Checked, Go, ToPose

        x, y, z = self.start_xyz()
        z += up_mm

        def j6_at(yaw: float) -> list[float] | None:
            pose = Pose.from_matrix(down_pose(x, y, z, yaw))
            r = self.answer(Chain(steps=[Go(to=ToPose(pose=pose))]))
            assert isinstance(r, Checked)
            if not r.passed or not r.steps or r.steps[0].end_deg is None:
                return None
            return list(r.steps[0].end_deg)

        tried: list[tuple[float, float, list[float]]] = []
        for yaw in np.arange(-180.0, 180.0, 15.0):
            q = j6_at(float(yaw))
            if q is not None:
                tried.append((abs(wrap_deg(q[5] - target_j6)), float(yaw), q))
        if not tried:
            raise RuntimeError("출발 자리에 도구가 아래를 보는 자세가 없다 (사슬 물음이 다 막힘)")
        tried.sort(key=lambda t: t[0])
        err, yaw, q = tried[0]
        for sign in (1.0, -1.0):
            if err <= 1.0:
                break
            y2 = yaw - sign * wrap_deg(q[5] - target_j6)
            q2 = j6_at(y2)
            if q2 is not None and abs(wrap_deg(q2[5] - target_j6)) < err:
                err, yaw, q = abs(wrap_deg(q2[5] - target_j6)), y2, q2
        if err > J6_OK_DEG:
            raise RuntimeError(f"J6 {target_j6:g}° 둘레 자세가 없다 (가장 가까운 것 {q[5]:.1f}°)")
        self.note(f"J6 {target_j6:g}° 자세: yaw {yaw:.1f}°, 관절 {[round(v, 1) for v in q]}")
        return yaw, q

    def go_joints(self, q: list[float]) -> None:
        from horilab_robot import Joints, Moved, PathTo

        # 정밀하게 서기(늘 같은 마지막 움직임)는 쓰지 않는다: 도구 끝이 책상에서 12 mm라 다가가는 움직임이 책상 쪽으로
        # 갈 수 있다. 카메라(링크 5)와 도구(링크 6) 사이는 J6 하나뿐이고, J6 되돌이 0.1°는 휨 읽기에 0.01 mm 아래다 (셈)
        r = self.ask(PathTo(to=Joints(q_deg=q)))
        assert isinstance(r, Moved)
        self.j6 = q[5]

    def line_z(self, z_mm: float, *, guarded: bool) -> tuple[bool, float | None]:
        """지금 자세에서 곧게 끝점 높이 z_mm로. 지킴이면 (선 것, 부하 변화)."""
        from horilab_msgs import Pose
        from horilab_robot import DESK, Contact, Guarded, GuardedLine, Line, Moved

        x, y, _ = self.start_xyz()
        if self.q0 is None:
            raise RuntimeError("출발 자세를 모른다")
        to = Pose.from_matrix(down_pose(x, y, z_mm, self.yaw))
        allowed = [Contact(part="held", other=DESK)] if self.holding else []
        if guarded:
            g = self.ask(
                GuardedLine(
                    to=to,
                    speed_mm_s=STEP_SPEED_MM_S,
                    load_change_percent=GUARD_PERCENT,
                    allowed=allowed,
                )
            )
            assert isinstance(g, Guarded)
            return g.tripped, g.load_change_percent
        m = self.ask(Line(to=to, speed_mm_s=20.0 if not self.holding else 10.0, allowed=allowed))
        assert isinstance(m, Moved)
        return False, None

    def wait(self, s: float) -> None:
        from horilab_msgs import Wait

        self.answer(Wait(seconds=s))

    # ---- 건네받기와 돌려주기 ----

    def take_tool(self) -> None:
        from horilab_msgs import Pose
        from horilab_robot import Attach, Box, Done, Grip, Gripped, Lock, WaitUnlock

        _, _, z0 = self.start_xyz()
        self.line_z(z0 + HANDOVER_UP_MM, guarded=False)
        for attempt in range(3):
            g = self.ask(Grip(action="move", width_mm=INSERT_MM))
            assert isinstance(g, Gripped)
            self.ask(
                Lock(
                    reason="도구 머리 홈을 닫은 손가락 끝에 끝까지 밀어 끼우고, 잡은 채로 잠금을 풀어 주세요"
                    + ("" if attempt == 0 else " (다시)")
                )
            )
            self.ask(WaitUnlock())
            g = self.ask(Grip(action="expand", width_mm=EXPAND_MM))
            assert isinstance(g, Gripped)
            self.note(f"벌려 잡기 {attempt + 1}: 쥠 {g.holding}, 폭 {g.width_mm:.1f} mm")
            self.gripped = g.holding
            if self.sim or (g.holding and abs(g.width_mm - GRASP_MM) <= GRASP_TOL_MM):
                break
        else:
            raise RuntimeError("도구를 세 번 다 잡지 못했다")
        self.holding = True
        T = down_pose(*self.start_xyz()[:2], z0 + HANDOVER_UP_MM, self.yaw)
        center = T.copy()
        center[:3, 3] += T[:3, 2] * ((TIP_BELOW_TCP_MM - TCP_BELOW_TOP_MM) / 2.0) * 1e-3
        box = Box(pose=Pose.from_matrix(center), size_mm=list(TOOL_BOX_MM))
        r = self.ask(Attach(name=TOOL, box=box, mass_g=TOOL_G))
        assert isinstance(r, Done)

    def give_back(self) -> None:
        from horilab_robot import Detach, Grip, Lock, SceneSet, WaitUnlock

        if self.q0 is not None:
            self.go_joints(self.q0)
        _, _, z0 = self.start_xyz()
        self.line_z(z0 + HANDOVER_UP_MM, guarded=False)
        self.ask(Lock(reason="도구를 잡고 잠금을 풀어 주세요: 손가락을 모아 놓습니다"))
        self.ask(WaitUnlock())
        # 쥔 것 풀기는 그리퍼가 잡았다고 한 뒤에만 받는다 (시뮬레이션 손가락은 잡은 것이 없다): 아니면 폭만 옮긴다
        self.ask(Grip(action="release" if self.gripped else "move", width_mm=INSERT_MM))
        self.ask(Detach(name=TOOL, group="flex"))
        self.ask(SceneSet(group="flex"))
        self.holding = False
        self.ask(Lock(reason="도구를 빼셨으면 잠금을 풀어 주세요: 쉬는 자세로 갑니다"))
        self.ask(WaitUnlock())

    # ---- 보기 ----

    def look(self, reader: fr.Reader, count: int, tag: str) -> list[fr.FrameReading]:
        images = self.frames.grab(count, tag)
        readings = [reader.read(im) for im in images]
        if images:
            cv2.imwrite(
                str(self.out / f"{tag}.png"),
                fr.draw(images[len(images) // 2], reader, readings[len(images) // 2], tag),
            )
        return readings

    def pick_exposure(self, priors: list[fr.MarkPrior]) -> float:
        """고정 노출마다 두 장을 읽어, 여섯 줄 가운데 가장 흐린 줄이 가장 어둡게 갈리는 노출 (같으면 짧은 것)."""
        best: tuple[float, float] | None = None
        rows = []
        for us in EXPOSURES_US:
            self.frames.exposure(us, GAIN)
            reader = fr.Reader(priors)
            images = self.frames.grab(2, f"exposure-{us:.0f}")
            worst = -math.inf
            ok = False
            if images:
                r = reader.read(images[-1])
                ok = r.ok
                worst = min(min(s.contrast.values()) for s in r.sets.values())
                cv2.imwrite(
                    str(self.out / f"exposure-{us:.0f}.png"),
                    fr.draw(images[-1], reader, r, f"{us:.0f} us"),
                )
            rows.append({"us": us, "ok": ok, "worst_contrast": worst})
            self.note(f"노출 {us:.0f} µs: 읽힘 {ok}, 가장 흐린 줄 {worst:.1f}")
            if ok and (best is None or worst > best[1] + 2.0):
                best = (us, worst)
        self.summary["exposures"] = rows
        if best is None:
            us = EXPOSURES_US[1]
            self.note(f"어느 노출에서도 여섯 줄이 다 읽히지 않았다: {us:.0f} µs로 두고 보기만 한다")
        else:
            us = best[0]
        self.frames.exposure(us, GAIN)
        self.summary["exposure_us"] = us
        return us

    def still(self, j6: float, tag: str) -> tuple[fr.Reader, fr.Zero | None]:
        """가만히 STILL_FRAMES장: 찾기, 흔들림, 영점."""
        priors = fr.load_priors(j6)
        reader = fr.Reader(priors)
        readings = self.look(reader, STILL_FRAMES, tag)
        good = [r for r in readings if r.ok]
        entry: dict[str, object] = {
            "frames": len(readings),
            "read": len(good),
            "registered_px": reader.registered,
            "whys": sorted({r.why for r in readings if r.why}),
        }
        zero = None
        if good:
            zero = fr.zero_of(reader, good)
            per_face = {
                face: [d[face] for r in good if face in (d := fr.deflection(r, zero))]
                for face in reader.faces
            }
            entry["ruler_ratio"] = zero.ruler_ratio
            entry["px_per_mm"] = zero.px_per_mm
            entry["std_mm"] = {f: float(np.std(v)) for f, v in per_face.items() if v}
            means = [m for r in good if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
            entry["std_mean_mm"] = float(np.std(means)) if means else None
            entry["face_gap_mm"] = (
                float(
                    np.mean(
                        [
                            abs(d["+x"] - d["-x"])
                            for r in good
                            if len(d := fr.deflection(r, zero)) == 2
                        ]
                    )
                )
                if all(f in zero.offset_px for f in ("+x", "-x"))
                else None
            )
        self.summary[tag] = entry
        self.note(f"{tag}: {json.dumps(entry, ensure_ascii=False, default=str)}")
        return reader, zero

    # ---- 누르기 ----

    def record(self, step: Step) -> None:
        step.t = round(time.monotonic() - self.t0, 2)
        self.steps_file.write(json.dumps(asdict(step), ensure_ascii=False) + "\n")
        self.steps_file.flush()

    def read_step(self, reader: fr.Reader, zero: fr.Zero, step: Step, tag: str, count: int) -> None:
        readings = self.look(reader, count, tag)
        for r in readings:
            d = fr.deflection(r, zero)
            for face, v in d.items():
                step.mm.setdefault(face, []).append(round(v, 4))
            if r.why:
                step.whys.append(r.why)
        means = [m for r in readings if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
        if means:
            step.mean_mm = float(np.mean(means))
            step.std_mm = float(np.std(means))

    def press(self, series: int, reader: fr.Reader, hold: bool) -> dict[str, object]:
        """누르기 한 판. 출발 자리에서 영점을 새로 잡는다."""
        _, _, z0 = self.start_xyz()
        self.line_z(z0, guarded=False)
        self.wait(SETTLE_S)
        rest = self.look(reader, ZERO_FRAMES, f"s{series}-zero")
        good = [r for r in rest if r.ok]
        if not good:
            return {
                "series": series,
                "skipped": "출발 자리에서 표식이 읽히지 않는다: 누르지 않는다",
            }
        zero = fr.zero_of(reader, good)
        limit = START_ABOVE_MM + LIMIT_BELOW_MM
        depth, step_mm, touched, k, false_trips = 0.0, 1.0, None, 0, 0
        stop_why = ""
        down: list[Step] = []
        while True:
            if self.stopping():
                stop_why = "끄기 신호"
                break
            nxt = min(depth + step_mm, limit)
            if nxt <= depth:
                stop_why = f"셈한 닿음보다 {LIMIT_BELOW_MM} mm 아래에 이름"
                break
            depth = nxt
            k += 1
            tripped, load = self.line_z(z0 - depth, guarded=True)
            self.wait(SETTLE_S)
            st = Step(series, k, "down", round(depth, 3), round(self.tcp_z, 3), tripped, load)
            self.read_step(reader, zero, st, f"s{series}-{k:02d}", STEP_FRAMES)
            self.record(st)
            down.append(st)
            if st.mean_mm is None:
                stop_why = "읽히지 않음: " + "; ".join(sorted(set(st.whys)))
                break
            if tripped:
                # 빈 공중의 헛걸림(휨이 닿음 아래)은 세 번까지 이어 간다. 닿은 뒤의 걸림은 멈춘다
                false_trips += 1
                self.note(f"누르기 {series} 걸음 {k}: 지킴이 (부하 {load}, 휨 {st.mean_mm:.2f} mm)")
                if touched is not None or abs(st.mean_mm) > TOUCH_MM or false_trips >= 3:
                    stop_why = f"지킴이 (부하 {load}, 휨 {st.mean_mm:.2f} mm)"
                    break
            if touched is None and abs(st.mean_mm) > TOUCH_MM:
                touched = depth
                step_mm = 0.5
            if abs(st.mean_mm) >= PRESS_TO_MM:
                break
        bottom = depth
        held: list[dict[str, float | None]] = []
        if hold and not stop_why and not self.stopping():
            t_end = time.monotonic() + HOLD_S
            while time.monotonic() < t_end:
                st = Step(series, k, "hold", round(depth, 3), round(self.tcp_z, 3))
                self.read_step(reader, zero, st, f"s{series}-hold", STEP_FRAMES)
                self.record(st)
                held.append({"t": st.t, "mean_mm": st.mean_mm})
                self.wait(4.0)
        up: list[Step] = []
        while depth > 0.0 and touched is not None and depth > touched - 1.0:
            depth = max(depth - 0.5, 0.0)
            k += 1
            self.line_z(z0 - depth, guarded=False)
            self.wait(SETTLE_S)
            st = Step(series, k, "up", round(depth, 3), round(self.tcp_z, 3))
            self.read_step(reader, zero, st, f"s{series}-{k:02d}", STEP_FRAMES)
            self.record(st)
            up.append(st)
        self.line_z(z0, guarded=False)
        self.wait(SETTLE_S)
        st = Step(series, k + 1, "back", 0.0, round(self.tcp_z, 3))
        self.read_step(reader, zero, st, f"s{series}-back", ZERO_FRAMES)
        self.record(st)
        touched_steps = [
            s
            for s in down
            if touched is not None and s.depth_mm >= touched and s.mean_mm is not None
        ]
        slope = None
        if len(touched_steps) >= 2:
            xs = np.array([s.depth_mm for s in touched_steps])
            ys = np.array([s.mean_mm for s in touched_steps], dtype=float)
            slope = float(np.polyfit(xs, ys, 1)[0])
        out: dict[str, object] = {
            "series": series,
            "touch_depth_mm": touched,
            "touch_vs_calc_mm": None if touched is None else touched - START_ABOVE_MM,
            "bottom_depth_mm": bottom,
            "max_mm": max((abs(s.mean_mm) for s in down if s.mean_mm is not None), default=None),
            "slope_mm_per_mm": slope,
            "return_mm": st.mean_mm,
            "stop": stop_why or "휨이 목표에 이름",
            "zero_ruler_ratio": zero.ruler_ratio,
            "steps_std_mm": float(np.median([s.std_mm for s in down if s.std_mm is not None]))
            if any(s.std_mm is not None for s in down)
            else None,
        }
        if held:
            vals = [h["mean_mm"] for h in held if h["mean_mm"] is not None]
            out["hold"] = {
                "first_mm": vals[0] if vals else None,
                "last_mm": vals[-1] if vals else None,
                "s": HOLD_S,
            }
        self.note(f"누르기 {series}: {json.dumps(out, ensure_ascii=False, default=str)}")
        return out

    # ---- 차례 ----

    def run(self) -> None:
        from horilab_robot import Blocked, Done, Grip, Refused, TakeControl, Wake

        self.ask(TakeControl())
        try:
            r = self.ask(Wake())
            assert isinstance(r, Done)
        except Refused:
            pass
        self.yaw, q0 = self.find_joints(0.0)
        self.q0 = q0
        for other in OTHER_J6:
            try:
                yaw_o, q_o = self.find_joints(other, up_mm=OTHER_UP_MM)
            except RuntimeError as error:
                self.note(f"반대쪽 자세 없음: {error}")
                continue
            self.q_other = q_o
            self.summary["yaw_other_deg"] = yaw_o
            break
        self.summary["yaw_deg"] = self.yaw
        self.ask(Grip(action="move", width_mm=INSERT_MM))
        self.go_joints(q0)
        self.take_tool()
        try:
            self.go_joints(q0)
            self.wait(SETTLE_S)
            self.pick_exposure(fr.load_priors(q0[5]))
            reader0, zero0 = self.still(q0[5], "still-j6-0")
            if self.q_other is not None and not self.stopping():
                try:
                    self.go_joints(self.q_other)
                    self.wait(SETTLE_S)
                    self.still(self.q_other[5], f"still-j6-{self.q_other[5]:.0f}")
                except Blocked as error:
                    self.note(f"반대쪽 자세로 못 감: {error}")
                self.go_joints(q0)
            series = []
            if zero0 is None:
                self.note("J6 0°에서 표식이 읽히지 않아 누르지 않는다")
            else:
                for s in range(1, SERIES + 1):
                    if self.stopping():
                        break
                    series.append(self.press(s, fr.Reader(reader0.priors), hold=s == SERIES))
            self.summary["series"] = series
        finally:
            if self.holding:
                try:
                    self.give_back()
                except Exception as error:
                    self.note(f"돌려주기 못함: {type(error).__name__} {error}")
                    raise

    def close(self) -> None:
        self.summary["notes"] = self.notes
        (self.out / "summary.json").write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        self.steps_file.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--at", type=float, nargs=2, default=list(AT_MM), help="시험 자리 (셀 x y) [mm]"
    )
    ap.add_argument(
        "--fake-frames", action="store_true", help="가짜 장 (시뮬레이션 로봇과 미리 돌려 보기)"
    )
    args = ap.parse_args()

    from horibot_bus.camera import Camera
    from horibot_bus.robot import Robot

    from horilab_msgs import Wait, Waited
    from horilab_robot import Rest
    from horilab_robot.bus import BusRobot
    from horilab_runtime import Module
    from jenga_game.module import SCENE_MARGIN_MM

    with Module.from_env() as m:
        run_dir = m.run_dir
        if run_dir is None:
            m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
            return 2
        out = run_dir / "flex"
        out.mkdir(parents=True, exist_ok=True)
        # 그때 돈 코드: 갈래 폴더의 커밋하지 않은 파일로 돌 수 있어 판 폴더에 복사해 둔다
        code = out / "code"
        code.mkdir(exist_ok=True)
        for name in ("flex_check.py", "flex_read.py", "marks_px.json"):
            shutil.copy2(Path(__file__).with_name(name), code / name)
        with Robot(m.session, sender=m.name, robot="horibot") as robot:
            bot = BusRobot(robot, app=m.app, margin_mm=SCENE_MARGIN_MM)

            def answer(q: object) -> object:
                if isinstance(q, Wait):
                    time.sleep(q.seconds)
                    return Waited()
                return bot.answer(q)  # type: ignore[arg-type]

            test: FlexTest
            if args.fake_frames:
                frames: Frames = FakeFrames(lambda: test.tcp_z, lambda: test.j6)
            else:
                frames = BusFrames(Camera(m.session, "wrist", sender=m.name))
            test = FlexTest(
                answer,
                frames,
                out,
                (args.at[0], args.at[1]),
                m.stopping.is_set,
                sim=args.fake_frames,
            )
            m.ready("휘는 손끝 책상 시험")
            try:
                test.run()
                test.ask(Rest())
                m.stop_reason = "끝"
            except Exception as error:
                test.note(f"멈춤: {type(error).__name__} {error}")
                raise
            finally:
                test.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
