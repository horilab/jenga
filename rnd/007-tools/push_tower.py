"""탑에서 도구 시험 (갈래 007, 2026-12-22): 휘는 손끝으로 탑의 블록을 밀어 내고, 맨 손가락으로 빼서 탑 위에 놓는다.

사용자 2026-12-17: "아니 근데 도구 테스트인데 탑이 없는게 말이 되나?" 책상을 누르는 시험(`flex_check.py`)은 없애고 목표 시험
1(새로 쌓은 13층 탑, 다섯 번 안에 둘 넘게 위에 놓기)을 도구로 민다 (spec.md 통과 기준 2·3을 한 판에서 잰다).

1. 대기 자세로 일어나 (12-17에는 갈 곳 없이 일어나 카메라가 탑에 닿았다) 탑을 둘러본다. 탑이 장면에 들어간 뒤에만 다른 곳으로
   간다.
2. 건네받기: 탑 반대쪽(AT_MM)에서 손가락을 닫고 잠금을 건다. 사람이 도구 머리 홈을 손가락 끝에 끝까지 끼우고 잠금을 푼다 →
   홈 안에서 벌려 잡는다. 거기서 노출을 고르고 표식을 찾는다.
3. 규칙이 허락하고, 도구로 밀 자세(tool_poses.json)와 물어 빼는 길이 있는 블록을 가운데·위층부터 --tries개까지 민다.
   - 믿는 끝면 STAND_MM 앞에 서서 휨의 영점과 탑의 앞 장을 잡고, 1 mm씩 나아가며 걸음마다 휨(표식)과 층마다 간 양(깊이)을
     읽는다. 판단은 `tower_feel.Judge`다: 다 밀면 물러나고, 빡빡하거나 위층이 같이 가면 물러나 다음 블록으로 간다.
   - 밀고 난 뒤 본 만큼 탑의 믿는 자리와 장면을 고친다.
4. 돌려주기: 사람이 도구를 받으면 탑을 다시 둘러보고(그 사이 탑이 움직였을 수 있다), 맨 손가락으로 물어 빼서 위에 놓는다.
5. --blocks번 되풀이하고, 끝나면 탑을 둘러봐 위에 놓인 블록을 센 뒤 쉬는 자세로 가 토크를 끈다.

기록: 판 폴더의 tool/ (걸음 steps.jsonl, 표식 그림, 요약 summary.json, 그때 돈 코드). 물은 장은 카메라 모듈이 남긴다.

    uv run horilab-launch build/wt/007-tools/rnd/007-tools/push-tower.toml       # 실물 (사용자 곁, 시작 말 뒤)
    uv run horilab-launch build/wt/007-tools/rnd/007-tools/push-tower-sim.toml   # 시뮬레이션 로봇 + 가짜 탑과 장
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).parent))

import flex_read as fr  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_feel as tf  # pyright: ignore[reportMissingImports]
from tool_sight import (  # pyright: ignore[reportMissingImports]
    FakeSight,
    RealSight,
    Shots,
    Sight,
    ToolWorld,
)

from horilab_msgs import Ask, Pose, StepRecord, Steps, ask
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    Lock,
    Margin,
    Moved,
    Named,
    PathTo,
    Refused,
    Rest,
    SceneSet,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    Wake,
)
from horilab_robot.bus import BusRobot, to_bus_pose
from horilab_runtime import Executor, Interrupted, Module, keys, repo_commit
from horilab_vision.depth import median_depth
from jenga_game.game import RobotMove, _Game
from jenga_game.module import (
    GAME_FILE,
    MOVES_FILE,
    PERCEPTION,
    RECORDER,
    SCENE_MARGIN_MM,
    WAIT_S,
    load_rule_sets,
)
from jenga_msgs import Block, GameInfo, GameStart, PoseTable, StartGame
from jenga_skills import WAIT, LookFailed, Reach, go_wait
from jenga_skills.names import TOWER, slot_name
from jenga_skills.scene import game_scene
from jenga_tower import JengaParams, load_params, push_frame
from jenga_tower.rules import Turn

F = NDArray[np.float64]
HERE = Path(__file__).parent

# ---- 도구 (horibot parts/jenga_tools.py, jenga params [grip]) ----
TCP_BELOW_TOP_MM = 4.5
TOOL_LEN_MM = 119.0
TIP_BELOW_TCP_MM = TOOL_LEN_MM - TCP_BELOW_TOP_MM
"""도구 끝점에서 도구 끝까지 (도구 축으로)"""
TOOL_BOX_MM = (73.0, 25.0, TOOL_LEN_MM)
TOOL_G = 33.0
FOOT_MM = 45.0
"""도구 끝에서 넓은 몸(세로 73 × 두께 8 mm)의 앞까지: 이보다 깊이 밀면 몸이 탑 면에 닿는다"""
BODY_HALF_MM = (38.0, 6.0)
"""몸이 옆 블록에 닿는지 볼 때의 반 크기 (도구 x, 도구 y), 2 mm씩 넉넉히"""
FOOT_GAP_MM = 1.0
INSERT_MM, EXPAND_MM = 0.0, 14.0
TOOL = "flex_tool"

# ---- 건네받는 곳 ----
AT_MM = (170.0, -165.0)
"""탑 자리(176, 171)의 반대쪽: 처음 쌓기의 집는 자리 가운데"""
HAND_TIP_MM = 92.0
"""건네받을 때 도구 끝과 책상 사이: 밑에서 끼울 틈"""
HAND_YAW_DEG = 115.0
HAND_NEAR_DEG = [-64.8, 38.4, 80.0, 152.3, 89.3, 0.0]
"""그 자리에서 도구가 아래를 보고 J6가 0°인 팔 꼴 (12-15 리허설)"""

# ---- 밀기 ----
STAND_FAR_MM = 30.0
STAND_MM = 10.0
"""믿는 끝면에서 이만큼 앞에 서서 영점과 앞 장을 잡는다"""
STEP_MM = 1.0
SLIDE_STEP_MM = 2.0
SLIDING_MM = 6.0
"""블록이 이만큼 미끄러져 나갔고 위층이 가만하면 걸음을 SLIDE_STEP_MM로 넓힌다"""
STEP_SPEED_MM_S = 3.0
GUARD_PERCENT = 15.0
"""걸음의 지킴이 (안전 그물): 12-09·12-13 밀기와 같다. 젠가 닿음은 못 느낀다"""
MIN_GOAL_MM = 34.0
"""도구 몸이 탑이나 옆 블록에 닿아 다 못 밀 때, 이만큼은 나와야 물 수 있다고 본다 (무는 가운데 14 mm + 손가락과 탑 면 사이)"""
STROKE_STEP_MM = 10.0
STROKE_TURN_DEG = 25.0
"""서기 전에 끝까지 밀 수 있는지 본다: 이 걸음마다 풀이가 있고, 어느 관절도 이보다 많이 돌지 않아야 한다"""
SPARE_MM = 4.0
"""도구 끝이 블록이 가야 하는 깊이보다 더 가는 양 (휨 3 mm와 끝면 자리의 틀림)"""
GRIP_FROM_END_MM = (9.0, 14.0)
"""나온 끝을 무는 자리 (블록 끝에서 손가락 가운데까지), 차례대로 해 본다. 설계는 14 mm이고, 그때 그리퍼는 탑 면에 5 ~ 7
mm로 다가가 층이 3.8 mm만 끌려와도 막혔다 (12-22 리허설). 9 mm면 5 mm 더 떨어지고, 손가락 끝(반폭 4 mm)은 블록 안이다"""
SHAPE_DEG = 30.0
J6_OK_DEG = 12.0
"""표식 자리 셈(marks_px.json)은 J6 0, ±5, ±10, ±20°에 있다"""
SETTLE_S = 0.3
STILL_DEG = 0.10
STILL_LIMIT_S = 3.0
"""선 자리에서는 관절마다 SETTLE_S 동안 STILL_DEG 안에 머물 때까지 기다린다 (horibot 0053의 3과 같은 창). 12-13 실물 기록에서
"도착" 때 손끝은 명령보다 0.7 ~ 2.9 mm 뒤에 있었고, 1 ~ 2초에 걸쳐 다가갔다"""
OFF_FACE_MM = (8.0, 5.0)
"""도구 끝(8 × 8 mm)이 끝면(25 × 18 mm) 가운데에서 벗어나도 되는 양 (옆, 위아래): 넘으면 이웃 블록을 같이 민다"""
ZERO_FRAMES = 10
STEP_FRAMES = 2
STEP_FRAMES_NOISY = 6
NOISY_MM = 0.3
"""선 자리에서 블록 면마다의 깊이가 이보다 흔들리거나 면이 안 읽히면 걸음마다 장을 더 찍는다 (판단은 1 mm 걸음의 차로 한다)"""
NEAR_PX = 14.0
"""탑 앞에서 표식을 다시 맞추는 넓이 (± 화소): 탑의 줄무늬(층 53, 블록 사이 74화소쯤)보다 훨씬 좁게"""
EXPOSURES_US = (5000.0, 10000.0, 20000.0, 45848.0, 80000.0)
LOOK_EXPOSURE_US = 45848.0
"""둘러보기의 노출 (인식 모델이 본 사진과 같은 값, 게인 16): 도구 일이 끝나면 되돌린다"""
MOVED_MM = 1.0
"""믿는 자리를 고칠 만큼 간 것 (깊이의 틀림보다 크게)"""


def down_pose(x: float, y: float, z: float, yaw_deg: float) -> F:
    """도구 끝점 자세 [m]: 도구 축이 아래, 도구 x가 셀 xy 평면에서 yaw_deg."""
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, 0], T[:3, 2] = (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, -1.0)
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    T[:3, 3] = np.array([x, y, z]) * 1e-3
    return T


def tool_pose(frame: F, at_mm: float, up: int, block_len_m: float) -> F:
    """밀기 틀(frame: x가 미는 쪽, 원점이 블록 가운데)에서 도구 끝이 끝면 가운데로 at_mm 들어간 도구 끝점 자세. 도구 x(넓은
    몸)가 세로다: up이 +1이면 위, -1이면 아래."""
    d = frame[:3, 0]
    T = np.eye(4)
    T[:3, 2] = d
    T[:3, 0] = (0.0, 0.0, float(up))
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    face = frame[:3, 3] - d * block_len_m / 2
    T[:3, 3] = face + d * (at_mm - TIP_BELOW_TCP_MM) * 1e-3
    return T


def grip_at(params: JengaParams, from_end_mm: float) -> JengaParams:
    """나온 끝을 블록 끝에서 from_end_mm 자리에서 무는 값 묶음."""
    return replace(params, extract=replace(params.extract, grip_from_end=from_end_mm * 1e-3))


def foot_room_mm(frame: F, others: list[F], half_m: F) -> float:
    """도구 몸의 앞이 옆 블록(others)에 닿기까지 도구 끝이 믿는 끝면에서 들어갈 수 있는 깊이 [mm]."""
    d = frame[:3, 0]
    side = np.cross((0.0, 0.0, 1.0), d)
    face = frame[:3, 3] - d * half_m[0]
    room = math.inf
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    for T in others:
        p = (T[:3, 3] + (signs * half_m) @ T[:3, :3].T - face) * 1e3
        up, across = p[:, 2], p @ side
        if up.min() > BODY_HALF_MM[0] or up.max() < -BODY_HALF_MM[0]:
            continue
        if across.min() > BODY_HALF_MM[1] or across.max() < -BODY_HALF_MM[1]:
            continue
        room = min(room, float((p @ d).min()) + FOOT_MM - FOOT_GAP_MM)
    return room


@dataclass
class Attempt:
    """블록 하나 밀기의 결과."""

    layer: int
    index: int
    sign: int
    verdict: str
    """`tower_feel.Verdict`나 no_pose, no_room, off_face, blocked, guard, stopping"""
    why: str = ""
    off_mm: tuple[float, float] | None = None
    """선 자리에서 도구 끝이 끝면 가운데에서 벗어난 양 (옆, 위): 잰 관절로 셈한 것"""
    goal_mm: float | None = None
    room_mm: float | None = None
    """도구 몸이 탑이나 옆 블록에 닿기까지 도구 끝이 들어갈 수 있는 깊이 (믿는 끝면에서): 명령이 이것을 넘지 않는다"""
    touch_mm: float | None = None
    """닿은 때 끝면의 자리 (믿는 끝면에서): 믿는 자리의 틀림"""
    block_mm: float = 0.0
    """블록 끝면이 믿는 자리에서 간 양"""
    depth_mm: float | None = None
    """그친 때 깊이로 잰, 그 블록이 아래층에 견주어 간 양 (block_mm과 견준다)"""
    max_flex_mm: float | None = None
    above_mm: float | None = None
    """그친 때 위층이 간 양"""
    beside_mm: float | None = None
    base_mm: float | None = None
    steps: int = 0
    zero_std_mm: float | None = None
    """선 채로 읽은 휨의 흔들림 (표준편차)"""
    faces: int = 0
    """앞 장에서 깊이로 읽힌 블록 면 수"""
    face_noise_mm: float | None = None
    """앞 장의 앞 반과 뒤 반이 면마다 다른 양 (가운데 값)"""
    seconds: float = 0.0


class ToolArm:
    """도구를 쥔 팔: 건네받기, 읽기, 밀기, 돌려주기. 로봇 물음은 버스 어댑터에 바로 보낸다 (가짜 세상은 도구를 모른다)."""

    def __init__(
        self,
        bot: BusRobot,
        robot: Any,
        sight: Sight,
        params: JengaParams,
        table: dict[str, list[dict[str, Any]]],
        out: Path,
        stopping: Callable[[], bool],
        world: ToolWorld | None = None,
    ) -> None:
        self.bot = bot
        self.robot = robot
        self.sight = sight
        self.p = params
        self.table = table
        self.out = out
        self.stopping = stopping
        self.world = world
        """시뮬레이션의 가짜 탑 (실물이면 없다)"""
        b = params.block
        self.half = np.array([b.length, b.width, b.thickness]) / 2
        self.holding = False
        self.gripped = False
        self.found: fr.Reader | None = None
        """건네받은 자리(책상 위)에서 표식을 찾은 읽개"""
        self.reader: fr.Reader | None = None
        """지금 쓰는 읽개 (표식을 못 찾았으면 없다: 깊이로만 본다)"""
        self.tuned = False
        """이번에 쥔 뒤 탑 앞에서 노출을 골랐다"""
        self.notes: list[str] = []
        self.attempts: list[Attempt] = []
        self.summary: dict[str, Any] = {}
        self.t0 = time.monotonic()
        self.steps_file = (out / "steps.jsonl").open("a", encoding="utf-8")

    def note(self, text: str) -> None:
        line = f"[{time.monotonic() - self.t0:6.1f} s] {text}"
        self.notes.append(line)
        print(line, flush=True)

    def ask(self, q: Ask) -> Any:
        r = self.bot.answer(q)
        tcp = getattr(r, "tcp", None)
        if self.world is not None and self.holding and tcp is not None:
            tip = tcp.to_matrix()
            tip[:3, 3] += tip[:3, 2] * TIP_BELOW_TCP_MM * 1e-3
            self.world.move(tip)
        return r

    # ---- 건네받기와 돌려주기 ----

    def hand_joints(self) -> list[float]:
        """건네받는 자리에서 도구가 아래를 보고 J6가 0°에 가장 가까운 관절 각."""
        z = TIP_BELOW_TCP_MM + HAND_TIP_MM
        best: tuple[float, list[float]] | None = None
        for turn in (0, 5, -5, 10, -10, 20, -20, 30, -30, 45, -45):
            pose = Pose.from_matrix(down_pose(*AT_MM, z, HAND_YAW_DEG + turn))
            for q in self.robot.ik(to_bus_pose(pose), near_deg=HAND_NEAR_DEG, every=True):
                near = max(abs(a - b) for a, b in zip(q[:5], HAND_NEAR_DEG[:5], strict=True))
                if near <= 60.0 and (best is None or abs(q[5]) < best[0]):
                    best = (abs(q[5]), list(q))
        if best is None or best[0] > J6_OK_DEG:
            raise RuntimeError(f"건네받는 자세가 없다: {best}")
        return best[1]

    def take(self) -> None:
        q = self.hand_joints()
        self.ask(Grip(action="move", width_mm=INSERT_MM))
        self.ask(PathTo(to=Joints(q_deg=q)))
        for attempt in range(3):
            self.ask(Grip(action="move", width_mm=INSERT_MM))
            again = "" if attempt == 0 else " (다시)"
            self.note(f"도구를 기다린다{again}")
            self.ask(
                Lock(
                    reason=f"도구 머리 홈을 손가락 끝에 끝까지 끼우고, 잡은 채로 잠금을 풀어 주세요{again}"
                )
            )
            self.ask(WaitUnlock())
            g = self.ask(Grip(action="expand", width_mm=EXPAND_MM))
            assert isinstance(g, Gripped)
            # 폭은 적기만 한다: 셈한 폭(10 mm)은 재지 않은 값이라 쥔 것을 놓는 까닭으로 쓰지 않는다 (12-13)
            self.note(f"벌려 잡기: 쥠 {g.holding}, 폭 {g.width_mm:.1f} mm (셈 10)")
            self.gripped = g.holding
            if self.world is not None or g.holding:
                break
        else:
            raise RuntimeError("도구를 세 번 다 잡지 못했다")
        self.holding = True
        T = self.robot_tcp()
        T[:3, 3] += T[:3, 2] * ((TIP_BELOW_TCP_MM - TCP_BELOW_TOP_MM) / 2) * 1e-3
        box = Box(pose=Pose.from_matrix(T), size_mm=list(TOOL_BOX_MM))
        self.ask(Attach(name=TOOL, box=box, mass_g=TOOL_G))
        self.found = self.reader = None
        self.tuned = False
        self.tune(q[5])
        self.found = self.reader

    def robot_tcp(self) -> F:
        c = self.robot.state.controller
        return Pose(xyz_mm=list(c.tcp.xyz_mm), quat_xyzw=list(c.tcp.quat_xyzw)).to_matrix()

    def tip_at(self, frame: F) -> tuple[float, float, float]:
        """잰 관절로 셈한 도구 끝이 믿는 끝면 가운데에서 벗어난 양 [mm]: (민 쪽, 옆, 위). 도구가 휘지 않았을 때의 끝이다."""
        T = self.robot_tcp()
        tip = T[:3, 3] + T[:3, 2] * TIP_BELOW_TCP_MM * 1e-3
        face = frame[:3, 3] - frame[:3, 0] * self.half[0]
        ahead, side, up = (frame[:3, :3].T @ (tip - face)) * 1e3
        return float(ahead), float(side), float(up)

    def settle(
        self, window_s: float = SETTLE_S, limit_s: float = STILL_LIMIT_S, poll_s: float = 0.02
    ) -> bool:
        """팔이 정말 설 때까지 기다린다: 관절마다 window_s 동안 STILL_DEG 안. limit_s 안에 서지 않으면 거짓이다."""
        start = time.monotonic()
        seen: list[tuple[float, list[float]]] = []
        while (now := time.monotonic()) - start < limit_s:
            seen.append((now, list(self.robot.state.controller.q_deg)))
            while len(seen) > 1 and now - seen[1][0] >= window_s:
                seen.pop(0)
            joints = np.array([q for _, q in seen])
            if now - seen[0][0] >= window_s and float(np.ptp(joints, axis=0).max()) <= STILL_DEG:
                return True
            time.sleep(poll_s)
        return False

    def give_back(self) -> None:
        self.ask(PathTo(to=Joints(q_deg=self.hand_joints())))
        self.note("도구를 돌려준다")
        self.ask(Lock(reason="도구를 잡고 잠금을 풀어 주세요: 손가락을 모아 놓습니다"))
        self.ask(WaitUnlock())
        self.ask(Grip(action="release" if self.gripped else "move", width_mm=INSERT_MM))
        self.ask(Detach(name=TOOL, group="flex"))
        self.ask(SceneSet(group="flex"))
        self.holding = self.gripped = False
        self.ask(Lock(reason="도구를 빼셨으면 잠금을 풀어 주세요: 탑을 다시 봅니다"))
        self.ask(WaitUnlock())
        self.sight.exposure(LOOK_EXPOSURE_US)

    # ---- 표식 ----

    def tune(self, j6: float, tower: tuple[dict[tuple[int, int], F], F] | None = None) -> None:
        """고정 노출마다 두 장을 찍어 쓸 노출과 읽개를 고른다. 책상 위(tower 없음)에서는 표식을 넓게 찾고, 여섯 줄 가운데
        가장 흐린 줄이 가장 어둡게 갈리는 노출(같으면 짧은 것)을 쓴다. 탑 앞(tower = 블록들과 미는 쪽)에서는 책상 위에서
        찾은 자리 둘레만 보고, 표식이 읽히는 노출 가운데 탑의 깊이가 가장 많이 읽히는 것을 쓴다. 표식이 어느 노출에서도 안
        읽히면 읽개를 비운다: 깊이로만 본다."""
        rows: list[dict[str, Any]] = []
        best: tuple[float, float, fr.Reader | None] | None = None
        """(점수, 노출, 읽개)"""
        for us in EXPOSURES_US:
            self.sight.exposure(us)
            shots = self.sight.shots(2, f"tool/marks-{len(self.attempts):02d}-{us:.0f}")
            points = 0
            if tower is not None:
                blocks, d = tower
                seen = tf.face_offsets(
                    median_depth(shots.depths), shots.K, shots.T_cam, blocks, self.half, d
                )
                points = sum(f.points for f in seen.values())
            reader: fr.Reader | None = None
            worst, why = 0.0, "표식 없음"
            if tower is None or self.found is not None:
                reader = (
                    fr.Reader(fr.load_priors(j6))
                    if self.found is None
                    else self.found.near(NEAR_PX, j6)
                )
                r = reader.read(shots.images[-1])
                worst = min(min(s.contrast.values()) for s in r.sets.values())
                why = r.why
                name = f"marks-{len(self.attempts):02d}-{us:.0f}.png"
                picture = fr.draw(shots.images[-1], reader, r, f"{us:.0f} us, depth {points}")
                cv2.imwrite(str(self.out / name), picture)
                if not r.ok:
                    reader = None
            rows.append({"us": us, "ok": reader is not None, "worst": round(worst, 1)})
            rows[-1] |= {"points": points, "why": why}
            score = float(points) if tower is not None else worst
            if tower is None and reader is None:
                continue
            # 표식이 읽히는 노출이 먼저이고, 그 안에서 점수가 3 % 넘게 나을 때만 더 긴 노출로 바꾼다
            if (
                best is None
                or (reader is not None and best[2] is None)
                or ((reader is None) == (best[2] is None) and score > best[0] * 1.03)
            ):
                best = (score, us, reader)
        self.summary.setdefault("exposures", []).append(rows)
        us, self.reader = (best[1], best[2]) if best is not None else (LOOK_EXPOSURE_US, None)
        self.sight.exposure(us)
        row = next((r for r in rows if r["us"] == us), {})
        self.note(
            f"노출 {us:.0f} µs: 표식 {'읽힘' if self.reader is not None else '안 읽힘 (깊이로만 본다)'},"
            f" 어두움 {row.get('worst')}, 탑 깊이 점 {row.get('points')},"
            f" 옮김 {self.reader.registered if self.reader is not None else None}"
        )

    # ---- 밀기 ----

    def stands(
        self, frame: F, layer: int, index: int, sign: int, to_mm: float
    ) -> list[tuple[list[float], int]]:
        """믿는 끝면 STAND_FAR_MM 앞에 서는 (관절 각, 도구 x가 위인지): 표(설계 탑 자리에서 셈한 J6 0° 자세, 짐이 가벼운
        차례)의 팔 꼴에 가장 가까운 풀이 가운데, 끝면에서 to_mm 들어갈 때까지 곧게 밀 수 있는 것."""
        name = f"{layer:02d}/{index:+d}/{'+' if sign > 0 else '-'}".replace("+0", "0")
        out: list[tuple[list[float], int]] = []
        for row in self.table.get(name, []):
            near = list(row["q_deg"])
            fk = self.robot.fk(near)
            x = Pose(xyz_mm=list(fk.xyz_mm), quat_xyzw=list(fk.quat_xyzw)).to_matrix()[:3, 0]
            up = 1 if x[2] > 0 else -1
            pose = Pose.from_matrix(tool_pose(frame, -STAND_FAR_MM, up, self.p.block.length))
            for q in self.robot.ik(to_bus_pose(pose), near_deg=near, every=True):
                turned = max(abs(a - b) for a, b in zip(q, near, strict=True))
                if turned > SHAPE_DEG or abs(q[5]) > J6_OK_DEG:
                    continue
                if self.stroke(list(q), frame, up, to_mm):
                    out.append((list(q), up))
                    break
        return out

    def stroke(self, q: list[float], frame: F, up: int, to_mm: float) -> bool:
        """선 자세에서 끝면 안 to_mm까지 곧게 밀어 가는 동안 관절 한계 안의 풀이가 끊기지 않고 이어진다."""
        last, at = q, -STAND_FAR_MM
        while at < to_mm:
            at = min(at + STROKE_STEP_MM, to_mm)
            pose = Pose.from_matrix(tool_pose(frame, at, up, self.p.block.length))
            found = self.robot.ik(to_bus_pose(pose), near_deg=last)
            if not found:
                return False
            if max(abs(a - b) for a, b in zip(found[0], last, strict=True)) > STROKE_TURN_DEG:
                return False
            last = list(found[0])
        return True

    def reach_of(self, layer: int, index: int, sign: int) -> bool:
        name = f"{layer:02d}/{index:+d}/{'+' if sign > 0 else '-'}".replace("+0", "0")
        return bool(self.table.get(name))

    def flex_of(self, shots: Shots, zero: fr.Zero | None, tag: str) -> tuple[float | None, str]:
        """장들의 휨 가운데 값 [mm]과 못 읽은 까닭."""
        if self.reader is None or zero is None:
            return None, "표식 없음"
        readings = [self.reader.read(im) for im in shots.images]
        cv2.imwrite(
            str(self.out / f"{tag}.png"), fr.draw(shots.images[-1], self.reader, readings[-1], tag)
        )
        means = [m for r in readings if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
        why = "; ".join(sorted({r.why for r in readings if r.why}))
        return (float(np.median(means)) if means else None), why

    def push(self, g: _Game, layer: int, index: int, sign: int) -> Attempt:
        """블록 하나를 민다. 끝나면 끝면에서 STAND_FAR_MM 앞으로 물러나 있고, 본 만큼 믿는 탑과 장면을 고쳤다."""
        t0 = time.monotonic()
        a = Attempt(layer, index, sign, "no_pose")
        self.attempts.append(a)
        key = (layer, index)
        T = g.believed(key)
        assert T is not None
        frame = push_frame(g.geom, layer, sign, T)
        d = frame[:3, 0]
        ahead = float((T[:3, 3] - g.geom.slot_center(layer, index)) @ d) * 1e3
        goal = self.p.push.depth * 1e3 - ahead
        blocks = {b.slot.key(): b.pose.to_matrix() for b in g.state.slots if b.slot is not None}
        others = [B for k, B in blocks.items() if k != key]
        others += [b.pose.to_matrix() for b in g.state.top]
        room = foot_room_mm(frame, others, self.half)
        a.room_mm = round(room, 1)
        a.goal_mm = goal = min(goal, room)
        where = f"{layer}층 {index:+d}"
        if goal < MIN_GOAL_MM - ahead:
            a.verdict, a.why = "no_room", f"옆 블록이 나와 있어 {room:.0f} mm까지만 들어간다"
            self.note(f"{where}: {a.why}")
            return a
        stood = False
        up, j6 = 1, 0.0
        for q, up in self.stands(frame, layer, index, sign, min(goal + SPARE_MM, room)):
            try:
                self.ask(PathTo(to=Joints(q_deg=q)))
                self.line(frame, -STAND_MM, up)
                stood, j6 = True, q[5]
                break
            except Blocked as error:
                a.verdict, a.why = "blocked", str(error)
                self.note(f"{where}: 서는 길이 막힘: {error}")
        if not stood:
            a.why = a.why or "표에 이 탑 자리에서 끝까지 밀 수 있는 자세가 없다"
            self.note(f"{where}: 서지 못했다 ({a.why})")
            return a
        try:
            moved = self.advance(g, a, frame, up, j6, blocks)
        finally:
            self.line(frame, -STAND_FAR_MM, up, speed=20.0)
        self.believe(g, key, sign, d, a, moved)
        a.seconds = round(time.monotonic() - t0, 1)
        row = {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(a).items()}
        self.note(f"{where}: {json.dumps(row, ensure_ascii=False)}")
        return a

    def line(self, frame: F, at_mm: float, up: int, speed: float = 20.0) -> None:
        r = self.ask(
            Line(
                to=Pose.from_matrix(tool_pose(frame, at_mm, up, self.p.block.length)),
                speed_mm_s=speed,
                allowed=[Contact(part="held", other=TOWER)],
                margins=[Margin(other=TOWER, mm=self.p.push.tower_margin * 1e3)],
            )
        )
        assert isinstance(r, Moved)

    def advance(
        self,
        game: _Game,
        a: Attempt,
        frame: F,
        up: int,
        j6: float,
        blocks: dict[tuple[int, int], F],
    ) -> tf.Advances | None:
        """선 자리에서 영점과 앞 장을 잡고 판단이 그칠 때까지 1 mm씩 민다. 마지막 걸음의 층마다 간 양을 낸다."""
        tag = f"{len(self.attempts):02d}-{a.layer:02d}{a.index:+d}"
        d = frame[:3, 0]
        still = self.settle()
        _, side, height = self.tip_at(frame)
        a.off_mm = (round(side, 2), round(height, 2))
        if abs(side) > OFF_FACE_MM[0] or abs(height) > OFF_FACE_MM[1]:
            a.verdict, a.why = "off_face", f"도구 끝이 끝면에서 옆 {side:.1f}, 위 {height:.1f} mm"
            return None
        rest, zero = self.zero(a, tag, j6, (blocks, d))
        faces = tf.face_offsets(median_depth(rest.depths), rest.K, rest.T_cam, blocks, self.half, d)
        a.faces = len(faces)
        halves = [
            tf.face_offsets(median_depth(part), rest.K, rest.T_cam, blocks, self.half, d)
            for part in (rest.depths[: len(rest.depths) // 2], rest.depths[len(rest.depths) // 2 :])
        ]
        both = [abs(halves[0][k].mm - halves[1][k].mm) for k in halves[0] if k in halves[1]]
        a.face_noise_mm = round(float(np.median(both)), 3) if both else None
        self.note(
            f"{a.layer}층 {a.index:+d} 앞에 섰다: 휨 흔들림 {a.zero_std_mm}, 깊이로 읽힌 면 {a.faces}개"
            f" (흔들림 {a.face_noise_mm} mm), 도구 끝 옆 {side:+.1f} 위 {height:+.1f} mm"
            f"{'' if still else ' (팔이 다 서지 않았다)'}"
        )
        assert a.goal_mm is not None and a.room_mm is not None
        clear = a.face_noise_mm is not None and a.face_noise_mm <= NOISY_MM
        count = STEP_FRAMES if clear else STEP_FRAMES_NOISY
        judge = tf.Judge(tf.PushLimits(goal_mm=a.goal_mm))
        touched = False
        adv: tf.Advances | None = None
        at = -STAND_MM
        false_trips = 0
        verdict: str = "go"
        while verdict == "go":
            if self.stopping():
                verdict = "stopping"
                break
            step = SLIDE_STEP_MM if judge.sliding(SLIDING_MM) else STEP_MM
            if at + step > a.room_mm:
                # 도구 몸이 탑이나 옆 블록에 닿는다: 여기까지 나온 것으로 물 수 있는지 본다
                where = judge.block_at(judge.steps[-1]) if judge.steps else None
                full = self.p.push.depth * 1e3
                enough = where is not None and where >= a.goal_mm - (full - MIN_GOAL_MM)
                verdict = "out" if enough else "no_room"
                a.why = f"도구 몸이 닿는 깊이 {a.room_mm} mm"
                break
            at += step
            a.steps += 1
            try:
                g = self.ask(
                    GuardedLine(
                        to=Pose.from_matrix(tool_pose(frame, at, up, self.p.block.length)),
                        speed_mm_s=STEP_SPEED_MM_S,
                        load_change_percent=GUARD_PERCENT,
                        allowed=[Contact(part="held", other=TOWER)],
                        margins=[Margin(other=TOWER, mm=self.p.push.tower_margin * 1e3)],
                    )
                )
            except Blocked as error:
                verdict, a.why = "blocked", str(error)
                break
            assert isinstance(g, Guarded)
            if self.world is None:
                time.sleep(SETTLE_S)
            shots = self.sight.shots(count, f"tool/{tag}/{a.steps:02d}")
            flex, why = self.flex_of(shots, zero, f"{tag}-{a.steps:02d}")
            now = tf.face_offsets(
                median_depth(shots.depths), shots.K, shots.T_cam, blocks, self.half, d
            )
            adv = tf.advances(faces, now, a.layer, a.index)
            # 도구가 들어간 깊이는 명령이 아니라 잰 관절에서 읽는다
            st = tf.step_of(self.tip_at(frame)[0], flex, a.layer, a.index, adv)
            verdict = judge.add(st)
            if judge.touch_mm is not None and not touched:
                touched = True
                self.touch(game, a)
            self.record(a, st, verdict, why, g, adv, at)
            if flex is not None:
                a.max_flex_mm = round(max(a.max_flex_mm or 0.0, flex), 3)
            if g.tripped and verdict == "go":
                false_trips += 1
                if false_trips > 3:
                    verdict, a.why = "guard", f"지킴이 (부하 변화 {g.load_change_percent})"
        a.verdict = verdict
        a.touch_mm = None if judge.touch_mm is None else round(judge.touch_mm, 2)
        if judge.steps:
            last = judge.steps[-1]
            where = judge.block_at(last)
            a.block_mm = round(max(where, 0.0), 2) if where is not None else 0.0
            a.above_mm, a.beside_mm, a.base_mm = last.above_mm, last.beside_mm, last.base_mm
            a.depth_mm = last.block_mm
        return adv

    def touch(self, game: _Game, a: Attempt) -> None:
        """규칙 엔진에 건드린 블록을 알린다 (끝면에 닿은 때, 0003의 2)."""
        key = (a.layer, a.index)
        if key not in game.turn.touched:
            game.engine.touch(game.turn, key, game.state)
            game.move.touched.append(key)

    def zero(
        self, a: Attempt, tag: str, j6: float, tower: tuple[dict[tuple[int, int], F], F]
    ) -> tuple[Shots, fr.Zero | None]:
        """선 자리의 앞 장들과 휨 영점. 쥔 뒤 처음 선 자리에서는 노출부터 고르고, 표식이 안 읽히면 한 번 다시 고른다."""
        for again in (False, True):
            if again or not self.tuned:
                self.tune(j6, tower)
                self.tuned = True
            elif self.found is not None:
                self.reader = self.found.near(NEAR_PX, j6)
            rest = self.sight.shots(ZERO_FRAMES, f"tool/{tag}/zero{'-again' if again else ''}")
            if self.reader is None:
                return rest, None
            readings = [self.reader.read(im) for im in rest.images]
            good = [r for r in readings if r.ok]
            cv2.imwrite(
                str(self.out / f"{tag}-zero.png"),
                fr.draw(rest.images[-1], self.reader, readings[-1], f"{tag} zero"),
            )
            if len(good) * 2 >= len(readings):
                zero = fr.zero_of(self.reader, good)
                means = [m for r in good if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
                a.zero_std_mm = round(float(np.std(means)), 4) if means else None
                return rest, zero
            if again:
                break
        self.reader = None
        return rest, None

    def record(
        self,
        a: Attempt,
        st: tf.PushStep,
        verdict: str,
        why: str,
        g: Guarded,
        adv: tf.Advances,
        sent_mm: float,
    ) -> None:
        row = {
            "layer": a.layer,
            "index": a.index,
            "sign": a.sign,
            "k": a.steps,
            "sent_mm": sent_mm,
            **{k: None if v is None else round(v, 3) for k, v in asdict(st).items()},
            "verdict": verdict,
            "why": why,
            "tripped": g.tripped,
            "load": g.load_change_percent,
            "faces": {f"{k}/{i:+d}": round(v, 2) for (k, i), v in sorted(adv.mm.items())},
            "t": round(time.monotonic() - self.t0, 2),
        }
        self.steps_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.steps_file.flush()

    def believe(
        self,
        g: _Game,
        key: tuple[int, int],
        sign: int,
        d: F,
        a: Attempt,
        adv: tf.Advances | None,
    ) -> None:
        """본 만큼 믿는 탑과 장면을 고친다: 민 블록은 끝면이 간 만큼, 미는 층과 위층, 바로 아래층은 깊이로 잰 만큼 (안 보인
        블록은 그 층의 가운데 값)."""
        slots: list[Block] = []
        for b in g.state.slots:
            assert b.slot is not None
            k = b.slot.key()
            mm = 0.0
            if k == key:
                mm = a.block_mm
            elif adv is not None and k[0] >= key[0] - 1:
                found = adv.mm.get(k, adv.layer(k[0]) if k[0] != key[0] else None)
                mm = found if found is not None and abs(found) >= MOVED_MM else 0.0
            if mm:
                T = b.pose.to_matrix()
                T[:3, 3] += d * mm * 1e-3
                along = float(g.geom.axis(k[0]) @ d)
                out = b.protrusion_mm if b.protrusion_mm is not None else 0.0
                b = b.model_copy(
                    update={"pose": Pose.from_matrix(T), "protrusion_mm": out + along * mm}
                )
            slots.append(b)
        g.state = g.state.model_copy(update={"slots": slots})
        self.ask(game_scene(g.state, g.p))

    def close(self) -> None:
        self.summary["notes"] = self.notes
        self.summary["attempts"] = [asdict(a) for a in self.attempts]
        (self.out / "summary.json").write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        self.steps_file.close()


class ToolGame(_Game):
    """차례를 사람에게 넘기지 않는다: 놓은 뒤 대기 자세로 간다 (탑은 다음 둘러보기가 본다)."""

    def end_turn(self) -> Steps[bool]:
        yield from go_wait()
        return True


@dataclass
class Result:
    tries: int = 0
    """밀어 본 블록 수 (목표 시험 1의 시도)"""
    pushed: list[str] = field(default_factory=list)
    extracted: list[str] = field(default_factory=list)
    placed: list[str] = field(default_factory=list)


class Play:
    """판 하나: 둘러보기 → 도구로 밀기 → 다시 보기 → 맨 손가락으로 빼고 놓기."""

    def __init__(self, g: ToolGame, tool: ToolArm, run: Callable[[Steps[Any]], Any]) -> None:
        self.g = g
        self.tool = tool
        self.run = run
        """게임의 단계 생성기를 끝까지 돌린다 (물음마다 moves.jsonl에 남는다)"""
        self.result = Result()
        self.stuck: set[tuple[int, int]] = set()
        """밀어 보았지만 다 나오지 않은 블록: 다음에는 다른 것을 먼저 민다"""

    def candidates(self) -> list[tuple[int, int, int]]:
        """규칙이 허락하고, 도구로 밀 자세와 물어 빼서 놓는 길이 있는 블록: 가운데 블록부터, 빼면 낮은 층(짓고 있는 층)에
        놓이는 것부터, 맨 위층부터 (위에 얹힌 무게가 가볍다)."""
        g = self.g
        reachable = {k for k in g.reach.removable() if g.ways(*k)}
        legal = g.engine.candidates(g.turn, g.state, reachable)
        out = []
        order = sorted(legal, key=lambda k: (k in self.stuck, k[1] != 0, self.lands(*k), -k[0]))
        for layer, index in order:
            signs = {s for s, _ in g.ways(layer, index)}
            sign = next(
                (s for s in (1, -1) if s in signs and self.tool.reach_of(layer, index, s)), 0
            )
            if sign:
                out.append((layer, index, sign))
        return out

    def lands(self, layer: int, index: int) -> int:
        """그 블록을 빼면 놓을 수 있는 가장 낮은 층 (놓을 곳이 없으면 아주 큰 수)."""
        g = self.g
        T = g.believed((layer, index))
        if T is None:
            return 99
        found = [
            next((spot.layer for spot, _ in g.place_options(held, eta)), 99)
            for sign, eta in g.ways(layer, index)
            for held in (g.expected_held(layer, index, sign, eta, T),)
        ]
        return min(found, default=99)

    def look(self) -> None:
        g = self.g

        def steps() -> Steps[None]:
            seen = yield from g.look_around()
            yield from g.accept(seen)

        self.run(steps())
        self.tool.note(
            f"탑: 자리 {np.round(np.array(g.p.tower.center) * 1e3, 1).tolist()} mm,"
            f" {math.degrees(g.p.tower.yaw):.2f}°, 자리 블록 {len(g.state.slots)}개, 위 {len(g.state.top)}개,"
            f" 떨어진 {len(g.state.off_tower)}개"
        )

    def play(self, tries: int, blocks: int) -> None:
        """blocks개를 위에 놓거나 블록을 tries번 밀어 볼 때까지. 못 빼거나 못 놓으면 다음 블록으로 간다."""
        g = self.g

        def start() -> Steps[None]:
            yield from ask(StartGame(rules=["normal@1"]), GameStart)
            yield from ask(WaitUnlock(), Unlocked)

        self.run(start())
        while self.result.tries < tries and len(self.result.placed) < blocks:
            self.look()
            self.new_turn()
            todo = self.candidates()
            self.tool.note(f"밀 수 있는 블록 {[(k, i) for k, i, _ in todo]}")
            if not todo:
                return
            self.tool.take()
            pushed = self.push_some(todo, tries)
            self.tool.give_back()
            if pushed is None:
                self.tool.note("다 민 블록이 없다")
                return
            self.result.pushed.append(slot_name(pushed.layer, pushed.index))
            self.look()
            g.pending = (pushed.layer, pushed.index, pushed.sign)
            if not self.take_out(f"{pushed.layer}층 {pushed.index:+d}"):
                self.stuck.add((pushed.layer, pushed.index))

    def new_turn(self) -> None:
        g = self.g
        g.turn = Turn("robot")
        g.move = RobotMove()
        g.report.robot_turns.append(g.move)
        g.must = g.pending = g.hand = None
        g.held = None
        g.retries = 0

    def push_some(self, todo: list[tuple[int, int, int]], tries: int) -> Attempt | None:
        """차례대로 밀어, 다 나온 첫 블록을 낸다. 도구는 쥔 채다."""
        for layer, index, sign in todo:
            if self.result.tries >= tries:
                return None
            if self.g.engine.attempts_left(self.g.turn) <= 1:
                self.g.turn = Turn("robot")  # 시험이라 꼭 빼야 하는 마지막 시도를 두지 않는다
            a = self.tool.push(self.g, layer, index, sign)
            if a.steps:
                self.result.tries += 1
            if a.verdict == "stopping":
                raise Interrupted("끄기 신호")
            if a.verdict == "out":
                return a
            self.stuck.add((layer, index))
        return None

    def take_out(self, name: str) -> bool:
        """다 민 블록을 맨 손가락으로 빼서 위에 놓는다. 끝 가까이를 물어 보고, 안 되면 더 안쪽을 문다."""
        g, tool = self.g, self.tool
        pending, blocked = g.pending, set(g.grab_blocked)
        for mm in GRIP_FROM_END_MM:
            g.p = grip_at(g.p, mm)
            g.pending, g.grab_blocked = pending, set(blocked)
            try:
                self.run(g.extract())
            except Stopped:
                raise
            except (Blocked, LookFailed, RuntimeError) as error:
                tool.note(f"{name} 빼기 막힘: {error}")
            if g.hand is not None:
                break
            tool.note(f"{name}: 끝에서 {mm:.0f} mm를 물어 못 뺐다 ({g.report.blocked[-2:]})")
            g.report.result = None
            g.pending = g.held = None
        g.p = grip_at(g.p, GRIP_FROM_END_MM[0])
        if g.hand is None:
            self.run(go_wait())
            return False
        self.result.extracted.append(name)
        tool.note(f"{name}: 뺐다")
        self.run(g.place())
        if g.hand is not None:
            tool.note(f"{name}: 못 놓았다 ({g.report.result}, {g.report.blocked[-2:]})")
            self.run(self.hand_block())
            return False
        assert g.move.placed is not None
        self.result.placed.append(name)
        tool.note(f"{name}: 탑 위 {g.move.placed}에 놓았다")
        return True

    def hand_block(self) -> Steps[None]:
        """놓을 곳이 없어 쥔 블록을 사람에게 건넨다."""
        g = self.g
        assert g.hand is not None
        yield from go_wait()
        yield from g.lock("블록을 잡고 잠금을 풀어 주세요")
        yield from ask(WaitUnlock(), Unlocked)
        yield from ask(Grip(action="release", width_mm=g.p.extract.open * 1e3), Gripped)
        yield from ask(Detach(name=g.hand, group=TOWER), Done)
        g.hand = g.held = None


def parse_slots(text: str) -> dict[tuple[int, int], float]:
    """ "12/0:4,11/0:1" → 자리마다의 값."""
    out: dict[tuple[int, int], float] = {}
    for part in filter(None, text.split(",")):
        slot, _, value = part.partition(":")
        layer, index = slot.split("/")
        out[(int(layer), int(index))] = float(value or 1.0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=Path("params"))
    ap.add_argument("--poses", type=Path, default=Path("params") / "poses.json")
    ap.add_argument(
        "--tries",
        type=int,
        default=8,
        help="밀어 볼 블록 수 (목표 시험 1은 다섯 번째까지로 셈하고, 그 뒤는 데이터로 남긴다)",
    )
    ap.add_argument("--blocks", type=int, default=2, help="빼서 위에 놓을 블록 수")
    ap.add_argument("--rehearse", type=float, nargs=3, metavar=("X", "Y", "YAW"), default=None)
    ap.add_argument("--slips", default="", help='리허설: 자리마다 미끄러지는 휨 [mm] "12/0:4"')
    ap.add_argument("--drags", default="", help='리허설: 밀면 위층이 다 같이 가는 자리 "11/0"')
    ap.add_argument("--no-marks", action="store_true", help="리허설: 표식이 안 보이는 도구")
    ap.add_argument(
        "--calibration",
        type=Path,
        default=Path.home() / "horilab-calibration" / "wrist" / "993a5d51.json",
        help="리허설: 손목 카메라 값 파일",
    )
    args = ap.parse_args()
    params: JengaParams = grip_at(load_params(args.params / "jenga.toml"), GRIP_FROM_END_MM[0])
    from horibot_bus.calibration import Calibration
    from horibot_bus.camera import Camera
    from horibot_bus.robot import Robot

    from jenga_game.real import RealAnswers, ScreenDefaults

    with Module.from_env() as m:
        run_dir = m.run_dir
        if run_dir is None:
            m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
            return 2
        needs = [(RECORDER, "기록기")]
        if args.rehearse is None:
            needs.append((PERCEPTION, "보기 모듈"))
        for needed, why in needs:
            if not m.wait_alive(needed, WAIT_S):
                m.health("error", f"{why}가 없다")
                return 2
        rule_sets = load_rule_sets(args.params / "rules")
        table = PoseTable.model_validate_json(args.poses.read_text(encoding="utf-8"))
        tool_table = json.loads((HERE / "tool_poses.json").read_text(encoding="utf-8"))["poses"]
        info = GameInfo(
            app=m.app,
            name=run_dir.name,
            kind=m.run_kind or "real",
            started=datetime.now().astimezone().isoformat(timespec="seconds"),
            commits={"jenga": repo_commit(Path.cwd()), "rnd": repo_commit(HERE)},
        )
        (run_dir / GAME_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")
        shutil.copytree(args.params, run_dir / "settings" / args.params.name)
        out = run_dir / "tool"
        (out / "code").mkdir(parents=True)
        for path in [*HERE.glob("*.py"), *HERE.glob("*.json"), *HERE.glob("*.toml")]:
            shutil.copy2(path, out / "code" / path.name)
        m.publish(keys.run(m.app), info)
        ended = "error"
        with Robot(m.session, sender=m.name, robot="horibot") as robot:
            bot = BusRobot(robot, app=m.app, margin_mm=SCENE_MARGIN_MM)
            bot.answer(TakeControl())
            for name, q_deg in table.poses_deg.items():
                robot.pose_set(name, list(q_deg))
            # 갈 곳을 꼭 준다: 주지 않으면 준비 자세로 가고, 거기서는 손목 카메라가 탑 자리 위에 온다 (12-17에 닿았다)
            try:
                bot.answer(Wake(to=Named(name=WAIT)))
            except Refused:
                bot.answer(PathTo(to=Named(name=WAIT)))
            reach = Reach.from_names(table.poses_deg)
            screen = ScreenDefaults(rules="normal@1", first="robot", now_ms=m.clock.now_ms)
            real = RealAnswers(m.session, m.app, bot, robot, table, params, screen)
            respond: Callable[[Ask], object] = real.answer
            world: ToolWorld | None = None
            calibration: Calibration | None = None
            sight: Sight
            if args.rehearse is None:
                calibration = Calibration(m.session, sender=m.name, cameras=("wrist",))
                sight = RealSight(Camera(m.session, "wrist", sender=m.name), calibration)
            else:
                respond, world = rehearsal(args, params, rule_sets, real)

                def links() -> object:
                    return robot.state.controller.links  # type: ignore[union-attr]

                def j6() -> float:
                    return float(robot.state.controller.q_deg[5])  # type: ignore[union-attr,index,arg-type]

                sight = FakeSight(world, args.calibration, links, j6, marks=not args.no_marks)
            g = ToolGame(params, rule_sets, reach)
            tool = ToolArm(
                bot, robot, sight, params, tool_table, out, m.stopping.is_set, world=world
            )
            with (run_dir / MOVES_FILE).open("a", encoding="utf-8") as moves:

                def record(step: StepRecord) -> None:
                    moves.write(step.model_dump_json(exclude_none=True) + "\n")
                    moves.flush()
                    m.publish(keys.steps(m.app, m.name), step)

                executor = Executor(respond, record=record, clock=m.clock, stopping=m.stopping)
                play = Play(g, tool, executor.run)
                m.ready("탑에서 도구 시험")
                try:
                    play.play(args.tries, args.blocks)
                    play.look()
                    ended = "played"
                    m.stop_reason = (
                        f"끝: 시도 {play.result.tries}번, 밀어 냄 {play.result.pushed},"
                        f" 뺌 {play.result.extracted}, 위에 놓음 {play.result.placed}"
                    )
                except Interrupted:
                    ended = "shutdown"
                except Exception as error:
                    tool.note(f"멈춤: {type(error).__name__} {error}")
                    raise
                finally:
                    tool.summary["result"] = asdict(play.result)
                    tool.summary["top"] = len(g.state.top)
                    try:
                        put_away(tool, g, bot)
                    finally:
                        tool.note(f"결과: {asdict(play.result)}, 탑 위 {len(g.state.top)}개")
                        tool.close()
                        info = info.model_copy(update={"ended": ended})
                        (run_dir / GAME_FILE).write_text(
                            info.model_dump_json(indent=2) + "\n", encoding="utf-8"
                        )
                        if calibration is not None:
                            calibration.close()
    return 0


def put_away(tool: ToolArm, g: _Game, bot: BusRobot) -> None:
    """판을 마치거나 막혀 멈춘 뒤: 도구를 쥐었으면 돌려주고, 쥔 블록이 없으면 쉬는 자세로 가 토크를 끈다. 팔이 서 버렸으면
    (보호 정지, 조종권을 잃음) 움직이지 않는다."""
    try:
        if tool.holding:
            tool.give_back()
        if g.hand is None:
            bot.answer(PathTo(to=Named(name=WAIT)))
            bot.answer(Rest())
            tool.note("쉬는 자세")
        else:
            tool.note(
                f"블록({slot_name(*g.move.extracted) if g.move.extracted else g.hand})을 쥔 채 섰다"
            )
    except (Stopped, Refused, Blocked) as error:
        tool.note(f"치우기 막힘: {type(error).__name__} {error}")


def rehearsal(
    args: argparse.Namespace,
    params: JengaParams,
    rule_sets: dict[str, Any],
    real: Any,
) -> tuple[Callable[[Ask], object], ToolWorld]:
    """시뮬레이션 리허설: 로봇 물음은 시뮬레이션 로봇 모듈이, 블록이 어떻게 되는지는 가짜 세상이 답한다."""
    from jenga_game.fake import GameFakes
    from jenga_game.rehearse import Rehearsal, move_tower
    from jenga_tower import slot_fit
    from jenga_tower.params import TowerPlace

    rules = next(r for label, r in rule_sets.items() if label == "normal@1")
    fakes = GameFakes(params, rules=rules, first="robot", built=True)
    x, y, yaw = args.rehearse
    move_tower(
        fakes,
        TowerPlace(center=(x * 1e-3, y * 1e-3), yaw=math.radians(yaw), layers=params.tower.layers),
    )

    def slot_of(i: int) -> tuple[int, int] | None:
        T = fakes.world.blocks[i]
        fit = slot_fit(fakes.world.geom, fakes.world.params, Block(pose=Pose.from_matrix(T)))
        return None if fit is None else fit[:2]

    b = params.block
    world = ToolWorld(
        fakes.world.blocks,
        np.array([b.length, b.width, b.thickness]) / 2,
        slot_of,
        slips=parse_slots(args.slips),
        drags=set(parse_slots(args.drags)),
    )
    return Rehearsal(real, fakes).answer, world


if __name__ == "__main__":
    sys.exit(main())
