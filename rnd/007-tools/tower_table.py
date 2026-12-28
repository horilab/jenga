"""돌림판 위의 탑 (갈래 007, 2026-12-24): 판을 돌려 가며, 팔은 책상의 한쪽에 서서 밀고 빼고 놓는다.

12-23 밤에 셈한 것: 책상에 그냥 둔 탑은 밀 수 있는 자리가 스물 남짓이고 그 가운데 몇은 팔꿈치에 힘이 안 걸려 떨린다. 돌림판에 올리면
2 ~ 13층의 밀 자리 70곳을 모두, 팔꿈치에 힘이 걸린 자세로 민다 (`table_poses.json`).

위의 코드(게임, 겨누기, 가까이서 재기, 가짜 세상)는 하나도 판을 모른다. 탑에 붙은 좌표로 말한다: 탑은 돌지 않고, 판의 윗면이 높이 0이다.
여기서 셀 좌표와 바꾼다.

- 관절 각마다 "그때 판의 각"이 딸려 있다 (`TurnedRobot.spots`). IK로 푼 각, 응용 자세로 넣은 각, 표에서 읽은 각은 어느 판 각에서 쓸
  것인지 기억하고, 그 각으로 길과 끝점을 묻는다. 모르는 관절 각은 지금 판의 각이다.
- 움직이기 전에 (`Turner`) 갈 곳에 딸린 각이 지금과 다르면 판을 먼저 돌린다. 팔이 탑이 쓸고 지나갈 자리에 있으면 먼저 비킨다.
- 판이 선 자리는 서보에서 읽은 각으로 셈한다 (시킨 각에서 0.3 ~ 0.7° 벗어나 선다). 축이 셀의 어디에 있는지는 판을 돌려 가며 깊이로 잰다
  (`find_axis`): 같은 자세의 팔로 재므로 팔이 셈과 다르게 서는 만큼은 축에도 같이 들어가 지워진다.
"""

from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from arm_error import ArmError  # pyright: ignore[reportMissingImports]
from horibot_bus import bus
from numpy.typing import NDArray
from tool_sight import GAIN, Shots  # pyright: ignore[reportMissingImports]
from tower_aim import GRAB  # pyright: ignore[reportMissingImports]

from horilab_msgs import Pose
from horilab_robot import Blocked, Box, Go, Joints, Named, PathTo, SceneSet, ToPose
from horilab_robot.bus import from_bus_pose, to_bus_pose
from jenga_msgs import Look, PlaceTower, PoseTable, SceneState, Seen, TowerPlaced
from jenga_msgs.scene import SceneBlock
from jenga_skills.names import TOWER
from jenga_tower.params import TowerPlace

F = NDArray[np.float64]
MM = 1e-3
TOP_MM = 42.4
"""책상에서 판의 윗면까지 (설계값. 실물에서 재지 않았다: 확인 필요). 닿는 높이는 가까이서 다시 재므로 몇 mm 틀려도 된다"""
BASE_MM = 70.0
"""돌림판 받침의 반지름"""
AXIS_MM = (200.0, 192.0)
"""재기 전에 믿는 축의 자리: 자세 표를 셈한 자리다"""
STANDBY = "jenga/대기"
NEAR_DEG = 1.0
"""판이 이만큼 안에 와 있으면 그 각에 선 것으로 본다"""
SHAPE_DEG = 30.0
"""탑 자리를 옮긴 자세의 풀이가 표의 관절 각에서 어느 관절이든 이만큼 넘게 바뀌면 쓰지 않는다 (`jenga_game.real`과 같다)"""
SWEEP_MM = 55.0
"""판이 돌 때 팔이 탑에서 떨어져 있어야 하는 양: 탑의 모서리와 47 mm 나온 블록이 축에서 85 mm까지 쓸고 지나간다 (탑 옆면은 37.5)"""
RETREATS_MM = tuple(
    (out, up) for up in (0.0, 50.0, 100.0, 150.0) for out in (0.0, 30.0, 60.0, 90.0)
)
"""팔이 탑 곁에 있으면 (축에서 바깥으로, 위로) 이만큼 비켜 본다. 다 막히면 대기로 간다. 바깥으로만 셋을 보던 12-27 실물 판은 안전 평면의 벽에
다 막혀 블록을 바꿀 때마다 대기까지 갔다 왔고, 거기에 톡 한 번의 95초 가운데 40초가 들었다"""
RETREAT_DEG = 60.0
"""물러난 자세가 지금 자세에서 어느 관절이든 이만큼 넘게 바뀌면 팔 꼴이 뒤집힌 것으로 보고 쓰지 않는다"""
APART_DEG = 2e-4
"""판의 각이 다른데 관절 각이 똑같은 자세를 가르려고 옮기는 양 (끝점으로 1 µm 남짓)"""
SETTLE_S = 0.5
"""판이 선 뒤 탑의 흔들림이 멎기를 기다리는 시간"""
UNSEEN_MM, UNSEEN_LAYERS = 170.0, 17
"""아직 못 본 탑을 덮는 덩어리의 폭과 층 수: 탑이 믿는 축에서 30 mm쯤 떨어져 어느 쪽으로 서 있어도, 위에 네 층까지 더 쌓여 있어도 든다"""


def wrap(deg: float) -> float:
    """-180 ~ 180°로."""
    return (deg + 180.0) % 360.0 - 180.0


def apart(a: float, b: float) -> float:
    """두 각의 사이 [°]."""
    return abs(wrap(a - b))


# ---- 좌표 ----


@dataclass(frozen=True)
class Turn:
    """판이 deg만큼 돈 때 (위에서 보아 반시계가 +) 탑 좌표와 셀 좌표를 바꾼다."""

    axis_mm: tuple[float, float]
    height_mm: float
    deg: float

    def matrix(self) -> F:
        """탑 좌표 → 셀 (4×4, m)."""
        a = math.radians(self.deg)
        c, s = math.cos(a), math.sin(a)
        x, y = (v * MM for v in self.axis_mm)
        T = np.eye(4)
        T[:2, :2] = ((c, -s), (s, c))
        T[:3, 3] = (x - c * x + s * y, y - s * x - c * y, self.height_mm * MM)
        return T

    def out(self, pose: bus.Pose) -> bus.Pose:
        """탑 좌표의 자세를 셀로."""
        x, y, z = pose.xyz_mm
        return self._spun(pose, self.deg, (x, y), z + self.height_mm)

    def back(self, pose: bus.Pose) -> bus.Pose:
        """셀의 자세를 탑 좌표로."""
        x, y, z = pose.xyz_mm
        return self._spun(pose, -self.deg, (x, y), z - self.height_mm)

    def _spun(self, pose: bus.Pose, deg: float, at: tuple[float, float], z: float) -> bus.Pose:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        dx, dy = at[0] - self.axis_mm[0], at[1] - self.axis_mm[1]
        qz, qw = math.sin(a / 2), math.cos(a / 2)
        x, y, zq, w = pose.quat_xyzw
        return bus.Pose(
            xyz_mm=[self.axis_mm[0] + c * dx - s * dy, self.axis_mm[1] + s * dx + c * dy, z],
            quat_xyzw=[qw * x - qz * y, qw * y + qz * x, qw * zq + qz * w, qw * w - qz * zq],
        )


# ---- 돌림판 ----


class TableStuck(Exception):
    """판이 가다가 섰다. deg는 선 자리의 서보 각이다."""

    def __init__(self, why: str, deg: float) -> None:
        super().__init__(why)
        self.deg = deg


class Drive(Protocol):
    """판을 돌리는 서보: 각은 서보가 세는 것이고 (여러 바퀴를 이어 센다) 선 자리를 돌려준다."""

    def read(self) -> float: ...

    def turn(self, deg: float) -> float: ...

    def close(self) -> None: ...

    settle_s: float
    """돌린 뒤 기다리는 시간"""


class Table:
    """돌림판: 축이 셀의 어디에 있고 지금 몇 도 돌아 있나. 0°는 탑 좌표가 셀과 나란한 때다."""

    def __init__(
        self,
        drive: Drive,
        axis_mm: Sequence[float] = AXIS_MM,
        height_mm: float = TOP_MM,
        zero_deg: float | None = None,
        sign: int = 1,
        say: Callable[[str], None] = print,
    ) -> None:
        self.drive = drive
        self.axis_mm = (float(axis_mm[0]), float(axis_mm[1]))
        self.height_mm = height_mm
        self.servo_deg = drive.read()
        self.zero_deg = self.servo_deg if zero_deg is None else zero_deg
        self.sign = sign
        """서보가 세는 쪽이 위에서 보아 반시계면 +1"""
        self.say = say
        self.turns: list[dict[str, float]] = []
        """돌린 기록"""
        self.file: Path | None = None
        """돌릴 때마다 여기에 적는다: 다음 판이 이어받는다"""

    @property
    def deg(self) -> float:
        """지금 판의 각 (-180 ~ 180)."""
        return wrap(self.sign * (self.servo_deg - self.zero_deg))

    def at(self, deg: float | None = None) -> Turn:
        return Turn(self.axis_mm, self.height_mm, self.deg if deg is None else deg)

    def turn_to(self, deg: float) -> float:
        """가까운 쪽으로 돌려 deg에 선다. 선 각을 낸다."""
        return self.turn_by(wrap(deg - self.deg))

    def turn_by(self, by_deg: float) -> float:
        start, t0 = self.deg, time.monotonic()
        try:
            self.servo_deg = self.drive.turn(self.servo_deg + self.sign * by_deg)
        except TableStuck as stuck:
            self.servo_deg = stuck.deg
            raise
        finally:
            took = time.monotonic() - t0
            self.turns.append(
                {
                    "from": round(start, 2),
                    "by": round(by_deg, 2),
                    "at": round(self.deg, 2),
                    "servo": round(self.servo_deg, 2),
                    "s": round(took, 2),
                }
            )
            if self.file is not None:
                self.save(self.file)
        self.say(
            f"돌림판: {start:.0f}°에서 {by_deg:+.0f}° 돌려 {self.deg:.1f}°에 섰다 ({took:.1f} s)"
        )
        time.sleep(self.drive.settle_s)
        return self.deg

    def know(self, found: Found) -> None:
        """잰 축을 쓴다."""
        self.axis_mm, self.zero_deg, self.sign = found.axis_mm, found.zero_deg, found.sign

    def save(self, file: Path) -> None:
        kept = {
            "axis_mm": list(self.axis_mm),
            "height_mm": self.height_mm,
            "zero_deg": self.zero_deg,
            "sign": self.sign,
            "servo_deg": self.servo_deg,
            "turns": self.turns,
        }
        file.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, file: Path, drive: Drive, say: Callable[[str], None] = print) -> Table:
        kept = json.loads(file.read_text(encoding="utf-8"))
        return cls(drive, kept["axis_mm"], kept["height_mm"], kept["zero_deg"], kept["sign"], say)


class PipeDrive:
    """hori3에서 도는 `turn_server.py`와 줄로 말한다. 줄이 끊기면 한 번 다시 연다: 서보는 전원이 있는 한 제 각을 잊지 않는다."""

    settle_s = SETTLE_S

    def __init__(self, command: Sequence[str], start_s: float = 40.0, turn_s: float = 30.0) -> None:
        self.command = list(command)
        self.start_s, self.turn_s = start_s, turn_s
        self.open()

    def open(self) -> None:
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._listen, args=(self.process, self.lines), daemon=True).start()
        self.last = self._heard(self.start_s)

    @staticmethod
    def _listen(process: subprocess.Popen[str], lines: queue.Queue[str | None]) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            if line.lstrip().startswith("{"):
                lines.put(line)
        lines.put(None)

    def _heard(self, timeout: float) -> float:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise ConnectionError(f"돌림판이 {timeout:.0f}초 안에 대답하지 않는다") from None
        if line is None:
            raise ConnectionError("돌림판과 이은 줄이 끊겼다")
        said = json.loads(line)
        if "stuck" in said:
            raise TableStuck(said["stuck"], float(said["deg"]))
        if "error" in said:
            raise ConnectionError(f"돌림판: {said['error']}")
        return float(said["deg"])

    def _asked(self, words: str, timeout: float) -> float:
        for again in (False, True):
            try:
                assert self.process.stdin is not None
                self.process.stdin.write(words + "\n")
                self.process.stdin.flush()
                return self._heard(timeout)
            except OSError:
                if again:
                    raise
                self.process.kill()
                self.open()
        raise AssertionError

    def read(self) -> float:
        self.last = self._asked("read", 5.0)
        return self.last

    def turn(self, deg: float) -> float:
        self.last = self._asked(f"turn {deg:.3f}", self.turn_s)
        return self.last

    def close(self) -> None:
        """토크를 끄게 하고 닫는다."""
        try:
            assert self.process.stdin is not None
            self.process.stdin.close()
            self.process.wait(8)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def ssh_drive(host: str = "hori3") -> PipeDrive:
    """실물 돌림판 (hori3의 ~/turntable, `turn_server.py`)."""
    run = (
        "cd ~/turntable && exec $HOME/.local/bin/uv run --no-project --exclude-newer 2026-12-06"
        " --with dynamixel-sdk python -I turn_server.py"
    )
    return PipeDrive(["ssh", "-T", "-o", "ServerAliveInterval=5", host, run])


class FakeDrive:
    """리허설의 돌림판: 시킨 각에서 벗어나 서고, 읽은 각도 정말 각과 조금 다르다. 축은 믿는 자리에 있지 않다."""

    settle_s = 0.0

    def __init__(
        self,
        seed: int = 0,
        axis_mm: Sequence[float] = AXIS_MM,
        s_per_deg: float = 0.0,
        yaw_deg: float | None = None,
    ) -> None:
        self.rng = np.random.default_rng(seed + 4000)
        self.at = self.true_deg = float(self.rng.uniform(-300.0, 700.0))
        turned = float(self.rng.uniform(-40.0, 40.0))
        self.zero_deg = self.at - (turned if yaw_deg is None else yaw_deg)
        """정말로 탑 좌표가 셀과 나란한 서보 각. 처음에 탑은 셀에서 yaw_deg만큼 돌아 있다"""
        self.axis_mm = (float(axis_mm[0]), float(axis_mm[1]))
        self.high_mm = TOP_MM + float(self.rng.uniform(-1.0, 1.0))
        self.off_deg = float(self.rng.uniform(-0.15, 0.15))
        """읽은 각이 정말 각과 다른 만큼"""
        self.s_per_deg = s_per_deg

    def put(self, deg: float) -> None:
        """앞 판이 두고 간 각에 있다."""
        self.at = deg
        self.true_deg = deg + self.off_deg

    def read(self) -> float:
        return self.at

    def turn(self, deg: float) -> float:
        if self.s_per_deg:
            time.sleep(0.5 + abs(deg - self.at) * self.s_per_deg)
        self.at = deg + float(self.rng.choice((-1.0, 1.0)) * self.rng.uniform(0.1, 0.7))
        self.true_deg = self.at + self.off_deg
        return self.at

    def close(self) -> None: ...


# ---- 로봇 ----


def _key(q_deg: Sequence[float]) -> tuple[float, ...]:
    return tuple(round(float(v), 5) for v in q_deg[:5])


class TurnedRobot:
    """탑 좌표로 말하는 로봇 (`horibot_bus.Robot`을 감싼다). 여기 없는 것은 그대로 넘긴다."""

    def __init__(self, raw: Any, table: Table) -> None:
        self.raw = raw
        self.table = table
        self.spots: dict[tuple[float, ...], float] = {}
        """관절 각 → 그 자세를 쓸 때의 판의 각"""
        self.named: dict[str, float | None] = {}
        """응용 자세 → 판의 각 (탑을 따르지 않는 자세는 None)"""
        self.things: dict[str, bus.SceneObject] = {}
        """장면에 넣은 물체 (탑 좌표). 손에 붙인 것은 없다"""
        self.groups: set[str] = set()
        self.fixed: set[str] = set()
        """책상에 붙은 묶음 (도구를 걸쳐 둔 통): 셀 좌표로 받아 그대로 넣고, 판이 돌아도 옮기지 않는다"""
        self.sent: Turn | None = None
        """로봇 모듈의 장면이 지금 어느 각의 것인가"""
        self.planned: float | None = None
        """마지막으로 길을 찾은 판의 각"""
        self._lock = threading.Lock()
        self._told: tuple[Any, Turn, Any] | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.raw, name)

    # 상태

    def told(self, raw: Any) -> Any:
        """상태 하나를 탑 좌표로. 같은 상태는 늘 같은 객체다 (BusRobot이 새 상태인지를 객체로 가린다)."""
        if raw is None or raw.controller is None:
            return raw
        turn = self.table.at()
        with self._lock:
            if self._told is not None and self._told[0] is raw and self._told[1] == turn:
                return self._told[2]
            c = raw.controller
            seen = {
                "tcp": None if c.tcp is None else turn.back(c.tcp),
                "flange": None if c.flange is None else turn.back(c.flange),
                "links": None if c.links is None else [turn.back(p) for p in c.links],
            }
            state = raw.model_copy(update={"controller": c.model_copy(update=seen)})
            self._told = (raw, turn, state)
            return state

    @property
    def state(self) -> Any:
        return self.told(self.raw.state)

    def wait_state(self, match: Callable[[Any], bool], timeout: float) -> Any:
        return self.told(self.raw.wait_state(lambda s: match(self.told(s)), timeout))

    # 관절 각과 판의 각

    def remember(self, q_deg: Sequence[float], deg: float) -> list[float]:
        """그 관절 각은 판이 deg에 있을 때 쓴다. 똑같은 관절 각이 다른 판 각에 벌써 쓰이면 (탑은 반 바퀴 돌려도 같은 모양이다) 아주 조금
        옮겨 가른다: 돌려준 것을 써야 한다."""
        q = [float(v) for v in q_deg]
        while (known := self.spots.get(_key(q))) is not None and apart(known, deg) > 1e-3:
            q[0] += APART_DEG
        self.spots[_key(q)] = wrap(deg)
        return q

    def loose(self, q_deg: Sequence[float]) -> list[float]:
        """판의 각이 딸려 있지 않은, 거의 같은 관절 각: 판을 돌리지 않고 그 자세로 간다."""
        q = [float(v) for v in q_deg]
        while _key(q) in self.spots:
            q[0] += APART_DEG / 2
        return q

    def _real(self, deg: float | None) -> float:
        """판이 벌써 거기 서 있으면 읽은 각을, 아니면 그 각을 쓴다."""
        now = self.table.deg
        return now if deg is None or apart(deg, now) <= NEAR_DEG else deg

    def turn_of(self, q_deg: Sequence[float]) -> float:
        """그 관절 각을 쓸 때의 판의 각."""
        return self._real(self.spots.get(_key(q_deg)))

    def turn_of_goal(self, to: Any) -> float | None:
        """갈 곳에 딸린 판의 각 (없으면 None: 판이 어떻든 된다)."""
        if isinstance(to, bus.NamedGoal):
            deg = self.named.get(to.name)
        elif isinstance(to, bus.JointsGoal):
            deg = self.spots.get(_key(to.q_deg))
        else:
            near = getattr(to, "near_deg", None)
            deg = None if near is None else self.spots.get(_key(near))
        return None if deg is None else self._real(deg)

    def ik_at(
        self,
        deg: float,
        pose: bus.Pose,
        *,
        near_deg: list[float] | None = None,
        every: bool = False,
    ) -> list[list[float]]:
        """판이 deg에 있을 때 그 끝점 자세(탑 좌표)로 서는 관절 각들."""
        found = self.raw.ik(self.table.at(deg).out(pose), near_deg=near_deg, every=every)
        return [self.remember(q, deg) for q in found]

    def ik(
        self, pose: bus.Pose, *, near_deg: list[float] | None = None, every: bool = False
    ) -> list[list[float]]:
        deg = self.table.deg if near_deg is None else self.turn_of(near_deg)
        return self.ik_at(deg, pose, near_deg=near_deg, every=every)

    def fk(self, q_deg: list[float]) -> bus.Pose:
        return self.table.at(self.turn_of(q_deg)).back(self.raw.fk(q_deg))

    def pose_set(self, name: str, q_deg: list[float] | None = None) -> Any:
        if q_deg is not None:
            self.named[name] = self.spots.get(_key(q_deg))
        return self.raw.pose_set(name, q_deg)

    def poses(self, app: str | None = None) -> list[bus.NamedPose]:
        found = self.raw.poses(app)
        for pose in found:
            deg = self.named.get(pose.name)
            if deg is not None:
                self.spots[_key(pose.q_deg)] = deg
        return found

    # 길과 움직임

    def _out(self, goal: Any, turn: Turn) -> Any:
        """갈 곳을 셀 좌표로."""
        if not isinstance(goal, bus.PoseGoal):
            return goal
        real = turn.out(bus.Pose(xyz_mm=goal.xyz_mm, quat_xyzw=goal.quat_xyzw))
        return goal.model_copy(update={"xyz_mm": real.xyz_mm, "quat_xyzw": real.quat_xyzw})

    def path(self, to: Any, *, start: Any = None, **kw: Any) -> tuple[Any, str | None]:
        """길 물음. 판을 돌려야 갈 수 있는 곳이면 판이 다 돈 뒤의 장면에서, 대기부터의 길을 본다."""
        deg = self.turn_of_goal(to)
        turn = self.table.at(deg)
        if start is None and deg is not None and apart(deg, self.table.deg) > NEAR_DEG:
            start = bus.NamedGoal(name=STANDBY)
        self.sync(turn.deg)
        self.planned = turn.deg
        return self.raw.path(self._out(to, turn), start=start, **kw)

    def chain(self, steps: list[Any], *, start: Any = None, fingers_mm: float | None = None) -> Any:
        turn = self.table.at(None if start is None else self.turn_of_goal(start))
        self.sync(turn.deg)
        out = []
        for step in steps:
            to = getattr(step.motion, "to", None) if isinstance(step, bus.ChainMoveStep) else None
            if isinstance(step, bus.ChainMoveStep) and to is not None:
                motion = step.motion.model_copy(update={"to": self._out(to, turn)})
                step = step.model_copy(update={"motion": motion})
            out.append(step)
        return self.raw.chain(out, start=start, fingers_mm=fingers_mm)

    def move(self, motion: Any, **kw: Any) -> Any:
        turn = self.table.at()
        if isinstance(motion, bus.WaypointsMove):
            planned = turn.deg if self.planned is None else self.planned
            if apart(planned, turn.deg) > NEAR_DEG:
                raise RuntimeError(f"판이 {planned:.0f}°일 때의 길인데 {turn.deg:.0f}°에 있다")
        else:
            motion = motion.model_copy(update={"to": self._out(motion.to, turn)})
        self.sync(turn.deg)
        return self.raw.move(motion, **kw)

    def wake(self, to: Any = None) -> int:
        self.sync(self.table.deg)
        return self.raw.wake(self._out(to, self.table.at()))

    def rest(self) -> int:
        self.sync(self.table.deg)
        return self.raw.rest()

    # 장면

    def _placed(self, group: str | None, turn: Turn) -> list[bus.SceneObject]:
        return [
            o.model_copy(update={"pose": turn.out(o.pose)})
            for o in self.things.values()
            if o.group == group
        ]

    def sync(self, deg: float) -> None:
        """로봇 모듈의 장면을 판이 deg에 있는 때의 것으로 맞춘다."""
        turn = self.table.at(deg)
        if self.sent == turn:
            return
        self.sent = turn
        for group in sorted(self.groups):
            self.raw.scene_group(group, self._placed(group, turn))
        if loose := self._placed(None, turn):
            self.raw.scene_add(loose)

    def _put(self, send: Callable[[Turn], str]) -> str:
        """물체를 넣은 뒤: 장면이 다른 각의 것이면 다 맞추고, 아니면 그것만 보낸다."""
        turn = self.table.at()
        if self.sent is not None and self.sent != turn:
            self.sync(turn.deg)
            return ""
        self.sent = turn
        return send(turn)

    def scene_group(self, group: str, objects: list[bus.SceneObject]) -> str:
        if group in self.fixed:
            return self.raw.scene_group(group, objects)
        self.things = {n: o for n, o in self.things.items() if o.group != group}
        self.things |= {o.name: o for o in objects}
        self.groups.add(group)
        return self._put(lambda turn: self.raw.scene_group(group, self._placed(group, turn)))

    def scene_add(self, objects: list[bus.SceneObject]) -> str:
        self.things |= {o.name: o for o in objects}
        self.groups |= {o.group for o in objects if o.group is not None}
        return self._put(
            lambda turn: self.raw.scene_add(
                [o.model_copy(update={"pose": turn.out(o.pose)}) for o in objects]
            )
        )

    def scene_attach(self, name: str, mass_g: float, center_mm: list[float] | None = None) -> str:
        self.things.pop(name, None)  # 이제 팔을 따라간다
        return self.raw.scene_attach(name, mass_g, center_mm)

    def scene(self, timeout: float = 2.0) -> Any:
        self.sync(self.table.deg)
        turn = self.table.at()
        state = self.raw.scene(timeout)
        back = [
            o if o.group in self.fixed else o.model_copy(update={"pose": turn.back(o.pose)})
            for o in state.objects
        ]
        return state.model_copy(update={"objects": back})

    def stand_still(self, margin_mm: float) -> None:
        """돌림판의 받침을 장면에 넣는다 (판이 돌아도 그대로인 것은 이것뿐이다)."""
        x, y = self.table.axis_mm
        ring = [
            (BASE_MM * math.cos(a), BASE_MM * math.sin(a), z)
            for z in (-self.table.height_mm / 2, self.table.height_mm / 2 - 1.0)
            for a in np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
        ]
        self.raw.scene_add(
            [
                bus.SceneObject(
                    name="돌림판",
                    margin_mm=margin_mm,
                    pose=bus.Pose(
                        xyz_mm=[x, y, self.table.height_mm / 2], quat_xyzw=[0.0, 0.0, 0.0, 1.0]
                    ),
                    shape=bus.ConvexShape.model_validate(
                        {"kind": "convex", "pieces_mm": [[list(p) for p in ring]]}
                    ),
                )
            ]
        )


class Turner:
    """로봇 물음 앞에 선다: 갈 곳에 딸린 각이 지금과 다르면 판을 먼저 돌린다."""

    def __init__(
        self, robot: TurnedRobot, inner: Callable[[Any], Any], say: Callable[[str], None]
    ) -> None:
        self.robot = robot
        self.inner = inner
        self.say = say

    def goal_deg(self, goal: Any) -> float | None:
        """갈 곳에 딸린 판의 각."""
        robot = self.robot
        if isinstance(goal, Named):
            return robot.turn_of_goal(bus.NamedGoal(name=goal.name))
        if isinstance(goal, Joints):
            return robot.turn_of_goal(bus.JointsGoal(q_deg=list(goal.q_deg)))
        if isinstance(goal, ToPose) and goal.near is not None:
            return robot.turn_of_goal(bus.NamedGoal(name=goal.near))
        return None

    def answer(self, q: Any) -> Any:
        if isinstance(q, PathTo | Go):
            deg = self.goal_deg(q.to)
            if deg is not None and apart(deg, self.robot.table.deg) > NEAR_DEG:
                self.turn(q, deg)
        return self.inner(q)

    def turn(self, q: Any, deg: float) -> None:
        """팔을 비키고 판을 돌린다."""
        self.make_room()
        try:
            self.robot.table.turn_to(deg)
        except TableStuck as stuck:
            raise Blocked(q, f"돌림판이 가다가 섰다: {stuck}") from stuck
        except ConnectionError as error:
            raise Blocked(q, f"돌림판과 말이 안 된다: {error}") from error

    def make_room(self) -> None:
        """탑이 쓸고 지나갈 자리에서 팔을 비킨다."""
        raw = self.robot.raw
        c = raw.state.controller
        here = list(c.q_deg)
        home = next((p.q_deg for p in raw.poses() if p.name == STANDBY), None)
        if home is not None and max(abs(a - b) for a, b in zip(here, home, strict=True)) < 0.5:
            return
        if self.clear(here):
            return
        x, y, z = c.tcp.xyz_mm
        ax, ay = self.robot.table.axis_mm
        away = np.array([x - ax, y - ay])
        away /= max(float(np.linalg.norm(away)), 1e-6)
        spots: list[tuple[float, float, float, list[float]]] = []
        for out, up in RETREATS_MM[1:]:
            pose = bus.Pose(
                xyz_mm=[x + away[0] * out, y + away[1] * out, z + up],
                quat_xyzw=list(c.tcp.quat_xyzw),
            )
            for q_deg in raw.ik(pose, near_deg=here)[:1]:
                turns = max(abs(a - b) for a, b in zip(q_deg, here, strict=True))
                if turns <= RETREAT_DEG:
                    spots.append((turns, out, up, list(q_deg)))
        for _, out, up, q_deg in sorted(spots):  # 팔이 적게 도는 자리부터
            if not self.clear(q_deg):
                continue
            try:
                self.inner(PathTo(to=Joints(q_deg=q_deg)))
            except Blocked:
                continue
            self.say(f"판을 돌리기 전에 비킨다: 바깥으로 {out:.0f}, 위로 {up:.0f} mm")
            return
        self.say("판을 돌리기 전에 비킬 가까운 자리가 없다: 대기로 간다")
        self.inner(PathTo(to=Named(name=STANDBY)))

    def clear(self, q_deg: list[float]) -> bool:
        """그 자세의 팔이 판이 도는 동안 탑에 안 닿는가: 탑에서 SWEEP_MM 떨어져 있는지 로봇 모듈에 묻는다. 그 자세에 그대로 있는 길로 묻는다: 끝
        자세는 모든 여유로 보고, 찾을 길이 없어 바로 답한다."""
        self.robot.sync(self.robot.table.deg)
        here = bus.JointsGoal(q_deg=q_deg)
        sweep = [bus.MarginOverride(object=TOWER, margin_mm=SWEEP_MM)]
        found, _ = self.robot.raw.path(here, start=here, margins=sweep)
        return bool(found.found)


# ---- 자세 표 ----


class Station:
    """돌림판 위 탑의 응용 자세 (`table_poses.json`): 이름마다 판을 돌릴 각과 팔 자세를 좋은 차례로 여럿 둔다."""

    def __init__(
        self,
        data: Mapping[str, Any],
        robot: TurnedRobot,
        fixed: Mapping[str, Sequence[float]],
    ) -> None:
        x, y, _ = (float(v) for v in data["made"]["tower"].split(",")[0].split())
        self.made = dict(data["made"])
        self.design = np.array([x, y, float(data["made"]["base_mm"])])
        """자세를 셈한 탑의 밑면 가운데 (셀). 자세마다 따로 적힌 자리("at")가 있으면 그것이다"""
        self.rows: dict[str, list[dict[str, Any]]] = data["poses"]
        self.tool_rows: dict[str, list[dict[str, Any]]] = data["tool"]
        self.robot = robot
        self.fixed = {n: list(q) for n, q in fixed.items()}
        """탑을 따르지 않는 자세 (대기 등)"""
        self.place = TowerPlace(center=(x * MM, y * MM), yaw=0.0, layers=13)
        self.tool: dict[str, list[dict[str, Any]]] = {}
        """도구로 미는 팔 꼴 (`ToolArm.table`): 관절 각마다 판의 각이 딸려 있다"""
        self._register()

    def _register(self) -> None:
        yaw = math.degrees(self.place.yaw)
        for name, rows in self.tool_rows.items():
            self.tool[name] = [
                {**row, "q_deg": self.robot.remember(row["q_deg"], row["turn"] - yaw)}
                for row in sorted(rows, key=self._far)
            ]

    def _made_at(self, row: Mapping[str, Any]) -> F:
        return np.array([*row.get("at", self.design[:2]), self.design[2]])

    def _far(self, row: Mapping[str, Any]) -> float:
        """그 자세를 셈한 자리가 지금 판에서 떨어진 거리 [mm]."""
        return round(float(np.linalg.norm(self._made_at(row)[:2] - self.robot.table.axis_mm)), 1)

    def near(self, name: str) -> list[dict[str, Any]]:
        """그 이름의 자세들: 지금 판에 가까운 데서 셈한 것이 먼저이고, 같은 데 것은 표의 차례다."""
        return sorted(self.rows[name], key=self._far)

    def table(self) -> PoseTable:
        """이름마다 첫 자세를 모은 표: 어떤 자세가 있는지를 게임이 이것으로 안다."""
        yaw = math.degrees(self.place.yaw)
        first = {
            name: self.robot.remember(row["q_deg"], row["turn"] - yaw)
            for name, row in ((n, self.near(n)[0]) for n in self.rows)
        }
        made = {k: str(v) for k, v in self.made.items()}
        return PoseTable(made=made, poses_deg={**self.fixed, **first})  # type: ignore[arg-type]

    def ways(self, name: str) -> int:
        """그 이름의 자세가 몇 가지인가."""
        return len(self.rows.get(name, ()))

    def solve(self, name: str, k: int) -> list[float] | None:
        """그 이름의 k째 자세를 지금 탑 자리로 옮긴 관절 각 (탑과 팔의 사이는 셈한 그대로다)."""
        row = self.near(name)[k]
        q = list(row["q_deg"])
        deg = row["turn"] - math.degrees(self.place.yaw)
        x, y = (v / MM for v in self.place.center)
        now = self.robot.table.at(deg).out(
            bus.Pose(xyz_mm=[x, y, 0.0], quat_xyzw=[0.0, 0.0, 0.0, 1.0])
        )
        at = self.robot.raw.fk(q)
        moved = bus.Pose(
            xyz_mm=(np.array(at.xyz_mm) + np.array(now.xyz_mm) - self._made_at(row)).tolist(),
            quat_xyzw=list(at.quat_xyzw),
        )
        for found in self.robot.raw.ik(moved, near_deg=q, every=True):
            if max(abs(a - b) for a, b in zip(found, q, strict=True)) <= SHAPE_DEG:
                return self.robot.remember(found, deg)
        return None

    def reaches(self, name: str, k: int, stand: Callable[[Pose], Pose]) -> bool:
        """그 이름의 k째 자세에서 같은 팔 꼴로 stand(그 끝점에서 셈한 다른 끝점)에도 설 수 있는가 (관절 한계만 본다)."""
        q = self.solve(name, k)
        if q is None:
            return False
        there = to_bus_pose(stand(from_bus_pose(self.robot.fk(q))))
        ways = self.robot.ik(there, near_deg=q)
        return any(max(abs(a - b) for a, b in zip(w, q, strict=True)) <= SHAPE_DEG for w in ways)

    def use(self, name: str, k: int) -> list[float] | None:
        """그 이름의 자세를 k째 것으로 바꿔 넣는다: 넣은 관절 각 (설 수 없으면 None이고 그대로다)."""
        q = self.solve(name, k)
        if q is not None:
            self.robot.pose_set(name, q)
        return q

    def put(self, place: TowerPlace) -> TowerPlaced:
        """찾은 탑 자리로 모든 자세를 옮긴다."""
        self.place = place
        self._register()
        kept, dropped = sorted(self.fixed), []
        for name in sorted(self.rows):
            good = any(self.use(name, k) is not None for k in range(self.ways(name)))
            (kept if good else dropped).append(name)
        return TowerPlaced(kept=kept, dropped=dropped)


# ---- 축 재기 ----


@dataclass(frozen=True)
class Spot:
    """서보가 그 각일 때 깊이로 잰 탑 자리 (셀 [mm], 방향 [°])."""

    servo_deg: float
    x_mm: float
    y_mm: float
    yaw_deg: float


@dataclass(frozen=True)
class Found:
    """잰 돌림판."""

    axis_mm: tuple[float, float]
    sign: int
    zero_deg: float
    """탑이 셀과 나란해지는 서보 각"""
    tower_mm: tuple[float, float]
    """탑 가운데 (탑 좌표)"""
    left_mm: float
    """잰 자리들이 축 둘레의 원에서 벗어난 가장 큰 양"""
    left_deg: float


def _spin(deg: float) -> F:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def solve_axis(spots: Sequence[Spot]) -> Found:
    """판을 돌려 가며 잰 탑 자리들에서 축을 푼다. 탑의 방향은 90°마다 같아 보이므로 90°로 나눈 나머지로 견준다."""
    best: tuple[float, Found] | None = None
    for sign in (1, -1):
        rows = [np.hstack([np.eye(2), _spin(sign * s.servo_deg)]) for s in spots]
        at = np.concatenate([[s.x_mm, s.y_mm] for s in spots])
        answer, *_ = np.linalg.lstsq(np.vstack(rows), at, rcond=None)
        left = np.linalg.norm((np.vstack(rows) @ answer - at).reshape(-1, 2), axis=1)
        turned = np.radians([4.0 * (s.yaw_deg - sign * s.servo_deg) for s in spots])
        mid = math.atan2(float(np.sin(turned).mean()), float(np.cos(turned).mean()))
        off = float(np.abs((turned - mid + math.pi) % (2 * math.pi) - math.pi).max())
        yaw = math.degrees(mid) / 4.0
        """서보가 0일 때의 탑 방향 (90°로 나눈 나머지)"""
        zero = -sign * yaw
        zero += 90.0 * round((spots[0].servo_deg - zero) / 90.0)
        tower = answer[:2] + _spin(sign * zero) @ answer[2:]
        found = Found(
            axis_mm=(float(answer[0]), float(answer[1])),
            sign=sign,
            zero_deg=zero,
            tower_mm=(float(tower[0]), float(tower[1])),
            left_mm=float(left.max()),
            left_deg=math.degrees(off) / 4.0,
        )
        if best is None or off < best[0]:
            best = (off, found)
    assert best is not None
    return best[1]


LOOKS_DEG = (0.0, 100.0, 90.0, 90.0)
"""축을 잴 때 차례로 돌리는 양: 90°씩만 돌리면 탑이 똑같아 보여 도는 쪽을 모른다"""
YAWS_DEG = tuple(range(0, 90, 15))
ON_MM = 2.5
"""점이 이 안에 있으면 그 옆면의 점이다"""
FAR_MM = 110.0
"""탑이 믿는 축에서 벗어나 있어도 윗면이 이 안에는 든다 (탑 모서리까지 53 mm에, 판을 옮겨 둔 양을 더한 것)"""
MIN_ROOF = 400
"""윗면의 점이 이만큼은 있어야 그 가운데에서 시작한다"""


def roof_center(points: F, center: Sequence[float], high: float) -> tuple[float, float] | None:
    """윗면의 가운데: 네모가 어느 쪽으로 돌아 있든 가장 끝의 점들의 한가운데다."""
    near = np.linalg.norm(points[:, :2] - np.asarray(center[:2]), axis=1) < FAR_MM
    roof = points[near & (np.abs(points[:, 2] - high) < 8.0), :2]
    if len(roof) < MIN_ROOF:
        return None
    x, y = np.percentile(roof, (1.0, 99.0), axis=0).mean(axis=0)
    return float(x), float(y)


def fit_any(points: F, eye: F, center: Sequence[float], layers: int) -> td.Place | None:
    """방향을 모르는 탑의 자리 (점과 카메라는 판의 윗면이 높이 0인 셀 좌표 [mm]). 윗면의 가운데에서 시작해 여러 방향으로 풀어 보고, 옆면의
    점은 네모의 둘레에, 맨 위 면의 점은 네모 안에 가장 많이 드는 것을 낸다."""
    best: tuple[float, td.Place] | None = None
    high = layers * td.LAYER_MM
    center = roof_center(points, center, high) or center
    near = points[np.linalg.norm(points[:, :2] - np.asarray(center[:2]), axis=1) < 90.0]
    wall = near[(near[:, 2] > 25.0) & (near[:, 2] < high - 8.0)]
    top = near[np.abs(near[:, 2] - high) < 5.0]
    if len(wall) + len(top) == 0:
        return None
    for yaw in YAWS_DEG:
        place = td.fit_place(points, eye, (center[0], center[1], float(yaw)), layers)
        if place is None:
            continue
        side, roof = (np.abs(td.in_tower(p, place)[:, :2]).max(axis=1) for p in (wall, top))
        fits = np.sum(np.abs(side - td.HALF_MM) < ON_MM) + np.sum(roof < td.HALF_MM + 1.0)
        score = float(fits) / (len(wall) + len(top))
        if best is None or score > best[0]:
            best = (score, place)
    return None if best is None else best[1]


def find_axis(
    table: Table,
    cloud: Callable[[str], tuple[F, F] | None],
    layers: int,
    say: Callable[[str], None],
) -> Found | None:
    """팔을 한 자리에 세운 채 판을 돌려 가며 탑을 보고 축을 푼다. cloud(이름)는 그 자리에서 본 점들과 카메라 자리다 (셀 [mm])."""
    spots: list[Spot] = []
    center: Sequence[float] = table.axis_mm
    for k, by in enumerate(LOOKS_DEG, 1):
        if by:
            table.turn_by(by)
        seen = cloud(f"axis-{k}")
        place = None
        if seen is not None:
            points, eye = (v - (0.0, 0.0, table.height_mm) for v in seen)
            place = fit_any(points, eye, center, layers)
        if place is None:
            say(f"축 재기 {k}: 탑을 못 풀었다")
            continue
        center = (place.x_mm, place.y_mm)
        spots.append(Spot(table.servo_deg, place.x_mm, place.y_mm, place.yaw_deg % 90.0))
        say(
            f"축 재기 {k}: 서보 {table.servo_deg:.1f}°, 탑 ({place.x_mm:.1f}, {place.y_mm:.1f}) mm"
            f" {place.yaw_deg % 90.0:.2f}°, 윗면 {place.top_mm:.1f} mm"
        )
    if len(spots) < 3:
        return None
    found = solve_axis(spots)
    say(
        f"돌림판의 축 ({found.axis_mm[0]:.1f}, {found.axis_mm[1]:.1f}) mm, 도는 쪽 {found.sign:+d},"
        f" 탑 ({found.tower_mm[0]:.1f}, {found.tower_mm[1]:.1f}) mm."
        f" 맞지 않는 양 {found.left_mm:.1f} mm, {found.left_deg:.2f}°"
    )
    return found


def unseen_tower(place: TowerPlace) -> SceneSet:
    """아직 못 본 탑을 덮는 덩어리 (탑 좌표): 축을 재러 가는 길이 여기를 피한다."""
    high = UNSEEN_LAYERS * td.LAYER_MM
    x, y = (v / MM for v in place.center)
    pose = Pose(xyz_mm=[x, y, high / 2], quat_xyzw=[0.0, 0.0, 0.0, 1.0])
    box = Box(pose=pose, size_mm=[UNSEEN_MM, UNSEEN_MM, high])
    return SceneSet(group=TOWER, boxes={f"{TOWER}/덩어리": box})


# ---- 보기와 답 ----


class TurnedSight:
    """실물 카메라의 장을 탑 좌표로 (`tool_sight.Sight`를 감싼다)."""

    def __init__(self, sight: Any, table: Table) -> None:
        self.sight, self.table = sight, table

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sight, name)

    def exposure(self, us: float, gain: float = GAIN) -> None:
        self.sight.exposure(us, gain)

    def shots(self, count: int, tag: str) -> Shots:
        shots = self.sight.shots(count, tag)
        back = np.linalg.inv(self.table.at().matrix())
        return replace(shots, T_cam=back @ shots.T_cam)


AROUND_MM = 55.0
"""인식이 볼 곳: 탑 가운데에서 이만큼 벗어난 자리의 블록까지"""
TALLEST = 17
CAMERA_SIDE_DEG = (-132.0, -120.0, -144.0, -108.0, -156.0)
"""탑에서 보아 카메라가 서기 좋은 쪽 (셀, 로봇이 있는 쪽)"""


def to_look_at(place: TowerPlace, turn: Turn, thick_mm: float) -> SceneState:
    """인식에 알려 줄 볼 곳: 탑 둘레를 맨 위에 네 층을 더 얹은 높이까지 덮는 블록들 (셀)."""
    x, y = (v / MM for v in place.center)
    blocks = []
    for z in (0.5 * thick_mm, (TALLEST - 3) * thick_mm):
        for dx, dy in ((AROUND_MM, 0), (-AROUND_MM, 0), (0, AROUND_MM), (0, -AROUND_MM)):
            at = turn.out(bus.Pose(xyz_mm=[x + dx, y + dy, z], quat_xyzw=[0.0, 0.0, 0.0, 1.0]))
            blocks.append(
                SceneBlock(
                    id=len(blocks),
                    pose=Pose(xyz_mm=list(at.xyz_mm), quat_xyzw=list(at.quat_xyzw)),
                    sigma_mm=10.0,
                    sigma_deg=10.0,
                    shape="unknown",
                    shape_from="none",
                    seen=0,
                    last_seen_ms=0,
                )
            )
    return SceneState(t_ms=0, blocks=blocks)


def in_tower_frame(seen: Seen, turn: Turn) -> tuple[Seen, int]:
    """본 것을 탑 좌표로. 판보다 낮은 블록(책상에 떨어진 것)은 탑의 것이 아니라 뺀다: 뺀 수도 낸다."""

    def back(pose: Pose) -> Pose:
        p = turn.back(to_bus_pose(pose))
        return Pose(xyz_mm=list(p.xyz_mm), quat_xyzw=list(p.quat_xyzw))

    blocks = [b.model_copy(update={"pose": back(b.pose)}) for b in seen.blocks]
    above = [b for b in blocks if b.pose.xyz_mm[2] > 0.0]
    camera = None if seen.camera is None else back(seen.camera)
    return seen.model_copy(update={"blocks": above, "camera": camera}), len(blocks) - len(above)


class OnTable:
    """돌림판에 올린 탑의 답 (`push_tower.QuickAnswers`에 섞는다): 자세를 옮길 때 판의 각까지 정하고, 막히면 같은 일을 하는 다른 자세로
    해 본다."""

    station: Station
    say: Callable[[str], None]
    stand: Callable[[str, Pose], Pose] | None = None
    """물기 자세(이름, 도구 끝점)로 갈 때 탑을 재러 설 끝점 (`push_tower.ToolArm.stand_for`). 재지 않는 판이면 None이다"""

    def answer(self, q: Any) -> Any:
        if not isinstance(q, PlaceTower):
            return super().answer(q)  # type: ignore[misc]
        self.place = TowerPlace(
            center=(q.center_mm[0] * MM, q.center_mm[1] * MM),
            yaw=math.radians(q.yaw_deg),
            layers=self.params.tower.layers,  # type: ignore[attr-defined]
        )
        return self.station.put(self.place)

    def look(self, q: Look) -> Seen:
        turn = self.station.robot.table.at()
        thick = self.params.block.thickness / MM  # type: ignore[attr-defined]
        q = q.model_copy(update={"scene": to_look_at(self.station.place, turn, thick)})
        seen, dropped = in_tower_frame(super().look(q), turn)  # type: ignore[misc]
        if dropped:
            self.say(f"{q.view}: 책상에 떨어진 블록 {dropped}개는 뺐다")
        return seen

    def arms(self, side_deg: float) -> Iterator[Callable[..., list[list[float]]]]:
        """탑의 side_deg 쪽(탑 좌표)을 볼 때 쓸 IK들: 그쪽이 팔 앞에 오게 판을 돌려 둔 각마다 하나다."""
        robot = self.station.robot
        for camera_deg in CAMERA_SIDE_DEG:
            yield partial(robot.ik_at, wrap(camera_deg - side_deg))

    def forms(self, name: str) -> Iterator[Pose]:
        """그 이름의 자세를 차례로 넣으며, 그때의 도구 끝점을 탑 좌표로 낸다 (`tower_look.QuickGame.forms`). 물기 자세는 탑을 재러 물러설 수 있는
        꼴부터다: 첫 꼴이 관절 한계에 붙어 있으면 재지 못하고 믿는 자리로 가서 문다 (12-27: 5 ~ 7층)."""
        ways = list(range(self.station.ways(name)))
        if self.stand is not None and name.startswith(GRAB):
            stand = partial(self.stand, name)
            ways.sort(key=lambda k: not self.station.reaches(name, k, stand))
        for k in ways:
            q_deg = self.station.use(name, k)
            if q_deg is not None:
                yield from_bus_pose(self.station.robot.fk(q_deg))

    def dry_grab(self, name: str, steps: list[Any]) -> str:
        opened = self.params.extract.open / MM  # type: ignore[attr-defined]
        found, why = self.station.robot.path(bus.NamedGoal(name=name), fingers_mm=opened)
        if not found.found:
            return why or "길이 없다"
        return self.dry(Named(name=name), opened, steps)  # type: ignore[attr-defined]


def true_turn(drive: FakeDrive) -> Turn:
    """리허설의 판이 정말로 돌아 있는 각과 정말 있는 축·높이: 참 탑 좌표와 셀을 바꾼다. 책상에 붙은 것(도구를 걸쳐 둔 통)을 가짜 세상에서
    그리고 따질 때 쓴다 (`tool_sight.ToolWorld.desk`)."""
    return Turn(drive.axis_mm, drive.high_mm, drive.true_deg - drive.zero_deg)


class TableError:
    """리허설: 팔이 벗어나 서는 것(`ArmError`)에, 판의 축·각·높이를 틀리게 아는 것을 더한다. 탑 좌표로 말하는 `ArmError`처럼 쓴다."""

    def __init__(self, arm: ArmError, table: Table, drive: FakeDrive) -> None:
        self.arm, self.table, self.drive = arm, table, drive

    @property
    def tilt(self) -> F:
        return self.arm.tilt

    @property
    def always(self) -> F:
        return self.arm.always

    def motion(self, T: F) -> F:
        """팔 셈의 자세 T(탑 좌표)에 섰을 때, 셈한 것을 정말 있는 자리로 옮기는 4×4 (탑 좌표)."""
        believed = self.table.at().matrix()
        return (
            np.linalg.inv(true_turn(self.drive).matrix()) @ self.arm.motion(believed @ T) @ believed
        )

    def true(self, T: F) -> F:
        return self.motion(T) @ T

    def at(self, T: F) -> F:
        return self.true(T)[:3, 3] - T[:3, 3]
