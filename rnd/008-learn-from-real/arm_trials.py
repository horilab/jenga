"""실물 팔이 제 움직임의 값을 스스로 해 보고, 재고, 고쳐 간다 (갈래 008).

한 번의 시도는 컨트롤러의 "시험 값"(horibot 0042의 `--trial`과 순서의 `trial` 단계: 그 실행에만 쓰이고 끝나면 되돌아간다) 한 묶음으로
정한 움직임을 한 번 하는 것이다. 그 기록에서 벗어남, 떨림, 서 있을 때 움직임, 자리 잡는 시간을 재서 점수를 매기고, 관절마다 점수를
가우시안 프로세스로 배워 다음에 해 볼 값을 고른다. 시도는 모두 `trials.jsonl`에 쌓이고, 다음에 띄우면 거기서 이어 배운다.

이것은 100 Hz로 목표를 고치는 정책(`arm_motion.py`)이 아니다. 컨트롤러가 받는 값(게인, 불감대, 앞당김, 처짐 보정)을 상황(느린 밀기,
작은 걸음, 가만히 서기)마다 고르는 것까지다. 찾은 값을 로봇 설정에 넣는 일도 하지 않는다: 사람이 결과를 보고 정한다.

    python arm_trials.py real --script slow-push --joints j1,j2,j3,j4 --budget 28   # 실물. 사람이 곁에 있을 때만
    python arm_trials.py real --script slow-push --look                              # 움직이지 않고 길과 서보 상태만 본다
    python arm_trials.py stop                                                        # 다른 창에서: 도는 팔을 감속해 세운다
    python arm_trials.py dry --joints j1,j2,j3,j4 --budget 14                        # 가짜 팔: 고리가 도는지만 본다
    python arm_trials.py script --out <파일>                                         # 묶음 판의 순서를 파일로 써 본다
    python arm_trials.py show [--folder <폴더>]

순서는 둘 가운데 하나다. `slow-push`는 이 파일이 만드는 묶음 판이다: 한 판에 시도 여덟(하나는 늘 지금 값)이 들어 한 시도가 20초쯤이다.
`data/scripts/...toml`은 파이에 이미 있는 순서이고, 한 판이 시도 하나다 (`arm.toml`은 한 번에 160초쯤).
"""

import argparse
import codecs
import csv
import dataclasses
import hashlib
import importlib.util
import io
import itertools
import json
import math
import queue
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import track
from numpy.typing import NDArray
from scipy.linalg import solve_triangular

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "build" / "008").is_dir())
HORIBOT = ROOT.parent / "horibot"
REAL, DRY = ROOT / "build/008/motion-real", ROOT / "build/008/motion-dry"
REAL_RUNS = ROOT / "build/008/real-motion-runs.json"
F = NDArray[np.float64]
Values = dict[str, float]
"""시험 값 한 묶음: "j3:p_gain" → 20, 실행 루프 값은 관절 없이 "lead_s" → 0.1"""

# ---- 파이의 자리: 이 PC에서 확인할 수 없는 것은 모두 여기 있다 (실물 전에 파이에서 확인한다) ----

PI = "hori1"
"""ssh 설정의 이름"""
PI_RELEASE = "/opt/horilab/current"
PI_PROGRAM = "./horibot-controller"
PI_RECORDS = "/var/lib/horilab/records"
PI_PORT = "/dev/serial/by-id/usb-1a86_*"
"""서보 어댑터. 껍데기가 푼다: 둘이 맞으면 컨트롤러가 명령을 못 읽고 움직이기 전에 끝난다"""
PI_SCRIPTS = "/tmp/arm-trials"
"""묶음 판의 순서를 보내 두는 자리"""
SSH = ["ssh", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]


# ---- 바꿀 수 있는 값 (crates/controller/src/trial.rs가 받는 이름과 범위. 시험이 그 파일과 견준다) ----


@dataclass(frozen=True)
class Knob:
    low: float
    high: float
    whole: bool = False
    """정수만 (서보 레지스터)"""
    joint: bool = True
    """관절마다의 값 (아니면 실행 루프 하나)"""
    command: bool = False
    """실행 명령으로만 받는다 (순서의 trial 단계에서는 받지 않는다)"""
    over: bool = False
    """가장 작은 값은 받지 않는다 (0 초과)"""


KNOBS = {
    "p_gain": Knob(16, 64, whole=True),
    "d_gain": Knob(32, 96, whole=True),
    "i_gain": Knob(0, 4, whole=True),
    "min_starting_torque": Knob(0, 80, whole=True),
    "dead_zone": Knob(0, 3, whole=True),
    "lead_s": Knob(0, 0.3, joint=False),
    "sag_gain_per_s": Knob(0, 5, joint=False),
    "sag_breakaway_deg_s": Knob(0, 30, joint=False),
    "lead_fast_s": Knob(0, 0.3, command=True),
    "lead_slow_deg_s": Knob(0, 30, joint=False, command=True, over=True),
    "max_speed_deg_s": Knob(0, 45, command=True, over=True),
    "max_acceleration_deg_s2": Knob(0, 90, command=True, over=True),
    "max_jerk_deg_s3": Knob(0, 450, command=True, over=True),
}
"""`dead_zone`은 + 쪽과 - 쪽(`dead_zone_positive`, `dead_zone_negative`)을 같이 바꾼다"""
DEFAULT_KNOBS = [
    "p_gain",
    "d_gain",
    "min_starting_torque",
    "dead_zone",
    "lead_s",
    "sag_gain_per_s",
    "sag_breakaway_deg_s",
]
JOINTS: tuple[str, ...] = ("j1", "j2", "j3", "j4", "j5", "j6")


def trial_words(values: Values, in_script: bool = False) -> list[str]:
    """컨트롤러가 받는 글 (`j3:p_gain=20`). 모르는 이름과 범위 밖의 값은 여기서 막는다."""
    out: list[str] = []
    for key, value in sorted(values.items()):
        joint, _, name = key.rpartition(":")
        knob = KNOBS.get(name)
        if knob is None:
            raise ValueError(f"컨트롤러가 받는 이름이 아니다: {key}")
        if knob.joint != bool(joint) or (joint and joint not in JOINTS):
            raise ValueError(f"관절을 {'적는다' if knob.joint else '적지 않는다'}: {key}")
        if in_script and knob.command:
            raise ValueError(f"순서 안에서는 바꿀 수 없다 (실행 명령으로만): {key}")
        inside = knob.low <= value <= knob.high and not (knob.over and value <= knob.low)
        if not math.isfinite(value) or not inside or (knob.whole and value != round(value)):
            raise ValueError(f"{key}는 {knob.low:g} ~ {knob.high:g}다: {value}")
        text = f"{round(value)}" if knob.whole else f"{value:.4g}"
        both = ("dead_zone_positive", "dead_zone_negative") if name == "dead_zone" else (name,)
        out += [f"{joint}:{n}={text}" if joint else f"{n}={text}" for n in both]
    return out


def robot_text() -> str:
    return (HORIBOT / "data/robot.toml").read_text(encoding="utf-8")


def present(
    joints: Iterable[str],
    knobs: Iterable[str] = tuple(DEFAULT_KNOBS),
    script: str = "slow-push",
    text: str = "",
) -> Values:
    """지금 팔이 쓰는 값 (로봇 설정). 묶음 판은 팔꿈치가 균형 자세라 지금의 팔은 거기서 J3의 균형 게인을 쓴다. 시험 값을 주면
    컨트롤러가 그 전환을 끄므로, 견줄 "지금 값"에도 그 게인을 적어 넣는다."""
    robot = tomllib.loads(text or robot_text())
    loop = robot["run_loop"]
    out: Values = {}
    for name in knobs:
        if not KNOBS[name].joint:
            out[name] = float(loop.get(name, 0.0))
            continue
        for joint in joints:
            j = robot["joints"][joint]
            registers = {**robot["models"][j["model"]]["registers"], **j.get("registers", {})}
            if script == "slow-push":
                registers.update(j.get("balance", {}).get("registers", {}))
            if KNOBS[name].command:
                value = j.get(name, loop.get(name, loop["lead_s"]))
            elif name == "dead_zone":
                value = registers.get("dead_zone_positive", 1)  # 메모리 표의 초기값
            else:
                value = registers.get(name, 0)
            out[f"{joint}:{name}"] = float(value)
    return out


# ---- 묶음 판: 한 순서에 시도 여럿 ----

PUSH_FROM = {"j1": -46.5, "j2": 56.0, "j3": 120.0, "j4": 183.7}
PUSH_TO = {"j1": -41.5, "j2": 51.0, "j3": 127.0, "j4": 188.7}
"""탑 10층을 왼쪽에서 밀던 자세(horibot의 `elbow-balance.toml`) 둘레. 관절 넷이 같이 1.4 ~ 2°/s로 간다"""
STAND = {"j1": -44.0, "j2": 54.1, "j3": 123.5, "j4": 186.0}
"""서서 사진을 찍듯 버티는 자리: 팔꿈치에 걸리는 무게가 0에 가까운 자세"""
SLOW, SMALL, QUICK = 6.6667, 25.0, 50.0
"""빠르기 [%]: 느린 밀기 2°/s, 작은 걸음, 자리 옮기기 15°/s"""
STEP_DEG, STEPS = 0.25, 3
"""작은 걸음: 관절마다 0.25° (손끝에서 1 mm 안팎, 어림)"""


@dataclass
class Piece:
    """시도 하나. 상황마다 다른 값이면 `by_kind`에 상황 → 값을 적는다."""

    role: str
    values: Values
    by_kind: dict[str, Values] | None = None
    first: int = 0
    last: int = 0
    """묶음 판에서 이 시도의 단계 번호 (1부터)"""


def move_text(pose: str | dict[str, float], percent: float | None = None) -> str:
    where = (
        f'"{pose}"'
        if isinstance(pose, str)
        else "{ " + ", ".join(f"{k} = {v:.2f}" for k, v in pose.items()) + " }"
    )
    return f"move = {where}" + (f"\nspeed_percent = {percent}" if percent else "")


def kind_of(degrees: float, seconds: float) -> str | None:
    """관절 하나의 움직임이 어떤 상황인가: 작은 걸음, 느리게/빠르게 +쪽/-쪽. 1초가 안 되는 큰 움직임은 점수를 매기지 않는다."""
    if abs(degrees) <= 0.7:
        return "step"
    if seconds < 1.0:
        return None
    pace = "slow" if abs(degrees) / seconds <= 4.5 else "fast"
    return pace + ("+" if degrees > 0 else "-")


def compose(pieces: list[Piece], joints: list[str]) -> str:
    """시도들을 한 순서로 잇는다. 쉬는 자세에서 떠나 쉬는 자세로 돌아온다. 길은 `elbow-balance.toml`의 것이다: 홈 자세를 거치지
    않아 로봇 왼쪽의 탑 자리를 지나지 않는다."""
    steps = [move_text("rest_above"), move_text({"j2": 30.0})]
    steps.append(move_text({**PUSH_FROM, "j3": 117.5, "j5": 50.0, "j6": 0.0}))
    steps.append(move_text(PUSH_FROM))

    def write(piece: Piece, phase: str) -> None:
        if phase and piece.by_kind is None:
            return
        values = dict(piece.values)
        for joint in joints if piece.by_kind else ():
            kind = phase or "push"
            if kind in ("push", "pull"):
                way = (PUSH_TO[joint] - PUSH_FROM[joint]) if joint in PUSH_TO else 0.0
                kind = "slow+" if way * (1 if kind == "push" else -1) > 0 else "slow-"
            own = (piece.by_kind or {}).get(kind, {})
            values.update({k: v for k, v in own.items() if k.startswith(f"{joint}:")})
        words = ", ".join(f'"{w}"' for w in trial_words(values, in_script=True))
        steps.append(f"trial = [{words}]")

    for piece in pieces:
        piece.first = len(steps) + 1
        write(piece, "")
        steps.append("hold_s = 0.8")
        steps.append(move_text(PUSH_TO, SLOW))
        write(piece, "still")
        steps.append("hold_s = 2.2")
        write(piece, "pull")
        steps.append(move_text(PUSH_FROM, SLOW))
        write(piece, "still")
        steps.append("hold_s = 2.2")
        write(piece, "step")
        for n in range(1, STEPS + 1):
            way = {j: math.copysign(STEP_DEG, PUSH_TO[j] - PUSH_FROM[j]) for j in PUSH_TO}
            steps.append(move_text({j: PUSH_FROM[j] + n * way[j] for j in PUSH_TO}, SMALL))
            steps.append("hold_s = 0.8")
        steps.append(move_text(STAND, QUICK))
        write(piece, "still")
        steps.append("hold_s = 2.5")
        steps.append(move_text(PUSH_FROM, QUICK))
        piece.last = len(steps)
    steps.append("trial = []")
    away = {"j1": -55.0, "j2": 30.0, "j3": 154.0, "j4": 329.0, "j5": 0.0, "j6": 0.0}
    steps += [move_text(away), move_text("rest_above"), move_text("rest")]
    steps.append('pause = "아래팔이 선반에 앉았으면 (다음에 토크를 끈다)"')
    steps.append("release = true")
    head = (
        "# 갈래 008의 arm_trials.py가 만든 순서: 느린 밀기, 작은 걸음, 서서 버티기를 시험 값마다 한 번씩 한다.\n"
        "# 준비: 로봇 오른쪽과 앞의 책상 위를 비운다. 그리퍼는 비워 둔다. 떨림이 점점 커지면 세운다 (게임패드 B, Enter).\n"
        'name = "팔이 스스로 고르기: 느린 밀기와 버티기"\n'
        'joints = ["j1", "j2", "j3", "j4", "j5", "j6"]\nspeed_percent = 50\nstart = "rest"\n'
    )
    return head + "".join(f"\n[[steps]]\n{step}\n" for step in steps)


def steps_of(text: str) -> list[dict[str, Any]]:
    return list(tomllib.loads(text)["steps"])


def move_seconds(
    start: dict[str, float], goal: dict[str, float], percent: float, robot: dict[str, Any]
) -> tuple[float, float]:
    """관절 이동의 (걸리는 시간, 빨라지는 데 드는 시간) [s]. 가장 오래 걸리는 관절이 정한다 (horibot 0032의 저크 제한)."""
    loop, longest = robot["run_loop"], (0.0, 0.0)
    for joint, angle in goal.items():
        own = robot["joints"][joint]
        v, a, jerk = (
            own.get(k, loop[k]) * percent / 100
            for k in ("max_speed_deg_s", "max_acceleration_deg_s2", "max_jerk_deg_s3")
        )
        far, ramp = abs(angle - start[joint]), v / a + a / jerk
        if far >= v * ramp:
            longest = max(longest, (far / v + ramp, ramp))
        elif far > 0:
            half = max(math.sqrt(far * ramp / v), 2 * (far / (2 * jerk)) ** (1 / 3))
            longest = max(longest, (2 * half, half))
    return longest


def walk(text: str, robot: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, float], float]]:
    """순서의 단계마다 (단계, 끝난 뒤의 자세, 걸리는 시간 [s])."""
    script = tomllib.loads(text)
    names = {
        k.removesuffix("_deg"): dict(zip(JOINTS, v, strict=True))
        for k, v in robot["poses"].items()
        if k.endswith("_deg")
    }
    at = dict(names["rest"])
    out: list[tuple[dict[str, Any], dict[str, float], float]] = []
    for step in script["steps"]:
        seconds = float(step.get("hold_s", 0.0))
        if "move" in step:
            pose = step["move"]
            goal = names[pose] if isinstance(pose, str) else pose
            percent = step.get("speed_percent", script.get("speed_percent", 100))
            seconds = move_seconds(at, goal, percent, robot)[0]
            at = {**at, **goal}
        out.append((step, at, seconds))
    return out


def script_seconds(text: str) -> float:
    """한 판에 걸리는 시간의 셈 [s]: 움직이기와 버티기, 토크를 켠 뒤의 1초. 사람이 누르기를 기다리는 시간은 없다."""
    return 1.0 + sum(s for _, _, s in walk(text, tomllib.loads(robot_text())))


# ---- 파이에 보내는 글 (만들기만 한다. 부르는 것은 RealArm이다) ----


def plain(path: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", path) or ".." in path:
        raise ValueError(f"받지 않는 이름이다: {path}")
    return path


def run_command(script: str, values: Values, go: bool = True, gamepad: bool = True) -> str:
    """파이에서 순서를 한 번 돌리는 명령. `go`가 아니면 움직이지 않고 길 검사와 서보 상태만 본다."""
    words = ["run", "--script", plain(script), "--records", PI_RECORDS]
    for word in trial_words(values):
        words += ["--trial", word]
    if not gamepad:
        words.append("--no-gamepad")
    if go:
        words.append("--yes")
    return f"cd {PI_RELEASE} && {PI_PROGRAM} {shlex.join(words)} --port {PI_PORT}"


def send_command(name: str) -> str:
    return f"mkdir -p {PI_SCRIPTS} && cat > {PI_SCRIPTS}/{plain(name)}"


def fetch_command(name: str) -> str:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[A-Za-z0-9_-]+", name):
        raise ValueError(f"실행 기록의 이름이 아니다: {name}")
    return f"tar -C {PI_RECORDS}/run -czf - {name}"


REST = (-55, 52, 154, 329, 17.5, 0)
"""쉬는 자세의 서보 각 (로봇 설정의 rest_deg)"""


class Watch:
    """파이의 화면 글을 읽어, 아래팔이 선반에 앉았는지 묻는 멈춤에서 읽은 각이 쉬는 자세일 때만 Enter를 보내라고 한다. 움직이거나
    버티는 동안의 Enter는 정지라서, 그 물음을 보기 전에는 보내지 않는다."""

    def __init__(self) -> None:
        self.asked = False

    def hear(self, line: str) -> bool:
        if "누를 차례:" in line:
            self.asked = "선반에 앉았으면" in line
            return False
        found = re.search(r"누를 차례 \| j1~j6((?: -?\d+){6})", line)
        if not self.asked or not found:
            return False
        angles = [float(v) for v in found.group(1).split()]
        if any(abs(a - r) > 3 for a, r in zip(angles, REST, strict=True)):
            return False
        self.asked = False
        return True


class ArmStopped(Exception):
    """순서가 기록을 남기지 못하고 끝났다 (명령이 막혔거나 연결이 끊겼다)."""


class RealArm:
    """실물 팔: 이 PC의 ssh로 파이의 실행 명령을 부르고, 기록 폴더를 받아 온다."""

    source = "real"

    def __init__(self, folder: Path, gamepad: bool, stop: Path) -> None:
        self.folder, self.gamepad, self.stop = folder / "records", gamepad, stop
        self.folder.mkdir(parents=True, exist_ok=True)

    def run(self, script: str, values: Values, go: bool = True) -> Path:
        if "\n" in script:
            name = f"slow-push-{time.strftime('%Y%m%d-%H%M%S')}.toml"
            (self.folder / name).write_text(script, encoding="utf-8", newline="\n")
            sent = subprocess.run(
                [*SSH, PI, send_command(name)], input=script.encode(), capture_output=True
            )
            if sent.returncode:
                raise ArmStopped(f"순서를 보내지 못했다: {sent.stderr.decode(errors='replace')}")
            script = f"{PI_SCRIPTS}/{name}"
        lines = self.drive(run_command(script, values, go, self.gamepad))
        if not go:
            return self.folder
        found = [re.search(r"기록: (\S+)$", line.strip()) for line in lines]
        names = [Path(m.group(1)).name for m in found if m]
        if not names:
            raise ArmStopped("기록을 남기지 못했다: " + " / ".join(lines[-4:]))
        packed = subprocess.run([*SSH, PI, fetch_command(names[-1])], capture_output=True)
        if packed.returncode:
            raise ArmStopped(f"기록을 받지 못했다 (파이의 {PI_RECORDS}/run/{names[-1]})")
        with tarfile.open(fileobj=io.BytesIO(packed.stdout)) as tar:
            tar.extractall(self.folder, filter="data")
        return self.folder / names[-1]

    def drive(self, command: str) -> list[str]:
        """명령을 띄우고 화면 글을 그대로 보인다. 멈춤 파일이 생기거나 Ctrl+C면 Enter를 보내 감속해 세운다.

        그 Enter는 움직이거나 버티는 동안("지켜보기")에만 정지다. 사람이 누르기를 기다리는 자리에서는 "다음"이라, 시작 물음에서는
        버려지고 선반 물음에서는 팔이 들려 있어도 토크를 끄게 한다. 그래서 그 자리에서는 보내지 않고 기억해 두었다가, 움직이기
        시작하면 그때 보낸다 (상태 줄은 0.5초마다 온다)."""
        process = subprocess.Popen(
            [*SSH, "-tt", PI, command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # Ctrl+C가 ssh까지 끊으면 팔을 세우라는 Enter를 보낼 길이 없어진다
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )
        assert process.stdin and process.stdout
        keys, screen = process.stdin, process.stdout
        heard: queue.Queue[bytes | None] = queue.Queue()

        def listen() -> None:
            while chunk := screen.read1(4096):  # type: ignore[attr-defined]
                heard.put(chunk)
            heard.put(None)

        def press() -> None:
            try:
                keys.write(b"\n")
                keys.flush()
            except OSError:
                pass  # 이미 끝났다

        threading.Thread(target=listen, daemon=True).start()
        decode = codecs.getincrementaldecoder("utf-8")("replace").decode
        watch, lines, left = Watch(), list[str](), ""
        wanted = sent = moving = (
            False  # 멈추라고 했다, 정지 Enter를 보냈다, 마지막 상태 줄이 "지켜보기"였다
        )
        while True:
            try:
                wanted = wanted or self.stop.exists()
                if wanted and moving and not sent:
                    sent = True
                    press()
                chunk = heard.get(timeout=0.2)
                if chunk is None:
                    break
                *whole, left = re.split(r"[\r\n]+", left + decode(chunk))
                for line in filter(None, (w.replace("\x07", "").strip() for w in whole)):
                    status = "지켜보기 (" in line or "누를 차례 |" in line
                    if status or "누를 차례:" in line:
                        moving = "지켜보기 (" in line
                    if not status:
                        lines.append(line)
                        print(f"  파이| {line}", flush=True)
                    if watch.hear(line):
                        press()
            except queue.Empty:
                continue
            except KeyboardInterrupt:
                wanted = True
        process.wait()
        return [*lines, left] if left else lines


# ---- 기록 읽기: 위험 신호와 점수 ----

HOT_C = 45
"""서보의 1초 가운데 값이 여기 닿으면 끝낸다 (로봇 설정의 알림 기준)"""
VOLTAGE_BIT = 1
"""서보 상태의 전압 비트. 전원이 잠깐 내려간 알림이라 여기서는 세지 않는다 (컨트롤러가 따로 알린다)"""


def metrics_tool() -> Any:
    """horibot의 지표 도구(`tools/run_metrics.py`)를 그대로 쓴다. 옆 레포에는 아무것도 쓰지 않는다 (__pycache__도)."""
    if "run_metrics" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "run_metrics", HORIBOT / "tools/run_metrics.py"
        )
        assert spec and spec.loader
        tool = importlib.util.module_from_spec(spec)
        sys.modules["run_metrics"] = tool
        before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            spec.loader.exec_module(tool)
        finally:
            sys.dont_write_bytecode = before
    return sys.modules["run_metrics"]


def dangers(folder: Path) -> list[str]:
    """실행 기록에서 더 돌리면 안 되는 신호: 고장, 서보 보호, 과열, 통신 실패, 되돌리지 못한 시험 값, 중간에 선 판."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    out: list[str] = []
    if meta.get("end") != "done":
        out.append(f"순서를 마치지 못했다: {meta.get('end')} ({meta.get('result')})")
    restored = (meta.get("trial") or {}).get("restored")
    if restored not in (None, True):
        out.append(f"시험 값을 되돌리지 못했다: {restored}")
    for servo, link in (meta.get("link_stats") or {}).items():
        lost = link["no_reply"] + link["bad_reply"]
        if link["consecutive_failures"] >= 2 or lost >= 5:
            out.append(f"서보 {servo} 통신 실패 {lost}번")
    if not (folder / "samples.csv").exists():
        return [*out, "박자 기록이 없다"]
    with (folder / "samples.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        column = {name: k for k, name in enumerate(next(reader))}
        rows = list(reader)
    if not rows:
        return [*out, "박자 기록이 비어 있다"]

    def read(name: str) -> NDArray[np.int64]:
        return np.array([int(row[column[name]]) for row in rows])

    if (read("mode") == 9).any():
        out.append("실행 루프가 고장으로 섰다")
    for joint in meta["joints"]:
        status = read(f"{joint}_status") & ~VOLTAGE_BIT
        if ((status[1:] != 0) & (status[:-1] != 0)).any():
            out.append(f"{joint} 서보 보호 신호 (상태 {int(status.max())})")
        heat = read(f"{joint}_temperature")
        middle = [np.median(heat[i : i + 101]) for i in range(0, max(1, len(heat) - 100), 101)]
        if max(middle) >= HOT_C:
            out.append(f"{joint} 온도 {max(middle):.0f}°C")
    return out


COSTS: dict[str, dict[str, float]] = {
    "moving": {
        "off_ticks": 4.0,  # 움직이는 동안 |읽은 자리 − 노린 자리|의 평균
        "shake_ticks": 0.5,  # 그 차이에서 5 ~ 15 Hz만 남긴 것의 RMS
        "sway_ticks": 1.0,  # 고르게 가는 동안 1.2 ~ 12 Hz에서 가장 센 흔들림의 크기 (run_metrics)
        "stalls_per_s": 1.0,  # 섰다 뛰기 (run_metrics)
        "start_s": 0.5,  # 출발 지연 (run_metrics)
        "settle_s": 1.0,  # 멈춘 뒤 1칸 안에 들기까지 (run_metrics)
        "past_ticks": 2.0,  # 움직이던 쪽으로 넘친 양
        "move_s": 10.0,  # 걸린 시간
    },
    "step": {
        "off_ticks": 1.0,  # 걸음 뒤 멈춘 자리 − 노린 자리 (버티기의 뒤쪽 반)
        "settle_s": 0.5,
        "past_ticks": 1.0,
    },
    "still": {
        "off_ticks": 1.0,  # 자리 잡은 뒤 |읽은 자리 − 노린 자리|의 가운데 값
        "moved_ticks_per_s": 2.0,  # 서 있어야 하는데 움직인 칸 수
        "shake_ticks": 0.5,
        "hunting_ticks": 1.0,  # 오간 폭 (run_metrics)
    },
}
"""벌점 1점이 되는 크기. 점수는 −(지표 ÷ 이 크기)의 합이고, 한 지표의 벌점은 WORST까지다. 크기는 0042의 통과 기준(처짐·헌팅 1칸,
넘침 2칸)과 11-29 실물 기록에서 나온 크기에 맞췄다: 무엇을 얼마나 쳐줬는지는 기록의 `terms`에 지표마다 남는다"""
WORST = 6.0
WEIGHTS = {"slow+": 1.0, "slow-": 1.0, "step": 1.0, "still": 1.5, "fast+": 0.5, "fast-": 0.5}
"""한 시도의 점수에서 상황의 몫: 사진 찍을 때 서 있기를 조금 더, 빠른 이동을 덜 친다 (젠가에서 중요한 차례)"""


def band_rms(x: Any) -> float:
    """100 Hz 흐름에서 5 ~ 15 Hz만 남긴 것의 RMS (`arm_motion.py`의 떨림과 같은 띠)."""
    x = np.asarray(x, dtype=float)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    f = np.fft.rfftfreq(len(x), 0.01)
    power = np.abs(np.fft.rfft(x)[(f >= 5) & (f <= 15)]) ** 2
    return float(np.sqrt(2 * power.sum()) / len(x))


def reach_m(record: Any, k: int) -> float:
    """그 박자에 손목이 J1 축에서 뻗은 거리 [m] (팔이 뻗은 정도)."""
    robot = tomllib.loads(record.meta.get("robot_toml", ""))
    q = {}
    for joint in ("j2", "j3"):
        own = robot.get("joints", {}).get(joint, {})
        if joint not in record.servos or "zero_raw" not in own:
            return 0.25
        ticks = record.servos[joint].position[k] - own["zero_raw"]
        q[joint] = math.radians(own["pin_deg"] + own["direction"] * ticks * 360 / 4096)
    return abs(0.22 * math.sin(q["j2"]) + 0.18 * math.sin(q["j2"] + q["j3"]))


def score(record: Any, first: int = 0, last: int = 10**9) -> dict[str, dict[str, Any]]:
    """기록(또는 묶음 판의 단계 first ~ last)에서 관절 → 상황 → 점수, 지표, 벌점의 몫. 같은 상황이 여러 번이면 지표를 평균 낸다."""
    tool = metrics_tool()
    t, modes = record.t, record.modes
    found: dict[str, dict[str, list[dict[str, float]]]] = {}
    parts = [
        s
        for s in tool.segments(record.labels)
        if s.number is not None and first <= s.number <= last
    ]
    arm = {name: s for name, s in record.servos.items() if name != tool.GRIPPER}
    errors = {
        n: [p - r for p, r in zip(s.position, s.reference, strict=True)] for n, s in arm.items()
    }

    def note(joint: str, kind: str, row: dict[str, float]) -> None:
        found.setdefault(joint, {}).setdefault(kind, []).append(row)

    for part in parts:
        rows = range(part.start, part.end)
        if part.kind == "hold":
            still = [k for k in rows if modes[k] == tool.HOLDING and t[k] - t[part.start] >= 1.0]
            if not still or t[still[-1]] - t[still[0]] < 0.95:
                continue
            for joint, s in arm.items():
                e = [errors[joint][k] for k in still]
                moved = float(np.abs(np.diff([s.position[k] for k in still])).sum())
                row = {
                    "off_ticks": abs(float(np.median(e))),
                    "moved_ticks_per_s": moved / (t[still[-1]] - t[still[0]]),
                    "shake_ticks": band_rms(e),
                    "hunting_ticks": tool.back_and_forth(e),
                }
                note(joint, "still", row | {"reach": reach_m(record, still[0])})
        if part.kind != "move":
            continue
        moving = [k for k in rows if modes[k] == tool.MOVING]
        if len(moving) < 5:
            continue
        a, b = moving[0], moving[-1]
        seconds = t[b] - t[a]
        stop = list(
            itertools.takewhile(
                lambda k, b=b: modes[k] == tool.HOLDING and t[k] - t[b] <= tool.STOP_S,
                range(b + 1, len(t)),
            )
        )
        for joint, s in arm.items():
            e, ticks = errors[joint], s.reference[min(b + 1, len(t) - 1)] - s.reference[a]
            if abs(ticks) < 2:
                continue  # 이 관절은 서 있었다
            kind = kind_of(ticks * tool.STEP_DEG * s.direction, seconds)
            if kind is None:
                continue
            way = 1 if ticks > 0 else -1
            settle, _ = tool.settling(t, e, s.position, b, stop)
            longest = t[stop[-1]] - t[b] if stop else 0.0
            row = {"reach": reach_m(record, a)}
            row["settle_s"] = min(longest if settle is None else settle, tool.STOP_S)
            row["past_ticks"] = max(0.0, tool.lasting_peak([e[k] * way for k in stop] or [0]))
            if kind == "step":
                after = [e[k] for k in stop if t[k] - t[b] >= longest / 2]
                row["off_ticks"] = float(np.mean(np.abs(after))) if after else 0.0
                note(joint, kind, row)
                continue
            row["off_ticks"] = float(np.mean([abs(e[k]) for k in moving]))
            row["shake_ticks"] = band_rms([e[k] for k in moving])
            row["move_s"] = seconds
            start = tool.start_of_motion(t, s, a, b)
            row["start_s"] = t[start[1]] - t[start[0]] if start else seconds
            steady = tool.steady_part(t, s, a, b, start[1]) if start else None
            if steady is not None:
                row["stalls_per_s"] = tool.count_stalls(s, steady) / (len(steady) * 0.01)
                sway = tool.shake(t, s.position, steady)
                if sway is not None:
                    row["sway_ticks"] = sway[1]
            note(joint, kind, row)
    out: dict[str, dict[str, Any]] = {}
    for joint, kinds in found.items():
        for kind, rows in kinds.items():
            costs = COSTS[kind if kind in COSTS else "moving"]
            mean = {
                k: float(np.mean([r[k] for r in rows if k in r]))
                for k in sorted({k for r in rows for k in r})
            }
            terms = {
                k: round(min(mean[k] / unit, WORST), 4) for k, unit in costs.items() if k in mean
            }
            out.setdefault(joint, {})[kind] = {
                "reward": -sum(terms.values()),
                "terms": terms,
                "metrics": {k: round(v, 4) for k, v in mean.items() if k != "reach"},
                "reach": round(mean["reach"], 3),
                "times": len(rows),
            }
    return out


def total(scores: dict[str, Any], joints: Iterable[str]) -> float:
    """한 시도의 점수: 배우는 관절들의 상황마다 점수 × 상황의 몫의 합."""
    return sum(
        WEIGHTS[kind] * row["reward"] for j in joints for kind, row in scores.get(j, {}).items()
    )


# ---- 배우기 ----

ZONE_START, ZONE_MOST, ZONE_LEAST = 0.12, 0.3, 0.05
"""믿는 구역의 반 폭 (받는 범위에 대한 몫): 지금 가장 믿는 값에서 이 안의 값만 해 본다. 나아지면 1.4배, 아니면 0.7배"""
MAX_DROP = 2.0
"""배운 것으로 보아 지금 가장 믿는 값보다 이만큼(점) 넘게 나쁠 값은 해 보지 않는다"""
SHARED = 0.6
"""상황끼리 닮은 몫 (느리게 갈 때 좋은 값이 서 있을 때도 좋을 만큼)"""
REACH_SCALE = 0.1
"""팔이 뻗은 정도 [m]가 이만큼 다르면 반쯤 남의 일로 본다"""


@dataclass
class Known:
    """관절 하나에서 지금까지 본 것과, 그것으로 맞춘 가우시안 프로세스."""

    names: list[str]
    x: F
    kinds: list[str]
    reach: F
    groups: list[str]
    y: F
    scale: float = 0.3
    size: float = 1.0
    noise: float = 0.3
    undo: F = field(default_factory=lambda: np.zeros((0, 0)))
    """공분산의 촐레스키 인수의 역행렬 (한 번만 푼다)"""
    solved: F = field(default_factory=lambda: np.zeros(0))


def near(a: F, b: F, scale: float) -> F:
    d = a[:, None, :] - b[None, :, :]
    return np.exp(-0.5 * (d**2).sum(-1) / scale**2)


def alike(kinds: list[str], reach: F, kinds2: list[str], reach2: F) -> F:
    same = np.array([[1.0 if a == b else SHARED for b in kinds2] for a in kinds])
    same = same.reshape(len(kinds), len(kinds2))
    return same * np.exp(-0.5 * ((reach[:, None] - reach2[None, :]) / REACH_SCALE) ** 2)


class Learner:
    """관절마다 "값, 상황, 뻗은 정도 → 점수"를 배우고 다음에 해 볼 값을 고른다. 상태는 모두 시도 기록에서 다시 셈한다.

    같은 판의 시도끼리는 온도와 그날의 사정이 같으므로, 판·상황마다 모르는 바탕 점수를 하나씩 두고 그 위의 차이만 배운다. 고르기는
    톰슨 표집이다: 배운 것에서 뽑은 가능한 답 하나마다 가장 좋은 값을 하나 고른다 (모르는 곳은 가끔, 좋은 곳은 자주)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        joints: list[str],
        knobs: list[str],
        now: Values,
        seed: int = 0,
        script: str = "slow-push",
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.joints, self.now, self.script = joints, dict(now), script
        self.loop = [k for k in knobs if not KNOBS[k].joint]
        self.own = {j: [f"{j}:{k}" for k in knobs if KNOBS[k].joint] for j in joints}
        self.rows = [r for r in rows if not r["danger"] and not r.get("by_kind")]
        self.mine = [r for r in self.rows if r["script"] == script]
        self.tried = {self.key(r["values"]) for r in self.mine} | {self.key(self.now)}
        self.seen = len(self.rows)
        self.known = {j: self.learn(j) for j in joints}
        self.radius = self.zone()
        self.center = self.best(caution=1.0)

    def key(self, values: Values) -> str:
        return json.dumps(
            {k: round(values.get(k, v), 6) for k, v in self.now.items()}, sort_keys=True
        )

    def unit(self, names: list[str], many: list[Values]) -> F:
        """값들을 받는 범위의 0 ~ 1로."""
        knobs = [KNOBS[n.rpartition(":")[2]] for n in names]
        return np.array(
            [
                [
                    (v.get(n, self.now[n]) - k.low) / (k.high - k.low)
                    for n, k in zip(names, knobs, strict=True)
                ]
                for v in many
            ]
        ).reshape(len(many), len(names))

    def learn(self, joint: str) -> Known:
        """그 관절의 시도들에 맞춘다. 닮는 폭, 점수의 크기, 잡음은 기록이 가장 그럴듯해지는 것으로 고른다."""
        names = [*self.own[joint], *self.loop]
        seen = [(r, kind, s) for r in self.rows for kind, s in r["scores"].get(joint, {}).items()]
        known = Known(
            names,
            self.unit(names, [r["values"] for r, _, _ in seen]),
            [kind for _, kind, _ in seen],
            np.array([s["reach"] for _, _, s in seen]),
            [f"{r['run']}/{kind}" for r, kind, _ in seen],
            np.array([s["reward"] for _, _, s in seen]),
        )
        if not seen:
            return known
        same = np.array([[a == b for b in known.groups] for a in known.groups], dtype=float)
        base = same @ known.y / same.sum(1)
        spread = max(float(np.var(known.y - base)), 0.05)
        likeness = alike(known.kinds, known.reach, known.kinds, known.reach)
        most, root = -np.inf, np.zeros((0, 0))
        for scale in (0.15, 0.3, 0.6):
            shape = near(known.x, known.x, scale) * likeness
            for size, noise in itertools.product((0.3, 1.0, 3.0), (0.1, 0.3, 1.0)):
                k = spread * (size * shape + noise * np.eye(len(seen)) + 30 * same)
                lower = np.linalg.cholesky(k + 1e-9 * np.eye(len(seen)))
                half = solve_triangular(lower, known.y - known.y.mean(), lower=True)
                fit = float(-0.5 * half @ half - np.log(np.diag(lower)).sum())
                if fit > most:
                    most = fit
                    known.scale, known.size, known.noise = scale, spread * size, spread * noise
                    root = lower
        known.undo = solve_triangular(root, np.eye(len(seen)), lower=True)
        known.solved = known.undo.T @ (known.undo @ (known.y - known.y.mean()))
        return known

    def places(self, joint: str) -> dict[str, float]:
        """이 순서에서 그 관절이 겪는 상황과 그때 뻗은 정도 [m]."""
        seen: dict[str, list[float]] = {}
        for r in self.mine:
            for kind, s in r["scores"].get(joint, {}).items():
                seen.setdefault(kind, []).append(s["reach"])
        if seen:
            return {kind: float(np.mean(v)) for kind, v in seen.items()}
        return dict.fromkeys(("slow+", "slow-", "step", "still"), 0.19)

    def gain(self, joint: str, many: list[Values], only: str = "") -> tuple[F, F]:
        """값들이 지금 값보다 얼마나 나을지 (상황의 몫으로 더한 점수의 차): 기댓값과 공분산. `only`면 그 상황만 본다."""
        known, places = self.known[joint], self.places(joint)
        kinds = [only] if only else list(places)
        weights = np.array([1.0 if only else WEIGHTS[k] for k in kinds])
        reach = np.array([places.get(k, 0.19) for k in kinds])
        x, x0 = self.unit(known.names, many), self.unit(known.names, [self.now])
        to_now = near(x, x0, known.scale)
        mix = float(weights @ alike(kinds, reach, kinds, reach) @ weights)
        cov = known.size * mix * (near(x, x, known.scale) - to_now - to_now.T + 1)
        if not len(known.y):
            return np.zeros(len(many)), cov
        cross = near(x, known.x, known.scale) - near(x0, known.x, known.scale)
        cross = known.size * cross * (weights @ alike(kinds, reach, known.kinds, known.reach))
        half = known.undo @ cross.T
        return cross @ known.solved, cov - half.T @ half

    def zone(self) -> float:
        """믿는 구역의 반 폭: 앞선 묶음마다 지금 값보다 잡음 넘게 나은 시도가 있었으면 넓히고, 없었으면 좁힌다."""
        radius, batch = ZONE_START, list[dict[str, Any]]()
        base = {r["run"]: total(r["scores"], self.joints) for r in self.mine if r["role"] == "now"}
        if not base:
            return radius
        usual = float(np.mean(list(base.values())))
        noise = math.sqrt(
            sum(
                self.known[j].noise * sum(WEIGHTS[k] ** 2 for k in self.places(j))
                for j in self.joints
            )
        )
        tries = [r for r in self.mine if r["role"] == "learn"]
        for r, after in itertools.zip_longest(tries, tries[1:]):
            batch.append(r)
            if after is not None and (after["run"] == r["run"] or len(batch) < 3):
                continue
            best = max(total(b["scores"], self.joints) - base.get(b["run"], usual) for b in batch)
            # 나아진 것이 없어도 여럿 가운데 가장 좋은 차이는 잡음만으로 이만큼 난다
            luck = noise * math.sqrt(2) * math.sqrt(2 * math.log(len(batch) + 1))
            radius *= 1.4 if best > luck else 0.7
            batch = []
        return min(max(radius, ZONE_LEAST), ZONE_MOST)

    def best(self, caution: float) -> Values:
        """해 본 값 가운데 지금 값보다 나을 것으로 가장 믿는 값 (기댓값 − caution × 표준편차). 없으면 지금 값이다."""
        tried = [self.now, *(r["values"] for r in self.mine)][-60:]
        loops = {json.dumps({k: v.get(k, self.now[k]) for k in self.loop}) for v in tried}
        loops.add(json.dumps({k: self.now[k] for k in self.loop}))
        most, chosen = 0.0, dict(self.now)
        for text in sorted(loops):
            loop = json.loads(text)
            together, sure = {**self.now, **loop}, 0.0
            for joint in self.joints:
                own = [
                    {k: v.get(k, self.now[k]) for k in self.own[joint]} for v in [self.now, *tried]
                ]
                mean, cov = self.gain(joint, [{**self.now, **o, **loop} for o in own])
                low = mean - caution * np.sqrt(np.clip(np.diag(cov), 0, None))
                k = int(np.argmax(low))
                sure += float(low[k])
                together.update(own[k])
            if sure > most + 1e-6:
                most, chosen = sure, together
        return chosen

    def policy(self, one: Values, caution: float) -> dict[str, Values]:
        """상황 → 값: 관절마다, 상황 하나만 보고 고른 값. 실행 루프 값은 하나뿐이라 `one`의 것이다. 확실하지 않으면 `one` 그대로."""
        out: dict[str, Values] = {}
        for joint in self.joints:
            own = [{k: r["values"].get(k, self.now[k]) for k in self.own[joint]} for r in self.mine]
            own = [{k: one[k] for k in self.own[joint]}, *own]
            for kind in self.places(joint):
                mean, cov = self.gain(joint, [{**one, **o} for o in own], only=kind)
                # `one`과의 차이의 흩어짐으로 본다
                apart = np.diag(cov) + cov[0, 0] - 2 * cov[0]
                low = mean - mean[0] - caution * np.sqrt(np.clip(apart, 0, None))
                low[0] = 0.0
                out.setdefault(kind, {}).update(own[int(np.argmax(low))])
        return out

    def nudged(self, names: list[str], center: Values) -> Values:
        """가운데 값에서 한둘 또는 셋만 구역 안에서 옮긴 것."""
        out = {n: center[n] for n in names}
        if not names:
            return out
        some = self.rng.choice(len(names), size=self.rng.integers(1, min(3, len(names)) + 1))
        for k in set(some.tolist()):
            knob = KNOBS[names[k].rpartition(":")[2]]
            wide = knob.high - knob.low
            far = max(self.radius * wide, 1.0 if knob.whole else 0.0)  # 정수는 한 칸은 움직인다
            value = center[names[k]] + self.rng.uniform(-far, far)
            least = knob.low + (0.01 * wide if knob.over else 0.0)
            value = min(max(value, least), knob.high)
            out[names[k]] = float(round(value)) if knob.whole else float(f"{value:.3g}")
        return out

    def ask(self, count: int) -> list[Values]:
        """다음에 해 볼 값 `count`묶음. 해 본 묶음은 다시 내지 않는다."""
        loops = [{k: self.center[k] for k in self.loop}]
        loops += [self.nudged(self.loop, self.center) for _ in range(9)] if self.loop else []
        drawn: dict[str, F] = {}
        owns: dict[str, list[Values]] = {}
        for joint in self.joints:
            names = self.own[joint]
            owns[joint] = [{k: self.center[k] for k in names}]
            owns[joint] += [self.nudged(names, self.center) for _ in range(29)] if names else []
            many = [{**self.now, **loop, **own} for loop in loops for own in owns[joint]]
            mean, cov = self.gain(joint, many)
            root = np.linalg.cholesky(
                cov + 1e-6 * (1 + np.trace(cov) / len(many)) * np.eye(len(many))
            )
            draws = mean + self.rng.standard_normal((count, len(many))) @ root.T
            draws[:, mean < mean[0] - MAX_DROP] = -np.inf  # mean[0]은 가운데 값이다
            drawn[joint] = draws.reshape(count, len(loops), len(owns[joint]))
        out: list[Values] = []
        for n in range(count):
            worth = sum(drawn[j][n].max(axis=1) for j in self.joints)
            which = int(np.argmax(worth))
            values = {**self.now, **loops[which]}
            for joint in self.joints:
                values.update(owns[joint][int(np.argmax(drawn[joint][n][which]))])
            for _ in range(500):
                if self.key(values) not in self.tried:
                    break
                for joint in self.joints:
                    values.update(self.nudged(self.own[joint], self.center))
                values.update(self.nudged(self.loop, self.center))
            self.tried.add(self.key(values))
            out.append(values)
        return out


# ---- 가짜 팔: 고리가 도는지 보는 데만 쓴다 ----


class FakeArm:
    """간단한 서보 모형으로 순서를 돌려 실물과 같은 꼴의 기록 폴더를 쓴다. 관성, 정지·운동 마찰, 불감대, 최소 기동 토크, 서보 안의
    PID, 늦은 읽기, 앞당김과 처짐 보정이 있다. 상수는 실물에서 맞추지 않은 어림이다: 여기서 나온 값과 숫자는 실물에 쓰지 않는다."""

    source = "dry"
    SUB = 4

    def __init__(self, folder: Path, seed: int = 0, fault_at: int = 0) -> None:
        self.folder, self.fault_at = folder / "records", fault_at
        self.rng, self.count = np.random.default_rng(seed), 0
        self.text = robot_text()
        self.robot = tomllib.loads(self.text)
        heavy = {"j1": 1.0, "j2": 1.2, "j3": 0.8, "j4": 0.4, "j5": 0.25, "j6": 0.15}
        self.mass = {j: 0.0012 * v for j, v in heavy.items()}
        self.rub = dict(zip(JOINTS, (3.5, 4.0, 4.0, 4.5, 3.0, 2.5), strict=True))
        self.pull = dict(zip(JOINTS, (0.0, 8.0, -1.0, 3.0, 0.5, 0.0), strict=True))

    def registers(self, values: Values) -> dict[str, dict[str, float]]:
        names = ("p_gain", "d_gain", "i_gain", "min_starting_torque", "dead_zone")
        base = present(JOINTS, names, script="")
        return {j: {n: values.get(f"{j}:{n}", base[f"{j}:{n}"]) for n in names} for j in JOINTS}

    def run(self, script: str, values: Values, go: bool = True) -> Path:
        self.count += 1
        text = script if "\n" in script else (HORIBOT / script).read_text(encoding="utf-8")
        folder = self.folder / f"{time.strftime('%Y-%m-%d_%H%M%S')}_fake-{self.count:03d}"
        while folder.exists():
            folder = folder.with_name(folder.name + "x")
        folder.mkdir(parents=True)
        plan = self.plan(text, values)
        broken = self.count == self.fault_at
        if broken:
            plan = plan[: len(plan) // 2]
        raw = {j: self.servo(j, [(row[2][j], row[4], row[1]) for row in plan]) for j in JOINTS}
        header = ["t_s", "step", "mode", "wake_us", "tick_us"]
        fields = "goal position speed load temperature voltage current status torque target".split()
        header += [f"{j}_{f}" for j in JOINTS for f in fields]
        with (folder / "samples.csv").open("w", encoding="utf-8", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(header)
            for k, (label, mode, _, _, _) in enumerate(plan):
                row: list[Any] = [f"{k * 0.01:.3f}", label, mode, 0, 0]
                for j in JOINTS:
                    goal, position, load, target = raw[j][k]
                    status = 32 if broken and j == "j3" and k > len(plan) - 50 else 0
                    row += [goal, position, 0, load, 32, 120, 0, status, 1, target]
                out.writerow(row)
        used = bool(values) or "trial =" in text
        meta = {
            "kind": "run",
            "script_name": tomllib.loads(text)["name"],
            "script": text,
            "robot_toml": self.text,
            "joints": list(JOINTS),
            "trial": {"asked": trial_words(values), "restored": True} if used else None,
            "end": "stopped" if broken else "done",
            "result": "가짜 팔의 과부하" if broken else "순서를 마쳤다",
            "link_stats": {},
        }
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return folder

    def ticks(self, joint: str, angle: float) -> float:
        own = self.robot["joints"][joint]
        return own["zero_raw"] + own["direction"] * (angle - own["pin_deg"]) * 4096 / 360

    def plan(self, text: str, values: Values) -> list[tuple[str, int, dict[str, float], int, Any]]:
        """박자마다 (단계 이름, 상태, 노린 자리 [칸], 단계 번호, 그때의 서보 값과 실행 루프 값)."""
        base = present((), ("lead_s", "sag_gain_per_s"))
        out: list[tuple[str, int, dict[str, float], int, Any]] = []
        at = dict(zip(JOINTS, self.robot["poses"]["rest_deg"], strict=True))
        now = (self.registers(values), {k: values.get(k, v) for k, v in base.items()})
        percent0 = tomllib.loads(text).get("speed_percent", 100)
        for n, (step, after, seconds) in enumerate(walk(text, self.robot), 1):
            if "trial" in step:
                changed = dict(values)
                for word in step["trial"]:
                    name, _, value = word.partition("=")
                    name = name.replace("dead_zone_positive", "dead_zone")
                    if not name.endswith("dead_zone_negative"):
                        changed[name] = float(value)
                now = (self.registers(changed), {k: changed.get(k, v) for k, v in base.items()})
            count = max(1, round(seconds * 100))
            if "move" in step:
                _, ramp = move_seconds(at, after, step.get("speed_percent", percent0), self.robot)
                ramp = max(ramp, 0.02)
                for k in range(1, count + 1):
                    x, whole = k * 0.01, max(seconds, 0.02)
                    peak = 1 / max(whole - ramp, 1e-6)
                    if x < ramp:
                        part = peak * x * x / (2 * ramp)
                    elif x < whole - ramp:
                        part = peak * (x - ramp / 2)
                    else:
                        part = 1 - peak * max(whole - x, 0) ** 2 / (2 * ramp)
                    pose = {
                        j: self.ticks(j, at[j] + (after[j] - at[j]) * min(part, 1)) for j in JOINTS
                    }
                    out.append((f"{n}-move", 1, pose, n, now))
            elif "hold_s" in step or "pause" in step:
                pose = {j: self.ticks(j, after[j]) for j in JOINTS}
                out += [(f"{n}-{'hold' if 'hold_s' in step else 'pause'}", 0, pose, n, now)] * count
            at = after
        return out

    def servo(self, joint: str, plan: list[tuple[float, Any, int]]) -> list[tuple[int, ...]]:
        """관절 하나: (쓴 목표, 읽은 자리, 부하, 노린 자리)를 박자마다."""
        mass, slide, weight = self.mass[joint], self.rub[joint], self.pull[joint]
        dt = 0.01 / self.SUB
        q, v, push, seen = plan[0][0], 0.0, 0.0, [plan[0][0]] * 3
        noise = self.rng.normal(0, 0.35, len(plan))
        out: list[tuple[int, ...]] = []
        for k, (aim, (registers, loop), mode) in enumerate(plan):
            own = registers[joint]
            target = round(aim)
            position = round(q)
            if mode == 0 and abs(target - position) > 1.5:
                push += loop["sag_gain_per_s"] * (target - position) * 0.01
                push = min(max(push, -34.0), 34.0)
            ahead = plan[min(k + round(loop["lead_s"] * 100), len(plan) - 1)] if mode else plan[k]
            goal = round((ahead[0] if ahead[2] else plan[k][0]) + push)
            effort = 0.0
            for _ in range(self.SUB):
                seen = [*seen[1:], q]
                error = goal - round(seen[0])
                speed = (seen[1] - seen[0]) / dt
                effort = 0.0
                if abs(error) > own["dead_zone"]:
                    effort = 0.025 * own["p_gain"] * error
                    least = own["min_starting_torque"] / 10
                    if abs(effort) < least:
                        effort = math.copysign(least, error)
                effort = min(max(effort - 0.0002 * own["d_gain"] * speed, -40), 40)
                net = effort + weight + noise[k]
                stick = slide * 1.5
                if abs(v) < 2 and abs(net) < stick:
                    v = 0.0
                    continue
                way = math.copysign(1, v if abs(v) >= 2 else net)
                before = v
                v += (net - way * slide - 0.004 * v) / mass * dt
                if before * v < 0:
                    v = 0.0
                q += v * dt
            out.append((goal, position, round(effort * 10), target))
        return out


# ---- 한 판의 고리 ----


def load_trials(file: Path) -> list[dict[str, Any]]:
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]


def add_trials(file: Path, rows: list[dict[str, Any]]) -> None:
    with file.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compare(now: F, found: F) -> dict[str, Any]:
    """번갈아 잰 점수의 짝마다 차이(찾은 값 − 지금 값): 평균, 그 표준오차, 95 % 폭이 0을 넘는지."""
    from scipy.stats import t as student

    gap = np.asarray(found, dtype=float) - np.asarray(now, dtype=float)
    n = len(gap)
    error = float(gap.std(ddof=1) / math.sqrt(n)) if n > 1 else float("inf")
    wide = error * float(student.ppf(0.975, n - 1)) if n > 1 else float("inf")
    return {
        "repeats": n,
        "now": float(np.mean(now)),
        "found": float(np.mean(found)),
        "mean": float(gap.mean()),
        "error": error,
        "low": float(gap.mean()) - wide,
        "high": float(gap.mean()) + wide,
        "better_times": int((gap > 0).sum()),
        "beyond_noise": bool(abs(gap.mean()) > wide),
    }


class Session:
    """한 번 띄운 것: 배우기 묶음들, 마지막 견주기, 기록과 MLflow."""

    def __init__(self, o: argparse.Namespace, arm: Any, folder: Path) -> None:
        self.o, self.arm, self.folder = o, arm, folder
        self.file = folder / "trials.jsonl"
        self.rows = load_trials(self.file)
        self.began, self.started = time.monotonic(), time.time()
        self.batched = not o.script.endswith(".toml")
        self.now = present(o.joints, o.knobs, o.script)
        self.per = o.per if self.batched else 1
        self.name = time.strftime("%Y-%m-%d_%H%M%S")
        self.batch = max([r["batch"] for r in self.rows], default=0)
        self.new: list[dict[str, Any]] = []
        self.ended = "끝까지"
        fixed = [KNOBS[k].command for k in o.knobs]
        if self.batched and any(fixed):
            raise SystemExit("이동 한계와 빠를 때 앞당김은 묶음 판에서 바꿀 수 없다 (순서 파일로)")

    def learner(self) -> Learner:
        return Learner(
            self.rows,
            self.o.joints,
            self.o.knobs,
            self.now,
            self.o.seed + self.batch,
            self.o.script,
        )

    def go(self, pieces: list[Piece]) -> bool:
        """판 하나를 돌리고 시도들을 기록에 쌓는다. 더 돌려도 되면 참."""
        self.batch += 1
        text = compose(pieces, self.o.joints) if self.batched else self.o.script
        began = time.time()
        try:
            record = self.arm.run(text, {} if self.batched else pieces[0].values)
        except ArmStopped as e:
            self.ended = f"멈춤: {e}"
            return False
        danger = dangers(record)
        meta = json.loads((record / "meta.json").read_text(encoding="utf-8"))
        used = present(self.o.joints, self.o.knobs, self.o.script, meta["robot_toml"])
        if used != self.now:
            danger.append("파이의 로봇 설정이 이 PC의 것과 다르다: 견줄 지금 값이 틀리다")
        # 위험 신호가 있는 판은 끝까지 가지 못했을 수 있어 점수를 매기지 않는다 (기록 폴더는 남는다)
        read = None if danger else metrics_tool().load_record(record)
        rows = []
        for n, piece in enumerate(pieces):
            where = (piece.first, piece.last) if self.batched else ()
            scores = score(read, *where) if read else {}
            rows.append(
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(began)),
                    "source": self.arm.source,
                    "session": self.name,
                    "script": self.o.script,
                    "run": record.name,
                    "batch": self.batch,
                    "piece": n,
                    "role": piece.role,
                    "joints": self.o.joints,
                    "values": piece.values,
                    "by_kind": piece.by_kind,
                    "reward": round(total(scores, self.o.joints), 4),
                    "scores": scores,
                    "seconds": round((time.time() - began) / len(pieces), 1),
                    "danger": danger,
                }
            )
        add_trials(self.file, rows)
        self.rows += rows
        self.new += rows
        for r in rows:
            print(f"  {self.batch}-{r['piece']} {r['role']}: 점수 {r['reward']:.2f}", flush=True)
        if danger:
            self.ended = "위험 신호"
            print("위험 신호가 보여 여기서 끝낸다: " + " / ".join(danger), flush=True)
        elif (self.folder / "stop").exists():
            self.ended = "사람이 멈춤"
        return self.ended == "끝까지"

    def check_seconds(self, ways: int) -> float:
        """마지막 견주기에 드는 시간 [s]."""
        return self.o.repeats * ways * self.piece_s + (self.around_s if self.batched else 0)

    def learn(self) -> bool:
        """예산만큼 해 본다. 판마다 지금 값을 하나 끼워 그 판의 바탕을 안다 (있는 순서로는 네 판에 한 번)."""
        left, since = self.o.budget, 0
        while left > 0:
            spent = time.monotonic() - self.began
            count = min(self.per, left)
            need = (count + 1) * self.piece_s + self.around_s if self.batched else self.piece_s
            if (
                self.o.minutes
                and spent + need + self.check_seconds(3 if self.batched else 2)
                > self.o.minutes * 60
            ):
                print("정한 시간에 맞추려고 배우기를 여기서 마친다")
                return True
            if self.batched:
                learner = self.learner()
                pieces = [Piece("learn", v) for v in learner.ask(count)]
                pieces.insert(self.batch % (count + 1), Piece("now", self.now))
            elif since % 5 == 0:
                learner, pieces = self.learner(), [Piece("now", self.now)]
            else:
                learner = self.learner()
                pieces = [Piece("learn", learner.ask(1)[0])]
            since += 1
            tries = sum(p.role == "learn" for p in pieces)
            print(
                f"판 {self.batch + 1}: 새 값 {tries}묶음, 구역 {learner.radius:.2f}, 지금까지 읽은 시도 {learner.seen}",
                flush=True,
            )
            left -= tries
            if not self.go(pieces):
                return False
        return True

    def check(self) -> dict[str, Any]:
        """지금 값과 찾은 값을 번갈아 다시 잰다. 앞뒤 차례를 뒤집어 가며 해서 판 안에서 더워지는 몫이 한쪽에 몰리지 않게 한다."""
        learner = self.learner()
        one = learner.best(caution=0.5)
        ways = {"one": Piece("check-one", one)}
        if self.batched:
            kinds = learner.policy(one, caution=0.5)
            own = {k: v for k, v in one.items() if ":" in k}
            if any(row != {k: own[k] for k in row} for row in kinds.values()):
                ways["policy"] = Piece("check-policy", one, kinds)
        if one == self.now:
            ways.pop("one")
        out: dict[str, Any] = {"values": one, "by_kind": None, "changed": one != self.now}
        nothing = {"repeats": 0, "mean": 0.0, "error": 0.0, "beyond_noise": False}
        out["one"] = nothing | {"note": "지금 값보다 나을 값을 찾지 못해 견줄 것이 없다"}
        if not ways:
            return out
        order: list[Piece] = []
        for n in range(self.o.repeats):
            turn = [Piece("check-now", self.now), *map(dataclasses.replace, ways.values())]
            order += turn if n % 2 == 0 else turn[::-1]
        began = len(self.rows)
        size = len(ways) + 1  # 한 짝은 같은 판에 둔다
        size = size * max(1, 15 // size) if self.batched else 1
        for k in range(0, len(order), size):
            if not self.go(order[k : k + size]):
                return out | {"cut": True}
        rows = self.rows[began:]
        now = [r for r in rows if r["role"] == "check-now"]
        for name in ways:
            mine = [r for r in rows if r["role"] == f"check-{name}"]
            out[name] = compare(
                np.array([r["reward"] for r in now]), np.array([r["reward"] for r in mine])
            )
            out[name]["parts"] = {
                f"{j}/{kind}": compare(
                    np.array([r["scores"][j][kind]["reward"] for r in now]),
                    np.array([r["scores"][j][kind]["reward"] for r in mine]),
                )
                for j in self.o.joints
                for kind in now[0]["scores"].get(j, {})
                if all(kind in r["scores"].get(j, {}) for r in rows)
            }
        if "policy" in ways:
            out["by_kind"] = ways["policy"].by_kind
        return out

    def play(self) -> dict[str, Any]:
        # 시도 하나와, 판마다 쉬는 자세에서 오가는 몫의 시간
        if self.batched:
            one, two = (
                script_seconds(compose([Piece("now", self.now)] * n, self.o.joints)) for n in (1, 2)
            )
            self.piece_s, self.around_s = two - one, 2 * one - two + 10
        else:
            text = (HORIBOT / self.o.script).read_text(encoding="utf-8")
            if "\ntrial" in text:
                raise SystemExit("이 순서는 안에서 시험 값을 바꾼다: 한 판이 시도 하나가 아니다")
            self.piece_s, self.around_s = script_seconds(text) + 10, 0.0
        print(
            f"시도 하나 {self.piece_s:.0f}초, 판마다 오가는 데 {self.around_s:.0f}초 (셈). 이어 배울 기록 {len(self.rows)}줄",
            flush=True,
        )
        check = self.check() if self.learn() else None
        return self.finish(check)

    def finish(self, check: dict[str, Any] | None) -> dict[str, Any]:
        """결과 파일을 먼저 쓰고, 실물 판 목록과 MLflow에 올린다. 못 올려도 기록은 남는다 (`track.py sync <폴더>`로 다시)."""
        session = self.folder / f"session-{self.name}"
        session.mkdir(parents=True, exist_ok=True)
        dry = self.arm.source == "dry"
        tries = [r for r in self.new if r["role"] == "learn"]
        metrics: dict[str, float] = {
            "tries": len(tries),
            "tries_before": len(self.rows) - len(self.new),
            "danger": float(self.ended == "위험 신호"),
        }
        for name in ("one", "policy"):
            got = (check or {}).get(name)
            if got and got["repeats"]:
                for k in ("now", "found", "mean", "error", "low", "high", "beyond_noise"):
                    metrics[f"check_{name}_{k}"] = float(got[k])
        base = {r["run"]: r["reward"] for r in self.new if r["role"] == "now"}
        usual = float(np.mean(list(base.values()))) if base else 0.0
        history = [("reward", r["reward"], n) for n, r in enumerate(self.new)]
        history += [
            ("better_than_now", r["reward"] - base.get(r["run"], usual), n)
            for n, r in enumerate(tries)
        ]
        note = {
            "kind": "trials-dry" if dry else "trials",
            "ended": time.time(),
            "started": self.started,
            "params": {
                "how": "gp-thompson-trust-region",
                "arm": "가짜 팔 (dry): 고리 시험, 성과가 아니다" if dry else "실물 팔",
                "script": self.o.script,
                "joints": ",".join(self.o.joints),
                "knobs": ",".join(self.o.knobs),
                "budget": self.o.budget,
                "repeats": self.o.repeats,
                "ended": self.ended,
                "costs": json.dumps(COSTS),
                "weights": json.dumps(WEIGHTS),
            },
            "metrics": {k: v for k, v in metrics.items() if math.isfinite(v)},
            "dataset": f"motion-{'dry' if dry else 'real'}/trials-{len(self.rows)}",
            "digest": hashlib.sha256(self.file.read_bytes()).hexdigest()
            if self.file.exists()
            else "0" * 16,
            "history": history,
        }
        done = {"session": str(session), "ended": self.ended, "check": check, "now": self.now}
        for name, body in (("motion.json", note), ("result.json", done)):
            (session / name).write_text(
                json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        add_trials(session / "trials.jsonl", self.new)
        print(verdict(done), flush=True)
        if self.new and not dry:
            runs = json.loads(REAL_RUNS.read_text(encoding="utf-8")) if REAL_RUNS.exists() else []
            runs.append(
                {
                    "session": str(session),
                    "kind": "시험 값을 실물에서 스스로 고르기 (100 Hz 고침 정책이 아니다)",
                    "tries": len(tries),
                    "records": sorted({r["run"] for r in self.new}),
                    "ended": self.ended,
                }
            )
            REAL_RUNS.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf-8")
        if self.new and not self.o.no_track:
            done["run"] = publish(session, note, dry)
        return done


def publish(session: Path, note: dict[str, Any], dry: bool) -> str:
    """이 판을 MLflow 실험 `arm-motion`의 실행 하나로 올린다."""
    from horilab_learn.tracking import log_training

    name = f"{'dry' if dry else 'real'}-{session.name}"
    files = {f.stem: f for f in sorted(session.iterdir()) if f.suffix in (".json", ".jsonl")}
    try:
        run = log_training(
            track.uri(),
            experiment=track.MOTION,
            run_name=name,
            params=note["params"],
            metrics=note["metrics"],
            dataset=(note["dataset"], note["digest"]),
            files=files,
            tags={**track.tags(f"motion-{note['kind']}"), "arm": "dry" if dry else "real"},
            history=[(k, float(v), int(n)) for k, v, n in note["history"]],
            window=(note["started"], note["ended"]),
        )
    except Exception as e:
        raise SystemExit(
            f"판은 끝났고 기록은 {session}에 있지만 MLflow에 못 올렸다 ({type(e).__name__})."
            f" 다시 올리기: python track.py sync {session}"
        ) from e
    track.remember(session, run)
    print(f"{track.MOTION}: {name} → 실행 {run}")
    return run


def verdict(done: dict[str, Any]) -> str:
    """사람이 볼 결과 글."""
    lines = [f"끝: {done['ended']}"]
    check, now = done["check"], done["now"]
    if done["ended"] == "위험 신호" or not check:
        lines.append("마지막 견주기를 하지 못했다.")
        lines.append("팔이 쉬는 자세가 아니면 (먼저 --yes 없이 길을 본다):")
        lines += [f"  ssh -t {PI} '{run_command('data/scripts/to-rest.toml', {}, go=False)}'"]
        return "\n".join(lines)
    changed = {k: v for k, v in check["values"].items() if v != now[k]}
    lines.append(
        "찾은 값 (지금 값 → 찾은 값): "
        + (", ".join(f"{k} {now[k]:g} → {v:g}" for k, v in changed.items()) or "지금 값 그대로")
    )
    for name, title in (("one", "하나로 고른 값"), ("policy", "상황마다 고른 값")):
        got = check.get(name)
        if not got or not got["repeats"]:
            continue
        sure = "잡음보다 크다" if got["beyond_noise"] else "잡음 안이다: 나아졌다고 할 수 없다"
        lines.append(
            f"{title}: 점수 {got['now']:.2f} → {got['found']:.2f}, 차이 {got['mean']:+.2f}"
            f" (95 % 폭 {got['low']:+.2f} ~ {got['high']:+.2f}, {got['repeats']}번 가운데 {got['better_times']}번 나음). {sure}"
        )
    return "\n".join(lines)


def show(o: argparse.Namespace) -> None:
    rows = load_trials(Path(o.folder) / "trials.jsonl")
    print("| 때 | 어디서 | 판-시도 | 무엇 | 점수 | 그 판의 지금 값과의 차 | 지금 값에서 바꾼 것 |")
    print("|---|---|---|---|---|---|---|")
    now = present(JOINTS, [k for k in KNOBS if not KNOBS[k].command])
    base = {r["run"]: r["reward"] for r in rows if r["role"] in ("now", "check-now")}
    for r in rows:
        gap = f"{r['reward'] - base[r['run']]:+.2f}" if r["run"] in base else "-"
        changed = [f"{k} {v:g}" for k, v in r["values"].items() if k in now and v != now[k]]
        what = ", ".join(changed)
        what += " / 위험: " + "; ".join(r["danger"]) if r["danger"] else ""
        print(
            f"| {r['time']} | {r['source']} | {r['batch']}-{r['piece']} | {r['role']} | {r['reward']:.2f} | {gap} | {what or '-'} |"
        )


def main(argv: list[str] | None = None) -> Any:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    for cmd in ("real", "dry"):
        p = sub.add_parser(cmd)
        p.add_argument("--script", default="slow-push")
        p.add_argument("--joints", default="j1,j2,j3,j4", type=lambda s: s.split(","))
        p.add_argument("--knobs", default=DEFAULT_KNOBS, type=lambda s: s.split(","))
        p.add_argument("--budget", type=int, default=28, help="해 볼 새 값의 수")
        p.add_argument("--per", type=int, default=7, help="묶음 판 하나에 넣는 새 값의 수")
        p.add_argument("--repeats", type=int, default=5, help="마지막 견주기의 번수")
        p.add_argument("--minutes", type=float, default=0, help="견주기까지 이 시간 안에 (0: 없음)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--no-track", action="store_true", help="MLflow에 올리지 않는다 (시험)")
        p.add_argument("--folder", type=Path, default=REAL if cmd == "real" else DRY)
        if cmd == "real":
            p.add_argument("--look", action="store_true", help="움직이지 않고 길과 상태만 본다")
            p.add_argument("--no-gamepad", action="store_true")
        else:
            p.add_argument("--fault-at", type=int, default=0, help="이 판에서 가짜 고장을 낸다")
    p = sub.add_parser("show")
    p.add_argument("--folder", type=Path, default=REAL)
    p = sub.add_parser("script")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--joints", default="j1,j2,j3,j4", type=lambda s: s.split(","))
    p.add_argument("--pieces", type=int, default=8)
    p = sub.add_parser("stop")
    p.add_argument("--folder", type=Path, default=REAL)
    o = a.parse_args(argv)
    if o.cmd == "stop":
        (o.folder / "stop").touch()
        return None
    if o.cmd == "show":
        return show(o)
    if o.cmd == "script":
        text = compose([Piece("now", present(o.joints))] * o.pieces, o.joints)
        o.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"{o.out}: 시도 {o.pieces}개, {script_seconds(text):.0f}초 (셈)")
        return None
    if not o.no_track and not importlib.util.find_spec("horilab_learn"):
        raise SystemExit("MLflow에 올릴 꾸러미가 없다: PYTHONPATH에 워크스페이스 꾸러미를 넣는다")
    o.folder.mkdir(parents=True, exist_ok=True)
    (o.folder / "stop").unlink(missing_ok=True)
    if o.cmd == "dry":
        return Session(o, FakeArm(o.folder, o.seed, o.fault_at), o.folder).play()
    arm = RealArm(o.folder, not o.no_gamepad, o.folder / "stop")
    if o.look:
        now = present(o.joints, o.knobs, o.script)
        batched = not o.script.endswith(".toml")
        text = compose([Piece("now", now)] * (o.per + 1), o.joints) if batched else o.script
        arm.run(text, {} if batched else now, go=False)
        return None
    return Session(o, arm, o.folder).play()


if __name__ == "__main__":
    main()
