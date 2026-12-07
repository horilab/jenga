"""일꾼 (jenga 0008의 3): PC마다 하나. 할 일 표에서 이 PC에 맞는 일을 잡아 따로 된 프로세스로 돌린다.

- 켜지면 사양(그래픽카드 메모리, RAM, CPU 수)과 규칙을 일꾼 표에 알린다. 설정 파일의 WORKER_* 값이 잰 값보다 먼저다.
- 일하는 동안 heartbeat_s마다 살아 있음을 적는다. 그사이 일이 넘어갔으면 하던 것을 버린다 (프로세스를 멈춘다).
- 승인을 받아야 하는 일꾼은 승인 시간이 끝나면 일을 멈추고 표에 돌려놓는다.
- 단계가 기다리겠다고 하면(steps.Wait) 그 일을 시도 수에 세지 않고 표에 돌려놓는다. 표는 그때까지 내주지 않는다.
- 그래픽카드 차례 (gpu.py): 앞 차례(실물 판, 사람)가 그래픽카드를 쓰는 동안 그래픽카드 일을 가져가지 않고, 돌던
  그래픽카드 일은 멈춰 표에 돌려놓는다. 그래픽카드 일을 시작하기 전에 앞 차례의 프로그램을 내리고, 일이 없으면 올린다.
- 일 번호마다의 작업 폴더(steps.jobs_dir)는 일이 끝나거나 아주 실패하면 지운다. 표에 돌려놓은 일의 폴더는 남겨,
  다시 잡으면 학습이 마지막 저장 지점부터 잇는다. 켜질 때 표에서 끝났거나 없는 일의 폴더를 치운다.
- Ctrl+C나 멈추라는 말(멈춤 파일, SIGTERM)이면 하던 일을 멈추고 표에 돌려놓는다 (시도 수에 세지 않는다).
- NAS에 못 붙으면(집 밖 등) 기다렸다 다시 붙는다. 돌던 일은 그동안 이어 돈다. 기록은 끊길 때와 다시 붙을 때만
  남기고, 일이 끝난 뒤 결과를 못 적어도 멈추지 않는다 (표가 그 일을 다른 일꾼에게 넘긴다).
- 전원이 꽂혀 있을 때만 일을 받는다 (노트북). 일꾼이 도는 동안 전원이 꽂혀 있으면 PC가 잠들지 않게 붙잡는다:
  잠든 맥북은 전원을 꽂아도 깨지 않고 접속 때만 몇 초씩 깨어, 일이 몇 분씩 멈췄다 (2026-12-06 세 대 시험).
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from horilab_archive.db import Conn
from horilab_archive.settings import Settings
from horilab_pipeline.gpu import Arbiter, is_gpu_job
from horilab_pipeline.jobs import (
    Job,
    claim,
    defer,
    fail,
    finish,
    heartbeat,
    register_worker,
    release,
    requeue_expired,
    seen,
)
from horilab_pipeline.matching import approval_over
from horilab_pipeline.steps import WAIT_FILE, jobs_dir

TRUE = {"1", "true", "yes"}
# 창 없이 뜬 일꾼(윈도 pythonw)이 부르는 명령 줄 프로그램이 창을 띄우지 않게 한다. 맥·리눅스는 0
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class StopRequested(KeyboardInterrupt):
    """멈추라는 말 (멈춤 파일, SIGTERM). Ctrl+C처럼 하던 일을 표에 돌려놓고 끝내되, 잘못이 아니다."""


@dataclass(frozen=True)
class Halt:
    """멈춤 파일: 생기면 멈춘다. 창 없이 뜬 윈도 일꾼은 Ctrl+C를 받지 못해 이것으로 멈춘다 (autostart stop)."""

    path: Path | None = None

    def check(self) -> None:
        if self.path is not None and self.path.exists():
            raise StopRequested

    def pause(self, seconds: float) -> None:
        """seconds 동안 쉬며 1초마다 멈춤 파일을 본다."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.check()
            time.sleep(min(1.0, left))
        self.check()


@dataclass(frozen=True)
class WorkerConfig:
    name: str
    specs: dict[str, Any]
    rules: dict[str, Any] = field(default_factory=dict)
    version: str | None = None
    # 맡은 일을 이 시간 안에 다시 알리지 않으면 표가 다른 일꾼에게 넘긴다
    lease_s: float = 120.0
    heartbeat_s: float = 30.0
    idle_s: float = 30.0
    # 그래픽카드 일을 돌리는 동안 앞 차례(실물 판, 사람)를 보는 간격
    gpu_check_s: float = 5.0


def repo_commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (done.stdout.strip() or None) if done.returncode == 0 else None


def gpu_memory_gb() -> float:
    """NVIDIA 그래픽카드 메모리 [GB], 없으면 0. 노트북은 이 물음이 잠든 그래픽카드를 깨우니 WORKER_GPU_MEM_GB로 준다."""
    if shutil.which("nvidia-smi") is None:
        return 0.0
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0.0
    values = [float(word) for word in done.stdout.split() if word.replace(".", "", 1).isdigit()]
    return round(max(values) / 1024, 1) if values else 0.0


def ram_gb() -> float:
    system = platform.system()
    if system == "Windows":

        class Status(ctypes.Structure):
            length: int
            total: int
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("avail", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong),
                ("page_avail", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong),
                ("virtual_avail", ctypes.c_ulonglong),
                ("extended", ctypes.c_ulonglong),
            ]

        status = Status()
        status.length = ctypes.sizeof(Status)
        getattr(ctypes, "windll").kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # noqa: B009
        return round(status.total / 2**30, 1)
    if system == "Darwin":
        done = subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10
        )
        return round(int(done.stdout.strip()) / 2**30, 1)
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 2**20, 1)
    return 0.0


# 윈도 SetThreadExecutionState: 부른 스레드가 놓을 때까지 PC가 잠들지 않는다
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def mains_from_pmset(text: str) -> bool:
    """맥 `pmset -g ps`의 첫 줄(Now drawing from 'AC Power' / 'Battery Power')로 전원이 꽂혀 있는지 본다."""
    return "'Battery Power'" not in text


def on_mains_power() -> bool:
    """전원이 꽂혀 있나. 배터리가 없는 PC와 알 수 없을 때는 참이다."""
    if sys.platform == "win32":

        class PowerStatus(ctypes.Structure):
            ac_line: int
            _fields_ = [
                ("ac_line", ctypes.c_ubyte),
                ("battery_flag", ctypes.c_ubyte),
                ("battery_percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte),
                ("life_s", ctypes.c_ulong),
                ("full_life_s", ctypes.c_ulong),
            ]

        status = PowerStatus()
        kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009
        if not kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return True
        return status.ac_line != 0  # 0 배터리, 1 전원, 255 모름
    if sys.platform == "darwin":
        try:
            done = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return True
        return mains_from_pmset(done.stdout)
    return True


class KeepAwake:
    """일꾼이 도는 동안 전원이 꽂혀 있으면 PC가 잠들지 않게 붙잡는다.

    맥: caffeinate -s를 일꾼에 묶어 띄운다 (전원이 꽂혀 있을 때만 먹고, 일꾼이 끝나면 같이 끝난다).
    윈도: 전원이 꽂혀 있는 동안 SetThreadExecutionState로 잠들기를 막고, 배터리면 놓는다.
    """

    def __init__(self) -> None:
        self._caffeinate: subprocess.Popen[bytes] | None = None
        self._held = False

    def start(self) -> None:
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            self._caffeinate = subprocess.Popen(["caffeinate", "-s", "-w", str(os.getpid())])

    def update(self, mains: bool) -> None:
        if sys.platform == "win32" and mains != self._held:
            flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if mains else 0)
            kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009
            kernel32.SetThreadExecutionState(ctypes.c_uint32(flags))
            self._held = mains

    def stop(self) -> None:
        self.update(False)
        if self._caffeinate is not None:
            self._caffeinate.terminate()
            self._caffeinate.wait()
            self._caffeinate = None


def config_from_settings(settings: Settings) -> WorkerConfig:
    """이 PC의 일꾼 설정. WORKER_NAME이 없으면 컴퓨터 이름이다."""
    own = settings.worker
    specs = {
        "gpu_mem_gb": float(own["gpu_mem_gb"]) if "gpu_mem_gb" in own else gpu_memory_gb(),
        "ram_gb": float(own["ram_gb"]) if "ram_gb" in own else ram_gb(),
        "cpus": int(own["cpus"]) if "cpus" in own else (os.cpu_count() or 1),
        # NAS 파일(사진, 데이터셋)에 닿는가: 설정 파일에 rclone과 그 설정(SFTP 열쇠가 든 것)이 있어야 한다
        "nas_files": float(own["nas_files"])
        if "nas_files" in own
        else (1.0 if settings.rclone and settings.rclone_config else 0.0),
        # 정답 도구(CVAT)가 있는가: 설정 파일에 CVAT_URL이 있어야 한다 (jenga 0010)
        "cvat": 1.0 if settings.cvat.get("url") else 0.0,
        "os": platform.system(),
    }
    rules = {"needs_approval": own.get("needs_approval", "").lower() in TRUE}
    return WorkerConfig(
        name=own.get("name") or socket.gethostname(),
        specs=specs,
        rules=rules,
        version=repo_commit(),
    )


def drop_folder(job_id: int) -> None:
    """일의 작업 폴더를 지운다 (없으면 그만)."""
    shutil.rmtree(jobs_dir() / str(job_id), ignore_errors=True)


def sweep_folders(conn: Conn) -> list[int]:
    """표에서 끝났거나 없는 일의 작업 폴더를 지운다 (PC가 꺼져 남은 것 등). 지운 일 번호."""
    root = jobs_dir()
    ids = (
        sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())
        if root.exists()
        else []
    )
    if not ids:
        return []
    rows = conn.execute(
        "select id from jobs where id = any(%s) and state in ('queued', 'running')", (ids,)
    ).fetchall()
    alive = {int(row["id"]) for row in rows}
    gone = [job_id for job_id in ids if job_id not in alive]
    for job_id in gone:
        drop_folder(job_id)
    return gone


class Link:
    """NAS 연결. 처음 쓸 때 붙고, 끊겼으면 한 번 다시 붙어 본다."""

    def __init__(self, connect: Callable[[], Conn]) -> None:
        self._connect = connect
        self._conn: Conn | None = None

    def call[T](self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self._conn is None or self._conn.closed:
            self._conn = self._connect()
        try:
            return fn(self._conn, *args, **kwargs)
        except psycopg.OperationalError:
            self.close()
            self._conn = self._connect()
            return fn(self._conn, *args, **kwargs)

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except psycopg.Error:
                pass
            self._conn = None


def run_worker(
    connect: Callable[[], Conn],
    config: WorkerConfig,
    *,
    once: bool = False,
    log: Callable[[str], None] = print,
    mains: Callable[[], bool] = on_mains_power,
    stop: Path | None = None,
    gpu: Arbiter | None = None,
) -> None:
    """일을 잡아 돌리기를 되풀이한다. once면 일 하나(없으면 바로)로 끝난다. 배터리일 때는 일을 받지 않는다.
    stop 파일이 생기면 하던 일을 표에 돌려놓고 StopRequested로 끝난다. gpu는 이 PC의 그래픽카드 차례다:
    앞 차례가 그래픽카드를 쓰는 동안은 그래픽카드 일을 가져가지 않는다."""
    link = Link(connect)
    halt = Halt(stop)
    awake = KeepAwake()
    awake.start()
    registered = False
    on_battery = False
    # 그래픽카드를 쓰는 앞 차례 (바뀔 때만 기록한다)
    blocked: str | None = None
    # NAS에 못 붙는 동안 (집 밖 등). 30초마다 다시 보지만 기록은 끊길 때와 다시 붙을 때만 남긴다
    offline = False
    try:
        while True:
            halt.check()
            power = mains()
            awake.update(power)
            if not power:
                if not on_battery:
                    log("배터리라 일을 받지 않는다. 전원을 꽂으면 다시 받는다")
                    on_battery = True
                if once:
                    return
                halt.pause(config.idle_s)
                continue
            if on_battery:
                log("전원이 꽂혀 다시 일을 받는다")
                on_battery = False
            try:
                if not registered:
                    link.call(
                        register_worker, config.name, config.specs, config.rules, config.version
                    )
                    registered = True
                    log(f"일꾼 {config.name}: 사양 {config.specs}, 규칙 {config.rules}")
                    if swept := link.call(sweep_folders):
                        log(f"끝난 일의 작업 폴더를 치웠다: {swept}")
                link.call(requeue_expired)
                ahead = gpu.blocker() if gpu is not None else None
                if ahead != blocked:
                    log(
                        f"그래픽카드는 앞 차례가 쓴다 ({ahead}): 그래픽카드 일을 가져가지 않는다"
                        if ahead
                        else "그래픽카드가 비었다: 그래픽카드 일을 다시 가져간다"
                    )
                    blocked = ahead
                job = link.call(
                    claim,
                    config.name,
                    config.specs if ahead is None else config.specs | {"gpu_mem_gb": 0.0},
                    config.rules,
                    lease_s=config.lease_s,
                    version=config.version,
                )
                if job is None and not once:
                    link.call(seen, config.name)
            except psycopg.OperationalError as error:
                if once:
                    raise
                if not offline:
                    log(
                        f"NAS에 못 붙었다 ({type(error).__name__}). "
                        f"{config.idle_s:g}초마다 다시 보고, 다시 붙으면 적는다"
                    )
                    offline = True
                halt.pause(config.idle_s)
                continue
            if offline:
                log("NAS에 다시 붙었다")
                offline = False
            if job is None:
                if gpu is not None:
                    gpu.idle()
                if once:
                    return
                halt.pause(config.idle_s)
                continue
            if gpu is not None and is_gpu_job(job.needs):
                gpu.before_gpu_job()
            log(f"일 {job.id} ({job.kind}) 시작: {job.attempts}번째")
            try:
                outcome = run_job(link, config, job, halt, gpu)
            except psycopg.OperationalError as error:
                # 끝난 뒤 결과를 적다 NAS가 끊겼다 (일하던 노트북을 들고 나갔을 때 등). 일꾼은 멈추지 않는다:
                # 맡은 시간이 지나면 표가 그 일을 다른 일꾼에게 넘긴다
                outcome = (
                    f"NAS에 못 붙어 결과를 적지 못했다 ({type(error).__name__}). "
                    "표가 다른 일꾼에게 넘긴다"
                )
            log(f"일 {job.id}: {outcome}")
            if once:
                return
    finally:
        awake.stop()
        link.close()


def run_job(
    link: Link, config: WorkerConfig, job: Job, halt: Halt | None = None, gpu: Arbiter | None = None
) -> str:
    """일 하나를 따로 된 프로세스로 돌리고 표에 결과를 적는다. 어떻게 끝났는지를 돌려준다."""
    with tempfile.TemporaryDirectory(prefix=f"horilab-job-{job.id}-") as folder:
        work = Path(folder)
        job_file, result_file, log_file = work / "job.json", work / "result.json", work / "log.txt"
        job_file.write_text(
            json.dumps(
                {
                    "id": job.id,
                    "kind": job.kind,
                    "args": job.args,
                    "attempt": job.attempts,
                    "worker": config.name,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        with log_file.open("wb") as out:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "horilab_pipeline",
                    "run-step",
                    str(job_file),
                    str(result_file),
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=os.environ | {"PYTHONUTF8": "1"},
                # 맥·리눅스: 자기 프로세스 묶음으로 띄워, 멈출 때 단계가 띄운 자식까지 같이 멈춘다
                start_new_session=sys.platform != "win32",
                creationflags=NO_WINDOW,
            )
            try:
                stopped = _watch(
                    link,
                    config,
                    job,
                    process,
                    halt or Halt(),
                    gpu if is_gpu_job(job.needs) else None,
                )
            except KeyboardInterrupt:  # Ctrl+C나 멈추라는 말 (StopRequested)
                _stop(process)
                _quietly(link, release, job.id, config.name, "일꾼을 멈췄다")
                raise
        if stopped:
            return stopped
        output = log_file.read_text(encoding="utf-8", errors="replace")
        wait_file = work / WAIT_FILE
        if process.returncode == 0 and wait_file.exists():
            wait = json.loads(wait_file.read_text(encoding="utf-8"))
            seconds, reason = float(wait["seconds"]), str(wait["reason"])
            if link.call(defer, job.id, config.name, seconds, reason):
                return f"기다림: {reason} ({seconds:g}초 뒤 다시)"
            return "기다리겠다고 했지만 그사이 다른 일꾼에게 넘어간 일이다"
        if process.returncode == 0 and result_file.exists():
            result = json.loads(result_file.read_text(encoding="utf-8"))
            if link.call(finish, job.id, config.name, result):
                drop_folder(job.id)
                return "끝"
            return "끝났지만 그사이 다른 일꾼에게 넘어간 일이라 결과를 버렸다"
        state = link.call(fail, job.id, config.name, f"끝 코드 {process.returncode}\n{output}")
        if state == "failed":
            drop_folder(job.id)
        return f"실패 (표에서 {state})"


def _watch(
    link: Link,
    config: WorkerConfig,
    job: Job,
    process: subprocess.Popen[bytes],
    halt: Halt,
    gpu: Arbiter | None = None,
) -> str | None:
    """프로세스가 끝날 때까지 살아 있음을 적는다. 스스로 끝났으면 None, 이쪽에서 멈췄으면 그 까닭.
    멈춤 파일은 1초마다 본다 (생기면 StopRequested). 그래픽카드 일이면 gpu_check_s마다 앞 차례를 보고,
    앞 차례가 그래픽카드를 쓰려 하면 멈춰 표에 돌려놓는다 (시도 수에 세지 않는다)."""
    next_gpu_check = time.monotonic() + config.gpu_check_s
    while True:
        end = time.monotonic() + config.heartbeat_s
        while (left := end - time.monotonic()) > 0:
            try:
                process.wait(timeout=min(1.0, left))
                return None
            except subprocess.TimeoutExpired:
                halt.check()
            if gpu is not None and time.monotonic() >= next_gpu_check:
                next_gpu_check = time.monotonic() + config.gpu_check_s
                if (ahead := gpu.blocker()) is not None:
                    _stop(process)
                    _quietly(link, release, job.id, config.name, f"그래픽카드를 비켜 줬다: {ahead}")
                    return f"그래픽카드를 비켜 줬다 ({ahead}): 표에 돌려놓았다"
        try:
            now = link.call(heartbeat, job.id, config.name, lease_s=config.lease_s)
        except psycopg.OperationalError:
            continue  # 일은 이어 돈다. 오래 끊기면 표가 다른 일꾼에게 넘기고, 다시 붙었을 때 알게 된다
        if now is None:
            _stop(process)
            return "그사이 다른 일꾼에게 넘어간 일이라 멈추고 버렸다"
        if approval_over(job.approval, config.rules, now):
            _stop(process)
            _quietly(link, release, job.id, config.name, "승인 시간이 끝났다")
            return "승인 시간이 끝나 멈추고 표에 돌려놓았다"


def _stop(process: subprocess.Popen[bytes]) -> None:
    """단계 프로세스를 그 자식까지 멈춘다. 윈도의 가상환경 python.exe는 진짜 파이썬을 자식으로 한 번 더 띄우므로,
    띄운 프로세스만 멈추면 일이 남아 돈다 (2026-12-06 시험에서 찾음)."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
            creationflags=NO_WINDOW,
        )
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if sys.platform != "win32":
            os.killpg(process.pid, signal.SIGKILL)
        process.kill()
        process.wait()


def _quietly(link: Link, fn: Callable[..., Any], *args: Any) -> None:
    try:
        link.call(fn, *args)
    except psycopg.Error:
        pass  # 못 적어도 맡은 시간이 지나면 표가 일을 되돌린다
