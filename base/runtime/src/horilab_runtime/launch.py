"""띄우개 (jenga 0003의 7): 묶음 파일(`stacks/<이름>.toml`)의 프로세스를 차례대로 띄우고, 하나가 끝나거나 Ctrl+C가
오면 거꾸로 끈다.

    uv run horilab-launch stacks/fake.toml

- 띄우기: 앞 프로세스가 준비된 뒤 다음을 띄운다. 준비는 모듈이면 살아 있음 토큰(`<응용>/alive/<이름>`), 라우터와
  horibot 실행 파일이면 듣는 포트, horibot 모듈이면 물으면 답하는 키(`ready = { key = "camera/wrist/info" }`)다. 준비
  중에 코드 0으로 끝난 모듈은 할 일을 마친 것으로 본다. 한 번 걸음(`once = true`, 모드 정하기 같은 것)은 끝나기를 기다려
  지켜보기에서 뺀다. 모듈이 아닌 도우미(그래픽카드 붙잡기)는 `ready = "started"`로 띄운 것만으로 준비된 것으로 본다.
- 끄기: 거꾸로. 모듈에는 끄기 신호를 버스로 보내고 끝나기를 기다린 뒤, 시간이 지나면 강제로 끈다. 버스의 끄기
  신호를 모르는 horibot 모듈(`stop_signal = true`)에는 OS 신호(윈도는 Ctrl+Break)를 먼저 보내 곱게 끝내게 한다. 다른
  것은 바로 끈다. Windows에는 SIGTERM이 없어서 끄는 차례를 OS 신호가 아니라 버스로 지킨다.
- 자식은 따로 된 프로세스 묶음으로 띄워 창의 Ctrl+C는 띄우개만 받는다. 자식의 출력은 이름을 붙여 띄우개 창에 낸다.
- 판 폴더(`<records>/<날짜>_<시각>_<종류>-<이름>/`)를 만들어 모든 프로세스에 환경 변수로 주고, 명령 인자의 `{run}`도
  판 폴더로 채운다 (horibot 모듈은 인자로 받는다, 0003의 6).
- 모듈의 건강을 모아 바뀔 때 보인다 (horibot 0046의 9).
"""

import argparse
import itertools
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import IO, Literal

import zenoh
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from horilab_msgs import Envelope, Health, RunKind, Shutdown, unwrap, wrap
from horilab_runtime import keys
from horilab_runtime.module import (
    ENV_APP,
    ENV_MODULE,
    ENV_NAMESPACE,
    ENV_ROUTER,
    ENV_RUN_DIR,
    ENV_RUN_KIND,
)
from horilab_runtime.session import DEFAULT_ROUTER, open_session

SENDER = "launcher"


class LaunchError(RuntimeError):
    """묶음을 띄우지 못한다 (묶음 파일이 틀렸거나 실행 파일이 없다)."""


class PortReady(BaseModel):
    """듣는 포트가 열리면 준비된 것이다 (horibot 실행 파일, 라우터)."""

    model_config = ConfigDict(extra="forbid")
    port: int = Field(gt=0, lt=65536)


class KeyReady(BaseModel):
    """그 키에 물으면 답이 오면 준비된 것이다 (horibot의 모듈: 카메라 모듈 `camera/<카메라>/info`, 캘리브레이션 모듈
    `calibration/info`, 로봇 모듈 `robot/<로봇>/info`)."""

    model_config = ConfigDict(extra="forbid")
    key: str


class ProcessSpec(BaseModel):
    """묶음의 프로세스 하나."""

    model_config = ConfigDict(extra="forbid")
    name: str
    """모듈 이름: 키의 한 마디가 된다"""
    cmd: list[str] = Field(min_length=1)
    """명령. 맨 앞이 `python`이면 띄우개와 같은 Python이고, `/`가 든 길은 레포 뿌리에서 찾는다. 인자의 `{run}`은 판
    폴더, `{router}`는 묶음의 라우터, `{home}`은 사용자 홈 폴더로 바꾼다 (horibot 모듈에 판 폴더를 넘긴다, 0003의 6)"""
    ready: Literal["alive", "started"] | PortReady | KeyReady = "alive"
    """준비: alive는 살아 있음 토큰(모듈), started는 띄운 것만으로 (모듈이 아닌 도우미, 예: 그래픽카드 붙잡기),
    포트와 키는 위의 꼴"""
    env: dict[str, str] = Field(default_factory=dict)
    """더할 환경 변수 (예: zenohd의 RUST_LOG)"""
    cwd: str | None = None
    """일하는 폴더 (레포 뿌리에서, 없으면 레포 뿌리): horibot 프로그램은 제 레포 폴더에서 설정 파일(`data/…`)을 읽는다.
    명령의 프로그램 경로는 그대로 레포 뿌리에서 찾고, 인자의 상대 경로는 이 폴더에서 읽힌다"""
    start_timeout_s: float = Field(default=30.0, gt=0)
    stop_timeout_s: float = Field(default=10.0, gt=0)
    """끄기 신호를 보낸 뒤 이만큼 기다리고 강제로 끈다"""
    once: bool = False
    """한 번 걸음: 끝나기를 기다리고(start_timeout_s 안) 코드 0이면 지켜보기에서 빼고 다음을 띄운다 (D405 모드 정하기
    같은 것). 0이 아니면 띄우기를 그친다"""
    stop_signal: bool = False
    """끌 때 OS 신호(윈도는 Ctrl+Break: 따로 된 프로세스 묶음이라 그 프로세스에만 간다, 그 밖은 SIGINT)를 먼저 보내
    곱게 끝내게 한다. 버스의 끄기 신호를 모르는 horibot 모듈에 쓴다: 카메라 모듈은 남은 무손실 장과 meta.json을 쓴다
    (horibot 0053의 5). 윈도의 terminate는 바로 죽여 이것을 쓰지 못한다"""


class StackSpec(BaseModel):
    """묶음 파일."""

    model_config = ConfigDict(extra="forbid")
    app: str
    """응용 이름: 키의 맨 앞 마디"""
    name: str
    """판 폴더 이름에 붙는다"""
    kind: RunKind
    router: str = DEFAULT_ROUTER
    """모든 모듈이 붙는 라우터"""
    namespace: str | None = None
    """여러 벌을 같이 돌릴 때 가르는 Zenoh 이름 공간 (horibot 0050의 2)"""
    records: str = "records/games"
    """판 폴더를 만들 곳 (레포 뿌리에서)"""
    process: list[ProcessSpec] = Field(min_length=1)


def load_stack(path: Path) -> StackSpec:
    """묶음 파일을 읽는다."""
    try:
        stack = StackSpec.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as error:
        raise LaunchError(f"{path}: {error}") from error
    keys.check_name(stack.app)
    names = [p.name for p in stack.process]
    for name in names:
        keys.check_name(name)
    if len(set(names)) != len(names):
        raise LaunchError(f"{path}: 프로세스 이름이 겹친다")
    return stack


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


_print_lock = threading.Lock()


def _print(line: str) -> None:
    with _print_lock:
        print(line, flush=True)


@dataclass
class _Child:
    spec: ProcessSpec
    popen: subprocess.Popen[bytes]
    pump: threading.Thread


class Launcher:
    """묶음 하나를 띄우고 끈다."""

    def __init__(
        self, stack: StackSpec, *, root: Path, out: Callable[[str], None] = _print
    ) -> None:
        self.stack = stack
        self.root = root
        self.out = out
        self.children: list[_Child] = []
        self.run_dir: Path | None = None
        self._stop = threading.Event()
        self._session: zenoh.Session | None = None
        self._subs: list[zenoh.Subscriber[None]] = []
        self._seen: set[str] = set()
        """살아 있음 토큰을 낸 적 있는 모듈 (금방 끝난 모듈도 준비된 것으로 본다)"""
        self._seen_lock = threading.Lock()
        self._health: dict[str, tuple[str, str]] = {}
        self._seq = itertools.count()

    def stop(self) -> None:
        """다른 스레드에서 끄라고 한다."""
        self._stop.set()

    def run(self) -> int:
        """띄우고, 하나가 끝나거나 Ctrl+C가 오거나 `stop`을 부르면 거꾸로 끈다. 돌려주는 값은 종료 코드다:
        끝난 프로세스의 코드, 띄우다 실패하면 1, Ctrl+C면 130."""
        self.run_dir = self._make_run_dir()
        self.out(f"[띄우개] 판 폴더 {self.run_dir}")
        try:
            for spec in self.stack.process:
                child = self._start(spec)
                if not self._wait_ready(child):
                    return 1
                if spec.once:
                    # 한 번 걸음 (모드 정하기 등): 끝나기를 기다려 지켜보기에서 뺀다
                    try:
                        code = child.popen.wait(timeout=spec.start_timeout_s)
                    except subprocess.TimeoutExpired:
                        self.out(
                            f"[띄우개] {spec.name}이 {spec.start_timeout_s:g}초 안에 끝나지 않았다"
                        )
                        return 1
                    child.pump.join(timeout=2.0)
                    self.children.remove(child)
                    if code != 0:
                        self.out(f"[띄우개] {spec.name}이 코드 {code}로 끝났다")
                        return 1
            return self._watch()
        except KeyboardInterrupt:
            self.out("[띄우개] Ctrl+C: 거꾸로 끈다")
            return 130
        finally:
            self._stop_all()

    def _make_run_dir(self) -> Path:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = self.root / self.stack.records / f"{stamp}_{self.stack.kind}-{self.stack.name}"
        for n in itertools.count(1):
            path = base if n == 1 else base.with_name(f"{base.name}-{n}")
            try:
                path.mkdir(parents=True)
                return path
            except FileExistsError:
                continue
        raise AssertionError("닿지 않는다")

    def _resolve(self, program: str) -> str:
        if program == "python":
            return sys.executable
        path = Path(program)
        if path.is_absolute() or len(path.parts) > 1:
            full = path if path.is_absolute() else self.root / path
            for candidate in (full, full.with_name(full.name + ".exe")):
                if candidate.is_file():
                    return str(candidate)
            raise LaunchError(
                f"{program}이 없다. 레포 안의 실행 파일은 tools/install.py로 깐다 (0003의 7)"
            )
        found = shutil.which(program)
        if found is None:
            raise LaunchError(f"{program}을 찾지 못했다")
        return found

    def _start(self, spec: ProcessSpec) -> _Child:
        assert self.run_dir is not None
        env = dict(os.environ)
        env.update(
            {
                ENV_APP: self.stack.app,
                ENV_MODULE: spec.name,
                ENV_ROUTER: self.stack.router,
                ENV_RUN_DIR: str(self.run_dir),
                ENV_RUN_KIND: self.stack.kind,
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
            }
        )
        if self.stack.namespace:
            env[ENV_NAMESPACE] = self.stack.namespace
        env.update(spec.env)
        cmd = [self._resolve(spec.cmd[0]), *(self._fill(arg) for arg in spec.cmd[1:])]
        cwd = self.root if spec.cwd is None else (self.root / spec.cwd).resolve()
        if sys.platform == "win32":
            popen = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            popen = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        assert popen.stdout is not None
        pump = threading.Thread(target=self._pump, args=(spec.name, popen.stdout), daemon=True)
        pump.start()
        child = _Child(spec, popen, pump)
        self.children.append(child)
        self.out(f"[띄우개] {spec.name} 띄움 (pid {popen.pid})")
        return child

    def _fill(self, arg: str) -> str:
        """명령 인자의 `{run}`(판 폴더), `{router}`(묶음의 라우터), `{home}`(사용자 홈 폴더: 레포 밖 보관함)을 채운다."""
        return (
            arg.replace("{run}", str(self.run_dir))
            .replace("{router}", self.stack.router)
            .replace("{home}", str(Path.home()))
        )

    def _pump(self, name: str, stream: IO[bytes]) -> None:
        for raw in iter(stream.readline, b""):
            self.out(f"[{name}] {raw.decode('utf-8', 'replace').rstrip()}")
        stream.close()

    def _bus(self) -> zenoh.Session:
        """띄우개의 세션: 라우터가 선 뒤 처음 쓸 때 연다."""
        if self._session is None:
            session = open_session(self.stack.router, namespace=self.stack.namespace)
            self._subs = [
                session.liveliness().declare_subscriber(
                    keys.alive(self.stack.app), self._on_alive, history=True
                ),
                session.declare_subscriber(keys.health(self.stack.app), self._on_health),
            ]
            self._session = session
        return self._session

    def _on_alive(self, sample: zenoh.Sample) -> None:
        if sample.kind == zenoh.SampleKind.PUT:
            with self._seen_lock:
                self._seen.add(str(sample.key_expr).rsplit("/", 1)[-1])

    def _on_health(self, sample: zenoh.Sample) -> None:
        try:
            envelope = Envelope.model_validate_json(sample.payload.to_bytes())
            health = unwrap(envelope, Health)
        except (ValidationError, ValueError):
            return
        now = (health.state, health.detail)
        if self._health.get(envelope.sender) != now:
            self._health[envelope.sender] = now
            detail = f" ({health.detail})" if health.detail else ""
            self.out(f"[건강] {envelope.sender}: {health.state}{detail}")

    def _ready(self, spec: ProcessSpec) -> bool:
        if spec.ready == "started":
            return True
        if isinstance(spec.ready, PortReady):
            return _port_open(spec.ready.port)
        if isinstance(spec.ready, KeyReady):
            replies = self._bus().get(spec.ready.key, timeout=0.5)
            return any(reply.ok is not None for reply in replies)
        self._bus()
        with self._seen_lock:
            return spec.name in self._seen

    def _wait_ready(self, child: _Child) -> bool:
        spec = child.spec
        deadline = time.monotonic() + spec.start_timeout_s
        while not self._stop.is_set():
            code = child.popen.poll()
            if code is not None:
                if code == 0:
                    self.out(f"[띄우개] {spec.name}이 할 일을 마쳤다")
                    return True
                self.out(f"[띄우개] {spec.name}이 준비 전에 끝났다 (코드 {code})")
                return False
            if self._ready(spec):
                self.out(f"[띄우개] {spec.name} 준비됨")
                return True
            if time.monotonic() > deadline:
                self.out(f"[띄우개] {spec.name}이 {spec.start_timeout_s:g}초 안에 준비되지 않았다")
                return False
            time.sleep(0.05)
        return False

    def _watch(self) -> int:
        while not self._stop.is_set():
            for child in self.children:
                code = child.popen.poll()
                if code is not None:
                    self.out(f"[띄우개] {child.spec.name}이 끝났다 (코드 {code}): 거꾸로 끈다")
                    return code
            time.sleep(0.1)
        self.out("[띄우개] 끄라고 했다: 거꾸로 끈다")
        return 0

    def _send_shutdown(self, name: str) -> None:
        envelope = wrap(
            Shutdown(reason="띄우개가 끈다"),
            sender=SENDER,
            seq=next(self._seq),
            t=time.time_ns() // 1_000_000,
        )
        self._bus().put(
            keys.shutdown(self.stack.app, name), envelope.model_dump_json(exclude_none=True)
        )

    def _stop_child(self, child: _Child) -> None:
        spec, popen = child.spec, child.popen
        if popen.poll() is None and spec.stop_signal:
            popen.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
            try:
                popen.wait(timeout=spec.stop_timeout_s)
            except subprocess.TimeoutExpired:
                self.out(
                    f"[띄우개] {spec.name}이 {spec.stop_timeout_s:g}초 안에 끝나지 않아 강제로 끈다"
                )
        elif popen.poll() is None and spec.ready == "alive" and self._session is not None:
            self._send_shutdown(spec.name)
            try:
                popen.wait(timeout=spec.stop_timeout_s)
            except subprocess.TimeoutExpired:
                self.out(
                    f"[띄우개] {spec.name}이 {spec.stop_timeout_s:g}초 안에 끝나지 않아 강제로 끈다"
                )
        forced = popen.poll() is None
        if forced:
            popen.terminate()
            try:
                popen.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                popen.kill()
                popen.wait()
        child.pump.join(timeout=2.0)
        how = "강제로 껐다" if forced else f"코드 {popen.returncode}"
        self.out(f"[띄우개] {spec.name} 꺼짐 ({how})")

    def _stop_all(self) -> None:
        try:
            for child in reversed(self.children):
                self._stop_child(child)
        finally:
            for sub in self._subs:
                sub.undeclare()
            self._subs = []
            if self._session is not None:
                self._session.close()
                self._session = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="horilab-launch",
        description="묶음 파일의 프로세스를 차례대로 띄우고, 하나가 끝나거나 Ctrl+C가 오면 거꾸로 끈다 (jenga 0003의 7)",
    )
    parser.add_argument("stack", type=Path, help="묶음 파일 (예: stacks/fake.toml)")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="레포 뿌리: 상대 경로의 기준 (기본: 지금 폴더)",
    )
    args = parser.parse_args(argv)
    try:
        stack = load_stack(args.stack)
        return Launcher(stack, root=args.root.resolve()).run()
    except LaunchError as error:
        _print(f"[띄우개] {error}")
        return 1
