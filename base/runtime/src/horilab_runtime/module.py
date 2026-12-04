"""모듈 틀 (jenga 0003의 7): 라우터에 붙은 세션, 살아 있음 토큰, 건강, 끄기 신호, 시각, 메시지 내기.

띄우개가 환경 변수로 응용, 모듈 이름, 라우터, 판 폴더를 준다 (`Module.from_env`):

    with Module.from_env() as m:
        ...준비...
        m.ready("기록 중")   # 살아 있음 토큰을 낸다: 띄우개가 이것을 보고 다음 모듈을 띄운다
        m.stopping.wait()    # 끄기 신호
"""

import itertools
import os
import subprocess
import threading
from pathlib import Path
from types import TracebackType
from typing import Self

import zenoh
from pydantic import ValidationError

from horilab_msgs import Envelope, Health, HealthState, Message, RunKind, Shutdown, unwrap, wrap
from horilab_runtime import keys
from horilab_runtime.clock import Clock, WallClock
from horilab_runtime.session import DEFAULT_ROUTER, open_session

ENV_APP = "HORILAB_APP"
ENV_MODULE = "HORILAB_MODULE"
ENV_ROUTER = "HORILAB_ROUTER"
ENV_NAMESPACE = "HORILAB_NAMESPACE"
ENV_RUN_DIR = "HORILAB_RUN_DIR"
ENV_RUN_KIND = "HORILAB_RUN_KIND"


def _run_kind(value: str | None) -> RunKind | None:
    if value == "real":
        return "real"
    if value == "sim":
        return "sim"
    if value == "fake":
        return "fake"
    return None


class Module:
    """모듈 하나의 틀. `with` 문 안에서만 버스를 쓴다."""

    def __init__(
        self,
        app: str,
        name: str,
        *,
        router: str = DEFAULT_ROUTER,
        namespace: str | None = None,
        clock: Clock | None = None,
        run_dir: Path | None = None,
        run_kind: RunKind | None = None,
    ) -> None:
        self.app = keys.check_name(app)
        self.name = keys.check_name(name)
        self.router = router
        self.namespace = namespace
        self.clock: Clock = clock or WallClock()
        self.run_dir = run_dir
        """판 폴더 (띄우개가 만든다, 0003의 6)"""
        self.run_kind: RunKind | None = run_kind
        self.stopping = threading.Event()
        """끄기 신호를 받았다"""
        self.stop_reason = ""
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._session: zenoh.Session | None = None
        self._token: zenoh.LivelinessToken | None = None
        self._shutdown_sub: zenoh.Subscriber[None] | None = None

    @classmethod
    def from_env(cls, *, clock: Clock | None = None) -> Self:
        """띄우개가 준 환경 변수로 만든다."""
        env = os.environ
        run_dir = env.get(ENV_RUN_DIR)
        return cls(
            env[ENV_APP],
            env[ENV_MODULE],
            router=env.get(ENV_ROUTER, DEFAULT_ROUTER),
            namespace=env.get(ENV_NAMESPACE) or None,
            clock=clock,
            run_dir=Path(run_dir) if run_dir else None,
            run_kind=_run_kind(env.get(ENV_RUN_KIND)),
        )

    @property
    def session(self) -> zenoh.Session:
        if self._session is None:
            raise RuntimeError("모듈의 세션은 with 문 안에서만 쓴다")
        return self._session

    def __enter__(self) -> Self:
        self._session = open_session(self.router, namespace=self.namespace)
        self._shutdown_sub = self._session.declare_subscriber(
            keys.shutdown(self.app, self.name), self._on_shutdown
        )
        self.health("starting")
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        try:
            if error is not None and not isinstance(error, KeyboardInterrupt):
                self.health("error", f"{type(error).__name__}: {error}")
            else:
                self.health("stopping", self.stop_reason)
        finally:
            if self._token is not None:
                self._token.undeclare()
                self._token = None
            if self._shutdown_sub is not None:
                self._shutdown_sub.undeclare()
                self._shutdown_sub = None
            self.session.close()
            self._session = None

    def ready(self, detail: str = "") -> None:
        """준비를 마쳤다: 살아 있음 토큰을 내고 건강을 ok로 둔다."""
        if self._token is None:
            self._token = self.session.liveliness().declare_token(keys.alive(self.app, self.name))
        self.health("ok", detail)

    def publish(self, key: str, msg: Message, *, id: int | None = None) -> Envelope:
        """메시지를 봉투에 넣어 낸다: 보낸 모듈 이름, 이 모듈의 차례, 버스 시각을 넣는다. 기록이 빠지지 않게 보내는
        줄이 차면 버리지 않고 기다린다 (Zenoh의 기본은 버리기다)."""
        with self._lock:
            seq = next(self._seq)
        envelope = wrap(msg, sender=self.name, seq=seq, t=self.clock.now_ms(), id=id)
        self.session.put(
            key,
            envelope.model_dump_json(exclude_none=True),
            congestion_control=zenoh.CongestionControl.BLOCK,
        )
        return envelope

    def health(self, state: HealthState, detail: str = "") -> None:
        self.publish(keys.health(self.app, self.name), Health(state=state, detail=detail))

    def wait_alive(self, module: str, timeout_s: float) -> bool:
        """다른 모듈의 살아 있음 토큰이 보일 때까지 벽시계로 기다린다. 보이면 참이다."""
        seen = threading.Event()

        def on_token(sample: zenoh.Sample) -> None:
            if sample.kind == zenoh.SampleKind.PUT:
                seen.set()

        sub = self.session.liveliness().declare_subscriber(
            keys.alive(self.app, module), on_token, history=True
        )
        try:
            return seen.wait(timeout_s)
        finally:
            sub.undeclare()

    def _on_shutdown(self, sample: zenoh.Sample) -> None:
        try:
            self.stop_reason = unwrap(
                Envelope.model_validate_json(sample.payload.to_bytes()), Shutdown
            ).reason
        except (ValidationError, ValueError):
            self.stop_reason = "끄기 신호"
        self.stopping.set()


def repo_commit(path: Path) -> str:
    """레포의 지금 커밋 (판 정보). 커밋하지 않은 고침이 있으면 끝에 `+`, git으로 읽지 못하면 `unknown`이다."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+" if dirty else "")
