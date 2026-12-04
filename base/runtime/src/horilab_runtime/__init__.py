"""모듈 틀과 띄우개 (jenga docs/decisions/0003-run-side-structure.md의 7).

- `Module`: 라우터에 붙은 세션, 살아 있음 토큰, 건강, 끄기 신호, 시각, 메시지 내기.
- `Executor`: 단계 생성기(솜씨와 흐름)를 모듈의 스레드 하나에서 돌리며 물음마다 앞뒤로 기록한다.
- 시각: 버스 시각(`BusClock`), 벽시계, 손으로 돌리는 시각.
- 띄우개: `uv run horilab-launch stacks/<이름>.toml` (`horilab_runtime.launch`).

젠가를 모른다 (horibot 0046의 4의 경계 6).
"""

from horilab_runtime import keys
from horilab_runtime.clock import BusClock, Clock, ClockStalled, ManualClock, WallClock
from horilab_runtime.executor import Executor, Interrupted
from horilab_runtime.module import (
    ENV_APP,
    ENV_MODULE,
    ENV_NAMESPACE,
    ENV_ROUTER,
    ENV_RUN_DIR,
    ENV_RUN_KIND,
    Module,
    repo_commit,
)
from horilab_runtime.session import DEFAULT_ROUTER, free_endpoint, open_router, open_session

__all__ = [
    "DEFAULT_ROUTER",
    "ENV_APP",
    "ENV_MODULE",
    "ENV_NAMESPACE",
    "ENV_ROUTER",
    "ENV_RUN_DIR",
    "ENV_RUN_KIND",
    "BusClock",
    "Clock",
    "ClockStalled",
    "Executor",
    "Interrupted",
    "ManualClock",
    "Module",
    "WallClock",
    "free_endpoint",
    "keys",
    "open_router",
    "open_session",
    "repo_commit",
]
