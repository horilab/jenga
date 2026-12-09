"""그래픽카드 차례 (jenga 0010의 3, 0008의 3): 실물 판 → 사람(정답 도구의 클릭 AI) → 학습.

- 실물 판: hold-gpu 프로세스가 살아 있는 동안이다 (붙잡기 폴더의 <pid>.json). 실물 판을 돌 때 그 명령을 띄워 두고,
  모듈 묶음에는 그 프로세스를 하나 넣는다. 프로세스가 죽으면(멈추거나 PC가 꺼지면) 붙잡기가 저절로 풀린다.
- 사람 같은 앞 차례는 깔린 꾸러미가 entry points("horilab_pipeline.gpu")로 건다: Settings를 받아 GpuUser를 내거나
  (이 PC에 없으면) None을 낸다. 바탕은 정답 도구를 import하지 않는다.
- 일꾼은 앞 차례가 그래픽카드를 쓰는 동안 그래픽카드 일(needs의 gpu_mem_gb가 0보다 큰 일)을 가져가지 않고, 돌던
  그래픽카드 일은 멈춰 표에 돌려놓는다 (시도 수에 세지 않고, 다시 잡으면 학습이 마지막 저장 지점부터 잇는다).
- 그래픽카드 일을 시작하기 전에 앞 차례의 프로그램을 내리고(release), 그래픽카드 일이 없으면 올린다(resume).
  실물 판 동안은 내려 둔다.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from horilab_pipeline.steps import jobs_dir, load, registered

GPU_GROUP = "horilab_pipeline.gpu"


class GpuUser(Protocol):
    """학습보다 앞 차례로 그래픽카드를 쓰는 것 (정답 도구의 클릭 AI 등)."""

    name: str

    def wants(self) -> str | None:
        """지금 그래픽카드를 먼저 써야 하면 그 까닭, 아니면 None."""
        ...

    def release(self) -> None:
        """학습이나 실물 판에 그래픽카드를 넘기기 전에 부른다 (클릭 AI 내리기)."""
        ...

    def resume(self) -> None:
        """그래픽카드 일이 없을 때 부른다 (클릭 AI 올리기)."""
        ...


def holds_dir() -> Path:
    """실물 판의 붙잡기 파일을 두는 곳 (이 PC)."""
    return jobs_dir().parent / "gpu-holds"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def active_holds() -> list[str]:
    """살아 있는 실물 판 붙잡기의 까닭. 죽은 프로세스의 파일은 지운다 (다른 프로세스가 쥐고 있으면 다음에)."""
    root = holds_dir()
    found = []
    for path in sorted(root.glob("*.json")) if root.exists() else []:
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            alive = pid_alive(int(info["pid"]))
        except (OSError, ValueError, KeyError):
            alive, info = False, {}
        if alive:
            found.append(str(info.get("reason") or "실물 판"))
        else:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
    return found


UNLINK_TRIES = 50
"""붙잡기를 풀 때 지우기를 해 보는 수 (0.02 s 사이): 윈도에서는 일꾼이 읽는 동안 지울 수 없다"""


def hold_gpu(reason: str, *, stop: Callable[[], bool] = lambda: False, poll_s: float = 1.0) -> None:
    """실물 판 동안 그래픽카드를 붙잡는다: Ctrl+C나 stop()이 참이 될 때까지 (프로세스가 죽어도 풀린다)."""
    root = holds_dir()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{os.getpid()}.json"
    # 다 쓴 뒤 이름을 바꿔 단다: 읽는 쪽이 반쯤 쓴 파일을 죽은 붙잡기로 보고 지우지 않게
    writing = path.with_suffix(".writing")
    writing.write_text(
        json.dumps(
            {"pid": os.getpid(), "reason": reason, "since": datetime.now(UTC).isoformat()},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.replace(writing, path)
    try:
        while not stop():
            time.sleep(poll_s)
    finally:
        for _ in range(UNLINK_TRIES):
            try:
                path.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.02)


def is_gpu_job(needs: dict[str, Any]) -> bool:
    return float(needs.get("gpu_mem_gb") or 0) > 0


class Arbiter:
    """이 PC의 그래픽카드 차례. 일꾼이 일을 잡기 전과 그래픽카드 일을 돌리는 동안 묻는다."""

    def __init__(self, users: Sequence[GpuUser] = ()) -> None:
        self.users = list(users)

    def blocker(self) -> str | None:
        """그래픽카드 일을 막는 앞 차례의 까닭 (없으면 None). 실물 판이 먼저다."""
        holds = active_holds()
        if holds:
            return f"실물 판: {holds[0]}"
        for user in self.users:
            if (why := user.wants()) is not None:
                return why
        return None

    def before_gpu_job(self) -> None:
        """그래픽카드 일을 돌리기 전: 앞 차례의 프로그램을 내린다."""
        for user in self.users:
            user.release()

    def idle(self) -> None:
        """그래픽카드 일이 없을 때: 실물 판 동안은 내려 두고, 아니면 올린다."""
        holding = bool(active_holds())
        for user in self.users:
            if holding:
                user.release()
            else:
                user.resume()


def load_arbiter(settings: Any, log: Callable[[str], None] = print) -> Arbiter:
    """깔린 꾸러미가 건 앞 차례들로 그래픽카드 차례를 만든다 (이 PC에 없는 것은 None을 낸다)."""
    users: list[GpuUser] = []
    for name, target in sorted(registered(GPU_GROUP).items()):
        user = load(target)(settings)
        if user is not None:
            users.append(user)
            log(f"그래픽카드 차례: {name}")
    return Arbiter(users)
