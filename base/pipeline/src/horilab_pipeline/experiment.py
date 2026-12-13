"""실험 단계 `experiment`: 여러 PC가 갈래(R&D 브랜치)의 실험을 나눠 돈다 (jenga CLAUDE.md의 "갈래 진행").

일꾼은 자기 레포(PC마다 홈 폴더의 clone)에 그 커밋을 받고(git fetch, 작업 트리는 그대로 둔다), 실험 폴더만 이 일의
작업 폴더에 꺼낸다. NAS의 입력을 받아 스크립트를 돌리고, 결과 폴더를 NAS에 올린다. 스크립트는 맨 위에 꾸러미와 판을
적은 uv 스크립트(PEP 723)라 `uv run --script`가 따로 된 환경에서 돌린다: 워크스페이스 가상환경을 바꾸지 않고, PC마다
같은 판으로 돈다. 올린 지 일주일이 안 된 판은 스크립트의 `[tool.uv] exclude-newer`로 막는다.

args
- commit: 커밋 40자 (GitHub에 올린 것). 가지 이름은 움직여서 받지 않는다
- folder: 레포 안의 실험 폴더 (예: rnd/004-video-push)
- script: 그 폴더 안의 스크립트 (예: phase_corr.py)
- argv: 스크립트에 넘길 인자. "{in}"은 입력 폴더, "{out}"은 결과 폴더로 바뀐다
- inputs: 이름 → NAS 경로(레포 이름부터, 파일이나 폴더). 입력 폴더의 <이름>/ 아래로 받는다
- out: 결과를 올릴 NAS 경로 (없으면 <레포 이름>/experiments/<폴더 끝 이름>/<일 번호>)
- timeout_s: 스크립트가 이보다 오래 돌면 멈추고 실패로 둔다 (없으면 끝까지)

결과 폴더에는 스크립트의 출력(log.txt)이 늘 들어간다. 스크립트가 실패해도 쓴 것까지 올리고 일을 실패로 둔다.
일의 결과는 올린 곳, 커밋, 일꾼, 걸린 시간, 결과 폴더의 result.json(있으면)이다.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from horilab_archive.nas import NO_WINDOW, Nas
from horilab_archive.settings import Settings
from horilab_pipeline.steps import StepContext

COMMIT = re.compile(r"[0-9a-f]{40}")


class Files(Protocol):
    """NAS 파일 (horilab_archive.nas.Nas에서 쓰는 것만)."""

    def copy_down(self, rel: str, local: Path, files: list[str] | None = None) -> None: ...

    def copy_up(self, local: Path, rel: str) -> None: ...

    def missing_up(self, local: Path, rel: str) -> list[str]: ...


def experiment_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    nas = Nas.from_settings(Settings.load())
    return run_experiment(args, ctx, nas=nas, repo=repo_root(), work=ctx.work_folder())


def run_experiment(
    args: dict[str, Any], ctx: StepContext, *, nas: Files, repo: Path, work: Path
) -> dict[str, Any]:
    commit = str(args["commit"])
    if not COMMIT.fullmatch(commit):
        raise ValueError(f"커밋은 40자 값이어야 한다 (가지 이름은 움직인다): {commit!r}")
    folder = relative(str(args["folder"]), "folder")
    script = relative(str(args["script"]), "script")
    out_rel = str(
        args.get("out") or f"{repo.name}/experiments/{PurePosixPath(folder).name}/{ctx.job_id}"
    )

    code = checkout(repo, commit, folder, work / "code")
    inputs, out = work / "in", work / "out"
    for name, rel in dict(args.get("inputs") or {}).items():
        nas.copy_down(str(rel), inputs / relative(str(name), "inputs의 이름"))
    inputs.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)  # 앞 시도가 남긴 결과를 올리지 않는다
    out.mkdir(parents=True)
    argv = [
        str(arg).replace("{in}", str(inputs)).replace("{out}", str(out))
        for arg in args.get("argv") or []
    ]
    timeout = float(args["timeout_s"]) if args.get("timeout_s") else None

    start = time.monotonic()
    status = run_script(code / script, argv, out / "log.txt", cwd=work, timeout_s=timeout)
    seconds = round(time.monotonic() - start, 1)
    nas.copy_up(out, out_rel)
    if missing := nas.missing_up(out, out_rel):
        raise RuntimeError(f"NAS {out_rel}에 덜 올라갔다: {missing[:5]}")
    if status != 0:
        tail = (out / "log.txt").read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        why = "시간이 넘어 멈췄다" if status is None else f"끝 코드 {status}"
        raise RuntimeError(f"스크립트 {why} (결과 폴더는 NAS {out_rel}):\n" + "\n".join(tail))
    result = out / "result.json"
    return {
        "out": out_rel,
        "commit": commit,
        "worker": ctx.worker,
        "seconds": seconds,
        "result": json.loads(result.read_text(encoding="utf-8")) if result.exists() else None,
    }


def relative(value: str, what: str) -> str:
    """레포나 폴더 안의 상대 경로만 받는다 ('/'로 적는다)."""
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"{what}는 안쪽의 상대 경로여야 한다: {value!r}")
    return path.as_posix()


def repo_root() -> Path:
    """이 꾸러미가 깔린 레포 (일꾼은 홈 폴더의 clone)."""
    return Path(git(Path(__file__).parent, "rev-parse", "--show-toplevel").decode().strip())


def git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=False, creationflags=NO_WINDOW
    )
    if done.returncode != 0:
        error = done.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise RuntimeError(f"git {args[0]} 실패: {error}")
    return done.stdout


def has_commit(repo: Path, commit: str) -> bool:
    try:
        git(repo, "cat-file", "-e", f"{commit}^{{commit}}")
    except RuntimeError:
        return False
    return True


def checkout(repo: Path, commit: str, folder: str, into: Path) -> Path:
    """커밋의 실험 폴더만 into/<folder>에 꺼낸다. 레포에 그 커밋이 없으면 origin에서 받는다."""
    if not has_commit(repo, commit):
        git(repo, "fetch", "--quiet", "origin")
        if not has_commit(repo, commit):
            git(repo, "fetch", "--quiet", "origin", commit)
    data = git(repo, "archive", "--format=tar", commit, "--", folder)
    if into.exists():
        shutil.rmtree(into)
    into.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(into, filter="data")
    return into / folder


def uv() -> str:
    """uv 실행 파일. 창 없이 뜬 일꾼의 PATH에 없을 수 있어(맥) 설치기가 두는 자리도 본다."""
    if found := shutil.which("uv"):
        return found
    for home in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin"):
        exe = home / ("uv.exe" if sys.platform == "win32" else "uv")
        if exe.exists():
            return str(exe)
    raise RuntimeError("uv를 못 찾았다 (PATH, ~/.local/bin, ~/.cargo/bin)")


def run_script(
    script: Path, argv: list[str], log: Path, *, cwd: Path, timeout_s: float | None
) -> int | None:
    """uv 스크립트를 돌려 출력을 log에 쓴다. 끝 코드, 시간이 넘어 멈췄으면 None."""
    with log.open("wb") as out:
        process = subprocess.Popen(
            [uv(), "run", "--no-progress", "--script", str(script), *argv],
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=os.environ | {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"},
            # 시간이 넘으면 uv가 띄운 파이썬까지 같이 멈춘다
            start_new_session=sys.platform != "win32",
            creationflags=NO_WINDOW,
        )
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    capture_output=True,
                    check=False,
                    creationflags=NO_WINDOW,
                )
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return None
