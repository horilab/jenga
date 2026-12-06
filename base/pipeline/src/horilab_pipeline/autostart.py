"""로그인하면 일꾼(집 PC는 스케줄러도)이 창 없이 저절로 뜨게 한다 (jenga 0008의 3).

python -m horilab_pipeline autostart on [--scheduler] | start | stop | off | status

- on: 깔고 지금 띄운다. start: 지금 띄운다. stop: 하던 일을 표에 돌려놓고 멈춘다 (다음 로그인에 다시 뜬다).
  off: 멈추고 지운다. status: 깔린 것과 도는지.
- 윈도: 작업 스케줄러의 로그인 작업 horilab-worker, horilab-scheduler. 창 없는 pythonw로 띄우고, 시간 제한을
  두지 않고, 배터리라고 멈추지 않는다 (배터리일 때 일을 받지 않는 것은 일꾼이 한다). 잘못으로 꺼지면 1분 뒤
  다시 띄운다. 멈춤은 기록 옆의 .stop 파일로 한다: 창 없는 프로세스는 Ctrl+C를 받지 못한다.
- 맥: 로그인 항목(launchd 에이전트 ~/Library/LaunchAgents/horilab.<역할>.plist). 꺼지면 다시 띄운다. 멈춤은
  launchctl bootout이고, 일꾼은 SIGTERM을 받으면 하던 일을 표에 돌려놓고 끝낸다.
- 기록: 윈도 %LOCALAPPDATA%\\horilab, 맥 ~/Library/Logs/horilab의 <역할>.log (1 MB씩 넷까지 돌려 쓴다).
- 이 명령을 돌린 가상환경으로 띄운다. 일꾼은 개발 폴더가 아니라 홈 폴더에 받은 jenga(main)에서 돌린다: 고치던
  코드가 도는 일에 섞이지 않고, 세 PC가 같은 방식이다.
"""

from __future__ import annotations

import base64
import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

from horilab_pipeline.worker import NO_WINDOW

ROLES = ("worker", "scheduler")
# 멈추라는 말을 받은 일꾼이 하던 일을 표에 돌려놓고 끝날 때까지 기다리는 시간. 넘으면 강제로 끈다
STOP_WAIT_S = 60.0


def log_dir() -> Path:
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "horilab"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / "horilab"
    return Path.home() / ".local" / "state" / "horilab"


def log_file(role: str) -> Path:
    return log_dir() / f"{role}.log"


def stop_file(log: Path) -> Path:
    """기록 파일 옆의 멈춤 파일 (worker.log → worker.stop)."""
    return log.with_suffix(".stop")


def launch_command(role: str, prefix: Path) -> list[str]:
    """가상환경 prefix의 파이썬으로 역할을 띄우는 명령. 윈도는 창 없는 pythonw다."""
    if sys.platform == "win32":
        python = prefix / "Scripts" / "pythonw.exe"
    else:
        python = prefix / "bin" / "python"
    return [str(python), "-m", "horilab_pipeline", role, "--log", str(log_file(role))]


def autostart(action: str, *, scheduler: bool = False) -> str:
    """action을 하고 지금 상태를 글로 돌려준다."""
    prefix = Path(sys.prefix)
    roles = ["worker", "scheduler"] if scheduler else ["worker"]
    if sys.platform == "win32":
        return _windows(action, roles, prefix)
    if sys.platform == "darwin":
        return _mac(action, roles, prefix)
    raise RuntimeError("윈도와 맥만 된다")


# --- 윈도: 작업 스케줄러 ---


def task_name(role: str) -> str:
    return f"horilab-{role}"


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def windows_install_script(roles: list[str], prefix: Path) -> str:
    """로그인 작업을 만드는 PowerShell (이미 있으면 바꾼다)."""
    lines = [
        "$ErrorActionPreference = 'Stop'",
        "$me = [Security.Principal.WindowsIdentity]::GetCurrent().Name",
        "$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited",
        "$trigger = New-ScheduledTaskTrigger -AtLogOn -User $me",
        # 시간 제한 없음, 배터리라고 안 멈춤, 잘못으로 꺼지면 1분 뒤 다시, 둘을 겹쳐 띄우지 않음
        "$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries"
        " -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999"
        " -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -MultipleInstances IgnoreNew",
    ]
    for role in roles:
        exe, *args = launch_command(role, prefix)
        lines += [
            f"$action = New-ScheduledTaskAction -Execute {_quote(exe)}"
            f" -Argument {_quote(subprocess.list2cmdline(args))}"
            f" -WorkingDirectory {_quote(str(prefix.parent))}",
            f"Register-ScheduledTask -TaskName {_quote(task_name(role))} -Action $action"
            " -Trigger $trigger -Principal $principal -Settings $settings -Force | Out-Null",
        ]
    return "\n".join(lines)


def _powershell(script: str) -> str:
    body = "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n" + script
    encoded = base64.b64encode(body.encode("utf-16-le")).decode()
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_WINDOW,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError((done.stderr or done.stdout).strip())
    return done.stdout.strip()


def _windows_states() -> dict[str, str]:
    """깔린 역할 → 작업 상태 (Running, Ready 등)."""
    out = _powershell(
        "Get-ScheduledTask -TaskName 'horilab-*' -ErrorAction SilentlyContinue | "
        "ForEach-Object { $_.TaskName + '=' + $_.State }"
    )
    states: dict[str, str] = {}
    for line in out.splitlines():
        name, _, state = line.partition("=")
        role = name.strip().removeprefix("horilab-")
        if role in ROLES:
            states[role] = state.strip()
    return states


def _windows_stop(roles: list[str]) -> list[str]:
    """멈춤 파일을 놓고 끝나기를 기다린다. 제때 안 끝나 강제로 끈 역할들."""
    for role in roles:
        flag = stop_file(log_file(role))
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.touch()
    deadline = time.monotonic() + STOP_WAIT_S
    running = roles
    while running and time.monotonic() < deadline:
        time.sleep(2)
        states = _windows_states()
        running = [role for role in roles if states.get(role) == "Running"]
    for role in running:
        _powershell(f"Stop-ScheduledTask -TaskName {_quote(task_name(role))}")
    for role in roles:
        stop_file(log_file(role)).unlink(missing_ok=True)
    return running


def _windows(action: str, roles: list[str], prefix: Path) -> str:
    states = _windows_states()
    forced: list[str] = []
    if action == "on":
        forced = _windows_stop([role for role in roles if states.get(role) == "Running"])
        log_dir().mkdir(parents=True, exist_ok=True)
        _powershell(windows_install_script(roles, prefix))
        for role in roles:
            _powershell(f"Start-ScheduledTask -TaskName {_quote(task_name(role))}")
    elif action == "start":
        for role in states:
            stop_file(log_file(role)).unlink(missing_ok=True)
            _powershell(f"Start-ScheduledTask -TaskName {_quote(task_name(role))}")
    elif action in ("stop", "off"):
        forced = _windows_stop([role for role, state in states.items() if state == "Running"])
        if action == "off":
            for role in states:
                _powershell(
                    f"Unregister-ScheduledTask -TaskName {_quote(task_name(role))} -Confirm:$false"
                )
    time.sleep(1)
    return _summary(_windows_states(), forced)


# --- 맥: launchd 에이전트 ---


def agent_label(role: str) -> str:
    return f"horilab.{role}"


def agent_file(role: str) -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{agent_label(role)}.plist"


def agent_plist(role: str, prefix: Path) -> dict[str, object]:
    return {
        "Label": agent_label(role),
        "ProgramArguments": launch_command(role, prefix),
        "WorkingDirectory": str(prefix.parent),
        "RunAtLoad": True,
        "KeepAlive": True,
        # SIGTERM을 받은 일꾼이 하던 일을 표에 돌려놓고 끝낼 시간 (단계 멈춤 10초 포함)
        "ExitTimeOut": 30,
        # 일꾼의 기록은 --log 파일에 남는다. 여기는 파이썬이 뜨지도 못할 때의 출력이다
        "StandardOutPath": str(log_dir() / f"{role}.launchd.log"),
        "StandardErrorPath": str(log_dir() / f"{role}.launchd.log"),
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True, check=False)


def _mac(action: str, roles: list[str], prefix: Path) -> str:
    if sys.platform == "win32":
        raise RuntimeError("맥에서만 된다")
    domain = f"gui/{os.getuid()}"
    installed = [role for role in ROLES if agent_file(role).exists()]
    notes: list[str] = []
    if action == "on":
        log_dir().mkdir(parents=True, exist_ok=True)
        for role in roles:
            _launchctl("bootout", f"{domain}/{agent_label(role)}")
            path = agent_file(role)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as out:
                plistlib.dump(agent_plist(role, prefix), out)
            done = _launchctl("bootstrap", domain, str(path))
            if done.returncode != 0:
                notes.append(
                    f"{role}: 지금 띄우지 못했다, 다음 로그인에 뜬다 ({done.stderr.strip()})"
                )
    elif action == "start":
        for role in installed:
            _launchctl("bootstrap", domain, str(agent_file(role)))
    elif action in ("stop", "off"):
        for role in installed:
            _launchctl("bootout", f"{domain}/{agent_label(role)}")
            if action == "off":
                agent_file(role).unlink(missing_ok=True)
    states: dict[str, str] = {}
    for role in ROLES:
        if not agent_file(role).exists():
            continue
        printed = _launchctl("print", f"{domain}/{agent_label(role)}")
        running = printed.returncode == 0 and "state = running" in printed.stdout
        states[role] = "Running" if running else "Ready"
    return _summary(states, [], notes)


def _summary(states: dict[str, str], forced: list[str], notes: list[str] | None = None) -> str:
    if states:
        shown = ", ".join(f"{role}: {state}" for role, state in sorted(states.items()))
    else:
        shown = "깔린 것 없음"
    lines = [f"{shown} (기록 {log_dir()})"]
    lines += [
        f"{role}: 제때 안 끝나 강제로 껐다 (하던 일은 2분 뒤 표로 돌아간다)" for role in forced
    ]
    lines += notes or []
    return "\n".join(lines)
