"""자동 시작: 로그인 작업과 로그인 항목의 내용 (실제로 깔고 지우는 것은 세 PC에서 본다)."""

from pathlib import Path

from horilab_pipeline.autostart import (
    agent_plist,
    launch_command,
    log_file,
    stop_file,
    windows_install_script,
)

PREFIX = Path("/home/me/jenga/.venv")


def test_the_worker_starts_from_the_venv_with_a_log_file() -> None:
    command = launch_command("worker", PREFIX)
    assert command[0].startswith(str(PREFIX))
    assert command[1:4] == ["-m", "horilab_pipeline", "worker"]
    assert command[4:] == ["--log", str(log_file("worker"))]
    assert stop_file(log_file("worker")).name == "worker.stop"


def test_the_windows_task_runs_at_logon_without_limits() -> None:
    script = windows_install_script(["worker", "scheduler"], PREFIX)
    assert "-AtLogOn" in script and "-LogonType Interactive" in script
    # 시간 제한이 없고, 배터리라고 멈추지 않고, 꺼지면 다시 띄운다
    assert "-ExecutionTimeLimit ([TimeSpan]::Zero)" in script
    assert "-DontStopIfGoingOnBatteries" in script and "-RestartCount" in script
    assert "'horilab-worker'" in script and "'horilab-scheduler'" in script
    assert f"-WorkingDirectory '{PREFIX.parent}'" in script


def test_the_mac_agent_runs_at_login_and_comes_back() -> None:
    plist = agent_plist("worker", PREFIX)
    assert plist["Label"] == "horilab.worker"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert plist["ProgramArguments"] == launch_command("worker", PREFIX)
    assert plist["WorkingDirectory"] == str(PREFIX.parent)
