"""리허설 여럿을 한꺼번에 돌리고 한 표로 모은다 (갈래 007). 뿌리 폴더에서 돌린다. 실물 로봇과 카메라에 붙지 않는다.

    uv run python -X utf8 build/wt/007-tools/rnd/007-tools/rehearse_many.py 이름="push_tower.py 옵션" …

--real-pace는 실물과 같은 빠르기(속도 비율 50 %)로 돌아 한 판에 드는 시간을 잰다. 사진에 드는 시간은 `--faults slow`로 넣는다.

판마다 라우터·시뮬레이션 서버·컨트롤러의 문을 따로 연다 (그래서 실물 판과 같이 돌 수도 있다). 기록은 build/rehearse/<이름>.log, 판 폴더는
records/games/…_sim-<이름>이다.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path("build") / "rehearse"
STACK = """app = "jenga"
name = "{name}"
kind = "sim"
router = "tcp/127.0.0.1:{router}"

[[process]]
name = "router"
cmd = [".tools/zenohd/bin/zenohd", "--listen", "tcp/127.0.0.1:{router}", "--no-multicast-scouting"]
ready = {{ port = {router} }}
env = {{ RUST_LOG = "warn" }}

[[process]]
name = "sim"
cmd = ["../horibot/.venv/Scripts/python.exe", "-X", "utf8", "-m", "horibot_sim", "--port", "{sim}"]
cwd = "../horibot"
ready = {{ port = {sim} }}
start_timeout_s = 90.0

[[process]]
name = "controller"
cmd = ["../horibot/target/release/horibot-controller", "serve", "--sim", "127.0.0.1:{sim}", "--listen", "127.0.0.1:{api}", "--auto", "--pace", "{pace}"]
cwd = "../horibot"
ready = {{ port = {api} }}

[[process]]
name = "robot-module"
cmd = ["../horibot/target/release/horibot-robot-module", "serve", "--robot", "horibot", "--router", "{{router}}", "--controller", "ws://127.0.0.1:{api}/api"]
cwd = "../horibot"
ready = {{ key = "robot/horibot/info" }}

[[process]]
name = "sim-human"
cmd = ["python", "-c", "import subprocess, time\\ndo = lambda *a: subprocess.run(['../horibot/target/release/horibot-remote.exe', '--url', 'ws://127.0.0.1:{api}/api', *a], capture_output=True)\\ntime.sleep(1)\\ndo('speed', '{speed}')\\nwhile True:\\n    do('unlock')\\n    time.sleep(2)"]
ready = "started"

[[process]]
name = "recorder"
cmd = ["python", "-m", "horilab_record"]

[[process]]
name = "push-tower"
cmd = {cmd}
start_timeout_s = 60.0
stop_timeout_s = 300.0
"""


DOORS = (7460, 5610, 5710)
"""라우터, 시뮬레이션 서버, 컨트롤러의 문 (판마다 번호를 더한다)"""


def free_from(k: int) -> int:
    """k부터 세어, 세 문이 다 비어 있는 첫 번호: 다른 묶음이 돌고 있어도 그 컨트롤러에 붙지 않는다 (12-23: 두 묶음이 서로 조종권을 빼앗았다)."""
    while True:
        try:
            for door in DOORS:
                with socket.socket() as s:
                    s.bind(("127.0.0.1", door + k))
            return k
        except OSError:
            k += 1


def main(cases: list[str]) -> int:
    pace, speed = "fast", 100
    if cases and cases[0] == "--real-pace":
        pace, speed, cases = "real", 50, cases[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    running = []
    k = os.getpid() % 16 * 6 - 1  # 같은 때 띄운 묶음은 다른 번호에서 시작한다
    for case in cases:
        k = free_from(k + 1)
        name, _, args = case.partition("=")
        cmd = ["python", "-X", "utf8", (HERE / "push_tower.py").as_posix(), *args.split()]
        text = STACK.format(
            name=name,
            router=DOORS[0] + k,
            sim=DOORS[1] + k,
            api=DOORS[2] + k,
            pace=pace,
            speed=speed,
            cmd=json.dumps(cmd, ensure_ascii=False),
        )
        (OUT / f"{name}.toml").write_text(text, encoding="utf-8")
        log = (OUT / f"{name}.log").open("w", encoding="utf-8")
        launch = [str(Path(sys.executable).parent / "horilab-launch"), str(OUT / f"{name}.toml")]
        running.append((name, time.monotonic(), subprocess.Popen(launch, stdout=log, stderr=log)))
        time.sleep(1.0)
    left = {name: (t0, p) for name, t0, p in running}
    while left:
        time.sleep(0.5)
        for name, (t0, p) in list(left.items()):
            if p.poll() is None:
                continue
            del left[name]
            text = (OUT / f"{name}.log").read_text(encoding="utf-8", errors="replace")
            ends = [line for line in text.splitlines() if "결과:" in line or "멈춤:" in line]
            told = (
                ends[-1].split("] ", 1)[-1][-400:]
                if ends
                else "결과가 없다 (판이 끝까지 가지 못했다)"
            )
            print(
                f"{name}: {time.monotonic() - t0:.0f}초, 코드 {p.returncode}\n    {told}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
