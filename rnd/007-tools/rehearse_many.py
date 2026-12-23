"""리허설 여럿을 한꺼번에 돌리고 한 표로 모은다 (갈래 007). 뿌리 폴더에서 돌린다. 실물 로봇과 카메라에 붙지 않는다.

    uv run python -X utf8 build/wt/007-tools/rnd/007-tools/rehearse_many.py 이름="push_tower.py 옵션" …
    …  이름="옵션 --faults die@벌려_잡기 >> --faults press:40"      # 끊긴 판을 다시 띄워 잇는다

- `>>` 뒤는 다시 띄우는 판이다: 앞의 옵션에서 --faults만 빼고 --resume과 그 뒤에 적은 것을 붙인다. 시뮬레이션 로봇과 컨트롤러는 그대로 떠
  있고 (바깥 묶음), 라우터부터 뒤는 실물처럼 새로 뜬다 (안쪽 묶음).
- --real-pace는 실물과 같은 빠르기(속도 비율 50 %)로 돌아 한 판에 드는 시간을 잰다. 사진에 드는 시간은 `--faults slow`로 넣는다.

판마다 라우터·시뮬레이션 서버·컨트롤러의 문을 따로 연다 (그래서 실물 판과 같이 돌 수도 있다). 기록은 build/rehearse/<이름>.log, 판 폴더는
records/games/…_sim-<이름>이다.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
OUT = Path("build") / "rehearse"
OUTER = """app = "jenga"
name = "{name}"
kind = "sim"
records = "{out}/outer"

[[process]]
name = "sim"
cmd = ["../horibot/.venv/Scripts/python.exe", "-X", "utf8", "-m", "horibot_sim", "--port", "{sim}"]
cwd = "../horibot"
ready = {{ port = {sim} }}
start_timeout_s = 90.0
{fault}
[[process]]
name = "controller"
cmd = ["../horibot/target/release/horibot-controller", "serve", "--sim", "127.0.0.1:{joined}", "--listen", "127.0.0.1:{api}", "--auto", "--pace", "{pace}"]
cwd = "../horibot"
ready = {{ port = {api} }}

[[process]]
name = "turns"
cmd = ["python", "-X", "utf8", "{here}/rehearse_many.py", "--turns", "{name}", "{api}", "{speed}"]
ready = "started"
"""
FAULT = """
[[process]]
name = "sim-fault"
cmd = ["python", "-X", "utf8", "{here}/sim_fault.py", "{joined}", "{sim}", "{out}/{name}.fault"]
ready = "started"
"""
"""보호 정지를 넣는 판에서만 시뮬레이션 서버 앞에 선다 (`sim_fault.py`)"""
INNER = """app = "jenga"
name = "{name}"
kind = "sim"
router = "tcp/127.0.0.1:{router}"

[[process]]
name = "router"
cmd = [".tools/zenohd/bin/zenohd", "--listen", "tcp/127.0.0.1:{router}", "--no-multicast-scouting"]
ready = {{ port = {router} }}
env = {{ RUST_LOG = "warn" }}

[[process]]
name = "robot-module"
cmd = ["../horibot/target/release/horibot-robot-module", "serve", "--robot", "horibot", "--router", "{{router}}", "--controller", "ws://127.0.0.1:{api}/api"]
cwd = "../horibot"
ready = {{ key = "robot/horibot/info" }}

[[process]]
name = "recorder"
cmd = ["python", "-m", "horilab_record"]

[[process]]
name = "push-tower"
cmd = {cmd}
start_timeout_s = 60.0
stop_timeout_s = 300.0
"""


DOORS = (7460, 5610, 5710, 5810)
"""라우터, 시뮬레이션 서버, 컨트롤러, 고장을 넣는 것의 문 (판마다 번호를 더한다)"""


def free_from(k: int) -> int:
    """k부터 세어, 문이 다 비어 있는 첫 번호: 다른 묶음이 돌고 있어도 그 컨트롤러에 붙지 않는다 (12-23: 두 묶음이 서로 조종권을 빼앗았다)."""
    while True:
        try:
            for door in DOORS:
                with socket.socket() as s:
                    s.bind(("127.0.0.1", door + k))
            return k
        except OSError:
            k += 1


def turns_of(args: str) -> list[list[str]]:
    """판마다 push_tower.py에 줄 옵션."""
    first, *later = (part.split() for part in args.split(">>"))
    same = re.sub(r"--faults \S+", "", " ".join(first)).split()
    return [first, *([*same, "--resume", *more] for more in later)]


def write(name: str, args: str, k: int, pace: str, speed: int) -> Path:
    """판 하나의 묶음 파일들을 쓰고 바깥 묶음의 자리를 낸다."""
    router, sim, api, fault = (door + k for door in DOORS)
    turns = turns_of(args)
    outside = {
        "pad": f"ws://127.0.0.1:{api}/api",
        "world": str(OUT / f"{name}.world"),
        "fault": str(OUT / f"{name}.fault"),
    }
    for old in OUT.glob(f"{name}[.-]*"):  # 앞에 돌린 같은 이름의 판
        if re.fullmatch(re.escape(name) + r"(-\d+)?\.(toml|json|world|fault|log)", old.name):
            old.unlink()
    (OUT / f"{name}.json").write_text(json.dumps(outside), encoding="utf-8")
    known = {"name": name, "out": OUT.as_posix(), "here": HERE.as_posix(), "api": api, "sim": sim}
    for n, turn in enumerate(turns, 1):
        tail = [*turn, "--outside", (OUT / f"{name}.json").as_posix()]
        cmd = ["python", "-X", "utf8", (HERE / "push_tower.py").as_posix(), *tail]
        text = INNER.format(**known, router=router, cmd=json.dumps(cmd, ensure_ascii=False))
        (OUT / f"{name}-{n}.toml").write_text(text, encoding="utf-8")
    trips = "trip" in args
    joined = fault if trips else sim
    text = OUTER.format(
        **known,
        joined=joined,
        pace=pace,
        speed=speed,
        fault=FAULT.format(**known, joined=joined) if trips else "",
    )
    outer = OUT / f"{name}.toml"
    outer.write_text(text, encoding="utf-8")
    return outer


def launcher() -> str:
    return str(Path(sys.executable).parent / "horilab-launch")


def take_turns(name: str, api: str, speed: str) -> int:
    """바깥 묶음 안에서: 판들을 차례로 띄운다."""
    remote = ["../horibot/target/release/horibot-remote.exe", "--url", f"ws://127.0.0.1:{api}/api"]
    subprocess.run([*remote, "speed", speed], capture_output=True, check=True)
    code = 0
    for n in range(1, 100):
        inner = OUT / f"{name}-{n}.toml"
        if not inner.exists():
            break
        t0 = time.monotonic()
        code = subprocess.run([launcher(), str(inner)], check=False).returncode
        print(f"[판 {n}] {time.monotonic() - t0:.0f}초, 코드 {code}", flush=True)
    return code


def summary(text: str) -> list[str]:
    """기록에서 판마다의 끝과, 사람이 다시 봐야 하는 줄."""
    out = []
    for line in text.splitlines():
        said = line.split("[push-tower] ", 1)[-1]
        if re.search(
            r"결과:|멈춤:|이어서 한다|고장 넣음|떨어뜨렸다|떨어졌다|부딪힘|팔이 선 채|정해 주세요|정함|\[판 \d",
            said,
        ):
            out.append(said.removeprefix("[turns] ")[:420])
    return out or ["결과가 없다 (판이 끝까지 가지 못했다)"]


def main(cases: list[str]) -> int:
    pace, speed = "fast", 100
    if cases and cases[0] == "--real-pace":
        pace, speed, cases = "real", 50, cases[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    left = {}
    k = os.getpid() % 16 * 6 - 1  # 같은 때 띄운 묶음은 다른 번호에서 시작한다
    for case in cases:
        k = free_from(k + 1)
        name, _, args = case.partition("=")
        outer = write(name, args, k, pace, speed)
        log = (OUT / f"{name}.log").open("w", encoding="utf-8")
        run = subprocess.Popen([launcher(), str(outer)], stdout=log, stderr=log)
        left[name] = (time.monotonic(), run)
        time.sleep(1.0)
    while left:
        time.sleep(0.5)
        for name, (t0, p) in list(left.items()):
            if p.poll() is None:
                continue
            del left[name]
            text = (OUT / f"{name}.log").read_text(encoding="utf-8", errors="replace")
            print(f"{name}: {time.monotonic() - t0:.0f}초, 코드 {p.returncode}", flush=True)
            print("".join(f"    {line}\n" for line in summary(text)), end="", flush=True)
            for empty in (OUT / "outer").glob(f"*_sim-{name}"):
                empty.rmdir()
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--turns"]:
        sys.exit(take_turns(*sys.argv[2:5]))
    sys.exit(main(sys.argv[1:]))
