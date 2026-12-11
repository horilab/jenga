"""띄우개: 실제 프로세스를 띄워 차례대로 준비를 기다리고, 거꾸로 끄는 것을 본다 (0003의 7).

라우터는 시험 프로세스 안에 띄운다. 모듈은 모듈 틀을 쓰는 짧은 Python이다.
"""

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from horilab_runtime import free_endpoint, open_router
from horilab_runtime.launch import (
    KeyReady,
    Launcher,
    LaunchError,
    PortReady,
    ProcessSpec,
    StackSpec,
    load_stack,
)

MODULE = """
import sys
import time
from horilab_runtime import Module
with Module.from_env() as m:
    m.ready()
    if len(sys.argv) > 2:
        time.sleep(0.5)
        raise SystemExit(int(sys.argv[2]))
    m.stopping.wait()
    with open(sys.argv[1], "a", encoding="utf-8") as log:
        log.write(m.name + "\\n")
"""
"""준비를 마치고 끄기 신호를 기다렸다가, 꺼질 때 제 이름을 적는 모듈. 셋째 인자를 주면 그 코드로 끝난다."""

LISTENER = """
import socket
import sys
import time
s = socket.socket()
s.bind(("127.0.0.1", int(sys.argv[1])))
s.listen()
time.sleep(60)
"""
"""포트를 열고 기다리기만 하는 프로그램 (라우터나 horibot 실행 파일 자리)."""


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Lines:
    """띄우개가 낸 줄."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._lock = threading.Lock()

    def __call__(self, line: str) -> None:
        with self._lock:
            self.lines.append(line)

    def wait_for(self, text: str, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if any(text in line for line in self.lines):
                    return
            if time.monotonic() > deadline:
                raise AssertionError(f"{text!r}이 나오지 않았다: {self.lines}")
            time.sleep(0.05)

    def index(self, text: str) -> int:
        with self._lock:
            return next(i for i, line in enumerate(self.lines) if text in line)


def stack(router: str, *processes: ProcessSpec) -> StackSpec:
    return StackSpec(app="test", name="launch", kind="fake", router=router, process=list(processes))


def module(name: str, log: Path, *extra: str) -> ProcessSpec:
    return ProcessSpec(name=name, cmd=["python", "-c", MODULE, str(log), *extra])


def test_the_stack_file_is_read_and_checked(tmp_path: Path) -> None:
    path = tmp_path / "fake.toml"
    path.write_text(
        'app = "jenga"\nname = "build"\nkind = "fake"\n'
        '[[process]]\nname = "router"\ncmd = ["zenohd"]\nready = { port = 7447 }\n'
        '[[process]]\nname = "game"\ncmd = ["python", "-m", "jenga_game"]\n',
        encoding="utf-8",
    )
    loaded = load_stack(path)
    assert [p.name for p in loaded.process] == ["router", "game"]
    assert loaded.process[0].ready == PortReady(port=7447)
    assert loaded.process[1].ready == "alive"
    path.write_text(
        'app = "jenga"\nname = "build"\nkind = "fake"\n'
        '[[process]]\nname = "game"\ncmd = ["a"]\n[[process]]\nname = "game"\ncmd = ["b"]\n',
        encoding="utf-8",
    )
    with pytest.raises(LaunchError, match="겹친다"):
        load_stack(path)


def test_starts_in_order_and_stops_in_reverse(router: str, tmp_path: Path) -> None:
    log = tmp_path / "stopped.txt"
    port = free_port()
    listener = ProcessSpec(
        name="listener", cmd=["python", "-c", LISTENER, str(port)], ready=PortReady(port=port)
    )
    out = Lines()
    launcher = Launcher(
        stack(router, listener, module("a", log), module("b", log)), root=tmp_path, out=out
    )
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(launcher.run()))
    thread.start()
    out.wait_for("b 준비됨")
    launcher.stop()
    thread.join(timeout=60)
    assert codes == [0]
    assert (
        out.index("listener 준비됨")
        < out.index("a 띄움")
        < out.index("a 준비됨")
        < out.index("b 띄움")
    )
    assert log.read_text(encoding="utf-8").split() == ["b", "a"], (
        "모듈은 끄기 신호를 받아 거꾸로 꺼진다"
    )
    assert all(child.popen.poll() is not None for child in launcher.children)
    assert launcher.run_dir is not None and launcher.run_dir.is_dir()
    assert launcher.run_dir.name.endswith("_fake-launch")


def test_a_module_that_ends_ends_the_stack(router: str, tmp_path: Path) -> None:
    log = tmp_path / "stopped.txt"
    out = Lines()
    launcher = Launcher(
        stack(router, module("a", log), module("b", log, "3")), root=tmp_path, out=out
    )
    assert launcher.run() == 3
    assert log.read_text(encoding="utf-8").split() == ["a"]


def test_a_module_that_never_gets_ready_stops_the_launch(router: str, tmp_path: Path) -> None:
    sleeper = ProcessSpec(
        name="sleeper",
        cmd=["python", "-c", "import time; time.sleep(60)"],
        start_timeout_s=0.5,
        stop_timeout_s=0.5,
    )
    out = Lines()
    start = time.monotonic()
    assert Launcher(stack(router, sleeper), root=tmp_path, out=out).run() == 1
    assert time.monotonic() - start < 20.0
    out.wait_for("준비되지 않았다", timeout=0)


def test_a_missing_program_is_reported(router: str, tmp_path: Path) -> None:
    missing = ProcessSpec(name="router", cmd=[".tools/nothing/bin/zenohd"], ready=PortReady(port=1))
    with pytest.raises(LaunchError, match=r"tools/install\.py"):
        Launcher(stack(router, missing), root=tmp_path, out=Lines()).run()


HORIBOT_MODULE = """
import signal
import sys
import threading
import zenoh
from horilab_runtime import open_session
stop = threading.Event()
signal.signal(signal.SIGINT, lambda *_: stop.set())
if sys.platform == "win32":
    signal.signal(signal.SIGBREAK, lambda *_: stop.set())
key, record, router = sys.argv[1], sys.argv[2], sys.argv[3]
with open_session(router) as session:
    queryable = session.declare_queryable(key, lambda query: (query.reply(key, "{}"), query.drop()))
    while not stop.wait(0.2):  # 윈도는 신호가 긴 기다림을 깨우지 않는다 (카메라 모듈도 0.5 s씩 본다)
        pass
    queryable.undeclare()
with open(record, "w", encoding="utf-8") as f:
    f.write("곱게 끝났다")
"""
"""horibot 모듈 자리: 물으면 답하는 키를 내고, OS 신호를 받으면 받은 판 폴더에 적고 끝난다 (버스의 끄기 신호를 모른다)."""


def test_a_horibot_module_gets_the_run_folder_and_a_signal_to_stop(
    router: str, tmp_path: Path
) -> None:
    spec = ProcessSpec(
        name="camera",
        cmd=[
            "python",
            "-c",
            HORIBOT_MODULE,
            "test/camera/info",
            "{run}/camera/done.txt",
            "{router}",
        ],
        ready=KeyReady(key="test/camera/info"),
        stop_signal=True,
        stop_timeout_s=10.0,
    )
    (tmp_path / "records" / "games").mkdir(parents=True)
    out = Lines()
    launcher = Launcher(stack(router, spec), root=tmp_path, out=out)
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(launcher.run()))
    thread.start()
    out.wait_for("camera 준비됨")
    assert launcher.run_dir is not None
    (launcher.run_dir / "camera").mkdir()
    launcher.stop()
    thread.join(timeout=60)
    assert codes == [0]
    assert (launcher.run_dir / "camera" / "done.txt").read_text(
        encoding="utf-8"
    ) == "곱게 끝났다", "판 폴더를 인자로 받고, 신호를 받아 곱게 끝났다"
    out.wait_for("camera 꺼짐 (코드", timeout=0)


def test_a_one_shot_step_runs_to_the_end_and_is_not_watched(router: str, tmp_path: Path) -> None:
    """한 번 걸음(모드 정하기 같은 것)은 끝나기를 기다린 뒤 다음을 띄우고, 끝났다고 묶음을 끄지 않는다. 모듈이 아닌
    도우미는 띄운 것만으로 준비된 것이다. 인자의 {home}은 사용자 홈 폴더다."""
    log = tmp_path / "stopped.txt"
    mark = tmp_path / "once.txt"
    once = ProcessSpec(
        name="mode",
        cmd=["python", "-c", f"import sys; open({str(mark)!r}, 'w').write(sys.argv[1])", "{home}"],
        ready="started",
        once=True,
    )
    helper = ProcessSpec(
        name="helper", cmd=["python", "-c", "import time; time.sleep(60)"], ready="started"
    )
    out = Lines()
    launcher = Launcher(stack(router, once, helper, module("a", log)), root=tmp_path, out=out)
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(launcher.run()))
    thread.start()
    out.wait_for("a 준비됨")
    time.sleep(0.5)
    assert thread.is_alive(), "한 번 걸음이 끝났다고 묶음이 꺼지지 않는다"
    launcher.stop()
    thread.join(timeout=60)
    assert codes == [0]
    assert mark.read_text(encoding="utf-8") == str(Path.home())
    assert out.index("mode 띄움") < out.index("helper 띄움") < out.index("a 띄움")


def test_a_process_can_work_in_another_folder(router: str, tmp_path: Path) -> None:
    """horibot 프로그램은 제 레포 폴더에서 설정 파일을 읽는다: `cwd`(레포 뿌리에서)를 주면 그 폴더에서 돈다. 프로그램
    경로는 그대로 레포 뿌리에서 찾는다."""
    other = tmp_path / "other"
    other.mkdir()
    once = ProcessSpec(
        name="where",
        cmd=["python", "-c", "import os; open('here.txt', 'w').write(os.getcwd())"],
        cwd="other",
        ready="started",
        once=True,
    )
    log = tmp_path / "stopped.txt"
    out = Lines()
    launcher = Launcher(stack(router, once, module("a", log)), root=tmp_path, out=out)
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(launcher.run()))
    thread.start()
    out.wait_for("a 준비됨")
    launcher.stop()
    thread.join(timeout=60)
    assert Path((other / "here.txt").read_text(encoding="utf-8")) == other.resolve()
