"""그래픽카드 차례: 실물 판 붙잡기(살아 있는 프로세스만), 차례(실물 판 → 사람 → 학습), 앞 차례를 올리고 내리기."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from horilab_pipeline.gpu import Arbiter, active_holds, hold_gpu, holds_dir


@pytest.fixture(autouse=True)
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))


class Person:
    name = "person"

    def __init__(self, why: str | None = None) -> None:
        self.why = why
        self.calls: list[str] = []

    def wants(self) -> str | None:
        return self.why

    def release(self) -> None:
        self.calls.append("release")

    def resume(self) -> None:
        self.calls.append("resume")


def dead_pid() -> int:
    done = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True
    )
    return int(done.stdout)


def test_only_living_holders_hold_the_card() -> None:
    root = holds_dir()
    root.mkdir(parents=True)
    (root / "a.json").write_text(
        json.dumps({"pid": os.getpid(), "reason": "판 1"}), encoding="utf-8"
    )
    (root / "b.json").write_text(
        json.dumps({"pid": dead_pid(), "reason": "옛 판"}), encoding="utf-8"
    )
    assert active_holds() == ["판 1"]
    assert sorted(p.name for p in root.iterdir()) == ["a.json"]


def test_a_hold_being_written_is_not_taken_for_a_dead_one() -> None:
    """쓰는 중인 붙잡기(이름을 바꿔 달기 전)는 읽지도 지우지도 않고, 남이 쥔 죽은 붙잡기는 다음에 지운다."""
    root = holds_dir()
    root.mkdir(parents=True)
    writing = root / f"{os.getpid()}.writing"
    writing.write_text('{"pid": ', encoding="utf-8")
    dead = root / "b.json"
    dead.write_text(json.dumps({"pid": dead_pid(), "reason": "옛 판"}), encoding="utf-8")
    with dead.open(encoding="utf-8"):  # 다른 프로세스가 읽는 중 (윈도에서는 지울 수 없다)
        assert active_holds() == []
    assert active_holds() == []
    assert [p.name for p in root.iterdir()] == [writing.name]


def test_holding_lasts_until_asked_to_stop() -> None:
    done = threading.Event()
    thread = threading.Thread(
        target=hold_gpu, args=("판 1",), kwargs={"stop": done.is_set, "poll_s": 0.05}
    )
    thread.start()
    deadline = time.monotonic() + 5
    while not active_holds() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert active_holds() == ["판 1"]
    done.set()
    thread.join()
    assert active_holds() == []


def test_a_real_run_comes_before_a_person_who_comes_before_training() -> None:
    person = Person()
    arbiter = Arbiter([person])
    assert arbiter.blocker() is None
    person.why = "사람이 CVAT에서 고치는 중"
    assert arbiter.blocker() == "사람이 CVAT에서 고치는 중"
    done = threading.Event()
    thread = threading.Thread(
        target=hold_gpu, args=("판 1",), kwargs={"stop": done.is_set, "poll_s": 0.05}
    )
    thread.start()
    try:
        while not active_holds():
            time.sleep(0.02)
        assert arbiter.blocker() == "실물 판: 판 1"
        # 실물 판 동안은 클릭 AI도 내려 둔다
        arbiter.idle()
        assert person.calls == ["release"]
    finally:
        done.set()
        thread.join()
    arbiter.idle()
    arbiter.before_gpu_job()
    assert person.calls == ["release", "resume", "release"]
