"""일꾼: 일을 따로 된 프로세스로 돌리고, 넘어간 일과 승인이 끝난 일을 멈춘다 (NAS 시험 데이터베이스, conftest.py)."""

import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol

import psycopg
import pytest

from horilab_archive.db import Conn
from horilab_pipeline.gpu import Arbiter, holds_dir
from horilab_pipeline.jobs import enqueue
from horilab_pipeline.steps import jobs_dir
from horilab_pipeline.worker import (
    StopRequested,
    WorkerConfig,
    mains_from_pmset,
    run_worker,
    sweep_folders,
)

SPECS = {"gpu_mem_gb": 12, "ram_gb": 32, "cpus": 12}


class Database(Protocol):
    """conftest.py의 db (importlib 방식이라 conftest를 직접 부르지 못한다)."""

    conn: Conn
    connect: Callable[[], Conn]


def config(name: str = "home", rules: dict[str, Any] | None = None) -> WorkerConfig:
    return WorkerConfig(
        name=name,
        specs=SPECS,
        rules=rules or {},
        version="test",
        lease_s=30.0,
        heartbeat_s=0.2,
        idle_s=0.2,
        gpu_check_s=0.2,
    )


def quiet(_: str) -> None:
    pass


class FakeArbiter(Arbiter):
    """앞 차례를 손으로 바꾸는 그래픽카드 차례."""

    def __init__(self, ahead: str | None = None) -> None:
        super().__init__([])
        self.ahead = ahead
        self.calls: list[str] = []

    def blocker(self) -> str | None:
        return self.ahead

    def before_gpu_job(self) -> None:
        self.calls.append("before")

    def idle(self) -> None:
        self.calls.append("idle")


def job_row(db: Database, job_id: int) -> dict[str, Any]:
    found = db.conn.execute(
        "select state, worker, attempts, error, result, ran_commit from jobs where id = %s",
        (job_id,),
    ).fetchone()
    assert found is not None
    return found


def test_the_worker_runs_a_job_in_its_own_process_and_records_the_result(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 0.1})
    run_worker(db.connect, config(), once=True, log=quiet)
    done = job_row(db, job_id)
    assert (done["state"], done["result"]) == ("done", {"slept": 0.1, "attempt": 1})
    assert (done["worker"], done["ran_commit"]) == ("home", "test")
    worker = db.conn.execute("select name, specs from workers").fetchone()
    assert worker is not None and (worker["name"], worker["specs"]) == ("home", SPECS)


def test_a_failing_step_records_the_error(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 0, "fail": True}, max_attempts=1)
    run_worker(db.connect, config(), once=True, log=quiet)
    failed = job_row(db, job_id)
    assert failed["state"] == "failed"
    assert "일부러 실패" in failed["error"]


def test_a_waiting_step_goes_back_to_the_table_without_using_an_attempt(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 0, "wait": 60}, max_attempts=1)
    logs: list[str] = []
    run_worker(db.connect, config(), once=True, log=logs.append)
    back = db.conn.execute(
        "select state, worker, attempts, error, not_before > now() + interval '50 seconds' as later "
        "from jobs where id = %s",
        (job_id,),
    ).fetchone()
    assert back is not None
    assert (back["state"], back["worker"], back["attempts"]) == ("queued", None, 0)
    assert (back["error"], back["later"]) == ("시험 단계가 기다린다", True)
    assert "기다림" in logs[-1]
    # 기다리는 동안은 다시 내주지 않는다
    run_worker(db.connect, config(), once=True, log=quiet)
    assert job_row(db, job_id)["attempts"] == 0


def test_the_tests_keep_their_job_folders_away_from_this_pcs(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """시험의 일꾼과 단계는 이 PC의 진짜 작업 폴더 자리를 쓰지 않는다 (conftest.py의 own_job_folders).

    일꾼은 뜰 때 표에 없는 일의 작업 폴더를 지운다 (`sweep_folders`). 시험의 표에는 이 PC의 진짜 일이 없어서, 시험이 진짜
    자리를 쓰면 도는 일의 폴더가 지워진다 (2026-12-25: 시험을 돌리는 사이에 학습 일이 받던 장이 사라져 실패했다)."""
    base = tmp_path_factory.getbasetemp()
    assert base in jobs_dir().parents
    assert base in holds_dir().parents


@pytest.fixture
def jobs_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """일의 작업 폴더를 시험 폴더 밑으로 (단계 프로세스도 같은 환경 변수를 받는다)."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    return jobs_dir()


def test_a_done_job_leaves_no_work_folder_but_a_waiting_job_keeps_it(
    db: Database, jobs_root: Path
) -> None:
    done = enqueue(db.conn, "sleep", {"seconds": 0, "touch": True})
    run_worker(db.connect, config(), once=True, log=quiet)
    assert job_row(db, done)["state"] == "done"
    assert not (jobs_root / str(done)).exists()
    waiting = enqueue(db.conn, "sleep", {"seconds": 0, "touch": True, "wait": 60})
    run_worker(db.connect, config(), once=True, log=quiet)
    assert (jobs_root / str(waiting) / "touched").read_text(encoding="utf-8") == "1"


def test_a_starting_worker_sweeps_folders_of_finished_and_unknown_jobs(
    db: Database, jobs_root: Path
) -> None:
    queued = enqueue(db.conn, "sleep", {"seconds": 0}, not_before=None)
    db.conn.execute(
        "update jobs set not_before = now() + interval '1 hour' where id = %s", (queued,)
    )
    finished = enqueue(db.conn, "sleep", {"seconds": 0})
    db.conn.execute("update jobs set state = 'done' where id = %s", (finished,))
    for job_id in (queued, finished, 999_999):
        (jobs_root / str(job_id)).mkdir(parents=True)
    assert sweep_folders(db.conn) == sorted([finished, 999_999])
    assert sorted(p.name for p in jobs_root.iterdir()) == [str(queued)]


def test_a_card_in_use_keeps_graphics_jobs_waiting_but_not_other_jobs(db: Database) -> None:
    graphics = enqueue(db.conn, "sleep", {"seconds": 0}, needs={"gpu_mem_gb": 8})
    other = enqueue(db.conn, "sleep", {"seconds": 0})
    arbiter = FakeArbiter("사람이 CVAT에서 고치는 중")
    run_worker(db.connect, config(), once=True, log=quiet, gpu=arbiter)
    assert (job_row(db, other)["state"], job_row(db, graphics)["state"]) == ("done", "queued")
    arbiter.ahead = None
    run_worker(db.connect, config(), once=True, log=quiet, gpu=arbiter)
    assert job_row(db, graphics)["state"] == "done"
    run_worker(db.connect, config(), once=True, log=quiet, gpu=arbiter)
    # 그래픽카드 일 앞에서 앞 차례를 내리고, 일이 없으면 올린다
    assert arbiter.calls == ["before", "idle"]


def test_a_graphics_job_steps_aside_for_a_person_without_using_an_attempt(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 30}, needs={"gpu_mem_gb": 8})
    arbiter = FakeArbiter()

    def person_comes() -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and job_row(db, job_id)["worker"] != "home":
            time.sleep(0.05)
        time.sleep(0.3)
        arbiter.ahead = "사람이 CVAT에서 고치는 중"

    thread = threading.Thread(target=person_comes)
    thread.start()
    start = time.monotonic()
    logs: list[str] = []
    run_worker(db.connect, config(), once=True, log=logs.append, gpu=arbiter)
    thread.join()
    assert time.monotonic() - start < 15
    back = job_row(db, job_id)
    assert (back["state"], back["attempts"]) == ("queued", 0)
    assert back["error"] == "그래픽카드를 비켜 줬다: 사람이 CVAT에서 고치는 중"
    assert "비켜 줬다" in logs[-1]


def test_the_worker_drops_a_job_that_went_to_another_worker(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 30})

    def take_over() -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and job_row(db, job_id)["worker"] != "home":
            time.sleep(0.05)
        time.sleep(0.3)
        db.conn.execute("update jobs set worker = 'other' where id = %s", (job_id,))

    thread = threading.Thread(target=take_over)
    thread.start()
    start = time.monotonic()
    run_worker(db.connect, config(), once=True, log=quiet)
    thread.join()
    assert time.monotonic() - start < 15
    taken = job_row(db, job_id)
    assert (taken["state"], taken["worker"]) == ("running", "other")


def test_a_stop_file_returns_the_running_job_and_stops(db: Database, tmp_path: Path) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 30})
    flag = tmp_path / "worker.stop"

    def ask_to_stop() -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and job_row(db, job_id)["worker"] != "home":
            time.sleep(0.05)
        flag.touch()

    thread = threading.Thread(target=ask_to_stop)
    thread.start()
    start = time.monotonic()
    with pytest.raises(StopRequested):
        run_worker(db.connect, config(), log=quiet, mains=lambda: True, stop=flag)
    thread.join()
    assert time.monotonic() - start < 15
    back = job_row(db, job_id)
    assert (back["state"], back["attempts"], back["error"]) == ("queued", 0, "일꾼을 멈췄다")


def test_a_lost_nas_is_logged_once_and_the_worker_waits(tmp_path: Path) -> None:
    flag = tmp_path / "worker.stop"
    tries: list[int] = []
    logs: list[str] = []

    def unreachable() -> Conn:
        tries.append(1)
        if len(tries) == 3:
            flag.touch()
        raise psycopg.OperationalError("집 밖이라 NAS가 없다")

    with pytest.raises(StopRequested):
        run_worker(unreachable, config(), log=logs.append, mains=lambda: True, stop=flag)
    assert len(tries) == 3
    assert [line for line in logs if "NAS에 못 붙었다" in line] == logs[:1]


def test_a_lost_nas_after_the_job_does_not_stop_the_worker(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cut(*_: Any, **__: Any) -> bool:
        raise psycopg.OperationalError("들고 나가서 끊겼다")

    monkeypatch.setattr("horilab_pipeline.worker.finish", cut)
    job_id = enqueue(db.conn, "sleep", {"seconds": 0})
    logs: list[str] = []
    run_worker(db.connect, config(), once=True, log=logs.append, mains=lambda: True)
    assert "결과를 적지 못했다" in logs[-1]
    # 맡은 시간이 지나면 표가 다른 일꾼에게 넘긴다
    assert job_row(db, job_id)["state"] == "running"


def test_a_laptop_on_battery_takes_no_jobs(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", {"seconds": 0})
    run_worker(db.connect, config(), once=True, log=quiet, mains=lambda: False)
    assert job_row(db, job_id)["state"] == "queued"


def test_pmset_tells_battery_from_mains() -> None:
    assert mains_from_pmset("Now drawing from 'AC Power'\n -InternalBattery-0 100%; charged")
    assert not mains_from_pmset("Now drawing from 'Battery Power'\n -InternalBattery-0 80%")
    assert mains_from_pmset("Now drawing from 'UPS Power'")


def test_an_approval_worker_stops_when_the_approval_ends(db: Database) -> None:
    clock = db.conn.execute("select now() as now").fetchone()
    assert clock is not None
    approval = {
        "from": (clock["now"] - timedelta(minutes=1)).isoformat(),
        "until": (clock["now"] + timedelta(seconds=2)).isoformat(),
    }
    job_id = enqueue(db.conn, "sleep", {"seconds": 30}, approval=approval)
    start = time.monotonic()
    run_worker(db.connect, config("away", {"needs_approval": True}), once=True, log=quiet)
    assert time.monotonic() - start < 15
    back = job_row(db, job_id)
    assert (back["state"], back["attempts"], back["error"]) == ("queued", 0, "승인 시간이 끝났다")
