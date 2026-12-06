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
from horilab_pipeline.jobs import enqueue
from horilab_pipeline.worker import StopRequested, WorkerConfig, mains_from_pmset, run_worker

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
    )


def quiet(_: str) -> None:
    pass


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
