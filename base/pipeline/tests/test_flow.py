"""단계 잇기: 끝난 일의 다음 단계를 넣는다 (NAS 시험 데이터베이스, conftest.py)."""

from collections.abc import Callable
from typing import Any, Protocol

from horilab_archive.db import Conn
from horilab_pipeline.flow import NextJob, follow_up
from horilab_pipeline.jobs import Job, claim, enqueue, fail, finish
from horilab_pipeline.worker import WorkerConfig, run_worker

SPECS = {"gpu_mem_gb": 12, "ram_gb": 32, "cpus": 12}
LEASE = 60.0


class Database(Protocol):
    """conftest.py의 db (importlib 방식이라 conftest를 직접 부르지 못한다)."""

    conn: Conn
    connect: Callable[[], Conn]


def quiet(_: str) -> None:
    pass


def row(conn: Conn, job_id: int) -> dict[str, Any]:
    found = conn.execute(
        "select kind, args, needs, state, parent, followed_at, error from jobs where id = %s",
        (job_id,),
    ).fetchone()
    assert found is not None
    return found


def done(conn: Conn, job_id: int, result: dict[str, Any] | None = None) -> None:
    job = claim(conn, "home", SPECS, {}, lease_s=LEASE)
    assert job is not None and job.id == job_id
    assert finish(conn, job_id, "home", result or {})


def test_a_finished_step_queues_its_next_steps_once(db: Database) -> None:
    then = [
        {"kind": "sleep", "args": {"seconds": 0}},
        {"kind": "sleep", "args": {"seconds": 0}, "needs": {"gpu_mem_gb": 8}},
    ]
    first = enqueue(db.conn, "sleep", {"seconds": 0, "then": then})
    done(db.conn, first)
    [(handled, created)] = follow_up(db.conn, commit="test")
    assert handled == first and len(created) == 2
    nexts = [row(db.conn, job_id) for job_id in created]
    assert [(n["state"], n["parent"]) for n in nexts] == [("queued", first)] * 2
    assert nexts[1]["needs"] == {"gpu_mem_gb": 8}
    assert row(db.conn, first)["followed_at"] is not None
    # 한 번만 넣는다
    assert follow_up(db.conn) == []


def test_steps_without_next_steps_and_failed_jobs_add_nothing(db: Database) -> None:
    plain = enqueue(db.conn, "sleep", {"seconds": 0})
    done(db.conn, plain)
    broken = enqueue(db.conn, "sleep", {"then": [{"kind": "sleep"}]}, max_attempts=1)
    job = claim(db.conn, "home", SPECS, {}, lease_s=LEASE)
    assert job is not None and job.id == broken
    assert fail(db.conn, broken, "home", "실패") == "failed"
    assert follow_up(db.conn) == [(plain, [])]
    assert row(db.conn, broken)["followed_at"] is None


def test_a_broken_rule_is_recorded_and_the_scheduler_goes_on(db: Database) -> None:
    def broken(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
        raise ValueError("설정이 틀렸다")

    first = enqueue(db.conn, "sleep")
    second = enqueue(db.conn, "sleep")
    done(db.conn, first)
    done(db.conn, second)
    rules = {"sleep": broken}
    assert follow_up(db.conn, rules=rules) == [(first, []), (second, [])]
    assert "다음 단계를 넣지 못했다" in row(db.conn, first)["error"]
    assert row(db.conn, second)["followed_at"] is not None


def test_a_chain_runs_through_the_worker(db: Database) -> None:
    config = WorkerConfig(
        name="home", specs=SPECS, version="test", lease_s=30.0, heartbeat_s=0.2, idle_s=0.2
    )
    first = enqueue(
        db.conn,
        "sleep",
        {"seconds": 0, "then": [{"kind": "sleep", "args": {"seconds": 0.1}}]},
    )
    run_worker(db.connect, config, once=True, log=quiet)
    [(_, [second])] = follow_up(db.conn)
    run_worker(db.connect, config, once=True, log=quiet)
    finished = db.conn.execute(
        "select state, parent, result from jobs where id = %s", (second,)
    ).fetchone()
    assert finished is not None
    assert (finished["state"], finished["parent"]) == ("done", first)
    assert finished["result"] == {"slept": 0.1, "attempt": 1}
