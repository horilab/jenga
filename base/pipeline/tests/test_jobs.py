"""할 일 표: NAS 시험 데이터베이스에서 돈다 (conftest.py)."""

from collections.abc import Callable
from datetime import timedelta
from typing import Any, Protocol

from horilab_archive.db import Conn
from horilab_pipeline.jobs import (
    Job,
    claim,
    enqueue,
    fail,
    finish,
    heartbeat,
    release,
    requeue_expired,
)

SPECS = {"gpu_mem_gb": 12, "ram_gb": 32, "cpus": 12}
LEASE = 60.0


class Database(Protocol):
    """conftest.py의 db (importlib 방식이라 conftest를 직접 부르지 못한다)."""

    conn: Conn
    connect: Callable[[], Conn]


def take(conn: Conn, worker: str, rules: dict[str, Any] | None = None) -> Job:
    job = claim(conn, worker, SPECS, rules or {}, lease_s=LEASE)
    assert job is not None
    return job


def row(conn: Conn, job_id: int) -> dict[str, Any]:
    found = conn.execute(
        "select state, worker, attempts, error, result from jobs where id = %s", (job_id,)
    ).fetchone()
    assert found is not None
    return found


def expire(conn: Conn, job_id: int) -> None:
    conn.execute(
        "update jobs set lease_until = now() - interval '1 second' where id = %s", (job_id,)
    )


def test_a_job_goes_to_one_worker_only(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep")
    first = take(db.conn, "a")
    assert (first.id, first.attempts) == (job_id, 1)
    assert claim(db.conn, "b", SPECS, {}, lease_s=LEASE) is None
    assert row(db.conn, job_id)["worker"] == "a"


def test_urgent_jobs_go_first_and_needs_must_fit(db: Database) -> None:
    low = enqueue(db.conn, "sleep")
    too_big = enqueue(db.conn, "sleep", needs={"gpu_mem_gb": 24}, priority=9)
    high = enqueue(db.conn, "sleep", priority=5)
    assert take(db.conn, "a").id == high
    assert take(db.conn, "a").id == low
    assert claim(db.conn, "a", SPECS, {}, lease_s=LEASE) is None
    assert row(db.conn, too_big)["state"] == "queued"


def test_a_big_worker_takes_the_big_jobs_first_and_leaves_small_ones(db: Database) -> None:
    small = enqueue(db.conn, "sleep")
    ram = enqueue(db.conn, "sleep", needs={"ram_gb": 16})
    gpu = enqueue(db.conn, "sleep", needs={"gpu_mem_gb": 8})
    # 맥북 크기의 일꾼은 들어가는 작은 일을 잡는다
    mac = claim(db.conn, "mac", {"ram_gb": 8, "cpus": 8}, {}, lease_s=LEASE)
    assert mac is not None and mac.id == small
    # 3060 PC는 먼저 넣은 작은 일보다 그래픽카드 일, 그다음 RAM 일을 먼저 잡는다
    assert [take(db.conn, "home").id for _ in range(2)] == [gpu, ram]


def test_an_approval_worker_takes_only_approved_jobs(db: Database) -> None:
    plain = enqueue(db.conn, "sleep")
    clock = db.conn.execute("select now() as now").fetchone()
    assert clock is not None
    approval = {
        "from": (clock["now"] - timedelta(hours=1)).isoformat(),
        "until": (clock["now"] + timedelta(hours=1)).isoformat(),
    }
    approved = enqueue(db.conn, "sleep", approval=approval)
    rules = {"needs_approval": True}
    assert take(db.conn, "away", rules).id == approved
    assert claim(db.conn, "away", SPECS, rules, lease_s=LEASE) is None
    assert row(db.conn, plain)["state"] == "queued"


def test_a_lost_job_goes_back_and_the_old_worker_cannot_touch_it(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep")
    take(db.conn, "a")
    expire(db.conn, job_id)
    assert requeue_expired(db.conn) == 1
    again = take(db.conn, "b")
    assert (again.id, again.attempts) == (job_id, 2)
    assert heartbeat(db.conn, job_id, "a", lease_s=LEASE) is None
    assert not finish(db.conn, job_id, "a", {"by": "a"})
    assert fail(db.conn, job_id, "a", "늦었다") is None
    assert heartbeat(db.conn, job_id, "b", lease_s=LEASE) is not None
    assert finish(db.conn, job_id, "b", {"by": "b"})
    done = row(db.conn, job_id)
    assert (done["state"], done["result"]) == ("done", {"by": "b"})


def test_failures_retry_until_the_limit(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", max_attempts=2)
    take(db.conn, "a")
    assert fail(db.conn, job_id, "a", "첫 실패") == "queued"
    take(db.conn, "a")
    assert fail(db.conn, job_id, "a", "둘째 실패") == "failed"
    failed = row(db.conn, job_id)
    assert (failed["attempts"], failed["error"]) == (2, "둘째 실패")
    assert claim(db.conn, "a", SPECS, {}, lease_s=LEASE) is None


def test_a_lost_job_out_of_attempts_fails(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep", max_attempts=1)
    take(db.conn, "a")
    expire(db.conn, job_id)
    requeue_expired(db.conn)
    failed = row(db.conn, job_id)
    assert failed["state"] == "failed"
    assert "(a)" in failed["error"]


def test_releasing_a_job_does_not_use_an_attempt(db: Database) -> None:
    job_id = enqueue(db.conn, "sleep")
    take(db.conn, "a")
    assert release(db.conn, job_id, "a", "일꾼을 멈췄다")
    back = row(db.conn, job_id)
    assert (back["state"], back["attempts"], back["worker"]) == ("queued", 0, None)
