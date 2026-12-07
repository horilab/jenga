"""할 일 표 (jenga 0008의 3): 넣기, 잡기, 살아 있음 알리기, 끝내기, 끊긴 일 되돌리기.

- 일꾼끼리 같은 일을 잡지 않게 PostgreSQL의 행 잠금(FOR UPDATE SKIP LOCKED)으로 고른다.
- 시각은 모두 NAS의 now()로 잰다. PC 시계가 어긋나도 된다.
- 맡은 일꾼이 아니면 살아 있음·끝내기·실패가 먹지 않는다: 끊긴 사이 다른 일꾼에게 넘어간 일이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from psycopg.types.json import Jsonb

from horilab_archive.db import Conn
from horilab_pipeline.matching import allowed, fits, size

# 한 번 잡을 때 살펴보는 줄 수. 밤마다 일이 수십 개라 넉넉하다
CLAIM_BATCH = 200
ERROR_TAIL = 4000


@dataclass(frozen=True)
class Job:
    id: int
    kind: str
    args: dict[str, Any]
    needs: dict[str, Any]
    approval: dict[str, Any] | None
    attempts: int
    max_attempts: int


def enqueue(
    conn: Conn,
    kind: str,
    args: dict[str, Any] | None = None,
    *,
    needs: dict[str, Any] | None = None,
    priority: int = 0,
    approval: dict[str, Any] | None = None,
    max_attempts: int = 3,
    code_commit: str | None = None,
    not_before: datetime | None = None,
    parent: int | None = None,
) -> int:
    """일을 넣고 그 id를 돌려준다. parent는 이 일을 넣게 한 앞 일이다 (단계 잇기, flow.py)."""
    row = conn.execute(
        "insert into jobs (kind, args, needs, priority, approval, max_attempts, code_commit, "
        "not_before, parent) values (%s, %s, %s, %s, %s, %s, %s, %s, %s) returning id",
        (
            kind,
            Jsonb(args or {}),
            Jsonb(needs or {}),
            priority,
            Jsonb(approval) if approval else None,
            max_attempts,
            code_commit,
            not_before,
            parent,
        ),
    ).fetchone()
    assert row is not None
    return int(row["id"])


def requeue_expired(conn: Conn) -> int:
    """살아 있음이 끊긴 일을 표로 돌린다. 시도를 다 쓴 일은 실패로 둔다. 돌린 일의 수."""
    rows = conn.execute(
        "update jobs set "
        "  state = case when attempts >= max_attempts then 'failed' else 'queued' end, "
        "  error = case when attempts >= max_attempts "
        "    then '일꾼이 끊겼다 (' || coalesce(worker, '?') || ')' else error end, "
        "  finished_at = case when attempts >= max_attempts then now() else null end, "
        "  worker = null, lease_until = null "
        "where state = 'running' and lease_until < now() returning id"
    ).fetchall()
    return len(rows)


def claim(
    conn: Conn,
    worker: str,
    specs: dict[str, Any],
    rules: dict[str, Any],
    *,
    lease_s: float,
    version: str | None = None,
) -> Job | None:
    """이 일꾼에게 맞는 일 하나를 잡는다: 급한 일 먼저, 같으면 큰 일(matching.size) 먼저, 같으면 먼저 넣은 일.
    없으면 None."""
    with conn.transaction():
        clock = conn.execute("select now() as now").fetchone()
        assert clock is not None
        rows = conn.execute(
            "select id, kind, args, needs, approval, attempts, max_attempts, priority from jobs "
            "where state = 'queued' and (not_before is null or not_before <= now()) "
            "order by priority desc, id limit %s for update skip locked",
            (CLAIM_BATCH,),
        ).fetchall()
        fitting = [
            row
            for row in rows
            if fits(row["needs"], specs) and allowed(row["approval"], rules, worker, clock["now"])
        ]
        if not fitting:
            return None
        row = max(fitting, key=lambda r: (r["priority"], size(r["needs"]), -r["id"]))
        conn.execute(
            "update jobs set state = 'running', worker = %s, attempts = attempts + 1, "
            "started_at = now(), heartbeat_at = now(), "
            "lease_until = now() + make_interval(secs => %s), ran_commit = %s where id = %s",
            (worker, lease_s, version, row["id"]),
        )
        return Job(
            id=int(row["id"]),
            kind=row["kind"],
            args=row["args"],
            needs=row["needs"],
            approval=row["approval"],
            attempts=int(row["attempts"]) + 1,
            max_attempts=int(row["max_attempts"]),
        )


def heartbeat(conn: Conn, job_id: int, worker: str, *, lease_s: float) -> datetime | None:
    """살아 있음을 적고 NAS 시각을 돌려준다. 그사이 일이 넘어갔으면 None."""
    row = conn.execute(
        "update jobs set heartbeat_at = now(), lease_until = now() + make_interval(secs => %s) "
        "where id = %s and worker = %s and state = 'running' returning now() as now",
        (lease_s, job_id, worker),
    ).fetchone()
    return row["now"] if row else None


def finish(conn: Conn, job_id: int, worker: str, result: dict[str, Any]) -> bool:
    """끝난 일의 결과를 적는다. 그사이 넘어간 일이면 거짓 (결과를 버린다)."""
    row = conn.execute(
        "update jobs set state = 'done', result = %s, finished_at = now(), lease_until = null "
        "where id = %s and worker = %s and state = 'running' returning id",
        (Jsonb(result), job_id, worker),
    ).fetchone()
    return row is not None


def fail(conn: Conn, job_id: int, worker: str, error: str) -> str | None:
    """실패를 적는다. 시도가 남았으면 표로 돌아간다. 바뀐 상태, 그사이 넘어간 일이면 None."""
    row = conn.execute(
        "update jobs set "
        "  state = case when attempts >= max_attempts then 'failed' else 'queued' end, "
        "  finished_at = case when attempts >= max_attempts then now() else null end, "
        "  worker = case when attempts >= max_attempts then worker else null end, "
        "  error = %s, lease_until = null "
        "where id = %s and worker = %s and state = 'running' returning state",
        (error[-ERROR_TAIL:], job_id, worker),
    ).fetchone()
    return row["state"] if row else None


def release(conn: Conn, job_id: int, worker: str, reason: str) -> bool:
    """일꾼을 멈췄거나 승인 시간이 끝나 일을 표에 돌려놓는다. 시도 수에 세지 않는다."""
    row = conn.execute(
        "update jobs set state = 'queued', worker = null, lease_until = null, "
        "attempts = greatest(attempts - 1, 0), error = %s "
        "where id = %s and worker = %s and state = 'running' returning id",
        (reason, job_id, worker),
    ).fetchone()
    return row is not None


def defer(conn: Conn, job_id: int, worker: str, seconds: float, reason: str) -> bool:
    """바깥 일을 기다리는 일을 표에 돌려놓고 seconds초 동안 내주지 않는다 (0008의 3의 기다리기).
    시도 수에 세지 않는다. 그사이 넘어간 일이면 거짓."""
    row = conn.execute(
        "update jobs set state = 'queued', worker = null, lease_until = null, "
        "attempts = greatest(attempts - 1, 0), error = %s, "
        "not_before = now() + make_interval(secs => %s) "
        "where id = %s and worker = %s and state = 'running' returning id",
        (reason[-ERROR_TAIL:], seconds, job_id, worker),
    ).fetchone()
    return row is not None


def register_worker(
    conn: Conn, name: str, specs: dict[str, Any], rules: dict[str, Any], version: str | None
) -> None:
    conn.execute(
        "insert into workers (name, specs, rules, version) values (%s, %s, %s, %s) "
        "on conflict (name) do update set specs = excluded.specs, rules = excluded.rules, "
        "version = excluded.version, started_at = now(), last_seen = now()",
        (name, Jsonb(specs), Jsonb(rules), version),
    )


def seen(conn: Conn, name: str) -> None:
    conn.execute("update workers set last_seen = now() where name = %s", (name,))
