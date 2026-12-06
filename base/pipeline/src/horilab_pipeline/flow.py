"""단계 잇기 (jenga 0008의 2와 3): 끝난 일의 다음 단계를 할 일 표에 넣는다.

- 다음 단계는 단계마다 NEXT에 적은 함수가 끝난 일과 그 결과로 정한다. 큰 일을 쪼개는 것(솜씨마다, 설정
  여러 벌마다)도 일을 여러 개 돌려주는 것이다. 새 단계를 만들면 그 뒤에 올 단계도 여기에 더한다. 다른
  패키지(젠가 등)의 단계는 그 pyproject의 entry points("horilab_pipeline.next")로 건다.
- 집 PC의 스케줄러 하나만 넣는다: 일꾼마다 코드 판이 달라도 다음 단계는 한 곳에서 정해진다. 끝난 일을
  하나씩 데이터베이스 잠금 아래에서 처리해, 앞 일 여럿을 기다려 하나를 넣는 단계도 두 번 넣지 않는다.
- 다음 단계를 넣었다는 표시(followed_at)를 넣은 일과 한 트랜잭션에 적는다. 스케줄러가 중간에 꺼져도 두 번
  넣거나 빠뜨리지 않는다. 넣은 일에는 앞 일(parent)을 적어 거슬러 볼 수 있다.
- 다음 단계를 정하다 오류가 나면 그 일의 다음 단계는 넣지 않고, 끝난 일의 error에 적는다. 스케줄러는 이어 돈다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from horilab_archive.db import Conn
from horilab_pipeline.jobs import Job, enqueue
from horilab_pipeline.steps import load, registered
from horilab_pipeline.worker import Halt, Link, repo_commit

# 단계 잇기를 한 번에 하나만 하게 하는 잠금 번호 (이 데이터베이스 안에서만 쓴다)
FOLLOW_LOCK = 8_000_801


@dataclass(frozen=True)
class NextJob:
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    needs: dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    max_attempts: int = 3


type Follow = Callable[[Conn, Job, dict[str, Any]], list[NextJob]]


def sleep_next(conn: Conn, job: Job, result: dict[str, Any]) -> list[NextJob]:
    """시험 단계: 설정의 then(넣을 일의 목록)을 다음 단계로 넣는다."""
    return [
        NextJob(
            kind=str(item["kind"]),
            args=dict(item.get("args") or {}),
            needs=dict(item.get("needs") or {}),
        )
        for item in job.args.get("then") or []
    ]


# 단계 이름 → 다음 단계를 정하는 함수("모듈:함수"). 부를 때 import한다 (학습 쪽 꾸러미를 미리 부르지 않게).
# 다른 패키지(젠가 등)의 것은 그 pyproject의 [project.entry-points."horilab_pipeline.next"]에 건다
NEXT: dict[str, str] = {
    "sleep": "horilab_pipeline.flow:sleep_next",
    "dataset": "horilab_pipeline.learn_steps:after_dataset",
    "train-seg": "horilab_pipeline.learn_steps:after_train",
}
NEXT_GROUP = "horilab_pipeline.next"


def all_rules() -> dict[str, Follow]:
    """바탕의 NEXT와 깔린 꾸러미가 entry points로 건 것."""
    targets = NEXT | registered(NEXT_GROUP)
    return {kind: load(target) for kind, target in targets.items()}


def follow_one(
    conn: Conn, rules: dict[str, Follow], commit: str | None
) -> tuple[int, list[int]] | None:
    """다음 단계를 아직 안 넣은 끝난 일 하나를 처리한다. (그 일, 넣은 일들), 남은 일이 없으면 None."""
    with conn.transaction():
        conn.execute("select pg_advisory_xact_lock(%s)", (FOLLOW_LOCK,))
        row = conn.execute(
            "select id, kind, args, needs, approval, attempts, max_attempts, result from jobs "
            "where state = 'done' and followed_at is null order by id limit 1"
        ).fetchone()
        if row is None:
            return None
        job = Job(
            id=int(row["id"]),
            kind=row["kind"],
            args=row["args"],
            needs=row["needs"],
            approval=row["approval"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
        )
        created: list[int] = []
        rule = rules.get(job.kind)
        if rule is not None:
            try:
                with conn.transaction():
                    created = [
                        enqueue(
                            conn,
                            item.kind,
                            item.args,
                            needs=item.needs,
                            priority=item.priority,
                            max_attempts=item.max_attempts,
                            code_commit=commit,
                            parent=job.id,
                        )
                        for item in rule(conn, job, row["result"] or {})
                    ]
            except psycopg.OperationalError:
                raise
            except Exception as error:  # 단계 함수의 잘못: 이 일만 건너뛰고 적어 둔다
                created = []
                conn.execute(
                    "update jobs set error = %s where id = %s",
                    (f"다음 단계를 넣지 못했다: {error!r}", job.id),
                )
        conn.execute("update jobs set followed_at = now() where id = %s", (job.id,))
        return job.id, created


def follow_up(
    conn: Conn, *, rules: dict[str, Follow] | None = None, commit: str | None = None
) -> list[tuple[int, list[int]]]:
    """끝났는데 다음 단계를 아직 안 넣은 일마다 다음 단계를 넣는다. (끝난 일, 넣은 일들)의 목록."""
    known = all_rules() if rules is None else rules
    handled: list[tuple[int, list[int]]] = []
    while (one := follow_one(conn, known, commit)) is not None:
        handled.append(one)
    return handled


def run_scheduler(
    connect: Callable[[], Conn],
    *,
    idle_s: float = 30.0,
    log: Callable[[str], None] = print,
    rules: dict[str, Follow] | None = None,
    stop: Path | None = None,
) -> None:
    """다음 단계 넣기를 되풀이한다 (집 PC에서 하나만 돈다). Ctrl+C나 stop 파일로 멈춘다."""
    link = Link(connect)
    halt = Halt(stop)
    rules = all_rules() if rules is None else rules
    commit = repo_commit()
    log(f"스케줄러: 다음 단계를 아는 단계 {sorted(rules)}, 코드 {commit}")
    offline = False
    try:
        while True:
            try:
                for done_id, created in link.call(follow_up, rules=rules, commit=commit):
                    if created:
                        log(f"일 {done_id}이 끝나 다음 단계를 넣었다: {created}")
                if offline:
                    log("NAS에 다시 붙었다")
                    offline = False
            except psycopg.OperationalError as error:
                if not offline:
                    log(
                        f"NAS에 못 붙었다 ({type(error).__name__}). "
                        f"{idle_s:g}초마다 다시 보고, 다시 붙으면 적는다"
                    )
                    offline = True
            halt.pause(idle_s)
    finally:
        link.close()
