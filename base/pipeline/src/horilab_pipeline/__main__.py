"""python -m horilab_pipeline <명령>: 표 만들기, 일꾼, 스케줄러, 일 넣기, 상황 보기 (jenga 0008)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from horilab_archive.db import connect, migrate
from horilab_archive.settings import Settings
from horilab_pipeline.flow import run_scheduler
from horilab_pipeline.jobs import enqueue
from horilab_pipeline.schema import SQL_DIRS
from horilab_pipeline.steps import run_step
from horilab_pipeline.worker import config_from_settings, repo_commit, run_worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horilab_pipeline",
        description="학습 파이프라인 (jenga docs/decisions/0008-learning-pipeline.md)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "migrate", help="NAS의 horilab 데이터베이스에 표(판 폴더 목록, 할 일)를 만들거나 고친다"
    )
    worker = commands.add_parser("worker", help="이 PC의 일꾼을 돌린다 (Ctrl+C로 멈춘다)")
    worker.add_argument("--once", action="store_true", help="일 하나만 하고(없으면 바로) 끝낸다")
    commands.add_parser(
        "scheduler",
        help="끝난 일의 다음 단계를 넣는다 (집 PC에서 하나만 돌린다, Ctrl+C로 멈춘다)",
    )
    add = commands.add_parser("enqueue", help="할 일을 넣는다")
    add.add_argument("kind", help="단계 이름 (horilab_pipeline.steps.STEPS)")
    add.add_argument("--args", default="{}", help="설정 (JSON)")
    add.add_argument("--priority", type=int, default=0)
    add.add_argument("--gpu-mem-gb", type=float, default=0.0)
    add.add_argument("--ram-gb", type=float, default=0.0)
    add.add_argument("--cpus", type=int, default=0)
    add.add_argument("--max-attempts", type=int, default=3)
    commands.add_parser("status", help="최근 할 일 20개와 일꾼을 보인다")
    step = commands.add_parser("run-step", help="일꾼이 부른다: 일 하나를 돌린다")
    step.add_argument("job_file", type=Path)
    step.add_argument("result_file", type=Path)
    args = parser.parse_args(argv)

    if args.command == "run-step":
        return run_step(args.job_file, args.result_file)
    settings = Settings.load()
    if args.command == "worker":
        run_worker(lambda: connect(settings), config_from_settings(settings), once=args.once)
        return 0
    if args.command == "scheduler":
        run_scheduler(lambda: connect(settings))
        return 0
    with connect(settings) as conn:
        if args.command == "migrate":
            applied = migrate(conn, SQL_DIRS)
            print("한 것:", ", ".join(applied) if applied else "없음")
        elif args.command == "enqueue":
            wanted = {"gpu_mem_gb": args.gpu_mem_gb, "ram_gb": args.ram_gb, "cpus": args.cpus}
            job_id = enqueue(
                conn,
                args.kind,
                json.loads(args.args),
                needs={key: value for key, value in wanted.items() if value},
                priority=args.priority,
                max_attempts=args.max_attempts,
                code_commit=repo_commit(),
            )
            print("넣었다:", job_id)
        elif args.command == "status":
            for row in conn.execute(
                "select id, kind, state, worker, attempts, created_at, error, parent "
                "from jobs order by id desc limit 20"
            ):
                error = (row["error"] or "").strip().splitlines()
                after = f"← {row['parent']} " if row["parent"] else ""
                print(
                    f"{row['id']:>5} {row['kind']:<12} {row['state']:<9} {row['worker'] or '-':<12} "
                    f"{row['attempts']}번 {row['created_at'].astimezone():%m-%d %H:%M} {after}"
                    f"{error[-1][:60] if error else ''}"
                )
            for row in conn.execute(
                "select name, specs, rules, version, last_seen from workers order by name"
            ):
                print(
                    f"일꾼 {row['name']}: {row['specs']} {row['rules']} {row['version']} "
                    f"{row['last_seen'].astimezone():%m-%d %H:%M}"
                )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
