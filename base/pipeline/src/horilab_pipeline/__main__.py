"""python -m horilab_pipeline <명령>: 표 만들기, 일꾼, 스케줄러, 자동 시작, 일 넣기, 상황 보기 (jenga 0008)."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import traceback
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from horilab_archive.db import connect, migrate
from horilab_archive.nas import Nas
from horilab_archive.settings import Settings
from horilab_pipeline.autostart import autostart, stop_file
from horilab_pipeline.flow import run_scheduler
from horilab_pipeline.gpu import hold_gpu, load_arbiter
from horilab_pipeline.jobs import enqueue
from horilab_pipeline.schema import SQL_DIRS
from horilab_pipeline.steps import run_step
from horilab_pipeline.worker import StopRequested, config_from_settings, repo_commit, run_worker

LOG_HELP = "기록을 이 파일에 시각과 함께 남긴다 (창 없이 뜰 때, 1 MB씩 넷까지). 옆의 .stop 파일이 생기면 멈춘다"


def file_log(path: Path | None) -> Callable[[str], None]:
    """기록할 곳: 파일을 주면 시각을 붙여 그 파일에 쓰고, 없으면 화면에 쓴다."""
    if path is None:
        return print
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger = logging.getLogger(f"horilab_pipeline.{path.stem}")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False
    return logger.info


def _stop_on_term(signum: int, frame: object) -> None:
    raise StopRequested


def serve(args: argparse.Namespace) -> int:
    """일꾼이나 스케줄러를 돌린다. 멈추라는 말(멈춤 파일, SIGTERM)이면 하던 일을 표에 돌려놓고 0으로 끝난다."""
    log = file_log(args.log)
    halt = stop_file(args.log) if args.log else None
    if halt is not None:
        halt.unlink(missing_ok=True)  # 지난번에 멈출 때 놓은 파일
    if sys.platform != "win32":
        signal.signal(signal.SIGTERM, _stop_on_term)
    try:
        settings = Settings.load()
        if args.command == "worker":
            config = config_from_settings(settings)
            gpu = load_arbiter(settings, log)
            run_worker(
                lambda: connect(settings), config, once=args.once, log=log, stop=halt, gpu=gpu
            )
        else:
            run_scheduler(lambda: connect(settings), log=log, stop=halt)
    except StopRequested:
        log("멈추라고 해서 멈췄다")
        return 0
    except Exception:
        if args.log is not None:
            log("잘못으로 멈췄다:\n" + traceback.format_exc())
        raise
    return 0


def pull_model(experiment: str, to: Path) -> int:
    """실험 이름의 데이터셋 줄로 가장 새로 가르친 모델을 받는다. 부류는 그 모델을 가르친 데이터셋 판(NAS)에서 읽는다."""
    from horilab_learn.datasets import DatasetVersion
    from horilab_learn.tracking import pull_latest

    settings = Settings.load()
    nas = Nas.from_settings(settings)

    def classes_of(path: str) -> list[str]:
        return list(DatasetVersion.from_json(json.loads(nas.read_text(path))).classes)

    spec = pull_latest(settings.mlflow_uri, experiment, to, classes_of)
    print("받았다:", spec.version, "→", to)
    return 0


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
    worker.add_argument("--log", type=Path, help=LOG_HELP)
    scheduler = commands.add_parser(
        "scheduler",
        help="끝난 일의 다음 단계를 넣는다 (집 PC에서 하나만 돌린다, Ctrl+C로 멈춘다)",
    )
    scheduler.add_argument("--log", type=Path, help=LOG_HELP)
    auto = commands.add_parser(
        "autostart",
        help="로그인하면 일꾼이 창 없이 뜨게 한다: on(깔고 띄움), start, stop(일을 돌려놓고 멈춤), "
        "off(멈추고 지움), status",
    )
    auto.add_argument("action", choices=["on", "start", "stop", "off", "status"])
    auto.add_argument("--scheduler", action="store_true", help="on: 스케줄러도 깐다 (집 PC)")
    add = commands.add_parser("enqueue", help="할 일을 넣는다")
    add.add_argument("kind", help="단계 이름 (horilab_pipeline.steps.STEPS)")
    add.add_argument("--args", default="{}", help="설정 (JSON)")
    add.add_argument("--priority", type=int, default=0)
    add.add_argument("--gpu-mem-gb", type=float, default=0.0)
    add.add_argument("--ram-gb", type=float, default=0.0)
    add.add_argument("--cpus", type=int, default=0)
    add.add_argument(
        "--nas-files",
        action="store_true",
        help="NAS 파일(사진, 데이터셋)을 오가는 일 (rclone이 있는 PC로만)",
    )
    add.add_argument(
        "--cvat", action="store_true", help="정답 도구(CVAT) 일감을 오가는 일 (CVAT가 있는 PC로만)"
    )
    add.add_argument("--max-attempts", type=int, default=3)
    commands.add_parser("status", help="최근 할 일 20개와 일꾼을 보인다")
    pull = commands.add_parser(
        "pull-model",
        help="실험 이름의 데이터셋 줄로 가장 새로 가르친 모델을 이 PC의 모델 폴더로 받는다 (가중치와 spec.json, 대결 중에는 이것만 읽는다)",
    )
    pull.add_argument("experiment", help="MLflow 실험 이름 (예: far-view)")
    pull.add_argument("--to", type=Path, required=True, help="받을 폴더 (예: models/far-view)")
    hold = commands.add_parser(
        "hold-gpu",
        help="실물 판 동안 이 PC의 그래픽카드를 붙잡는다: 일꾼이 그래픽카드 일을 멈추고 클릭 AI를 내린다 "
        "(Ctrl+C나 프로세스가 끝나면 풀린다, jenga 0010의 3)",
    )
    hold.add_argument("--reason", default="실물 판", help="상황 보기와 일꾼 기록에 나올 까닭")
    step = commands.add_parser("run-step", help="일꾼이 부른다: 일 하나를 돌린다")
    step.add_argument("job_file", type=Path)
    step.add_argument("result_file", type=Path)
    args = parser.parse_args(argv)

    if args.command == "run-step":
        return run_step(args.job_file, args.result_file)
    if args.command == "hold-gpu":
        print(f"그래픽카드를 붙잡았다 ({args.reason}). Ctrl+C로 푼다")
        try:
            hold_gpu(args.reason)
        except KeyboardInterrupt:
            print("풀었다")
        return 0
    if args.command == "autostart":
        print(autostart(args.action, scheduler=args.scheduler))
        return 0
    if args.command in ("worker", "scheduler"):
        return serve(args)
    if args.command == "pull-model":
        return pull_model(args.experiment, args.to)
    settings = Settings.load()
    with connect(settings) as conn:
        if args.command == "migrate":
            applied = migrate(conn, SQL_DIRS)
            print("한 것:", ", ".join(applied) if applied else "없음")
        elif args.command == "enqueue":
            wanted = {
                "gpu_mem_gb": args.gpu_mem_gb,
                "ram_gb": args.ram_gb,
                "cpus": args.cpus,
                "nas_files": 1 if args.nas_files else 0,
                "cvat": 1 if args.cvat else 0,
            }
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
                "select id, kind, state, worker, attempts, created_at, error, parent, "
                "state = 'queued' and not_before > now() as waiting, not_before "
                "from jobs order by id desc limit 20"
            ):
                # 끝난 일에는 앞 시도의 잘못이나 기다린 까닭을 내지 않는다 (몇 번 돌았는지는 시도 수로 보인다)
                error = (row["error"] or "").strip().splitlines() if row["state"] != "done" else []
                after = f"← {row['parent']} " if row["parent"] else ""
                # 기다리는 일(0008의 3): 다시 볼 시각과 까닭
                state = "기다림" if row["waiting"] else row["state"]
                until = f"~{row['not_before'].astimezone():%H:%M} " if row["waiting"] else ""
                print(
                    f"{row['id']:>5} {row['kind']:<12} {state:<9} {row['worker'] or '-':<12} "
                    f"{row['attempts']}번 {row['created_at'].astimezone():%m-%d %H:%M} {after}"
                    f"{until}{error[-1][:60] if error else ''}"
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
