"""분할 모델 단계의 잇기: 데이터셋 판 → 학습 (NAS 시험 데이터베이스, conftest.py)."""

from collections.abc import Callable
from typing import Any, Protocol

from horilab_archive.db import Conn
from horilab_pipeline.flow import follow_up
from horilab_pipeline.jobs import claim, enqueue, finish
from horilab_pipeline.learn_steps import TRAIN_NEEDS

SPECS = {"gpu_mem_gb": 12, "ram_gb": 32, "cpus": 12, "nas_files": 1}


class Database(Protocol):
    """conftest.py의 db (importlib 방식이라 conftest를 직접 부르지 못한다)."""

    conn: Conn
    connect: Callable[[], Conn]


def run(conn: Conn, job_id: int, result: dict[str, Any]) -> None:
    job = claim(conn, "home", SPECS, {}, lease_s=60)
    assert job is not None and job.id == job_id
    assert finish(conn, job_id, "home", result)


def jobs(conn: Conn, kind: str) -> list[dict[str, Any]]:
    return conn.execute(
        "select id, args, needs, parent from jobs where kind = %s order by id", (kind,)
    ).fetchall()


def test_a_dataset_trains_the_model_and_the_chain_ends_there(db: Database) -> None:
    dataset = enqueue(
        db.conn,
        "dataset",
        {
            "labels": "x",
            "name": "y",
            "hold_out": ["s02"],
            "train": ["rfdetr-seg-medium"],
            "resolution": 576,
            "epochs": 60,
            "patience": 10,
        },
    )
    run(db.conn, dataset, {"dataset": "y/abc.json"})
    follow_up(db.conn)
    [train] = jobs(db.conn, "train-seg")
    assert train["args"]["model"] == "rfdetr-seg-medium"
    assert train["args"]["resolution"] == 576 and train["needs"] == TRAIN_NEEDS
    result = {"model": "rfdetr-seg-medium", "mlflow_run": "r", "eval": {"by_class": {}}}
    run(db.conn, train["id"], result)
    # 견주기는 없다: 쓸 모델은 pull-model이 가장 새로 가르친 실행에서 받는다 (0006의 6)
    assert follow_up(db.conn) == [(train["id"], [])]
