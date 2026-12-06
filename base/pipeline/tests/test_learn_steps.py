"""분할 모델 단계의 잇기: 데이터셋 판 → 학습 둘 → 견주기 한 번 (NAS 시험 데이터베이스, conftest.py)."""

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


def test_a_dataset_trains_each_model_then_compares_once(db: Database) -> None:
    dataset = enqueue(
        db.conn,
        "dataset",
        {
            "labels": "x",
            "name": "y",
            "hold_out": ["s02"],
            "train": ["rfdetr-seg-medium", "yolo26s-seg"],
            "resolution": 576,
            "epochs": 60,
            "patience": 10,
        },
    )
    run(db.conn, dataset, {"dataset": "y/abc.json"})
    follow_up(db.conn)
    trains = jobs(db.conn, "train-seg")
    assert [t["args"]["model"] for t in trains] == ["rfdetr-seg-medium", "yolo26s-seg"]
    assert all(t["args"]["resolution"] == 576 and t["needs"] == TRAIN_NEEDS for t in trains)
    for t in trains:
        model = t["args"]["model"]
        run(db.conn, t["id"], {"model": model, "mlflow_run": model, "eval": {"by_class": {}}})
        follow_up(db.conn)
        # 앞 학습만 끝났을 때는 견주기를 넣지 않는다
        assert len(jobs(db.conn, "compare-seg")) == (1 if t is trains[-1] else 0)
    [compare] = jobs(db.conn, "compare-seg")
    assert set(compare["args"]["runs"]) == {"rfdetr-seg-medium", "yolo26s-seg"}
    assert follow_up(db.conn) == []
