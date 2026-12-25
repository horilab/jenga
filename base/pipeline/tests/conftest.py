"""NAS의 시험 데이터베이스(horilab_test)에 시험마다 따로 된 칸(스키마)을 만들어 표를 놓고, 끝나면 지운다.

설정 파일이 없거나 NAS에 못 붙으면 그 시험은 건너뛴다 (집 밖이나 설정 파일이 없는 PC).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from horilab_archive.db import Conn, connect, migrate
from horilab_archive.settings import Settings, settings_file
from horilab_pipeline.schema import SQL_DIRS
from horilab_pipeline.steps import JOBS_ENV

TEST_DB = "horilab_test"


@pytest.fixture(autouse=True)
def own_job_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """일의 작업 폴더와 그래픽카드 붙잡기 폴더를 시험마다의 폴더 밑에 둔다 (단계 프로세스도 같은 환경 변수를 받는다).

    일꾼은 뜰 때 표에 없는 일의 작업 폴더를 지운다. 시험의 표에는 이 PC의 진짜 일이 없어서, 이 PC의 진짜 자리를 쓰면
    진짜 일꾼이 돌리는 일의 폴더(받던 장, 학습의 저장 지점)를 지운다 (2026-12-25에 학습 일이 그렇게 실패했다)."""
    monkeypatch.setenv(JOBS_ENV, str(tmp_path / "horilab" / "jobs"))


@dataclass
class Database:
    conn: Conn
    connect: Callable[[], Conn]


@pytest.fixture
def db() -> Iterator[Database]:
    path = settings_file()
    if not path.exists():
        pytest.skip("파이프라인 설정 파일이 없다")
    settings = Settings.load(path)
    try:
        admin = connect(settings, dbname=TEST_DB)
    except psycopg.OperationalError as error:
        pytest.skip(f"NAS 시험 데이터베이스에 못 붙었다 ({type(error).__name__})")
    schema = f"t_{uuid.uuid4().hex[:12]}"
    admin.execute(sql.SQL("create schema {}").format(sql.Identifier(schema)))

    def make() -> Conn:
        return connect(settings, dbname=TEST_DB, schema=schema)

    conn = make()
    migrate(conn, SQL_DIRS)
    try:
        yield Database(conn, make)
    finally:
        conn.close()
        admin.execute(sql.SQL("drop schema {} cascade").format(sql.Identifier(schema)))
        admin.close()
