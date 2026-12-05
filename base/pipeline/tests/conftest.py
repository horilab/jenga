"""NAS의 시험 데이터베이스(horilab_test)에 시험마다 따로 된 칸(스키마)을 만들어 표를 놓고, 끝나면 지운다.

설정 파일이 없거나 NAS에 못 붙으면 그 시험은 건너뛴다 (집 밖이나 설정 파일이 없는 PC).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import psycopg
import pytest
from psycopg import sql

from horilab_archive.db import Conn, connect, migrate
from horilab_archive.settings import Settings, settings_file
from horilab_pipeline.schema import SQL_DIRS

TEST_DB = "horilab_test"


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
