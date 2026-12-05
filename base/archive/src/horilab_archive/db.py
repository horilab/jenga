"""NAS PostgreSQL 연결과 표 만들기 (sql/ 폴더의 파일을 이름 차례대로 한 번씩, 한 것은 schema_migrations에 적는다)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row

from horilab_archive.settings import Settings

# 이 패키지의 표 (판 폴더 목록). 파일 이름은 패키지 이름으로 시작해 다른 패키지의 것과 겹치지 않게 한다
SQL_DIR = Path(__file__).parent / "sql"

type Conn = psycopg.Connection[DictRow]


def connect(
    settings: Settings,
    role: str = "horilab",
    dbname: str | None = None,
    schema: str | None = None,
) -> Conn:
    """자동 커밋 연결. 여러 문장을 묶을 때는 `with conn.transaction():`을 쓴다. schema를 주면 그 칸만 본다(시험)."""
    info = settings.conninfo(role, dbname)
    if schema:
        info["options"] = f"-c search_path={schema}"
    # psycopg 3.3의 connect는 Self를 돌려주는 클래스 메서드라, 행 형식을 클래스에 붙여 부른다
    return psycopg.Connection[DictRow].connect(
        make_conninfo(**info), row_factory=dict_row, autocommit=True
    )


def migrate(conn: Conn, dirs: Sequence[Path] = (SQL_DIR,)) -> list[str]:
    """dirs의 sql 파일 가운데 아직 안 한 것을 폴더 차례, 이름 차례로 하고, 한 것의 이름을 돌려준다."""
    conn.execute(
        "create table if not exists schema_migrations "
        "(version text primary key, applied_at timestamptz not null default now())"
    )
    done = {row["version"] for row in conn.execute("select version from schema_migrations")}
    applied: list[str] = []
    for folder in dirs:
        for path in sorted(folder.glob("*.sql")):
            if path.stem in done:
                continue
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))  # type: ignore[arg-type]
                conn.execute("insert into schema_migrations (version) values (%s)", (path.stem,))
            applied.append(path.stem)
            done.add(path.stem)
    return applied
