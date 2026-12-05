"""파이프라인이 쓰는 표: 판 폴더 목록(horilab_archive)과 할 일 표(이 패키지)를 이 차례로 만든다."""

from pathlib import Path

from horilab_archive.db import SQL_DIR as ARCHIVE_SQL

PIPELINE_SQL = Path(__file__).parent / "sql"
SQL_DIRS = (ARCHIVE_SQL, PIPELINE_SQL)
