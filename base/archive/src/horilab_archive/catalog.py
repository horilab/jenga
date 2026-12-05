"""판 폴더 목록 (jenga 0008의 2의 1, 들이기): NAS의 판 폴더마다 runs 한 줄, 파일마다 run_files 한 줄.

경로는 NAS 공유 폴더 안의 레포 경로다 (예: horibot/records/camera/<폴더>, jenga/records/games/<폴더>). 다시 들이면
그 폴더의 줄을 새로 쓴다. 올리기는 지우지 않으니, PC 사본을 줄여도(horibot 0022의 장 줄이기) 목록은 NAS 것이다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from psycopg.types.json import Jsonb

from horilab_archive.db import Conn
from horilab_archive.nas import NasFile

# 폴더 맨 위에서 읽어 목록에 같이 적는 파일 (판 정보). 이보다 크면 적지 않는다
META_FILES = ("meta.json", "game.json")
META_MAX_BYTES = 1_000_000
NAME_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{6})")


class Files(Protocol):
    """목록에 쓰는 NAS 쪽 (horilab_archive.nas.Nas, 시험은 가짜)."""

    def list_files(self, rel: str) -> list[NasFile]: ...

    def read_text(self, rel: str) -> str: ...


@dataclass(frozen=True)
class RunEntry:
    id: int
    path: str
    files: int
    bytes: int


def split_path(rel: str) -> tuple[str, str, str]:
    """레포 경로 → (레포, 갈래, 이름). 예: horibot/records/camera/X → (horibot, camera, X)."""
    parts = [part for part in rel.strip("/").split("/") if part]
    if len(parts) < 3:
        raise ValueError(f"판 폴더 경로가 아니다: {rel}")
    return parts[0], parts[-2], parts[-1]


def started_at(name: str) -> datetime | None:
    """폴더 이름 앞의 날짜와 시각 (YYYY-MM-DD_HHMMSS). 이 PC의 시간대로 읽는다."""
    match = NAME_TIME.match(name)
    if match is None:
        return None
    return datetime.strptime(f"{match[1]}_{match[2]}", "%Y-%m-%d_%H%M%S").astimezone()


def read_meta(nas: Files, rel: str, files: list[NasFile]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    sizes = {item.path: item.bytes for item in files}
    for name in META_FILES:
        if 0 < sizes.get(name, 0) <= META_MAX_BYTES:
            try:
                meta[name] = json.loads(nas.read_text(f"{rel.rstrip('/')}/{name}"))
            except json.JSONDecodeError:
                meta[name] = None
    return meta


def index_run(conn: Conn, nas: Files, rel: str) -> RunEntry:
    """NAS의 판 폴더 하나를 목록에 적는다 (있으면 새로 쓴다)."""
    rel = rel.strip("/")
    repo, kind, name = split_path(rel)
    files = nas.list_files(rel)
    meta = read_meta(nas, rel, files)
    total = sum(item.bytes for item in files)
    with conn.transaction():
        row = conn.execute(
            "insert into runs (path, repo, kind, name, started_at, files, bytes, meta) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s) "
            "on conflict (path) do update set files = excluded.files, bytes = excluded.bytes, "
            "started_at = excluded.started_at, meta = excluded.meta, indexed_at = now() "
            "returning id",
            (rel, repo, kind, name, started_at(name), len(files), total, Jsonb(meta)),
        ).fetchone()
        assert row is not None
        run_id = int(row["id"])
        conn.execute("delete from run_files where run_id = %s", (run_id,))
        with conn.cursor().copy(
            "copy run_files (run_id, path, bytes, modified) from stdin"
        ) as copy:
            for item in files:
                copy.write_row((run_id, item.path, item.bytes, item.modified))
    return RunEntry(id=run_id, path=rel, files=len(files), bytes=total)


class Uploader(Files, Protocol):
    def copy_up(self, local: Path, rel: str) -> None: ...

    def missing_up(self, local: Path, rel: str) -> list[str]: ...


def upload_run(conn: Conn, nas: Uploader, local: Path, rel: str) -> RunEntry:
    """PC의 판 폴더를 NAS에 올리고(지우지 않는다), 다 갔는지 크기로 확인한 뒤 목록에 적는다."""
    nas.copy_up(local, rel)
    missing = nas.missing_up(local, rel)
    if missing:
        raise RuntimeError(f"NAS에 다 가지 않았다 ({len(missing)}개, 예: {missing[:3]})")
    return index_run(conn, nas, rel)
