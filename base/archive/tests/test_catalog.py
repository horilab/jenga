"""판 폴더 목록: 가짜 NAS로 NAS 시험 데이터베이스에 적는다 (conftest.py)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from horilab_archive.catalog import index_run, split_path, started_at, upload_run
from horilab_archive.db import Conn
from horilab_archive.nas import NasFile

STAMP = datetime(2026, 12, 5, 14, 0, tzinfo=UTC)
RUN = "horibot/records/camera/2026-12-05_204726_d405-view-hori2"


class FakeNas:
    def __init__(self) -> None:
        self.folders: dict[str, list[NasFile]] = {}
        self.texts: dict[str, str] = {}
        self.copied: list[tuple[Path, str]] = []
        self.missing: list[str] = []

    def list_files(self, rel: str) -> list[NasFile]:
        return self.folders[rel]

    def read_text(self, rel: str) -> str:
        return self.texts[rel]

    def copy_up(self, local: Path, rel: str) -> None:
        self.copied.append((local, rel))
        self.folders[rel] = [NasFile("game.json", 2, STAMP), NasFile("bus/bus.mcap", 900, STAMP)]
        self.texts[f"{rel}/game.json"] = "{}"

    def missing_up(self, local: Path, rel: str) -> list[str]:
        return self.missing


def test_paths_split_into_repo_kind_and_name() -> None:
    assert split_path(RUN) == ("horibot", "camera", "2026-12-05_204726_d405-view-hori2")
    assert split_path("/jenga/records/games/2026-12-07_101500_real-r1/") == (
        "jenga",
        "games",
        "2026-12-07_101500_real-r1",
    )
    with pytest.raises(ValueError):
        split_path("horibot/records")


def test_the_folder_time_comes_from_its_name() -> None:
    when = started_at("2026-12-05_204726_d405-view-hori2")
    assert when is not None and when.tzinfo is not None
    assert (when.hour, when.minute, when.second) == (20, 47, 26)
    assert started_at("calibration") is None


def test_a_folder_is_listed_with_its_files_and_meta(conn: Conn) -> None:
    nas = FakeNas()
    nas.folders[RUN] = [
        NasFile("meta.json", 40, STAMP),
        NasFile("frames.csv", 100, STAMP),
        NasFile("color/000001.png", 5000, STAMP),
    ]
    nas.texts[f"{RUN}/meta.json"] = json.dumps({"mode": "1280x720@5+ir"})
    entry = index_run(conn, nas, RUN)
    assert (entry.files, entry.bytes) == (3, 5140)
    run = conn.execute(
        "select repo, kind, files, meta from runs where id = %s", (entry.id,)
    ).fetchone()
    assert run is not None
    assert (run["repo"], run["kind"], run["files"]) == ("horibot", "camera", 3)
    assert run["meta"] == {"meta.json": {"mode": "1280x720@5+ir"}}
    paths = [row["path"] for row in conn.execute("select path from run_files order by path")]
    assert paths == ["color/000001.png", "frames.csv", "meta.json"]


def test_listing_again_replaces_the_files(conn: Conn) -> None:
    nas = FakeNas()
    nas.folders[RUN] = [NasFile("a.png", 1, STAMP), NasFile("b.png", 1, STAMP)]
    first = index_run(conn, nas, RUN)
    nas.folders[RUN] = [NasFile("a.png", 1, STAMP)]
    again = index_run(conn, nas, RUN)
    assert first.id == again.id
    count = conn.execute("select count(*) as n from run_files").fetchone()
    assert count is not None and count["n"] == 1


def test_upload_checks_that_everything_arrived(conn: Conn, tmp_path: Path) -> None:
    nas = FakeNas()
    rel = "jenga/records/games/2026-12-07_101500_real-r1"
    entry = upload_run(conn, nas, tmp_path, rel)
    assert nas.copied == [(tmp_path, rel)] and entry.files == 2
    nas.missing = ["bus/bus.mcap"]
    with pytest.raises(RuntimeError, match="다 가지 않았다"):
        upload_run(conn, nas, tmp_path, rel)
