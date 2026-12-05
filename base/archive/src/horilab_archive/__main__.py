"""python -m horilab_archive <명령>: 판 폴더 올리기와 목록 (jenga 0008의 2의 1)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from horilab_archive.catalog import index_run, upload_run
from horilab_archive.db import connect, migrate
from horilab_archive.nas import Nas
from horilab_archive.settings import Settings


def repo_path(local: Path) -> str:
    """PC 폴더의 NAS 경로: 그 폴더가 든 git 레포의 이름 + 레포 안 경로 (horibot 0022와 같은 비춤)."""
    done = subprocess.run(
        ["git", "-C", str(local), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise SystemExit(f"{local}는 git 레포 안이 아니다. --as로 NAS 경로를 준다")
    top = Path(done.stdout.strip()).resolve()
    return f"{top.name}/{local.resolve().relative_to(top).as_posix()}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horilab_archive", description="판 폴더 올리기와 목록 (jenga 0008)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "migrate", help="목록 표를 만들거나 고친다 (파이프라인의 migrate도 같이 한다)"
    )
    index = commands.add_parser("index", help="NAS의 판 폴더를 목록에 적는다")
    index.add_argument(
        "paths", nargs="+", help="NAS 공유 폴더 안의 경로 (예: horibot/records/run/<폴더>)"
    )
    upload = commands.add_parser("upload", help="PC의 판 폴더를 NAS에 올리고 목록에 적는다")
    upload.add_argument("folder", type=Path)
    upload.add_argument("--as", dest="target", help="NAS 경로 (없으면 레포 이름 + 레포 안 경로)")
    listing = commands.add_parser("list", help="목록의 판 폴더를 보인다")
    listing.add_argument("--kind", help="갈래만 (camera, run, games ...)")
    listing.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)

    settings = Settings.load()
    with connect(settings) as conn:
        if args.command == "migrate":
            applied = migrate(conn)
            print("한 것:", ", ".join(applied) if applied else "없음")
        elif args.command == "index":
            nas = Nas.from_settings(settings)
            for rel in args.paths:
                entry = index_run(conn, nas, rel)
                print(f"{entry.path}: 파일 {entry.files}개, {entry.bytes / 2**30:.2f} GiB")
        elif args.command == "upload":
            nas = Nas.from_settings(settings)
            rel = args.target or repo_path(args.folder)
            entry = upload_run(conn, nas, args.folder, rel)
            print(f"올렸다 {entry.path}: 파일 {entry.files}개, {entry.bytes / 2**30:.2f} GiB")
        elif args.command == "list":
            rows = conn.execute(
                "select path, kind, started_at, files, bytes from runs "
                "where %(kind)s::text is null or kind = %(kind)s "
                "order by started_at desc nulls last limit %(limit)s",
                {"kind": args.kind, "limit": args.limit},
            ).fetchall()
            for row in rows:
                when = f"{row['started_at'].astimezone():%m-%d %H:%M}" if row["started_at"] else "-"
                print(
                    f"{when} {row['kind']:<8} {row['files']:>7}개 {row['bytes'] / 2**30:>7.2f} GiB  {row['path']}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
