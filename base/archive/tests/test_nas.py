from datetime import UTC, datetime
from pathlib import Path

from horilab_archive.nas import Nas, parse_lsjson


def test_lsjson_output_becomes_files() -> None:
    text = (
        '[{"Path":"frames.csv","Name":"frames.csv","Size":1200,"ModTime":"2026-12-05T23:53:23.5+09:00","IsDir":false},'
        '{"Path":"color/000001.png","Name":"000001.png","Size":812345,"ModTime":"2026-12-05T23:33:24Z","IsDir":false}]'
    )
    files = parse_lsjson(text)
    assert [(item.path, item.bytes) for item in files] == [
        ("frames.csv", 1200),
        ("color/000001.png", 812345),
    ]
    assert files[1].modified == datetime(2026, 12, 5, 23, 33, 24, tzinfo=UTC)


def test_remote_paths_sit_under_the_share() -> None:
    nas = Nas(Path("rclone.exe"), Path("rclone.conf"), "nas:horilab/")
    assert nas.remote("/horibot/records/run/X/") == "nas:horilab/horibot/records/run/X"
