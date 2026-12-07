import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from horilab_archive.nas import NO_WINDOW, Nas, parse_lsjson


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


def test_rclone_opens_no_console_window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """창 없이 도는 일꾼(pythonw)이 rclone을 불러도 콘솔 창이 떴다 사라지지 않는다 (윈도)."""
    flags: list[object] = []

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        flags.append(kwargs.get("creationflags"))
        return subprocess.CompletedProcess[str]([], 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    nas = Nas(Path("rclone.exe"), Path("rclone.conf"), "nas:horilab")
    nas.read_text("a.json")
    nas.missing_up(tmp_path, "b")
    assert flags == [NO_WINDOW, NO_WINDOW]


def test_remote_paths_sit_under_the_share() -> None:
    nas = Nas(Path("rclone.exe"), Path("rclone.conf"), "nas:horilab/")
    assert nas.remote("/horibot/records/run/X/") == "nas:horilab/horibot/records/run/X"


def test_copy_down_takes_only_the_listed_files(tmp_path: Path) -> None:
    calls: list[tuple[tuple[str, ...], list[str]]] = []

    class Fake(Nas):
        def _run(self, *args: str) -> str:
            listed = (
                Path(args[-1]).read_text(encoding="utf-8").split()
                if "--files-from-raw" in args
                else []
            )
            calls.append((args, listed))
            return ""

    nas = Fake(Path("rclone.exe"), Path("rclone.conf"), "nas:horilab")
    nas.copy_down("horibot/records/camera/X", tmp_path / "in", ["a_depth.png", "b_infrared.png"])
    args, listed = calls[0]
    assert args[:3] == ("copy", "nas:horilab/horibot/records/camera/X", str(tmp_path / "in"))
    assert listed == ["a_depth.png", "b_infrared.png"]
    nas.copy_down("jenga/datasets/x", tmp_path / "all")
    assert calls[1][0] == ("copy", "nas:horilab/jenga/datasets/x", str(tmp_path / "all"))
