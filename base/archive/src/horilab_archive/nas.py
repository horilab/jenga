"""NAS 파일: rclone(SFTP)으로 목록을 읽고 올린다 (horibot 0022와 같은 길). 지우는 명령은 쓰지 않는다 (copy만).

NAS 계정은 셸이 없는 SFTP 전용이라 NAS에서 해시를 셈하지 못한다. 그래서 목록은 경로, 크기, 시각이고, 올린 뒤의
확인도 크기로 한다. 장의 지문은 데이터셋을 만들 때 고른 장에만 셈한다 (원본 장은 한 번 쓰고 고치지 않는다, 0008).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from horilab_archive.settings import Settings

# 윈도: 창 없이 도는 일꾼(pythonw)이 rclone(콘솔 프로그램)을 부르면 부를 때마다 새 콘솔 창이 떴다 사라진다
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class NasFile:
    path: str  # 판 폴더 안의 '/' 경로
    bytes: int
    modified: datetime | None


def parse_lsjson(text: str) -> list[NasFile]:
    """`rclone lsjson -R --files-only`의 출력."""
    files = []
    for item in json.loads(text):
        stamp = item.get("ModTime")
        files.append(
            NasFile(
                path=item["Path"],
                bytes=int(item["Size"]),
                modified=datetime.fromisoformat(stamp) if stamp else None,
            )
        )
    return files


class RcloneError(RuntimeError):
    pass


class Nas:
    """NAS 공유 폴더(root, 예: nas:horilab) 안의 레포 경로(예: horibot/records/camera/<폴더>)를 다룬다."""

    def __init__(self, exe: Path, config: Path, root: str) -> None:
        self.exe, self.config, self.root = exe, config, root.rstrip("/")

    @classmethod
    def from_settings(cls, settings: Settings) -> Nas:
        if settings.rclone is None or settings.rclone_config is None:
            raise RcloneError("설정 파일에 RCLONE과 RCLONE_CONFIG가 없다 (.env.example)")
        return cls(settings.rclone, settings.rclone_config, settings.nas_root)

    def remote(self, rel: str) -> str:
        return f"{self.root}/{rel.strip('/')}"

    def _run(self, *args: str) -> str:
        done = subprocess.run(
            [str(self.exe), *args, "--config", str(self.config)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            creationflags=NO_WINDOW,
        )
        if done.returncode != 0:
            raise RcloneError(
                f"rclone {args[0]} 실패 ({done.returncode}): {done.stderr.strip()[-500:]}"
            )
        return done.stdout

    def list_files(self, rel: str) -> list[NasFile]:
        return parse_lsjson(
            self._run("lsjson", "-R", "--files-only", "--no-mimetype", self.remote(rel))
        )

    def read_text(self, rel: str) -> str:
        return self._run("cat", self.remote(rel))

    def copy_up(self, local: Path, rel: str) -> None:
        """PC 폴더를 NAS로 올린다. NAS에만 있는 파일은 그대로 둔다 (지우지 않는다)."""
        self._run("copy", str(local), self.remote(rel))

    def copy_down(self, rel: str, local: Path, files: list[str] | None = None) -> None:
        """NAS 폴더를 PC 폴더로 받는다. files를 주면 그 파일들만 받는다 (rel 안의 '/' 경로)."""
        local.mkdir(parents=True, exist_ok=True)
        if files is None:
            self._run("copy", self.remote(rel), str(local))
            return
        with tempfile.TemporaryDirectory(prefix="horilab-files-") as folder:
            listing = Path(folder) / "files.txt"
            listing.write_text("\n".join(files) + "\n", encoding="utf-8")
            self._run("copy", self.remote(rel), str(local), "--files-from-raw", str(listing))

    def missing_up(self, local: Path, rel: str) -> list[str]:
        """PC 폴더의 파일 가운데 NAS에 없거나 크기가 다른 것."""
        done = subprocess.run(
            [
                str(self.exe),
                "check",
                str(local),
                self.remote(rel),
                "--one-way",
                "--size-only",
                "--combined",
                "-",
                "--config",
                str(self.config),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            creationflags=NO_WINDOW,
        )
        return [line[2:] for line in done.stdout.splitlines() if line[:1] in {"-", "*", "!"}]
