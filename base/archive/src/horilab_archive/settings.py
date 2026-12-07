"""NAS 설정: 주소, 포트, 비밀번호, rclone, 이 PC의 일꾼 설정, 정답 도구(CVAT) 계정을 레포 밖 파일에서 읽는다
(꼴은 base/pipeline/nas/.env.example).

파일 자리는 환경 변수 HORILAB_PIPELINE_ENV, 없으면 홈 폴더의 horilab-pipeline.env다. 비밀번호는 기록이나 화면에
내지 않는다 (repr에도 없다).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_VAR = "HORILAB_PIPELINE_ENV"
DEFAULT_FILE = "horilab-pipeline.env"


def settings_file() -> Path:
    given = os.environ.get(ENV_VAR)
    return Path(given) if given else Path.home() / DEFAULT_FILE


def read_env_file(path: Path) -> dict[str, str]:
    """`이름=값` 줄을 읽는다. 빈 줄과 #으로 시작하는 줄은 건너뛴다."""
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Settings:
    host: str
    postgres_port: int
    mlflow_port: int
    # 역할 이름(postgres, horilab, mlflow) → 비밀번호
    passwords: dict[str, str] = field(repr=False)
    # WORKER_* 값 (앞머리를 떼고 소문자로): 이 PC의 일꾼 이름, 사양 덮어쓰기, 승인 규칙
    worker: dict[str, str] = field(default_factory=dict)
    # NAS 파일: rclone 실행 파일과 설정(SFTP 열쇠가 든 것), NAS 공유 폴더의 rclone 경로
    rclone: Path | None = None
    rclone_config: Path | None = None
    nas_root: str = "nas:horilab"
    # CVAT_* 값 (앞머리를 떼고 소문자로): 정답 도구의 주소, 이름, 비밀번호 (jenga 0010, CVAT가 있는 PC만)
    cvat: dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        values = read_env_file(path or settings_file())
        passwords = {
            key.removesuffix("_DB_PASSWORD").lower(): value
            for key, value in values.items()
            if key.endswith("_DB_PASSWORD")
        }
        if "POSTGRES_PASSWORD" in values:
            passwords["postgres"] = values["POSTGRES_PASSWORD"]
        return cls(
            host=values["PIPELINE_HOST"],
            postgres_port=int(values.get("POSTGRES_PORT", "5433")),
            mlflow_port=int(values.get("MLFLOW_PORT", "5555")),
            passwords=passwords,
            worker={
                key.removeprefix("WORKER_").lower(): value
                for key, value in values.items()
                if key.startswith("WORKER_")
            },
            rclone=Path(values["RCLONE"]) if values.get("RCLONE") else None,
            rclone_config=Path(values["RCLONE_CONFIG"]) if values.get("RCLONE_CONFIG") else None,
            nas_root=values.get("NAS_ROOT", "nas:horilab"),
            cvat={
                key.removeprefix("CVAT_").lower(): value
                for key, value in values.items()
                if key.startswith("CVAT_")
            },
        )

    def conninfo(self, role: str = "horilab", dbname: str | None = None) -> dict[str, Any]:
        """psycopg.connect에 넘길 값. 데이터베이스를 주지 않으면 역할과 같은 이름이다.

        SCRAM으로만 로그인한다: 노트북이 집 밖 네트워크에서 NAS와 같은 주소의 다른 기기에 붙어도, 그 기기가
        비밀번호를 그대로 달라고 하면 붙지 않는다 (NAS의 PostgreSQL은 SCRAM이다, 2026-12-06 확인).
        """
        return {
            "host": self.host,
            "port": self.postgres_port,
            "user": role,
            "dbname": dbname or role,
            "password": self.passwords[role],
            "connect_timeout": 5,
            "require_auth": "scram-sha-256",
        }

    @property
    def mlflow_uri(self) -> str:
        return f"http://{self.host}:{self.mlflow_port}"
