"""모델 파일과 그 명세 (jenga 0008의 8): 대결 중에는 `models/`의 파일만 읽고, 읽기 전에 파일의 지문을 명세와 견준다.

모델 하나는 폴더 하나다: 가중치 파일과 명세(`spec.json`). 명세는 파이프라인이 모델을 받아 둘 때 같이 쓴다:
모델 이름, 가중치 파일 이름, 지문, 부류, 입력 크기, 거슬러 볼 곳(MLflow 실행, 데이터셋 판).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SPEC_FILE = "spec.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    name: str  # 모델 이름: rfdetr-seg-medium 같은 것 (horilab_vision.models.SegSpec)
    file: str  # 명세 옆의 가중치 파일 이름
    sha256: str
    classes: tuple[str, ...]
    resolution: int
    source: dict[str, str] = field(default_factory=dict)  # mlflow_run, dataset, fingerprint 같은 것

    @property
    def version(self) -> str:
        """판에 남길 모델 판: 이름@지문 앞 12자."""
        return f"{self.name}@{self.sha256[:12]}"

    @classmethod
    def read(cls, folder: Path) -> ModelSpec:
        data = json.loads((folder / SPEC_FILE).read_text(encoding="utf-8"))
        return cls(
            name=str(data["name"]),
            file=str(data["file"]),
            sha256=str(data["sha256"]),
            classes=tuple(str(c) for c in data["classes"]),
            resolution=int(data["resolution"]),
            source={str(k): str(v) for k, v in (data.get("source") or {}).items()},
        )

    def write(self, folder: Path) -> None:
        data = asdict(self) | {"classes": list(self.classes)}
        (folder / SPEC_FILE).write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def checked_weights(folder: Path) -> tuple[ModelSpec, Path]:
    """명세를 읽고 가중치 파일의 지문이 명세와 같은지 본다. 다르거나 없으면 ValueError다."""
    spec = ModelSpec.read(folder)
    weights = folder / spec.file
    if not weights.is_file():
        raise ValueError(f"가중치 파일이 없다: {weights}")
    found = sha256_file(weights)
    if found != spec.sha256:
        raise ValueError(
            f"가중치 파일의 지문이 명세와 다르다: {weights} ({found[:12]}, 명세 {spec.sha256[:12]})"
        )
    return spec, weights
