"""데이터셋 판 (jenga 0008의 2의 3): 정답 목록에서 장을 골라 굳힌 목록.

원본 장은 판 폴더에 한 번 쓰고 고치지 않으므로, 판을 매길 것은 "무엇을 골랐나"와 정답뿐이다 (0008의 데이터의 판).
정답 목록(index.json)은 정답 그리기 단계가 장마다 남긴다: 이름, 무리(통째로 빼 둘 단위, 젠가는 탑 상태), 정답이 맞은
정도(fit), 장과 정답 파일의 지문. 장 파일은 images/<이름>.png, 정답은 labels/<이름>.txt(YOLO 분할 꼴)다.
판 하나가 정답 묶음 여럿(탑 정답과 책상 정답)에서 장을 고를 수 있다: 첫 묶음 밖의 장은 제 묶음 자리(labels)를 적는다.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Entry:
    name: str
    group: str
    fit: float
    image_sha256: str
    label_sha256: str
    labels: str = ""  # 이 장의 정답 묶음 자리. 비면 판의 labels


@dataclass(frozen=True)
class DatasetVersion:
    labels: str  # 정답 묶음의 자리 (NAS 경로). 여럿이면 첫 묶음
    classes: list[str]
    train: list[Entry]
    val: list[Entry]
    min_fit: float
    hold_out: list[str]  # 평가에만 쓰는 무리 (판마다 같게 둔다, 0006의 8)

    @property
    def fingerprint(self) -> str:
        """고른 장과 정답, 나눔이 같으면 같다."""
        body = {
            "classes": self.classes,
            "train": sorted((e.name, e.image_sha256, e.label_sha256) for e in self.train),
            "val": sorted((e.name, e.image_sha256, e.label_sha256) for e in self.val),
        }
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return asdict(self) | {"fingerprint": self.fingerprint}

    def sources(self) -> dict[str, list[str]]:
        """정답 묶음 자리마다 그 묶음에서 고른 장 이름."""
        out: dict[str, list[str]] = {}
        for e in self.train + self.val:
            out.setdefault(e.labels or self.labels, []).append(e.name)
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> DatasetVersion:
        return cls(
            labels=data["labels"],
            classes=list(data["classes"]),
            train=[Entry(**e) for e in data["train"]],
            val=[Entry(**e) for e in data["val"]],
            min_fit=float(data["min_fit"]),
            hold_out=list(data["hold_out"]),
        )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    labels: str,
    index: Iterable[dict[str, Any]],
    classes: Sequence[str],
    *,
    min_fit: float,
    hold_out: Sequence[str],
) -> DatasetVersion:
    """정답 목록에서 맞은 정도가 min_fit 이상인 장을 골라, hold_out 무리는 평가로 나눈다."""
    entries = [
        Entry(
            name=str(item["name"]),
            group=str(item["group"]),
            fit=float(item["fit"]),
            image_sha256=str(item["image_sha256"]),
            label_sha256=str(item["label_sha256"]),
            labels="" if item.get("labels", labels) == labels else str(item["labels"]),
        )
        for item in index
    ]
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("정답 묶음들에 같은 이름의 장이 있다")
    keep = sorted((e for e in entries if e.fit >= min_fit), key=lambda e: e.name)
    out = set(hold_out)
    return DatasetVersion(
        labels=labels,
        classes=list(classes),
        train=[e for e in keep if e.group not in out],
        val=[e for e in keep if e.group in out],
        min_fit=min_fit,
        hold_out=sorted(out),
    )


def write_yolo(version: DatasetVersion, source: Path, out: Path) -> Path:
    """source(images/, labels/)의 장으로 YOLO 분할 꼴 폴더를 만든다: train·valid의 images·labels와 data.yaml.
    RF-DETR과 YOLO가 같은 폴더를 읽는다. 지문이 다른 파일이 섞이면 멈춘다."""
    for part, entries in (("train", version.train), ("valid", version.val)):
        for kind in ("images", "labels"):
            (out / part / kind).mkdir(parents=True, exist_ok=True)
        for e in entries:
            image, label = source / "images" / f"{e.name}.png", source / "labels" / f"{e.name}.txt"
            if sha256_file(image) != e.image_sha256 or sha256_file(label) != e.label_sha256:
                raise ValueError(f"데이터셋 판과 다른 파일: {e.name}")
            shutil.copy2(image, out / part / "images" / image.name)
            shutil.copy2(label, out / part / "labels" / label.name)
    names = ", ".join(version.classes)
    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train/images\nval: valid/images\n"
        f"nc: {len(version.classes)}\nnames: [{names}]\n",
        encoding="utf-8",
    )
    return out
