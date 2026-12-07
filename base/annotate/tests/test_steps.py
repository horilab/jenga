"""정답 고치기 단계: 고칠 장 고르기, 받기 잇기, 실제 CVAT로 보내고 한 장씩 받기.

CVAT 시험은 이 PC의 CVAT(설정 파일의 CVAT_*)에 시험용 프로젝트를 만들고 끝나면 지운다. NAS 대신 PC의 임시
폴더를 쓴다. CVAT가 없는 PC나 CVAT가 꺼져 있으면 건너뛴다.
"""

import json
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import urllib3
from cvat_sdk import models
from cvat_sdk.api_client.exceptions import NotFoundException

from horilab_annotate import cvat, steps
from horilab_annotate.convert import Polygon, polygons_to_yolo
from horilab_archive.nas import RcloneError
from horilab_archive.settings import Settings, settings_file
from horilab_pipeline.jobs import Job
from horilab_pipeline.steps import StepContext, Wait

CLASSES = ["end", "side", "top"]


def test_the_worst_fitting_images_are_chosen_first() -> None:
    images = [{"name": "c", "fit": 0.9}, {"name": "a", "fit": 0.5}, {"name": "b", "fit": 0.5}]
    assert steps.choose(images, 2, None) == ["a", "b"]
    assert steps.choose(images, 2, ["c", "c"]) == ["c"]
    with pytest.raises(ValueError, match="없는 장"):
        steps.choose(images, 2, ["z"])


def test_sending_is_followed_by_receiving_on_a_pc_with_cvat() -> None:
    job = Job(id=7, kind="cvat-send", args={}, needs={}, approval=None, attempts=1, max_attempts=3)
    result = {"task": 3, "labels": "x/l", "out": "x/l-fix-7", "classes": CLASSES, "project": "p"}
    (follow,) = steps.after_send(None, job, result)  # type: ignore[arg-type]
    assert follow.kind == "cvat-receive"
    assert follow.args == result | {"send": 7}
    assert follow.needs == {"nas_files": 1, "cvat": 1}


class LocalNas:
    """NAS 대신 PC 폴더 (read_text, copy_down, copy_up만)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def read_text(self, rel: str) -> str:
        path = self.root / rel
        if not path.exists():
            raise RcloneError(f"없다: {rel}")
        return path.read_text(encoding="utf-8")

    def copy_down(self, rel: str, local: Path, files: list[str] | None = None) -> None:
        for name in files or []:
            (local / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / rel / name, local / name)

    def copy_up(self, local: Path, rel: str) -> None:
        shutil.copytree(local, self.root / rel, dirs_exist_ok=True)


def make_bundle(root: Path) -> None:
    """작은 정답 묶음: 120x80 사진 셋, 장마다 면 둘."""
    for part in ("images", "labels"):
        (root / part).mkdir(parents=True)
    entries = []
    for number, fit in enumerate([0.9, 0.4, 0.6]):
        name = f"s{number:02d}"
        image = np.full((80, 120, 3), 60, np.uint8)
        cv2.rectangle(image, (10 + number, 10), (50, 40), (200, 200, 200), -1)
        cv2.imwrite(str(root / "images" / f"{name}.png"), image)
        text = polygons_to_yolo(
            [
                Polygon(0, [10.0 + number, 10.0, 50.0, 10.0, 50.0, 40.0, 10.0 + number, 40.0]),
                Polygon(2, [60.0, 20.0, 100.0, 20.0, 100.0, 60.0]),
            ],
            120,
            80,
        )
        (root / "labels" / f"{name}.txt").write_text(text, encoding="utf-8")
        entries.append({"name": name, "group": "s00", "fit": fit})
    (root / "index.json").write_text(
        json.dumps({"classes": CLASSES, "images": entries}), encoding="utf-8"
    )


@pytest.fixture
def cvat_settings() -> Settings:
    path = settings_file()
    if not path.exists():
        pytest.skip("파이프라인 설정 파일이 없다")
    settings = Settings.load(path)
    if not settings.cvat.get("url"):
        pytest.skip("이 PC에는 CVAT가 없다")
    try:
        urllib3.request("GET", settings.cvat["url"] + "/api/server/about", timeout=3, retries=False)
    except urllib3.exceptions.HTTPError:
        pytest.skip("CVAT가 꺼져 있다")
    return settings


@pytest.fixture
def project(cvat_settings: Settings) -> Iterator[str]:
    name = f"horilab-test-{uuid.uuid4().hex[:8]}"
    yield name
    with cvat.connect(cvat_settings) as client:
        for found in client.projects.list():
            if found.name == name:
                found.remove()


def test_photos_go_to_cvat_one_job_each_and_come_back_one_by_one(
    cvat_settings: Settings, project: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nas = LocalNas(tmp_path)
    make_bundle(tmp_path / "bundle")
    monkeypatch.setattr(steps, "_setup", lambda: (cvat_settings, nas))
    sent = steps.send_step(
        {"labels": "bundle", "project": project, "count": 2},
        StepContext(job_id=41, attempt=1, worker="test"),
    )
    assert (sent["images"], sent["out"]) == (["s01", "s02"], "bundle-fix-41")
    args = {key: sent[key] for key in ("task", "labels", "out", "classes", "project")}
    ctx = StepContext(job_id=42, attempt=1, worker="test")

    with cvat.connect(cvat_settings) as client:
        task = client.tasks.retrieve(sent["task"])
        jobs = sorted(task.get_jobs(), key=lambda job: job.start_frame)
        assert [job.stop_frame - job.start_frame for job in jobs] == [0, 0]
        # 고치지 않고 첫 장만 끝낸다: 받기는 그 장만 받고 기다린다
        cvat.finish_job(jobs[0])
        with pytest.raises(Wait, match="1장이 남았다"):
            steps.receive_step(args, ctx)
        got = json.loads(nas.read_text("bundle-fix-41/index.json"))
        assert [e["name"] for e in got["images"]] == ["s01"]
        assert got["images"][0]["diff"]["same"] and got["images"][0]["diff"]["px"] == 0.0
        assert (tmp_path / "bundle-fix-41/labels/s01.txt").read_text(encoding="utf-8") == (
            tmp_path / "bundle/labels/s01.txt"
        ).read_text(encoding="utf-8")
        # 둘째 장은 끝면을 3화소 옮겨 고친 뒤 끝낸다
        shapes = jobs[1].get_annotations().shapes
        end = next(s for s in shapes if s.label_id == min(s.label_id for s in shapes))
        moved = [v + 3 if i % 2 == 0 else v for i, v in enumerate(end.points)]
        jobs[1].update_annotations(
            cvat.build(
                models.PatchedLabeledDataRequest,
                shapes=[
                    models.LabeledShapeRequest(
                        id=end.id,
                        type=end.type,
                        frame=end.frame,
                        label_id=end.label_id,
                        points=moved,
                    )
                ],
            )
        )
        cvat.finish_job(jobs[1])
        done = steps.receive_step(args, ctx)
        assert (done["images"], done["changed"]) == (2, 1)
        assert done["px_max"] > 0.5
        with pytest.raises(NotFoundException):
            client.tasks.retrieve(sent["task"])
    second = json.loads(nas.read_text("bundle-fix-41/index.json"))["images"][1]
    assert (second["name"], second["fit"], second["auto_fit"]) == ("s02", 1.0, 0.6)
    assert not second["diff"]["same"]
