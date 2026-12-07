"""CVAT에 붙기, 프로젝트와 일감 만들기, 끝낸 장 읽기 (jenga 0010의 6). cvat-sdk는 이 모듈과 convert.py만 부른다.

- 응용(과 데이터 종류)마다 프로젝트 하나에 부류를 적는다. 있던 프로젝트에 없는 부류가 오면 멈춘다: 부류를 바꾸는 것은
  사람이 정한다.
- 일감 하나에 사진 한 장마다 작은 일감(job) 하나를 둔다 (segment_size 1). 사용자는 원할 때 한 장만 고치고 끝낸다.
- 장 이름은 올린 파일 이름(확장자 뺌)이고, 장 번호와는 CVAT가 돌려준 장 목록으로 잇는다.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from cvat_sdk import Client, make_client, models
from cvat_sdk.core.proxies.jobs import Job
from cvat_sdk.core.proxies.tasks import ResourceType, Task

from horilab_annotate.convert import Polygon
from horilab_archive.settings import Settings

# CVAT가 화면에 보일 장을 다시 누르는 품질 (원본은 따로 둔다). 고칠 때 경계가 흐리지 않게 기본 70보다 높인다
IMAGE_QUALITY = 95
DONE = "completed"


@dataclass(frozen=True)
class Frame:
    number: int
    name: str
    width: int
    height: int


def value(field: Any) -> str:
    """cvat-sdk의 고른 값(ShapeType 등)이나 글자를 글자로."""
    return str(getattr(field, "value", field))


def build[T](kind: type[T], **fields: Any) -> T:
    """cvat-sdk의 모델을 만든다. 생성된 모델은 돌려주는 타입이 넓게 적혀 있어, 만든 그 타입으로 둔다."""
    return cast(T, kind(**fields))


@contextmanager
def connect(settings: Settings) -> Iterator[Client]:
    cvat = settings.cvat
    if not cvat.get("url"):
        raise RuntimeError("설정 파일에 CVAT_URL이 없다 (CVAT가 있는 PC에서만 돈다)")
    with make_client(cvat["url"], credentials=(cvat["user"], cvat["password"])) as client:
        yield client


def project_labels(
    client: Client, name: str, classes: Sequence[str], colors: Mapping[str, str]
) -> tuple[int, dict[str, int]]:
    """이름이 name인 프로젝트 (없으면 부류를 적어 만든다). (프로젝트 번호, 부류 이름 → 라벨 번호)."""
    found = [p for p in client.projects.list() if p.name == name]
    if found:
        project = found[0]
    else:
        project = client.projects.create(
            build(
                models.ProjectWriteRequest,
                name=name,
                labels=[
                    models.PatchedLabelRequest(
                        name=c, type=models.LabelType("any"), **_color(colors.get(c))
                    )
                    for c in classes
                ],
            )
        )
    labels = {label.name: label.id for label in project.get_labels()}
    missing = [c for c in classes if c not in labels]
    if missing:
        raise ValueError(
            f"CVAT 프로젝트 {name}에 없는 부류: {missing} (부류를 바꾸는 것은 사람이 정한다)"
        )
    return project.id, labels


def _color(color: str | None) -> dict[str, str]:
    return {"color": color} if color else {}


def remove_tasks(client: Client, project_id: int, name: str) -> int:
    """프로젝트에서 이름이 name인 일감을 지운다 (앞 시도가 남긴 것). 지운 수."""
    project = client.projects.retrieve(project_id)
    old = [task for task in project.get_tasks() if task.name == name]
    for task in old:
        task.remove()
    return len(old)


def create_task(client: Client, project_id: int, name: str, images: Sequence[Path]) -> Task:
    """사진 한 장마다 작은 일감 하나인 일감을 만들고 사진을 올린다 (준 차례대로)."""
    return client.tasks.create_from_data(
        spec=build(
            models.TaskWriteRequest, name=name, project_id=project_id, segment_size=1, overlap=0
        ),
        resources=list(images),
        resource_type=ResourceType.LOCAL,
        data_params={"image_quality": IMAGE_QUALITY, "sorting_method": "predefined"},
    )


def frames(task: Task) -> list[Frame]:
    """일감의 장 (장 번호 차례). 이름은 올린 파일 이름에서 확장자를 뺀 것."""
    return [
        Frame(number, Path(f.name).stem, int(f.width), int(f.height))
        for number, f in enumerate(task.get_meta().frames)
    ]


def put_polygons(
    task: Task, polygons: Mapping[int, Sequence[Polygon]], labels: Sequence[int]
) -> None:
    """장 번호마다 미리 그린 다각형을 일감의 정답으로 넣는다. labels는 부류 번호 → 라벨 번호."""
    shapes = [
        models.LabeledShapeRequest(
            type=models.ShapeType("polygon"),
            frame=number,
            label_id=labels[polygon.cls],
            points=polygon.points,
            occluded=False,
            z_order=0,
            source="auto",
        )
        for number, found in polygons.items()
        for polygon in found
    ]
    task.set_annotations(build(models.LabeledDataRequest, shapes=shapes))


def finished(task: Task) -> tuple[list[tuple[Job, int]], int]:
    """(끝낸 작은 일감과 그 장 번호, 작은 일감 수)."""
    jobs = task.get_jobs()
    done = [(job, int(job.start_frame)) for job in jobs if value(job.state) == DONE]
    return done, len(jobs)


def job_shapes(job: Job) -> list[Any]:
    return list(job.get_annotations().shapes)


def finish_job(job: Job) -> None:
    """사람 대신 작은 일감을 끝낸다 (화면의 Finish the job과 같다). 왕복 확인과 시험에서만 쓴다."""
    job.update(
        build(
            models.PatchedJobWriteRequest,
            state=models.OperationStatus(DONE),
            stage=models.JobStage("acceptance"),
        )
    )
