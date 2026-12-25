"""단계 이름(할 일의 kind) → 돌릴 함수. 함수는 (설정, 상황)을 받아 결과 dict를 낸다 (jenga 0008의 2).

새 단계는 STEPS에 "모듈:함수"로 더하고, 그 뒤에 올 단계는 flow.NEXT에 더한다. 부를 때 import해서, 이 모듈은
학습 쪽 꾸러미를 미리 부르지 않는다. 다른 패키지(젠가 등)의 단계는 그 패키지 pyproject의
[project.entry-points."horilab_pipeline.steps"]에 "이름 = 모듈:함수"로 건다: 바탕은 젠가 코드를 import하지 않고,
깔린 꾸러미의 이름표만 읽는다.
끊겨도 이어 돌 수 있게 단계는 저장 지점을 NAS에 두고 job_id로 찾는다. 일꾼은 단계를 따로 된 프로세스로 돌린다.
바깥 일(사람이 CVAT에서 장을 끝내기 등)을 기다리는 단계는 Wait를 낸다: 일꾼이 그 일을 시도 수에 세지 않고 표에 돌려놓고,
표는 seconds초 동안 그 일을 내주지 않는다 (0008의 3의 기다리기).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STEP_GROUP = "horilab_pipeline.steps"
# 단계가 Wait를 내면 run_step이 결과 파일 옆에 남기는 파일 (일꾼이 읽는다)
WAIT_FILE = "wait.json"


class Wait(Exception):
    """바깥 일을 기다린다: seconds초 뒤에 다시 잡게 한다. reason은 상황 보기에 나온다. 잘못이 아니라 "아직"이라는 답이다."""

    def __init__(self, seconds: float, reason: str) -> None:
        super().__init__(reason)
        self.seconds = float(seconds)
        self.reason = reason


JOBS_ENV = "HORILAB_JOBS"
"""작업 폴더를 둘 곳을 바꾸는 환경 변수. 시험이 쓴다: 일꾼은 뜰 때 표에 없는 일의 작업 폴더를 지우므로, 시험의 일꾼이 이 PC의
진짜 자리를 쓰면 진짜 일꾼이 돌리는 일의 폴더를 지운다"""


def jobs_dir() -> Path:
    """일 번호마다의 작업 폴더를 두는 곳 (이 PC). 일이 끝나면 일꾼이 지운다."""
    if given := os.environ.get(JOBS_ENV):
        return Path(given)
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "horilab" / "jobs"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "horilab" / "jobs"
    return Path.home() / ".cache" / "horilab" / "jobs"


@dataclass(frozen=True)
class StepContext:
    job_id: int
    attempt: int
    worker: str

    def work_folder(self) -> Path:
        """이 일의 작업 폴더. 같은 PC가 이 일을 다시 잡으면 그대로 있어(그래픽카드를 비켜 준 뒤, PC를 다시 켠 뒤)
        학습이 마지막 저장 지점부터 잇는다 (0008의 3). 일이 끝나거나 아주 실패하면 일꾼이 지운다."""
        folder = jobs_dir() / str(self.job_id)
        folder.mkdir(parents=True, exist_ok=True)
        return folder


type Step = Callable[[dict[str, Any], StepContext], dict[str, Any]]

STEPS: dict[str, str] = {
    "sleep": "horilab_pipeline.steps:sleep_step",
    # 분할 모델: 정답 목록 → 데이터셋 판 → 학습 (0006의 6, 0008의 2)
    "dataset": "horilab_pipeline.learn_steps:dataset_step",
    "train-seg": "horilab_pipeline.learn_steps:train_step",
    # 갈래(R&D 브랜치)의 실험 하나: 커밋의 실험 폴더 + NAS 입력 → uv 스크립트 → 결과 폴더를 NAS에
    "experiment": "horilab_pipeline.experiment:experiment_step",
}


def registered(group: str) -> dict[str, str]:
    """깔린 꾸러미가 group에 건 이름 → "모듈:함수"."""
    return {entry.name: entry.value for entry in importlib.metadata.entry_points(group=group)}


def load(target: str) -> Any:
    """ "모듈:함수"를 불러온다."""
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


def resolve(kind: str) -> Step:
    target = STEPS.get(kind) or registered(STEP_GROUP).get(kind)
    if target is None:
        raise KeyError(f"모르는 단계: {kind}")
    return load(target)


def run_step(job_file: Path, result_file: Path) -> int:
    """일꾼이 띄운 프로세스: job.json의 단계를 돌려 결과를 result.json에 쓴다. 실패는 예외로 끝난다.
    단계가 Wait를 내면 결과 대신 옆의 wait.json에 기다릴 초와 까닭을 쓴다."""
    job = json.loads(job_file.read_text(encoding="utf-8"))
    context = StepContext(
        job_id=int(job["id"]), attempt=int(job["attempt"]), worker=str(job["worker"])
    )
    try:
        result = resolve(job["kind"])(job["args"], context)
    except Wait as wait:
        (result_file.parent / WAIT_FILE).write_text(
            json.dumps({"seconds": wait.seconds, "reason": wait.reason}, ensure_ascii=False),
            encoding="utf-8",
        )
        return 0
    result_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


def sleep_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    """시험 단계: seconds초 쉬고 끝난다. fail이면 일부러 실패하고, wait면 그 초만큼 기다리겠다고 답한다.
    touch면 작업 폴더에 파일 하나를 남긴다."""
    seconds = float(args.get("seconds", 1.0))
    if args.get("touch"):
        (ctx.work_folder() / "touched").write_text(str(ctx.attempt), encoding="utf-8")
    time.sleep(seconds)
    if args.get("fail"):
        raise RuntimeError("시험 단계가 일부러 실패했다")
    if args.get("wait"):
        raise Wait(float(args["wait"]), "시험 단계가 기다린다")
    return {"slept": seconds, "attempt": ctx.attempt}
