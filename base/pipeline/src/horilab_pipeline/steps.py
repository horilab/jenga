"""단계 이름(할 일의 kind) → 돌릴 함수. 함수는 (설정, 상황)을 받아 결과 dict를 낸다 (jenga 0008의 2).

새 단계는 STEPS에 "모듈:함수"로 더하고, 그 뒤에 올 단계는 flow.NEXT에 더한다. 부를 때 import해서, 이 모듈은
학습 쪽 꾸러미를 미리 부르지 않는다. 다른 패키지(젠가 등)의 단계는 그 패키지 pyproject의
[project.entry-points."horilab_pipeline.steps"]에 "이름 = 모듈:함수"로 건다: 바탕은 젠가 코드를 import하지 않고,
깔린 꾸러미의 이름표만 읽는다.
끊겨도 이어 돌 수 있게 단계는 저장 지점을 NAS에 두고 job_id로 찾는다. 일꾼은 단계를 따로 된 프로세스로 돌린다.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STEP_GROUP = "horilab_pipeline.steps"


@dataclass(frozen=True)
class StepContext:
    job_id: int
    attempt: int
    worker: str


type Step = Callable[[dict[str, Any], StepContext], dict[str, Any]]

STEPS: dict[str, str] = {
    "sleep": "horilab_pipeline.steps:sleep_step",
    # 분할 모델: 정답 목록 → 데이터셋 판 → 학습 → 견주기 (0006의 6, 0008의 2)
    "dataset": "horilab_pipeline.learn_steps:dataset_step",
    "train-seg": "horilab_pipeline.learn_steps:train_step",
    "compare-seg": "horilab_pipeline.learn_steps:compare_step",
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
    """일꾼이 띄운 프로세스: job.json의 단계를 돌려 결과를 result.json에 쓴다. 실패는 예외로 끝난다."""
    job = json.loads(job_file.read_text(encoding="utf-8"))
    context = StepContext(
        job_id=int(job["id"]), attempt=int(job["attempt"]), worker=str(job["worker"])
    )
    result = resolve(job["kind"])(job["args"], context)
    result_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return 0


def sleep_step(args: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
    """시험 단계: seconds초 쉬고 끝난다. fail이면 일부러 실패한다."""
    seconds = float(args.get("seconds", 1.0))
    time.sleep(seconds)
    if args.get("fail"):
        raise RuntimeError("시험 단계가 일부러 실패했다")
    return {"slept": seconds, "attempt": ctx.attempt}
