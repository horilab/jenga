"""단계 이름(할 일의 kind) → 돌릴 함수. 함수는 (설정, 상황)을 받아 결과 dict를 낸다 (jenga 0008의 2).

새 단계는 STEPS에 "모듈:함수"로 더하고, 그 뒤에 올 단계는 flow.NEXT에 더한다. 부를 때 import해서, 이 모듈은
학습 쪽 꾸러미를 미리 부르지 않는다.
끊겨도 이어 돌 수 있게 단계는 저장 지점을 job_id로 찾는다. 일꾼은 단계를 따로 된 프로세스로 돌린다.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StepContext:
    job_id: int
    attempt: int
    worker: str


type Step = Callable[[dict[str, Any], StepContext], dict[str, Any]]

STEPS: dict[str, str] = {
    "sleep": "horilab_pipeline.steps:sleep_step",
}


def resolve(kind: str) -> Step:
    target = STEPS.get(kind)
    if target is None:
        raise KeyError(f"모르는 단계: {kind}")
    module, _, name = target.partition(":")
    return getattr(importlib.import_module(module), name)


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
