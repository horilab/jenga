"""물음과 답의 실행기 (jenga 0003의 3, 7): 단계 생성기(솜씨와 흐름)를 모듈의 스레드 하나에서 돌린다.

- 물음마다 앞뒤로 기록한다: 보내기 전(ask), 답을 받은 뒤(reply), 답 대신 예외(멈춤 등)가 오면(error). 기록은 수 기록
  파일과 버스로 간다 (0003의 6). 물음을 보내기 전에 그 물음(나가는 직선 포함)이 남아서, 모듈이 죽어도 어디서 섰는지 안다.
- 끄기 신호가 서면 다음 물음 앞에서 `Interrupted`를 흐름에 던진다. 흐름은 멈춤(`Stopped`)만 잡으므로 밖으로 나온다.
- 기록에 남길 것(`Note`, 시도 기록 같은 것)은 바깥에 묻지 않고 물음처럼 앞뒤로 남긴다. 이미 한 일의 기록이라 끄기
  신호가 서도 남긴다.
"""

import threading
from collections.abc import Callable

from pydantic import BaseModel, JsonValue

from horilab_msgs import Ask, Note, Noted, StepPhase, StepRecord, Steps, run
from horilab_runtime.clock import Clock


class Interrupted(Exception):
    """끄기 신호로 흐름을 멈췄다."""


def _dump(value: object) -> JsonValue:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return None if value is None else repr(value)


def _error(error: Exception) -> JsonValue:
    """예외의 기록: 글과, 멈춤이면 까닭과 끝나지 못한 물음."""
    body: dict[str, JsonValue] = {"message": str(error)}
    cause = getattr(error, "cause", None)
    if isinstance(cause, str):
        body["cause"] = cause
    during = getattr(error, "during", None)
    if isinstance(during, BaseModel):
        body["during"] = type(during).__name__
    return body


class Executor:
    """물음 하나에 답하는 함수(`answer`)로 단계를 돌린다. 로봇·인식 어댑터나 가짜 셋을 꽂는다."""

    def __init__(
        self,
        answer: Callable[[Ask], object],
        *,
        record: Callable[[StepRecord], None],
        clock: Clock,
        stopping: threading.Event | None = None,
    ) -> None:
        self.answer = answer
        self.record = record
        self.clock = clock
        self.stopping = stopping
        self.asks = 0
        """지금까지 보낸 물음 수"""

    def _record(self, phase: StepPhase, kind: str, body: JsonValue) -> None:
        self.record(
            StepRecord(n=self.asks, phase=phase, type=kind, body=body, t=self.clock.now_ms())
        )

    def _answer(self, q: Ask) -> object:
        self.asks += 1
        if isinstance(q, Note):
            noted = Noted()
            self._record("ask", type(q).__name__, _dump(q))
            self._record("reply", type(noted).__name__, _dump(noted))
            return noted
        if self.stopping is not None and self.stopping.is_set():
            self._record("error", Interrupted.__name__, {"ask": type(q).__name__})
            raise Interrupted(f"끄기 신호: {type(q).__name__}을 보내지 않았다")
        self._record("ask", type(q).__name__, _dump(q))
        try:
            reply = self.answer(q)
        except Exception as error:
            self._record("error", type(error).__name__, _error(error))
            raise
        self._record("reply", type(reply).__name__, _dump(reply))
        return reply

    def run[R](self, steps: Steps[R]) -> R:
        """단계를 끝까지 돌린다. 끄기 신호를 받았으면 `Interrupted`다."""
        return run(steps, self._answer)
