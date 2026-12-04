"""기록기 (jenga 0003의 6): 버스 메시지를 받은 그대로 판 폴더의 MCAP 파일 하나에 쓴다.

- 키마다 채널이다. JSON 메시지는 그대로 쓴다 (꼴은 정의 파일에 있다). JSON이 아닌 메시지(영상)는 `binary` 채널이다.
- 받은 때(벽시계)를 log_time, 봉투의 버스 시각을 publish_time, 봉투의 차례를 sequence로 쓴다. 봉투가 아니면 받은 때와
  0이다. 봉투의 꼴은 horibot 버스와 같다 (horibot 0050의 3).
- 살아 있음 토큰이 생기고 사라지는 것을 `@alive` 채널에 쓴다: 모듈이 언제 뜨고 졌는지 같은 시간줄에 남는다.
- 묻고 답은 구독에 오지 않는다: 묻고 답한 모듈이 기록 키로 다시 낸다 (horibot 0050의 11, 0003의 6).
"""

import json
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import IO, Self

import zenoh
from mcap.writer import Writer

ALIVE_TOPIC = "@alive"


def _envelope_time(data: bytes, received_ns: int) -> tuple[int, int, bool]:
    """(publish_time [ns], sequence, JSON인지)."""
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return received_ns, 0, False
    if not isinstance(value, dict):
        return received_ns, 0, True
    t, seq = value.get("t"), value.get("seq")
    publish = t * 1_000_000 if isinstance(t, int) and t >= 0 else received_ns
    sequence = seq if isinstance(seq, int) and 0 <= seq < 2**32 else 0
    return publish, sequence, True


class Recorder:
    """`with` 문 동안 key에 맞는 버스 메시지를 path에 쓴다."""

    def __init__(self, session: zenoh.Session, path: Path, *, key: str = "**") -> None:
        self.session = session
        self.path = path
        self.key = key
        self.count = 0
        """쓴 메시지 수"""
        self._lock = threading.Lock()
        self._file: IO[bytes] | None = None
        self._writer: Writer | None = None
        self._channels: dict[str, int] = {}
        self._subs: list[zenoh.Subscriber[None]] = []

    def __enter__(self) -> Self:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("wb")
        self._writer = Writer(self._file)
        self._writer.start(profile="", library="horilab_record")
        self._subs = [
            self.session.declare_subscriber(self.key, self._on_sample),
            self.session.liveliness().declare_subscriber(self.key, self._on_alive, history=True),
        ]
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for sub in self._subs:
            sub.undeclare()
        self._subs = []
        with self._lock:
            if self._writer is not None:
                self._writer.finish()
                self._writer = None
            if self._file is not None:
                self._file.close()
                self._file = None

    def _write(
        self, topic: str, data: bytes, *, log: int, publish: int, seq: int, encoding: str
    ) -> None:
        with self._lock:
            if self._writer is None:
                return
            channel = self._channels.get(topic)
            if channel is None:
                channel = self._writer.register_channel(
                    topic=topic, message_encoding=encoding, schema_id=0
                )
                self._channels[topic] = channel
            self._writer.add_message(
                channel_id=channel, log_time=log, publish_time=publish, data=data, sequence=seq
            )
            self.count += 1

    def _on_sample(self, sample: zenoh.Sample) -> None:
        if sample.kind != zenoh.SampleKind.PUT:
            return
        received = time.time_ns()
        data = sample.payload.to_bytes()
        publish, seq, is_json = _envelope_time(data, received)
        self._write(
            str(sample.key_expr),
            data,
            log=received,
            publish=publish,
            seq=seq,
            encoding="json" if is_json else "binary",
        )

    def _on_alive(self, sample: zenoh.Sample) -> None:
        received = time.time_ns()
        kind = "put" if sample.kind == zenoh.SampleKind.PUT else "delete"
        data = json.dumps({"key": str(sample.key_expr), "kind": kind}).encode()
        self._write(ALIVE_TOPIC, data, log=received, publish=received, seq=0, encoding="json")
