"""기록기 (jenga 0003의 6): 버스 메시지를 받은 그대로 판 폴더의 MCAP 파일에 쓴다.

- 키마다 채널이다. JSON 메시지는 그대로 쓴다 (꼴은 정의 파일에 있다). JSON이 아닌 메시지는 `binary` 채널이다.
- 받은 때(벽시계)를 log_time, 봉투의 버스 시각을 publish_time, 봉투의 차례를 sequence로 쓴다. 바이너리 메시지가
  [머리 길이 4바이트 (빅 엔디언)][머리: 봉투 JSON][바이트] 꼴이면(horibot 카메라의 장, 0053의 2) 머리의 봉투로 같은
  값을 쓴다. 봉투가 아니면 받은 때와 0이다. 봉투의 꼴은 horibot 버스와 같다 (horibot 0050의 3).
- 영상 키(`camera/<카메라>/video`)는 따로 된 파일에 쓴다 (`video_path`): 상태와 이벤트만 읽는 분석이 영상을 지나지
  않게 하려는 것이다. 따로 된 파일을 주지 않으면 한 파일에 쓴다.
- 살아 있음 토큰이 생기고 사라지는 것을 `@alive` 채널에 쓴다: 모듈이 언제 뜨고 졌는지 같은 시간줄에 남는다.
- 묻고 답은 구독에 오지 않는다: 묻고 답한 모듈이 기록 키로 다시 낸다 (horibot 0050의 11, 0003의 6).
"""

import json
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

import zenoh
from mcap.writer import Writer

ALIVE_TOPIC = "@alive"
VIDEO_KEY = "camera/*/video"
"""영상 흘림의 키 꼴 (horibot 0053의 2)"""
HEAD = struct.Struct(">I")
"""바이너리 메시지 앞의 머리 길이"""


def _stamp(value: Any, received_ns: int) -> tuple[int, int]:
    if not isinstance(value, dict):
        return received_ns, 0
    t, seq = value.get("t"), value.get("seq")
    publish = t * 1_000_000 if isinstance(t, int) and t >= 0 else received_ns
    sequence = seq if isinstance(seq, int) and 0 <= seq < 2**32 else 0
    return publish, sequence


def _binary_head(data: bytes) -> Any:
    """[머리 길이][머리 JSON][바이트] 꼴이면 머리, 아니면 None."""
    if len(data) < HEAD.size:
        return None
    (size,) = HEAD.unpack_from(data, 0)
    if size == 0 or HEAD.size + size > len(data):
        return None
    try:
        return json.loads(data[HEAD.size : HEAD.size + size])
    except (ValueError, UnicodeDecodeError):
        return None


def _envelope_time(data: bytes, received_ns: int) -> tuple[int, int, bool]:
    """(publish_time [ns], sequence, JSON인지)."""
    try:
        value = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        publish, sequence = _stamp(_binary_head(data), received_ns)
        return publish, sequence, False
    publish, sequence = _stamp(value, received_ns)
    return publish, sequence, True


@dataclass
class _Out:
    """MCAP 파일 하나."""

    path: Path
    file: IO[bytes] | None = None
    writer: Writer | None = None
    channels: dict[str, int] = field(default_factory=dict)
    count: int = 0

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("wb")
        self.writer = Writer(self.file)
        self.writer.start(profile="", library="horilab_record")

    def close(self) -> None:
        if self.writer is not None:
            self.writer.finish()
            self.writer = None
        if self.file is not None:
            self.file.close()
            self.file = None


class Recorder:
    """`with` 문 동안 key에 맞는 버스 메시지를 path에 쓴다 (영상 키는 video_path를 주면 거기에)."""

    def __init__(
        self,
        session: zenoh.Session,
        path: Path,
        *,
        key: str = "**",
        video_path: Path | None = None,
        video_key: str = VIDEO_KEY,
    ) -> None:
        self.session = session
        self.path = path
        self.key = key
        self._lock = threading.Lock()
        self._bus = _Out(path)
        self._video = None if video_path is None else _Out(video_path)
        self._video_key = zenoh.KeyExpr(video_key)
        self._subs: list[zenoh.Subscriber[None]] = []

    @property
    def count(self) -> int:
        """쓴 메시지 수 (두 파일을 합쳐)"""
        return self._bus.count + (0 if self._video is None else self._video.count)

    @property
    def video_count(self) -> int:
        """영상 파일에 쓴 메시지 수"""
        return 0 if self._video is None else self._video.count

    def __enter__(self) -> Self:
        self._bus.open()
        if self._video is not None:
            self._video.open()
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
            self._bus.close()
            if self._video is not None:
                self._video.close()

    def _write(
        self,
        out: _Out,
        topic: str,
        data: bytes,
        *,
        log: int,
        publish: int,
        seq: int,
        encoding: str,
    ) -> None:
        with self._lock:
            if out.writer is None:
                return
            channel = out.channels.get(topic)
            if channel is None:
                channel = out.writer.register_channel(
                    topic=topic, message_encoding=encoding, schema_id=0
                )
                out.channels[topic] = channel
            out.writer.add_message(
                channel_id=channel, log_time=log, publish_time=publish, data=data, sequence=seq
            )
            out.count += 1

    def _on_sample(self, sample: zenoh.Sample) -> None:
        if sample.kind != zenoh.SampleKind.PUT:
            return
        received = time.time_ns()
        data = sample.payload.to_bytes()
        publish, seq, is_json = _envelope_time(data, received)
        video = self._video is not None and self._video_key.intersects(sample.key_expr)
        self._write(
            self._video if video and self._video is not None else self._bus,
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
        self._write(
            self._bus, ALIVE_TOPIC, data, log=received, publish=received, seq=0, encoding="json"
        )
