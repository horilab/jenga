"""기록기: 버스 메시지를 키마다 채널로, 봉투의 시각과 차례를 실어 MCAP에 쓴다 (0003의 6)."""

import json
import struct
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from mcap.reader import make_reader

from horilab_msgs import Health
from horilab_record import ALIVE_TOPIC, Recorder
from horilab_runtime import ManualClock, Module, free_endpoint, keys, open_router, open_session


@pytest.fixture
def router() -> Iterator[str]:
    endpoint = free_endpoint()
    session = open_router(endpoint)
    try:
        yield endpoint
    finally:
        session.close()


def read(path: Path) -> list[tuple[str, str, int, int, bytes]]:
    """(채널, 인코딩, publish_time, sequence, 내용)."""
    with path.open("rb") as f:
        return [
            (
                channel.topic,
                channel.message_encoding,
                message.publish_time,
                message.sequence,
                message.data,
            )
            for _, channel, message in make_reader(f).iter_messages()
        ]


def test_bus_messages_and_alive_tokens_go_into_the_file(router: str, tmp_path: Path) -> None:
    path = tmp_path / "bus" / "bus.mcap"
    with open_session(router) as session, Recorder(session, path) as recorder:
        time.sleep(0.3)
        with Module("jenga", "game", router=router, clock=ManualClock(1234)) as game:
            game.ready("쌓는 중")
            session.put("cell/raw", "not json at all")
            time.sleep(0.3)
        time.sleep(0.3)
    assert recorder.count > 0
    rows = read(path)

    health = [r for r in rows if r[0] == keys.health("jenga", "game")]
    assert [json.loads(r[4])["body"]["state"] for r in health] == ["starting", "ok", "stopping"]
    assert [r[3] for r in health] == [0, 1, 2], "봉투의 차례가 sequence다"
    assert {r[2] for r in health} == {1234 * 1_000_000}, "봉투의 버스 시각이 publish_time이다"
    assert all(r[1] == "json" for r in health)
    assert json.loads(health[1][4])["body"] == Health(state="ok", detail="쌓는 중").model_dump(
        mode="json"
    )

    raw = [r for r in rows if r[0] == "cell/raw"]
    assert len(raw) == 1 and raw[0][1] == "binary" and raw[0][4] == b"not json at all"

    alive = [json.loads(r[4]) for r in rows if r[0] == ALIVE_TOPIC]
    assert alive == [
        {"key": "jenga/alive/game", "kind": "put"},
        {"key": "jenga/alive/game", "kind": "delete"},
    ]


def picture(t_ms: int, seq: int, jpeg: bytes) -> bytes:
    """horibot 카메라 모듈의 영상 장 꼴: [머리 길이][봉투 JSON][JPEG] (horibot 0053의 2)."""
    head = json.dumps(
        {"sender": "camera-module/cell", "seq": seq, "t": t_ms, "type": "picture", "body": {}}
    ).encode()
    return struct.pack(">I", len(head)) + head + jpeg


def test_video_goes_to_its_own_file_with_the_head_time(router: str, tmp_path: Path) -> None:
    bus_path, video_path = tmp_path / "bus" / "bus.mcap", tmp_path / "bus" / "video.mcap"
    with (
        open_session(router) as session,
        Recorder(session, bus_path, video_path=video_path) as recorder,
    ):
        time.sleep(0.3)
        session.put("camera/cell/video", picture(5000, 7, b"\xff\xd8jpeg"))
        session.put("camera/wrist/video", picture(5001, 3, b"\xff\xd8jpeg2"))
        session.put("camera/cell/health", json.dumps({"seq": 1, "t": 5002, "body": {}}))
        session.put("cell/raw", b"\x00\x00\x00\x10short")
        time.sleep(0.3)
    assert recorder.video_count == 2
    videos = read(video_path)
    assert [(r[0], r[1], r[2], r[3]) for r in videos] == [
        ("camera/cell/video", "binary", 5000 * 1_000_000, 7),
        ("camera/wrist/video", "binary", 5001 * 1_000_000, 3),
    ], "영상은 따로 된 파일에, 머리의 봉투 시각과 차례로"
    assert videos[0][4].endswith(b"\xff\xd8jpeg")
    rows = read(bus_path)
    assert {r[0] for r in rows} >= {"camera/cell/health", "cell/raw"}
    assert not any(r[0].endswith("/video") for r in rows)
    raw = next(r for r in rows if r[0] == "cell/raw")
    assert raw[1] == "binary" and raw[3] == 0, "머리 꼴이 아닌 바이너리는 받은 때와 0이다"
