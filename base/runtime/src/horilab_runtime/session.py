"""Zenoh 세션 (jenga 0003의 7): 정한 주소의 라우터에 손님으로 붙고, 자동 찾기는 끈다 (horibot 0046의 2)."""

import json
import socket

import zenoh

DEFAULT_ROUTER = "tcp/127.0.0.1:7447"
"""PC의 라우터 하나 (horibot 0046의 2). 여러 벌을 같이 돌릴 때는 이름 공간으로 가른다 (horibot 0050의 2)"""


def config(
    *,
    mode: str = "client",
    connect: str | None = None,
    listen: str | None = None,
    namespace: str | None = None,
) -> zenoh.Config:
    """세션 설정. 같은 랜의 다른 셀에 붙지 않게 자동 찾기를 끈다."""
    c = zenoh.Config()
    c.insert_json5("mode", json.dumps(mode))
    c.insert_json5("scouting/multicast/enabled", "false")
    if connect is not None:
        c.insert_json5("connect/endpoints", json.dumps([connect]))
    if listen is not None:
        c.insert_json5("listen/endpoints", json.dumps([listen]))
    if namespace:
        c.insert_json5("namespace", json.dumps(namespace))
    return c


def open_session(router: str = DEFAULT_ROUTER, *, namespace: str | None = None) -> zenoh.Session:
    """라우터에 손님으로 붙는다. 라우터가 없으면 실패한다."""
    return zenoh.open(config(connect=router, namespace=namespace))


def open_router(listen: str) -> zenoh.Session:
    """프로세스 안의 라우터: 시험에 쓴다. 실물과 시뮬레이션 묶음은 zenohd를 띄운다 (0003의 7)."""
    return zenoh.open(config(mode="router", listen=listen))


def free_endpoint() -> str:
    """이 PC의 빈 TCP 포트 주소 (시험에서 라우터를 띄울 곳)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"tcp/127.0.0.1:{port}"
