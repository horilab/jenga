"""시뮬레이션 서버와 컨트롤러 사이에 서서, 파일이 생기면 서보 하나가 과부하라고 잠깐 답한다 (갈래 007 리허설의 보호 정지). 나머지는 그대로
넘긴다 (JSON 한 줄씩, horibot_sim.server). 시뮬레이션 서버는 손님을 하나만 받아서, 밖에서 고장을 넣을 길이 없다.

    python sim_fault.py <들을 문> <시뮬레이션 서버의 문> <지켜볼 파일>
"""

from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

SERVO = "3"
OVERLOAD = 32
"""서보 상태의 과부하 비트"""
LASTS_S = 0.3


def main(listen: int, sim: int, file: Path) -> None:
    with socket.create_server(("127.0.0.1", listen)) as server:
        while True:
            controller, _ = server.accept()
            with controller, socket.create_connection(("127.0.0.1", sim)) as there:
                pass_on(controller, there, file)


def pass_on(controller: socket.socket, there: socket.socket, file: Path) -> None:
    for s in (controller, there):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    asks, answers = controller.makefile("rb"), there.makefile("rb")
    until = look = 0.0
    for ask in asks:
        there.sendall(ask)
        reply = answers.readline()
        now = time.monotonic()
        if now > look:
            look = now + 0.02
            if file.exists():
                until = now + LASTS_S
                file.unlink()
        if now < until:
            told = json.loads(reply)
            if servo := told.get("replies", {}).get(SERVO):
                servo["fault"] = OVERLOAD
                if "status" in servo["values"]:
                    servo["values"]["status"] = OVERLOAD
                reply = (json.dumps(told) + "\n").encode()
        controller.sendall(reply)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
