"""젠가 화면의 백엔드 모듈 (0005의 4): 띄우개가 `python -m jenga_backend`로 띄운다.

지금은 로봇 쪽이 백엔드 안의 흉내 로봇뿐이다 (`--robot demo`, 0005의 7의 차례 1): 화면의 틀(연결, 맨 위 띠, 정지,
잠금 풀기)을 버스의 다른 모듈 없이 본다. 누름은 버스에 내서(`<응용>/screen/press`) 기록기가 판 기록에 남긴다.

폰에서 열려면 집 랜에서 들어야 하고(`--host 0.0.0.0`), 화면 켜 두기에는 HTTPS가 든다 (`--tls-cert`, `--tls-key`:
집 안 이름 인증서). 개발 서버(`corepack pnpm dev`)에서 열 때는 그 출처를 `--origin`으로 더한다.
"""

import argparse
from pathlib import Path

from horilab_gateway import DemoRobot, Gateway, Press, Server
from horilab_runtime import Module, keys

TITLE = "젠가 화면"
"""사람 확인의 누른 곳에 붙는 화면 이름"""
PORT = 8700
"""백엔드가 듣는 포트 (기본)"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_backend",
        description="젠가 화면의 백엔드 모듈 (jenga 0005). 띄우개가 띄운다",
    )
    parser.add_argument(
        "--robot",
        choices=["demo"],
        default="demo",
        help="로봇 쪽: demo 백엔드 안의 흉내 로봇 (지금은 이것만 된다)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="들을 주소 (폰에서 열려면 0.0.0.0)")
    parser.add_argument("--port", type=int, default=PORT, help=f"들을 포트 (기본: {PORT})")
    parser.add_argument(
        "--web", type=Path, default=Path("web/dist"), help="만든 화면 파일 폴더 (기본: web/dist)"
    )
    parser.add_argument("--tls-cert", type=Path, help="HTTPS 인증서 (집 안 이름 인증서)")
    parser.add_argument("--tls-key", type=Path, help="HTTPS 인증서의 열쇠")
    parser.add_argument(
        "--origin",
        action="append",
        default=[],
        help="출처 검사에 더 받을 출처 (예: 개발 서버 http://localhost:5173)",
    )
    args = parser.parse_args(argv)
    if (args.tls_cert is None) != (args.tls_key is None):
        parser.error("--tls-cert와 --tls-key는 같이 준다")

    with Module.from_env() as m:
        robot = DemoRobot(now_ms=m.clock.now_ms)

        def on_press(press: Press) -> None:
            m.publish(keys.press(m.app), press)

        gateway = Gateway(
            title=TITLE,
            robot=robot,
            now_ms=m.clock.now_ms,
            on_press=on_press,
            web=args.web,
            origins=args.origin,
        )
        server = Server(
            gateway.app, args.host, args.port, certfile=args.tls_cert, keyfile=args.tls_key
        )
        try:
            server.start()
            m.ready(f"{server.url} (로봇 쪽: 흉내)")
            m.stopping.wait()
        finally:
            server.stop()
            robot.close()
    return 0
