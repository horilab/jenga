"""띄우개가 쓰는 실행 파일을 레포 안(`.tools/`, git에서 뺀다)에 깐다 (docs/decisions/0003-run-side-structure.md의 7).

    uv run tools/install.py zenohd     # 라우터 zenohd (crates.io에서 빌드한다, 몇 분 걸린다)

horibot 실행 파일(로봇 모듈, 시뮬레이션의 컨트롤러)은 horibot의 응용 길이 생기면 고정한 태그에서 까는 것을 더한다
(0003의 9의 단계 5). 그때도 빌드 결과는 이 레포 안에 쓴다: horibot 폴더에는 아무것도 쓰지 않는다.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
ZENOHD_VERSION = "1.10.2"
"""Python `eclipse-zenoh`와 같은 판 (horibot 0046의 7: 모든 조각을 같은 판으로 묶는다)"""


def install_zenohd() -> int:
    cmd = [
        "cargo",
        "install",
        "zenohd",
        "--version",
        ZENOHD_VERSION,
        "--locked",
        "--root",
        str(TOOLS / "zenohd"),
    ]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="띄우개가 쓰는 실행 파일을 .tools/에 깐다 (0003의 7)"
    )
    parser.add_argument("what", choices=["zenohd"], help="깔 것")
    args = parser.parse_args(argv)
    if args.what == "zenohd":
        return install_zenohd()
    return 2


if __name__ == "__main__":
    sys.exit(main())
