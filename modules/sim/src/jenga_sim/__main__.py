"""블록 조각을 파일로 쓴다 (horibot 시뮬레이션 서버에 넘길 것, 0003의 9의 단계 4).

uv run python -m jenga_sim --out build/jenga-blocks.xml              # 처음 탑을 다 쌓은 자리
uv run python -m jenga_sim --layout pick --out build/jenga-blocks.xml  # 처음 쌓기의 시작 (집는 자리에 다섯)
"""

import argparse
import sys
from pathlib import Path

from jenga_sim.blocks import block_mjcf
from jenga_sim.layout import pick_layout, tower_layout
from jenga_tower import load_params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_sim", description="블록 MJCF 조각을 쓴다 (jenga 0003의 9의 단계 4)"
    )
    parser.add_argument("--params", type=Path, default=Path("params/jenga.toml"), help="값 파일")
    parser.add_argument(
        "--layout", choices=["tower", "pick"], default="tower", help="처음 자리: 탑이나 집는 자리"
    )
    parser.add_argument("--no-grooves", action="store_true", help="홈 있는 모양 없이 바깥 상자만")
    parser.add_argument("--out", type=Path, help="쓸 파일. 없으면 표준 출력")
    args = parser.parse_args(argv)
    params = load_params(args.params)
    poses = tower_layout(params) if args.layout == "tower" else pick_layout(params)
    xml = block_mjcf(params, poses, grooves=not args.no_grooves)
    if args.out is None:
        sys.stdout.write(xml)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(xml, encoding="utf-8")
        print(f"{args.out}: 블록 {len(poses)}개", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
