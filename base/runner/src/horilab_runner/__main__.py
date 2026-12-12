"""정책 실행기 모듈: 띄우개가 `python -m horilab_runner --policy <명세 파일> ... [--shadow <정책 이름>=<명세 파일> ...]
[--seed N]`으로 띄운다."""

import argparse
import sys
from pathlib import Path

from horilab_policy import Policy, load_spec, make_policy
from horilab_runner.runner import Runner
from horilab_runtime import Module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horilab_runner", description="정책 실행기 (jenga 0003의 5). 띄우개가 띄운다"
    )
    parser.add_argument(
        "--policy", type=Path, action="append", required=True, help="정책 명세 파일 (여럿)"
    )
    parser.add_argument(
        "--shadow",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help="그림자 칸: 정책 이름 NAME의 물음에 결정만 내고 기록할 정책의 명세 파일 (여럿)",
    )
    parser.add_argument("--seed", type=int, default=0, help="판의 씨앗 (기본 0)")
    args = parser.parse_args(argv)
    policies = [make_policy(load_spec(path)) for path in args.policy]
    shadows: dict[str, list[Policy]] = {}
    for item in args.shadow:
        name, sep, path = item.partition("=")
        if not sep:
            parser.error(f"--shadow는 NAME=SPEC다: {item!r}")
        shadows.setdefault(name, []).append(make_policy(load_spec(Path(path))))
    with Module.from_env() as m, Runner(m, policies, seed=args.seed, shadows=shadows):
        names = ", ".join(f"{p.spec.name}@{p.spec.version}" for p in policies)
        shadowed = ", ".join(
            f"{s.spec.name}@{s.spec.version}({n})" for n, group in shadows.items() for s in group
        )
        m.ready(f"정책 {names}" + (f", 그림자 {shadowed}" if shadowed else ""))
        m.stopping.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
