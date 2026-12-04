"""정책 실행기 모듈: 띄우개가 `python -m horilab_runner --policy <명세 파일> ... [--seed N]`으로 띄운다."""

import argparse
import sys
from pathlib import Path

from horilab_policy import load_spec, make_policy
from horilab_runner.runner import Runner
from horilab_runtime import Module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m horilab_runner", description="정책 실행기 (jenga 0003의 5). 띄우개가 띄운다"
    )
    parser.add_argument(
        "--policy", type=Path, action="append", required=True, help="정책 명세 파일 (여럿)"
    )
    parser.add_argument("--seed", type=int, default=0, help="판의 씨앗 (기본 0)")
    args = parser.parse_args(argv)
    policies = [make_policy(load_spec(path)) for path in args.policy]
    with Module.from_env() as m, Runner(m, policies, seed=args.seed):
        names = ", ".join(f"{p.spec.name}@{p.spec.version}" for p in policies)
        m.ready(f"정책 {names}")
        m.stopping.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
