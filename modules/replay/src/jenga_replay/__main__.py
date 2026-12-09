"""재생 벤치의 명령 (걸음 0).

    uv run python -m jenga_replay <실험> [--records ../horibot/records] [--out build/replay] [--model models/far-view]

실험: near (1, 가까운 보기의 첫 걸음), placed (4, 놓은 블록 재기), views (2, 보기마다 블록으로 카메라 고치기),
depth (5, 깊이의 고르기. near의 결과를 쓴다), shapes (3, 블록의 꼴과 붙은 무리), scene (걸음 2, 12-08 판을 장면과 판단에 다시 넣기),
times (걸음 3, --run 판 폴더의 블록마다 시간과 그 몫). 로봇과 카메라에 아무것도 보내지 않는다. 결과는 --out 폴더의
<실험>.json(장마다)과 <실험>.md(숫자표)다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from jenga_replay.bench import run_depth, run_near, run_placed, run_shapes, run_views
from jenga_replay.records import Records
from jenga_replay.scene_replay import run_scene
from jenga_replay.times import run_times


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_replay",
        description="재생 벤치 (걸음 0): 지난 실물 판의 기록으로 실험을 돌린다",
    )
    parser.add_argument(
        "experiment", choices=["near", "placed", "views", "depth", "shapes", "scene", "times"]
    )
    parser.add_argument("--run", type=Path, help="times: 판 폴더 (records/games/…)")
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("..") / "horibot" / "records",
        help="horibot records 폴더 (기본: 옆 폴더의 horibot/records)",
    )
    parser.add_argument("--out", type=Path, default=Path("build") / "replay")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models") / "far-view",
        help="분할 모델 폴더. 'none'이면 분할 모델 길(S+E)을 뺀다",
    )
    parser.add_argument("--only", default="", help="이름에 이 조각이 든 버티기만")
    args = parser.parse_args(argv)
    rec = Records(args.records.resolve())
    model = None if str(args.model) == "none" else args.model
    if args.experiment == "times":
        if args.run is None:
            parser.error("times는 판 폴더(--run)가 있어야 한다")
        run_times(args.run, args.out)
        return 0
    if args.experiment == "near":
        run_near(rec, args.out, model, args.only)
    elif args.experiment == "placed":
        run_placed(rec, args.out)
    elif args.experiment == "views":
        if model is None:
            parser.error("views는 분할 모델이 있어야 한다 (--model)")
        run_views(rec, args.out, model)
    elif args.experiment == "scene":
        run_scene(rec, args.out)
    elif args.experiment == "depth":
        run_depth(rec, args.out)
    elif args.experiment == "shapes":
        if model is None:
            parser.error("shapes는 분할 모델이 있어야 한다 (--model)")
        run_shapes(rec, args.out, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
