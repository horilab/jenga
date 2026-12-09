"""인식 모듈: 띄우개가 `python -m jenga_perception [--model models/far-view] [--params params]`로 띄운다."""

import argparse
import sys
from pathlib import Path

import numpy as np

from horilab_runtime import Module
from horilab_vision.models import load_seg
from jenga_perception.module import Perception
from jenga_perception.seer import Seer
from jenga_tower import load_params

WARM = (720, 1280, 3)
"""모델을 데우는 빈 사진 크기 (D405 1280 × 720): 첫 물음이 데우기를 기다리지 않게"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m jenga_perception",
        description="인식 모듈 (jenga 0003의 4): 보라에 버스로 답한다. 띄우개가 띄운다",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/far-view"), help="분할 모델 폴더"
    )
    parser.add_argument(
        "--params", type=Path, default=Path("params"), help="값 파일 폴더 (기본: params)"
    )
    parser.add_argument("--camera", default="wrist", help="카메라 이름 (기본: wrist)")
    args = parser.parse_args(argv)
    params = load_params(args.params / "jenga.toml")
    spec, model = load_seg(args.model)
    model.predict(np.zeros(WARM, np.uint8), threshold=params.look.min_score)
    seer = Seer(
        params,
        predict=lambda image: model.predict(image, threshold=params.look.min_score),
        model=spec.version,
        top_class=model.classes.index("top"),
    )
    with Module.from_env() as m, Perception(m, seer, params.look, camera=args.camera):
        m.ready(f"인식 ({spec.version}, 카메라 {args.camera})")
        m.stopping.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
