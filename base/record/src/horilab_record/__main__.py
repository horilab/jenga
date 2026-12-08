"""기록기 모듈: 띄우개가 `python -m horilab_record`로 띄운다. 판 폴더의 bus/bus.mcap에 쓰고, 영상 키는
bus/video.mcap에 따로 쓴다 (0003의 6)."""

import sys

from horilab_record.recorder import Recorder
from horilab_runtime import Module

BUS_FILE = "bus/bus.mcap"
VIDEO_FILE = "bus/video.mcap"


def main() -> int:
    with Module.from_env() as m:
        if m.run_dir is None:
            m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
            return 2
        with Recorder(
            m.session, m.run_dir / BUS_FILE, video_path=m.run_dir / VIDEO_FILE
        ) as recorder:
            m.ready("기록 중")
            m.stopping.wait()
        m.stop_reason = f"메시지 {recorder.count}개를 썼다 (영상 {recorder.video_count}개)"
    return 0


if __name__ == "__main__":
    sys.exit(main())
