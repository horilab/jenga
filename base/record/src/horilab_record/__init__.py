"""기록기 (jenga docs/decisions/0003-run-side-structure.md의 6): 대결 중 버스 메시지를 판 폴더의 `bus/bus.mcap`에 쓴다.

띄우개가 `python -m horilab_record`로 띄운다. 기록기가 없으면 게임은 수를 두지 않는다. NAS 올리기와 색인은
`horilab_archive`가 판이 끝난 뒤에 한다 (경계 10).
"""

from horilab_record.recorder import ALIVE_TOPIC, Recorder

__all__ = ["ALIVE_TOPIC", "Recorder"]
