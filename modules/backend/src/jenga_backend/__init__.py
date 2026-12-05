"""젠가 화면의 백엔드 모듈 (docs/decisions/0005-game-screen.md): 띄우개가 `python -m jenga_backend`로 띄운다.

화면 파일과 상태 밀기, 누름 받기는 바탕(`horilab_gateway`)이 하고, 이 모듈은 젠가 몫(판 상태, 게임의 물음, 무너짐
알림)을 더한다 (0005의 7의 차례 2).
"""

from jenga_backend.module import TITLE, main

__all__ = ["TITLE", "main"]
