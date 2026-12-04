"""정책 실행기 (jenga docs/decisions/0003-run-side-structure.md의 5): 정책 판을 불러 버스로 결정을 내고, 결정마다
받은 것, 난수 상태, 정책 판을 남긴다. 대결 중 돈다 (NAS를 부르지 않는다).

띄우개가 `python -m horilab_runner --policy <명세 파일> ...`로 띄운다. 게임은 `ask`로 묻고, 판 정보에 남길 정책 판과
씨앗은 `served`로 묻는다.
"""

from horilab_runner.runner import PolicyError, Runner, Served, ask, served

__all__ = ["PolicyError", "Runner", "Served", "ask", "served"]
