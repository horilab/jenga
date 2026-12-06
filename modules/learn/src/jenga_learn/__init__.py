"""젠가의 학습 단계 (jenga docs/decisions/0006-block-recognition.md의 6): 탑 모양으로 사진에 정답을 그린다.

파이프라인(바탕)은 젠가 코드를 직접 부르지 않는다. 이 패키지의 단계는 pyproject의 entry points로 이름만 걸리고,
파이프라인은 그 이름으로 찾아 부른다. 대결 밖에서만 돈다.
"""
