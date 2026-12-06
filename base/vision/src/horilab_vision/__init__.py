"""모델 포트 (jenga docs/decisions/0006-block-recognition.md의 10): 분할 모델을 가르치고, 모델 파일을 읽어 조각을 낸다.

모델 꾸러미(rfdetr, ultralytics)를 부르는 곳은 models.py 하나다. 팔레타이징(크기 다른 상자)도 그대로 쓴다.
"""
