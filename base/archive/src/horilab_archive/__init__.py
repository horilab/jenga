"""판이 끝난 뒤 NAS로 올리기와 판 폴더 목록 (jenga docs/decisions/0003-run-side-structure.md의 1, 0008의 2의 1).

NAS 설정(settings), PostgreSQL 연결과 표 만들기(db), rclone(nas), 목록(catalog)이 여기 있고, 학습 파이프라인
(horilab_pipeline)이 가져다 쓴다. 대결 중 도는 모듈은 부르지 않는다 (경계 10).
"""
