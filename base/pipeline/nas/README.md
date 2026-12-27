# NAS 학습 파이프라인 서비스

[0008](../../../docs/decisions/0008-learning-pipeline.md)의 PostgreSQL과 MLflow 서버를 NAS의 Docker(Container Manager)로 띄우는 파일이다. 판, 포트, 비밀번호를 두는 곳은 [compose.yaml](compose.yaml)의 머리 글에 있다.

- NAS 자리: `/volume1/docker/horilab-pipeline/`(이 폴더의 파일과 `.env`). PostgreSQL 데이터는 Docker 볼륨 `horilab-pipeline_pgdata`에, MLflow가 받은 파일은 그 폴더의 `mlartifacts/`에 있다.
- 데이터베이스: `horilab`(할 일 표, 데이터 목록. 표는 `python -m horilab_pipeline migrate`가 만든다), `mlflow`(MLflow만 쓴다), `horilab_test`(`horilab_pipeline`의 시험이 시험마다 칸을 만들었다 지운다). 역할 `horilab`과 `mlflow`와 함께, 데이터가 빈 처음 한 번 `initdb/10-roles.sh`가 만든다.
- PC 쪽: NAS 주소, 포트, 비밀번호는 PC마다 레포 밖 파일에 둔다. 꼴은 [.env.example](.env.example)이다.
- 고치기: 이 폴더의 파일을 NAS 자리에 덮어쓰고, NAS의 그 폴더에서 `sudo docker compose up -d --build`. 이미지 판을 올릴 때는 판과 올린 때를 먼저 확인하고 허락받는다.
- 백업: 아직 없다 (2026-12-27). PostgreSQL은 날마다 덤프 파일로 떨구고, 그 파일과 `mlartifacts/`를 NAS의 둘째 사본(USB 외장하드의 Hyper Backup)에 넣기로 했다 ([horibot 0056](https://github.com/horilab/horibot/blob/main/docs/decisions/0056-nas-backup.md)). 할 일 표와 MLflow의 실행 기록은 PostgreSQL에만 있다. 덤프 예약은 만들 것이다 ([horibot status](https://github.com/horilab/horibot/blob/main/docs/status.md)).
- 웹 화면: 집 안에서 `http://<NAS 주소>:5555`.
- 시놀로지 기본 PostgreSQL(5432, NAS 안에서만 열림, 사진 앱과 색인이 쓴다)은 쓰지도 끄지도 않는다 (사용자, 2026-12-06).
