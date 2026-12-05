# MLflow 서버: 공식 기본 이미지에 PostgreSQL 부품만 더한다.
# 다 든 -full 이미지는 클라우드와 AI 게이트웨이까지 들어 있어 쓰지 않는다 (2026-12-06).
FROM ghcr.io/mlflow/mlflow:v3.18.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.13
