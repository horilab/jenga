#!/bin/sh
# 데이터가 빈 처음 한 번만 돈다 (postgres 이미지의 /docker-entrypoint-initdb.d).
# MLflow와 horilab의 역할과 데이터베이스를 만든다. 비밀번호는 환경 변수로 받는다 (영문자와 숫자만).
set -eu
psql -v ON_ERROR_STOP=1 --username postgres --dbname postgres <<SQL
CREATE ROLE mlflow LOGIN PASSWORD '${MLFLOW_DB_PASSWORD}';
CREATE DATABASE mlflow OWNER mlflow;
CREATE ROLE horilab LOGIN PASSWORD '${HORILAB_DB_PASSWORD}';
CREATE DATABASE horilab OWNER horilab;
-- horilab_pipeline의 시험이 시험마다 칸(스키마)을 만들었다 지운다
CREATE DATABASE horilab_test OWNER horilab;
SQL
