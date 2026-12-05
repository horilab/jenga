-- 판 폴더 목록 (jenga docs/decisions/0008-learning-pipeline.md의 2의 1, 들이기).
-- 이름에 칸(스키마)을 붙이지 않는다: 시험은 search_path로 따로 된 칸에 만든다.

create table runs (
    id bigint generated always as identity primary key,
    -- NAS 공유 폴더 안의 레포 경로 (예: horibot/records/camera/2026-12-05_204726_d405-view-hori2)
    path text not null unique,
    repo text not null,
    -- 판 폴더의 갈래: 기록 폴더 아래 첫 폴더 이름 (camera, run, games ...)
    kind text not null,
    name text not null,
    -- 폴더 이름 앞의 날짜와 시각 (그 PC의 시간대로 읽는다)
    started_at timestamptz,
    files integer not null,
    bytes bigint not null,
    -- 폴더 맨 위의 meta.json, game.json (있으면 그 내용)
    meta jsonb not null default '{}',
    indexed_at timestamptz not null default now()
);

create table run_files (
    run_id bigint not null references runs (id) on delete cascade,
    -- 판 폴더 안의 '/' 경로
    path text not null,
    bytes bigint not null,
    modified timestamptz,
    primary key (run_id, path)
);
