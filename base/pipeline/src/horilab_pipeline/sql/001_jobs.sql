-- 할 일 표와 일꾼 표 (jenga docs/decisions/0008-learning-pipeline.md의 3).
-- 이름에 칸(스키마)을 붙이지 않는다: 시험은 search_path로 따로 된 칸에 만든다.

create table jobs (
    id bigint generated always as identity primary key,
    -- 단계 이름 (horilab_pipeline.steps.STEPS)
    kind text not null,
    -- 설정과 입력 데이터셋 판
    args jsonb not null default '{}',
    -- 드는 것: gpu_mem_gb, ram_gb, cpus
    needs jsonb not null default '{}',
    priority integer not null default 0,
    -- 집 밖 PC처럼 승인을 받아야 하는 일꾼용: {"from": ISO 시각, "until": ISO 시각, "worker": 이름(없으면 아무나)}
    approval jsonb,
    state text not null default 'queued'
        check (state in ('queued', 'running', 'done', 'failed', 'cancelled')),
    attempts integer not null default 0,
    max_attempts integer not null default 3,
    worker text,
    -- 넣은 쪽의 코드 커밋과 실제로 돌린 일꾼의 커밋
    code_commit text,
    ran_commit text,
    lease_until timestamptz,
    heartbeat_at timestamptz,
    not_before timestamptz,
    created_at timestamptz not null default now(),
    started_at timestamptz,
    finished_at timestamptz,
    result jsonb,
    error text,
    mlflow_run_id text
);

create index jobs_queued on jobs (priority desc, id) where state = 'queued';
create index jobs_running on jobs (lease_until) where state = 'running';

create table workers (
    name text primary key,
    -- gpu_mem_gb, ram_gb, cpus, os
    specs jsonb not null,
    -- needs_approval: 승인이 붙은 일만, 그 시간 안에서만 가져간다
    rules jsonb not null default '{}',
    version text,
    started_at timestamptz not null default now(),
    last_seen timestamptz not null default now()
);
