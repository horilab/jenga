-- 단계 잇기 (jenga docs/decisions/0008-learning-pipeline.md의 2와 3): 이 일을 넣게 한 앞 일, 다음 단계를 넣은 때.

alter table jobs add column parent bigint references jobs (id) on delete set null;
alter table jobs add column followed_at timestamptz;

create index jobs_to_follow on jobs (id) where state = 'done' and followed_at is null;
