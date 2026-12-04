# jenga

horibot 팔이 사람과 번갈아 하는 젠가. GitHub 조직 horilab의 첫 응용 레포다. 로봇은 [horibot](https://github.com/horilab/horibot) 레포에 있고, 이 레포는 horibot이 내주는 모듈과 버스로만 로봇을 쓴다 ([horibot 0046](https://github.com/horilab/horibot/blob/main/docs/decisions/0046-software-foundation.md)).

지금 단계와 다음 할 일은 [진행 상황](docs/status.md)에 있다.

## 문서

| 문서 | 내용 |
|---|---|
| [status.md](docs/status.md) | 지금 단계, 다음 할 일, 남은 질문 |
| [goals.md](docs/goals.md) | 젠가 작업, 걸리는 것, 로봇에서 받는 것 |
| [decisions/](docs/decisions/) | 결정 기록 |

문서·코드·테스트·git 규칙은 horibot의 [conventions.md](https://github.com/horilab/horibot/blob/main/docs/conventions.md)를 따른다. 이 레포만의 것은 [CLAUDE.md](CLAUDE.md)에 있다.

## 폴더

자리는 horibot 0046의 6과 [0003](docs/decisions/0003-run-side-structure.md)의 1을 따른다. 폴더는 첫 코드를 넣을 때 만든다.

```
jenga/
├── platform/      여러 응용이 같이 쓸 바탕 (horilab_*). 젠가를 모르고, 팔레타이징을 시작할 때 떼어 낸다
├── modules/       젠가 실행 모듈 (jenga_*): 메시지, 탑 계산과 규칙, 게임, 솜씨, 인식, 정책, 백엔드, 시뮬레이션
├── web/           젠가 화면 (React, R3F)
├── design/        설계 쪽. 따로 된 uv 프로젝트 (horibot 설계 라이브러리 허용 목록만 쓴다)
├── experiments/   학습과 평가의 실행 설정
├── stacks/        모듈 묶음 (실물, 시뮬레이션, 빠른 시뮬레이션, 재생)
├── params/        블록, 탑, 자리, 과제의 값 (jenga.toml)
├── data/prints/   판 계획
├── schema/        생성한 JSON Schema (tools/schemas.py)
├── tools/         레포 도구 (정의 파일 뽑기)
├── docs/          status.md, decisions/, 주제 문서
├── tests/         구조 검사, 시뮬레이션에서 한 판 끝까지
└── records/, datasets/, models/, build/    git 제외 (비공개로 NAS에 둔다)
```

## 라이선스

[MIT](LICENSE)
