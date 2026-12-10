# CLAUDE.md

jenga: GitHub 조직 horilab의 첫 응용 레포. horibot 팔이 사람과 번갈아 하는 젠가를 한다. 로봇은 옆 폴더의 horibot 레포(`../horibot`, github.com/horilab/horibot)에 있다. 이전 프로젝트(zzingobomi/horibot)는 늘 "이전 프로젝트"라고 부른다. 문서는 모두 한국어로 쓴다.

## 세션을 시작하면

1. [docs/intent.md](docs/intent.md)를 읽는다. 사용자의 의도와 연구 방향이다. 설계, 검토, 실물 판의 계획은 먼저 이 문서와 맞는지 본다.
2. [docs/status.md](docs/status.md)를 읽고 지금 단계와 다음 할 일을 확인한다.
3. horibot의 [CLAUDE.md](../horibot/CLAUDE.md)를 읽는다. 이 세션이 horibot까지 맡는다 (아래 "두 레포를 한 세션에서"). 이 레포도 그 "작업 방식"과 "문서 쓰는 법"을 따르고, 다른 것만 아래에 적는다. horibot 일을 하는 날은 horibot의 세션 시작 절차(status.md, 부품표, 작업 안내 메모, 용량 정리)도 한다.
4. 구조, 데이터 흐름, 경계, 바탕 라이브러리는 horibot의 [0046](../horibot/docs/decisions/0046-software-foundation.md)이다. 작업에 필요한 절만 읽는다.
5. `docs-local/`이 있으면 개인 참고 자료다. 작업에 꼭 필요한 정보는 여기에 두지 않는다.

## 이 레포만의 규칙

- 경계 (0046의 4). 문서에만 두지 않고 `tests/test_structure.py`와 ruff 금지 목록(`pyproject.toml`)으로 막는다. 새 규칙을 정하면 거기에 먼저 넣는다.
  - 실행 쪽(`base/`, `modules/`)은 horibot에서 버스 패키지(`horibot_bus`)만 부르고, horibot 모듈과는 Zenoh 메시지로만 말한다. 로봇은 horibot의 로봇 모듈을 거쳐서만 움직이고, 컨트롤러에 직접 붙지 않는다.
  - 바탕(`base/`, `horilab_*`)은 젠가(`jenga_*`)를 부르지 않는다. 팔레타이징을 시작할 때 떼어 낸다.
  - 정책(`jenga_policy`)은 통신하지 않는다: Zenoh, 버스, 로봇을 부르지 않고 받은 값에서 낼 값만 계산한다. 통신과 기록은 정책 실행기가 한다.
  - 대결 중 도는 모듈은 DB와 MLflow를 부르지 않는다. 게임이 도는 길에 NAS가 없다. 학습과 파이프라인(`horilab_learn`, `horilab_pipeline`)도 부르지 않고, 모델은 `models/`의 파일로만 읽는다 ([0008](docs/decisions/0008-learning-pipeline.md)의 8).
  - 시뮬레이션 입구는 `jenga_sim`과 평가 도구만 쓴다.
  - 화면(`web/`, `base/web`)은 백엔드만 안다. Zenoh와 horibot 코드를 쓰지 않는다. 바탕 화면 조각(`base/web`의 `@horilab/web`)은 젠가 화면을 모른다 (eslint 설정과 구조 검사).
  - 사람 확인 키는 `horilab_gateway`의 잠금 풀기 한 곳에서만 보낸다 (구조 검사, [0005](docs/decisions/0005-game-screen.md)).
  - 설계 쪽(`design/`)은 따로 된 uv 프로젝트이고, horibot 설계 패키지는 허용 목록(`parts/shapes`, `printcheck`, `slicing`, `guide`, 팔 모델 입구)만 부른다 ([0040](../horibot/docs/decisions/0040-github-organization.md)).
- 두 레포를 한 세션에서. 이 세션이 horibot 파일도 고치고(로봇 모듈, 컨트롤러 기능, 시뮬레이션 입구, 팔 모델 입구, 팔 부품), horibot 세션은 따로 띄우지 않는다. 두 세션 사이에 말을 옮기는 일과 그때 생기는 실수를 없애고, 같은 폴더를 두 세션이 동시에 고치지 않게 하려는 것이다. horibot 일은 horibot CLAUDE.md의 규칙(작업 방식, 자주 쓰는 명령, 커밋 전 검사)을 따르고, 커밋은 레포마다 따로 한다. 위의 코드 경계는 그대로다. 드론 레포 horibee(`../horibee`)도 자리 잡을 때까지 이 세션에서 논의하고 문서를 고친다 (2026-12-10 사용자). 그 일은 horibee의 [CLAUDE.md](../horibee/CLAUDE.md)를 따르고, 커밋은 그 레포에 따로 한다.
- 젠가 설계 코드(블록, 젠가 검토, 3D 페이지 "젠가 탑과 자세", 블록 출력 묶음)는 horibot에 팔 모델 입구가 생길 때까지 horibot의 `packages/design/`에 있다. 그 명령은 horibot 폴더에서 돈다 (horibot CLAUDE.md의 자주 쓰는 명령).
- 실물 로봇을 움직이는 날도 이 세션이 이끈다. 실물을 움직이는 명령은 horibot CLAUDE.md대로 확인을 받은 뒤에 보낸다.
  - 실물 판 전에 단계마다 실제로 쓸 길(사진 버티기, 인식, 카메라에서 로봇 좌표, 계획, 시뮬레이션 검사)을 그 단계와 같은 장면의 실물 사진으로 처음부터 끝까지 돌려 본다. 가짜 입력이나 다른 장면의 사진으로만 본 단계는 준비됐다고 하지 않는다. 같은 장면의 사진이 없으면 사진만 찍는 걸음을 판 맨 앞에 두고, 거기서 확인한 뒤 움직이는 단계로 간다. 2026-12-06 밤 R1-A의 첫 단계는 이 확인 없이 들어가 두 문제가 실물에서 처음 드러났다. 탑 크기로 자른 인식이 대충 놓은 블록을 잘랐고, 카메라 자세 셈이 전날과 달라 책상이 5.4° 기울어 보였다.
  - 사진을 쓰는 단계는 사진마다 책상 평면으로 카메라 기울기와 높이를 바로잡는다 (2026-12-07). 바로잡는 양이 받는 한계(2026-12-06 보기 100개의 가장 큰 값보다 3분의 1쯤 넉넉히)를 넘으면 책상 아닌 면을 잡았거나 팔이 다르게 선 것이라 계획을 내지 않는다.
  - 판 중에 막히면 팔을 먼저 쉬는 자세로 보내 토크를 끄고, 찍어 둔 기록으로 원인을 본다. 그 자리에서 땜빵(장면을 좁히기, 막힌 단계를 다른 셈으로 갈아 끼우기)을 넣지 않고, 방법을 바꿔야 하면 사용자에게 먼저 묻는다. 방법 자체는 AI든 깊이·기하든 결과가 더 좋은 쪽을 쓴다 ([intent](docs/intent.md)의 2).
  - 모델을 쓰는 프로그램은 임시 도구라도 뜰 때 모델을 한 번 읽고 떠 있는다.
  - 사람에게 블록이나 물건을 놓을 자리를 좁혀 맞추게 하지 않는다. 인식과 솜씨가 장면을 따라간다 ([intent](docs/intent.md)의 8).
- 대결 기록, 데이터셋, 모델(`records/`, `datasets/`, `models/`)은 git에서 빼고 비공개로 NAS에 둔다 (0046의 3).

## 자주 쓰는 명령

- 환경 맞추기: `uv sync`. torch는 윈도에서 PyTorch의 CUDA 13.2 색인에서 받는다 (루트 pyproject)
- 커밋 전 검사. Python(`.py`, `pyproject.toml`, `uv.lock`, `params/`, `schema/`, `base/`·`modules/` 아래의 새 폴더: 워크스페이스 멤버라 `pyproject.toml`이 없으면 uv가 멈춘다)을 바꿨으면 넷 다 돌리고, 문서만 바꿨으면 돌리지 않는다:
  - `uv run ruff format --check .`
  - `uv run ruff check .`
  - `uv run pyright`
  - `uv run pytest` (CPU 수만큼의 프로세스로 나눠 돈다. 파일 하나만 볼 때는 `-n 0`)
- 화면(`base/web/`, `web/`, 뿌리의 `package.json`·`pnpm-workspace.yaml`·`eslint.config.js` 등)을 바꿨으면 커밋 전에 넷을 더 돌린다: `corepack pnpm format:check`, `corepack pnpm lint`, `corepack pnpm typecheck`, `corepack pnpm test`. 꾸러미는 처음과 package.json을 고친 뒤 `corepack pnpm install`로 받는다 (올린 지 일주일이 안 된 판은 받지 않는다, `pnpm-workspace.yaml`). Python 꾸러미도 같은 규칙이라, 새로 받은 판의 올린 때를 `uv.lock`의 `upload-time`으로 보고 일주일이 안 됐으면 앞 판으로 묶는다 (`uv lock -P "<이름>==<판>"`)
- 정의 파일 다시 뽑기: `uv run tools/schemas.py` (`jenga_msgs`나 `horilab_msgs`의 타입을 고치면 `schema/jenga-msgs.json`을, `horilab_gateway`의 타입을 고치면 `schema/horilab-gateway.json`과 화면 타입 `base/web/src/api.ts`를 다시 뽑아 같이 커밋한다. 다르면 pytest와 화면 시험이 알린다)
- 화면 만들기: `corepack pnpm build` (`web/dist`에 쓰고 백엔드가 낸다). 화면을 고치며 볼 때는 `corepack pnpm dev`(http://localhost:5173, `/api`는 백엔드로 넘긴다)
- 블록 MJCF 조각 쓰기 (horibot 시뮬레이션 서버에 넘긴다, [0002](docs/decisions/0002-robot-contract.md)의 1의 시뮬레이션 입구): `uv run python -m jenga_sim --out build/jenga-blocks.xml` (`--layout pick`은 처음 쌓기의 시작)
- 새 패키지는 `base/<이름>`(바탕, `horilab_<이름>`)이나 `modules/<이름>`(젠가, `jenga_<이름>`)에 두고, 루트 `pyproject.toml`의 의존성과 `tests/test_structure.py`의 허용 목록(`ALLOWED`)에 먼저 넣는다 ([0003](docs/decisions/0003-run-side-structure.md)의 1)
- 모듈 묶음 띄우기 ([0003](docs/decisions/0003-run-side-structure.md)의 7): `uv run horilab-launch stacks/<이름>.toml`. 하나가 끝나거나 Ctrl+C면 거꾸로 끄고, 판 폴더는 `records/games/`에 생긴다. 가짜 셋으로 한 판(처음 쌓기와 판)을 모듈로 도는 것은 `stacks/fake.toml`이고, 화면의 틀을 흉내 로봇으로 보는 것은 `stacks/fake-screen.toml`이다 (화면은 http://127.0.0.1:8700). 라우터 zenohd는 처음 한 번 `uv run tools/install.py zenohd`로 `.tools/`에 깐다 (몇 분 걸린다)
- 학습 파이프라인 ([0008](docs/decisions/0008-learning-pipeline.md)): NAS 주소와 비밀번호는 PC마다 레포 밖 파일에 둔다 (꼴은 `base/pipeline/nas/.env.example`, NAS 서비스는 [README](base/pipeline/nas/README.md)). 표 만들기 `uv run python -m horilab_pipeline migrate`, 이 PC의 일꾼 `... worker`(일 하나만은 `--once`), 끝난 일의 다음 단계 넣기 `... scheduler`(집 PC에서 하나만), 로그인하면 창 없이 뜨게 하기 `... autostart on`(집 PC는 `--scheduler`도, 멈춤 `stop`, 다시 `start`, 지우기 `off`, 기록은 윈도 `%LOCALAPPDATA%\horilab`, 맥 `~/Library/Logs/horilab`. 일꾼은 개발 폴더가 아니라 PC마다 홈 폴더의 jenga에서 돌므로, 파이프라인 코드를 올린 뒤에는 거기서 `git pull`, `uv sync --no-dev`, `autostart stop`·`start`로 맞춘다), 일 넣기 `... enqueue <단계> --args '<JSON>'`, 상황 `... status`. 판 폴더 들이기는 `uv run python -m horilab_archive upload <PC 폴더>`(NAS에 올리고 목록에 적는다, 지우지 않는다), NAS에 이미 있는 폴더는 `... index <NAS 경로>`(예: `horibot/records/run/<폴더>`), 목록 보기는 `... list`. 분할 모델은 정답 그리기 일 하나(`... enqueue label-tower --nas-files --args '<재료·정답 자리와 데이터셋 설정 JSON>'`)를 넣으면 데이터셋 판과 RF-DETR 학습이 단계 잇기로 이어진다 (0008의 2). 책상에 놓인 블록은 `label-table`이고, 데이터셋 설정의 `with`에 탑 정답 묶음을 적어 합친다. 가장 새로 가르친 모델을 이 PC로 받기는 `... pull-model far-view --to models/far-view`(가중치와 spec.json. 인식은 지문을 명세와 견준 뒤 이 파일만 읽는다). 사람이 정답 고치기([0010](docs/decisions/0010-annotation-tool.md)의 6)는 `... enqueue cvat-send --nas-files --cvat --args '{"labels": "<정답 묶음>", "project": "jenga-blocks", "count": 20}'`(맞은 정도가 낮은 차례로 한 장씩 CVAT 일감에 올린다. 받기는 단계 잇기로 이어져, 사람이 끝낸 장을 `<정답 묶음>-fix-<일 번호>`로 받고 다 받으면 일감을 지운다). CVAT와 클릭 AI 띄우기는 [base/annotate/cvat](base/annotate/cvat/README.md). 집 PC의 그래픽카드는 실물 판 → 사람(클릭 AI) → 학습 차례다 (0010의 3): 실물 판을 도는 동안 `... hold-gpu --reason "<판>"`을 띄워 두면 일꾼이 그래픽카드 일을 멈춰 표에 돌려놓고 클릭 AI를 내린다 (Ctrl+C나 프로세스가 끝나면 풀린다) 파이프라인과 목록 시험은 NAS의 시험 데이터베이스에서 돌고, 설정 파일이 없거나 NAS에 못 붙으면 건너뛴다

## 문서 쓰는 법

horibot과 같다 ([conventions.md](../horibot/docs/conventions.md)): 결정, 근거, 사실만 쓰고, 정보는 한 곳에만 쓰고 다른 곳에서는 링크하며, 지금 유효한 것만 둔다. 결정 기록은 `docs/decisions/NNNN-영어-제목.md`이고 번호는 이 레포에서 0001부터 센다. 문서에서 horibot 문서는 GitHub 주소로 링크한다 (`https://github.com/horilab/horibot/blob/main/docs/...`).
