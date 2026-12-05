# CLAUDE.md

jenga: GitHub 조직 horilab의 첫 응용 레포. horibot 팔이 사람과 번갈아 하는 젠가를 한다. 로봇은 옆 폴더의 horibot 레포(`../horibot`, github.com/horilab/horibot)에 있다. 이전 프로젝트(zzingobomi/horibot)는 늘 "이전 프로젝트"라고 부른다. 문서는 모두 한국어로 쓴다.

## 세션을 시작하면

1. [docs/intent.md](docs/intent.md)를 읽는다. 사용자의 의도와 연구 방향이다. 설계, 검토, 실물 판의 계획은 먼저 이 문서와 맞는지 본다.
2. [docs/status.md](docs/status.md)를 읽고 지금 단계와 다음 할 일을 확인한다.
3. horibot의 [CLAUDE.md](../horibot/CLAUDE.md)에서 "작업 방식"과 "문서 쓰는 법"을 읽는다. 이 레포도 그대로 따르고, 다른 것만 아래에 적는다. horibot의 세션 시작 절차(부품표, 작업 안내 메모)와 명령은 horibot 세션의 일이다.
4. 구조, 데이터 흐름, 경계, 바탕 라이브러리는 horibot의 [0046](../horibot/docs/decisions/0046-software-foundation.md)이다. 작업에 필요한 절만 읽는다.
5. `docs-local/`이 있으면 개인 참고 자료다. 작업에 꼭 필요한 정보는 여기에 두지 않는다.

## 이 레포만의 규칙

- 경계 (0046의 4). 문서에만 두지 않고 `tests/test_structure.py`와 ruff 금지 목록(`pyproject.toml`)으로 막는다. 새 규칙을 정하면 거기에 먼저 넣는다.
  - 실행 쪽(`base/`, `modules/`)은 horibot에서 버스 패키지(`horibot_bus`)만 부르고, horibot 모듈과는 Zenoh 메시지로만 말한다. 로봇은 horibot의 로봇 모듈을 거쳐서만 움직이고, 컨트롤러에 직접 붙지 않는다.
  - 바탕(`base/`, `horilab_*`)은 젠가(`jenga_*`)를 부르지 않는다. 팔레타이징을 시작할 때 떼어 낸다.
  - 정책(`jenga_policy`)은 통신하지 않는다: Zenoh, 버스, 로봇을 부르지 않고 받은 값에서 낼 값만 계산한다. 통신과 기록은 정책 실행기가 한다.
  - 대결 중 도는 모듈은 DB와 MLflow를 부르지 않는다. 게임이 도는 길에 NAS가 없다.
  - 시뮬레이션 입구는 `jenga_sim`과 평가 도구만 쓴다.
  - 화면(`web/`)은 백엔드만 안다. Zenoh와 horibot 코드를 쓰지 않는다.
  - 설계 쪽(`design/`)은 따로 된 uv 프로젝트이고, horibot 설계 패키지는 허용 목록(`parts/shapes`, `printcheck`, `slicing`, `guide`, 팔 모델 입구)만 부른다 ([0040](../horibot/docs/decisions/0040-github-organization.md)).
- horibot 레포의 파일은 이 세션에서 고치지 않는다. horibot 세션이 같은 폴더에서 일하고 있을 수 있다. horibot 쪽에 필요한 것(로봇 모듈, 컨트롤러 기능, 시뮬레이션 입구, 팔 모델 입구, horibot에 남은 젠가 설계 코드)은 사용자에게 알려 horibot 세션에 맡긴다. horibot의 파일은 읽고 명령은 돌리기만 한다.
- 젠가 설계 코드(블록, 젠가 검토, 3D 페이지 "젠가 탑과 자세", 블록 출력 묶음)는 horibot에 팔 모델 입구가 생길 때까지 horibot의 `packages/design/`에 있다. 그 명령은 horibot 폴더에서 돈다 (horibot CLAUDE.md의 자주 쓰는 명령).
- 실물 로봇을 움직이는 날은 horibot 세션이 이끈다 (블록 날은 horibot status.md의 사용자 순서 5).
- 대결 기록, 데이터셋, 모델(`records/`, `datasets/`, `models/`)은 git에서 빼고 비공개로 NAS에 둔다 (0046의 3).

## 자주 쓰는 명령

- 환경 맞추기: `uv sync`
- 커밋 전 검사. Python(`.py`, `pyproject.toml`, `uv.lock`, `params/`, `schema/`)을 바꿨으면 넷 다 돌리고, 문서만 바꿨으면 돌리지 않는다:
  - `uv run ruff format --check .`
  - `uv run ruff check .`
  - `uv run pyright`
  - `uv run pytest` (CPU 수만큼의 프로세스로 나눠 돈다. 파일 하나만 볼 때는 `-n 0`)
- 메시지 정의 파일 다시 뽑기: `uv run tools/schemas.py` (`jenga_msgs`나 `horilab_msgs`의 타입을 고치면 `schema/jenga-msgs.json`을 다시 뽑아 같이 커밋한다. 다르면 pytest가 알린다)
- 블록 MJCF 조각 쓰기 (horibot 시뮬레이션 서버에 넘긴다, [0002](docs/decisions/0002-robot-contract.md)의 1의 시뮬레이션 입구): `uv run python -m jenga_sim --out build/jenga-blocks.xml` (`--layout pick`은 처음 쌓기의 시작)
- 새 패키지는 `base/<이름>`(바탕, `horilab_<이름>`)이나 `modules/<이름>`(젠가, `jenga_<이름>`)에 두고, 루트 `pyproject.toml`의 의존성과 `tests/test_structure.py`의 허용 목록(`ALLOWED`)에 먼저 넣는다 ([0003](docs/decisions/0003-run-side-structure.md)의 1)
- 모듈 묶음 띄우기 ([0003](docs/decisions/0003-run-side-structure.md)의 7): `uv run horilab-launch stacks/<이름>.toml`. 하나가 끝나거나 Ctrl+C면 거꾸로 끄고, 판 폴더는 `records/games/`에 생긴다. 가짜 셋으로 한 판(처음 쌓기와 판)을 모듈로 도는 것은 `stacks/fake.toml`이다. 라우터 zenohd는 처음 한 번 `uv run tools/install.py zenohd`로 `.tools/`에 깐다 (몇 분 걸린다)

## 문서 쓰는 법

horibot과 같다 ([conventions.md](../horibot/docs/conventions.md)): 결정, 근거, 사실만 쓰고, 정보는 한 곳에만 쓰고 다른 곳에서는 링크하며, 지금 유효한 것만 둔다. 결정 기록은 `docs/decisions/NNNN-영어-제목.md`이고 번호는 이 레포에서 0001부터 센다. 문서에서 horibot 문서는 GitHub 주소로 링크한다 (`https://github.com/horilab/horibot/blob/main/docs/...`).
