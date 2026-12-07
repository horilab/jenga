# CVAT (정답 도구)

[0010](../../../docs/decisions/0010-annotation-tool.md)대로 집 PC에 띄우는 CVAT의 설정이다. CVAT는 받은 그대로 띄우고, 이 폴더에는 우리가 바꾼 클릭 AI 설정과 띄우는 법만 둔다.

- 판: CVAT v2.84.0과 그에 맞는 nuclio 1.16.3. 판을 올릴 때는 새 판과 CVAT가 받는 이미지들이 올라온 때를 보고(일주일 규칙) 허락받는다. 클릭 AI의 파이썬 꾸러미 판은 [sam-gpu.yaml](sam-gpu.yaml)의 머리 글대로 다시 고른다.
- 자리: 집 PC 홈 폴더의 `cvat`. `git -c core.autocrlf=false clone --depth 1 --branch v2.84.0 https://github.com/cvat-ai/cvat.git cvat`로 받는다 (줄 끝이 CRLF로 바뀌면 컨테이너 안의 셸 스크립트가 깨진다). 일감의 사진과 정답은 Docker 볼륨(`cvat_db`, `cvat_data` 등)에 있고, 원본은 NAS의 정답 묶음이다 (0010의 1).
- 띄우기: 그 폴더에서 `docker compose -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f <jenga 폴더>/base/annotate/cvat/compose.override.yml up -d`. 덧댄 설정([compose.override.yml](compose.override.yml))은 127.0.0.1로도 붙게 한다: 이 PC는 Docker가 연 문에 IPv6로 붙으면 답이 없어, 파이프라인은 `http://127.0.0.1:8080`으로 붙는다. 컨테이너의 다시 켜기가 `always`라, Docker Desktop이 로그인 때 뜨면(설정의 자동 시작) CVAT와 클릭 AI도 같이 뜬다.
- 클릭 AI: SAM ViT-H를 그래픽카드로 돌린다. 집 PC의 WSL Ubuntu에서 `bash <jenga 폴더>/base/annotate/cvat/deploy-sam.sh /mnt/c/Users/<이름>/cvat`로 올린다 ([deploy-sam.sh](deploy-sam.sh)). nuctl은 1.16.3 리눅스 판(`nuctl-1.16.3-linux-amd64`)을 WSL의 `~/.local/bin/nuctl`에 둔다. 처음 올리기는 torch와 가중치(2.4 GB)를 받느라 오래 걸린다. 문 번호는 8101로 고정했다 (0010의 4). 올린 뒤에는 집 PC 일꾼이 그래픽카드 차례대로 함수 컨테이너를 켜고 끈다 (0010의 3, `horilab_annotate.gpu`): 그래픽카드 일이 없으면 켜 두고, 학습이 돌거나 실물 판이 붙잡으면 끈다. 손으로 끄면 일꾼이 곧 다시 켠다.
- 계정: 관리자 `horilab` 하나를 사람과 파이프라인이 같이 쓴다. 주소, 이름, 비밀번호는 레포 밖 파일(`horilab-pipeline.env`의 `CVAT_*`, 꼴은 [.env.example](../../pipeline/nas/.env.example))에 있다.
- 화면: 집 PC에서 http://localhost:8080. 밖에서는 크롬 원격 데스크톱으로 집 PC에 들어가 연다. 밖에서 바로 여는 이름은 NAS 정문 뒤에 둔다 (0010의 2).
