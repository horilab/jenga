# 001 기록

## 2026-12-13

- 06:54 실물 `2026-12-13_06-54-44_real-extract-one` (옛 잡기 판단). 결과 0개.
  - 7층 가운데 + 쪽을 2.5 mm씩 16번 밀어 미는 깊이까지 갔다. 지킴이는 한 번도 걸리지 않았다. 사용자: "탑 거의 무너지기 직전".
  - 반대쪽에서 물었다 (holding, 16.26 mm). 18 ± 1 mm 가정이 잘못 문 것으로 보고 블록을 놓았다.
- 고침: `jenga_skills.pull`의 잡기 판단을 holding과 3 mm 당겨 보기로 바꿨다. `modules/skills/tests/test_push_pull.py` 10개가 통과했다.
  ruff와 pyright는 깨끗하다.
- 시험 먼저: `test_a_held_grab_is_kept_whatever_the_width` (holding인데 폭 16.26 mm, 3 mm 당겨 본 뒤 마저 빼기). 옛
  `pull.py`에서 깨지고(`outcome == "held"`에서), 새 `pull.py`에서 지난다. 파일 전체 11 통과.
- 도구를 `build/real-2026-12-13/`에서 이 폴더로 옮겼다.
