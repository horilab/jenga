#!/bin/bash
# 옆에서 보지 않고 바로 무는 판(실물 판 프로그램의 차례)의 연습 기록을 모은다 (갈래 008, `extract.py run --straight`).
#
#   bash straight.sh <묶음 수> [일꾼 수]
#
# 묶음 하나는 탑 12개다. 버릇(habit)과 고른 값 망(아무거나 고르는 몫 0.15)을 번갈아 돌린다:
#   build/008/extract-s0/desktop   버릇
#   build/008/extract-sq/desktop   값 망 (build/008/chosen-fit.txt의 이름)
# 이미 있는 묶음은 건너뛰어, 같은 명령으로 이어 간다. build/008/night.stop이 있으면 묶음 사이에서 멈춘다.
# 씨앗은 7000000부터(버릇), 7200000부터(값 망)다: 견줄 탑(900000 ~ 900119)과 다른 모으기의 씨앗과 겹치지 않는다.
set -u
N=$1
JOBS=${2:-6}
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
PY=$B/speed/.venv4/Scripts/python.exe
FIT=$(tr -d '\r\n' <$B/chosen-fit.txt)
export PYTHONUTF8=1
say() { echo "$(date +%H:%M:%S) [straight] $*"; }

for i in $(seq 0 $((N - 1))); do
  for kind in s0 sq; do
    [ -f $B/night.stop ] && { say "night.stop이 있어 멈춘다"; exit 0; }
    if [ $kind = s0 ]; then
      who=habit
      first=$((7000000 + 12 * i))
    else
      who="q|$BW/extract-fit/$FIT/q.npz|0.15"
      first=$((7200000 + 12 * i))
    fi
    $PY -X utf8 $W/extract.py run --seeds 12 --first $first --jobs $JOBS --chunk 12 --tries 5 --who "$who" --straight \
      --out $BW/extract-$kind/desktop >>$B/extract-$kind.log 2>&1
    say "$kind 묶음 $i: $(tail -1 $B/extract-$kind.log)"
  done
done
