#!/bin/bash
# 실물 판 하나가 끝난 뒤에 치는 한 줄 (갈래 008): 배우고 → 실물에서 해 보고 → 다시 배우는 순환의 돌아오는 쪽을 끝까지 한다.
#
#   bash after.sh <판 폴더> [cycle.py after에 넘길 것: --fell 9/0, --stood ...]
#
#   1. 판 기록을 장부와 학습 기록으로 옮기고, 실물 당기기 걸음을 트윈·값 망과 견주고, 다음에 얻을 것을 다시 셈한다 (cycle.py after)
#   2. 요구 목록을 다시 낸다 (asks.py): 아직 안 된 줄만 보인다
#   3. 그 실물 기록을 넣어 값 망을 다시 가르치고 견준다 (loop.sh. 바퀴 번호는 있는 값 망의 다음 번호다). 견줌의 차례는
#      실물 판과 같은 조합의 탑 48개(다음 판에 쓸지를 이 줄로 정한다: 지금 쓰는 값 망의 같은 줄이 나란히 찍힌다)
#      → 처음 보는 탑 120개 → 실물 차례·눈의 탑 48개
#
# - 다른 셈이 없을 때 돌린다: 이 PC는 CPU가 12/20 넘게 차면 가르치기 걸음이 서너 배 느려진다 (log 12-25).
# - NO_FIT=1이면 3을 건너뛴다. FOLDER=<폴더>를 주면 장부와 옮긴 기록을 거기에 두고 3을 건너뛴다 (리허설 기록으로 돌려 볼 때).
# - 새 값 망은 견줌에서 지금 쓰는 것(build/008/chosen-fit.txt)보다 나을 때 다음 판에 쓴다: 그 파일은 사람이 고친다.
set -u
RUN=${1:?판 폴더}
shift
ROOT=/d/Study/horilab/jenga
WT=$ROOT/build/wt/008-learn-from-real
W=$WT/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
RP=$ROOT/.venv/Scripts/python.exe
F='View \|http'
export PYTHONUTF8=1 MLFLOW_DISABLE_AGENT_HINT=1
PP=$(ls -d $WT/base/*/src $WT/modules/*/src | sed 's#^/d/#D:/#' | tr '\n' ';')
LOG=${FOLDER:-$B}/after.log
mkdir -p "$(dirname "$LOG")"

echo "$(date +%H:%M:%S) 1. 판 기록 옮기기: $RUN"
# shellcheck disable=SC2086
PYTHONPATH="$PP" $RP -X utf8 $W/cycle.py after "$RUN" "$@" ${FOLDER:+--folder "$FOLDER"} >"$LOG" 2>&1
code=$?
grep -v "$F" "$LOG"
if [ $code != 0 ]; then
  echo "판 기록을 옮기지 못했다 (코드 $code): 위의 글대로 --fell <층/자리>나 --stood를 붙여 다시 친다"
  exit 1
fi

echo "$(date +%H:%M:%S) 2. 아직 안 된 요구"
PYTHONPATH="$PP" $RP -X utf8 $W/asks.py 2>&1 | grep -v "$F" | grep '안 됨' | cut -d'|' -f2,4 | cut -c1-330

if [ "${NO_FIT:-0}" = 1 ] || [ -n "${FOLDER:-}" ]; then
  echo "$(date +%H:%M:%S) 다시 배우기는 건너뛴다"
  exit 0
fi
# 바퀴 번호는 cycle.py의 next_round와 같은 셈이다: 가르치기를 끝낸(fit.json이 있는) v<번호>의 가장 큰 것 다음
LAST=$(ls $B/extract-fit/v*/fit.json 2>/dev/null | sed -E 's#.*/v([0-9]+)[^/]*/fit\.json#\1#' | sort -n | tail -1)
N=$((${LAST:-0} + 1))
echo "$(date +%H:%M:%S) 3. 다시 배우기: v$N (지금 쓰는 값 망 $(cat $B/chosen-fit.txt), 기록은 $B/loop-v$N.log)"
EYES=real GATHER=0 JOBS=${JOBS:-10} bash $W/loop.sh $N --real $BW/real_tries.json --procs 5 --threads 1 >$B/loop-v$N.log 2>&1
grep -v "$F" $B/loop-v$N.log | grep "\[v$N\]" | sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
echo "$(date +%H:%M:%S) 끝: 표는 $B/loop.md"
