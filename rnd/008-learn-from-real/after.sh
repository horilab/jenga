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
#   4. 그 판의 밀기 걸음 그림에 방금 가르친 값 망의 답을 붙여 SmolVLA를 다시 가르친다 (vla_again.sh): 실물 판에서 값 망이 배운
#      것이 그림을 보는 쪽으로 간다. 가르치기 전의 SmolVLA가 그 판의 처음 보는 그림에서 값 망과 같은 쪽을 고른 몫이 판마다 남는다
#
# - 다른 셈이 없을 때 돌린다: 이 PC는 CPU가 12/20 넘게 차면 가르치기 걸음이 서너 배 느려진다 (log 12-25).
# - NO_FIT=1이면 3을 건너뛴다. FOLDER=<폴더>를 주면 장부와 옮긴 기록을 거기에 두고 3을 건너뛴다 (리허설 기록으로 돌려 볼 때).
# - 3은 통째로 46분쯤이다 (12-25에 빈 PC에서 잼: 가르치기 5분, 실물 판과 같은 조합 16분, 탑 120개 18분, 실물 차례·눈 7분).
#   QUICK=1이면 다음 판에 쓸지를 정하는 줄(실물 판과 같은 조합)까지만 하고 끝낸다 (22분쯤). 남은 견줌과 4는 PC가 빌 때
#   끝에 찍힌 줄(REST=1 ... loop.sh, vla_again.sh)로 잇는다.
# - 4는 GPU를 쓴다. 판 폴더의 밀기는 여기서 한 번 모아 둔다 (build/008/vla-real/raw): 4가 끝나기 전에는 판 폴더를 지우지 않는다.
# - 트윈의 기록은 묶어 둔다 (DROP, FETCH, BASE. 아래 3의 주석): 새 값 망이 같은 트윈 기록으로 가르친 값 망(BASE)과 다른 것은
#   실물 판의 기록뿐이라, 그 둘의 짝 견줌이 실물 기록이 바꾼 것이다.
# - 새 값 망을 다음 판에 쓸지는 같은 탑끼리 짝지은 줄(pairs.py: "한쪽만 해낸 탑의 수 | 우연히 이만큼 갈릴 확률")로 정한다:
#   새 망이 진 쪽인데 그 확률이 0.05 밑이면 버리기 전에 다른 탑 72개를 더 둬서(끝에 찍히는 MORE=1 줄, 23 ~ 25분) 합친 120개에서도
#   진 쪽이면서 0.05 밑일 때만 지금 것을 그대로 쓴다. 아니면 실물 걸음이 든 새 망을 쓴다 (탑 48개의 0.04는 우연히도 나온다:
#   log 12-25 "실물 판과 같은 조합을 탑 120개로"). 트윈이 못 가르는 차는 다음 실물 판의 성공률이 가른다. 쓰기로 하면
#   build/008/chosen-fit.txt를 사람이 고친다.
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
# 되풀이 25: 같은 기록에서 60과 견줘 나쁘지 않고(탑 120개: 29 / 36 / −0.373 대 32 / 40 / −0.426, 29 / 43 / −0.470) 가르치기가
# 짧다 (시도 14,570개로 25는 10분, 60은 31 ~ 40분이었다. 아래처럼 묶어 둔 기록 6,601개로는 4분 33초. log 12-25 "값 망 고르기")
# 트윈의 기록은 v5-noq4·v5-noq4b와 같게 묶어 둔다 (지문이 같다):
#   FETCH=0: 다른 PC가 그 뒤에 모은 판은 여기서 가져오지 않는다 (같은 탑에서 따로 견준 뒤에 넣는다)
#   DROP=extract-q4: v4가 스스로 둔 판을 넣어 가르친 값 망 셋은 v4보다 뚜렷이 더 떨어뜨렸고(짝 견줌 0.01 밑), 뺀 v5-noq4는
#     v4와 갈리지 않았다 (0.10). 까닭은 모른다 (log 12-25 "기록이 늘자 값 망이 더 떨어뜨린다")
#   BASE: 같은 트윈 기록에 실물 판만 뺀 값 망. 새 값 망을 지금 쓰는 값 망과 이것 둘 다와 짝지어 견준다
DROP=${DROP-extract-q4} FETCH=${FETCH:-0} BASE=${BASE-v5-noq4b} EYES=real GATHER=0 JOBS=${JOBS:-10} UNTIL=${QUICK:+4b} \
  bash $W/loop.sh $N --real $BW/real_tries.json --procs 5 --threads 1 --rounds 25 >$B/loop-v$N.log 2>&1
grep -v "$F" $B/loop-v$N.log | grep "\[v$N\]" | sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
echo "$(date +%H:%M:%S) 값 망 쪽 끝: 표는 $B/loop.md"

# 교사는 방금 가르친 값 망이다: 이 판의 실물 끝을 본 값 망은 이것뿐이다. SmolVLA는 실물 판에서 아직 밀지 않으므로, 이 값 망을
# 다음 판에 안 쓰기로 해도 판을 망치지 않는다 (그때는 쓰기로 한 값 망의 이름으로 아래 줄을 다시 친다)
AGAIN="bash $W/vla_again.sh real-v$N v$N"
if [ -n "${QUICK:-}" ]; then
  echo "$(date +%H:%M:%S) 4. SmolVLA 다시 가르치기는 건너뜀 (QUICK). PC와 GPU가 빌 때: $AGAIN"
  exit 0
fi
echo "$(date +%H:%M:%S) 4. SmolVLA 다시 가르치기: 이 판의 밀기 걸음 그림에 v$N의 답을 붙인다 (기록은 $B/vla-real/real-v$N.*.log)"
$AGAIN 2>&1 | grep -v "$F" | sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
code=${PIPESTATUS[0]}
if [ "$code" = 2 ]; then
  echo "GPU가 비면 다시: $AGAIN"
elif [ "$code" != 0 ]; then
  echo "SmolVLA 다시 가르치기가 실패로 끝남 (코드 $code). 값 망 쪽 결과는 그대로다. 다시: $AGAIN"
fi
echo "$(date +%H:%M:%S) 끝"
