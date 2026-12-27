#!/bin/bash
# 당기기를 배우는 고리 한 바퀴 (갈래 008): 모아 둔 연습(build/008/pull-practice의 폴더 모두. real은 실물에서 당긴 것이다)으로 당기기의
# 값 망을 다시 가르치고(끝나면 스스로 MLflow에 올린다), 처음 보는 탑의 같은 물기 100개에서 지금 실물 판에 쓰는 법과 짝으로 견준다.
#
#   bash pull_loop.sh <이름> [pull_learn.py fit에 더 넘길 것...]
#   DATA="<폴더> <폴더>" bash pull_loop.sh <이름>     # 이 연습들로만 가르친다
#   JOBS=12 bash pull_loop.sh <이름>
#
# 지금 쓰는 법은 build/008/chosen-pull.txt에 적는다: unroll(실물 판 프로그램의 규칙. 없으면 이것이다)이나 값 망의 이름(pull-fit의 폴더).
# 견주는 물기는 실물 판과 같은 조합의 처음 보는 탑 48개에서 난 것이고(TOWERS), 연습에는 쓰지 않는다. 끝나면 여기까지 11분쯤이다
# (가르치기 2분, 물기 100개를 셋씩 9분). 물기 100개는 점수의 흔들림이 크다(95 % 폭이 ±0.3쯤): 바꿀지는 판을 끝까지 두는 견줌
# (extract.py run --who 'tap|<밀기의 값 망>|6|push|middle|pull=<이 값 망>')까지 보고 사람이 정한다.
set -u
NAME=${1:?이름}
shift
ROOT=/d/Study/horilab/jenga
WT=$ROOT/build/wt/008-learn-from-real
W=$WT/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
PY=$B/speed/.venv4/Scripts/python.exe # 물리 (MuJoCo)
RP=$ROOT/.venv/Scripts/python.exe     # 학습과 기록
TOWERS=${TOWERS:-$BW/extract-eval/tap6-v7-run}
export PYTHONUTF8=1 MLFLOW_DISABLE_AGENT_HINT=1
PP=$(ls -d $WT/base/*/src $WT/modules/*/src | sed 's#^/d/#D:/#' | tr '\n' ';')
say() { echo "$(date +%H:%M:%S) [$NAME] $*"; }

DATA=${DATA:-$(ls -d $B/pull-practice/*/ | while read -r d; do
  case $d in */smoke*) continue ;; esac
  ls "$d" | grep -q '^part-.*npz$' && echo "${d%/}" | sed 's#^/d/#D:/#'
done)}
FIT=$BW/pull-fit/$NAME
say "연습 폴더: $(echo $DATA | xargs -n1 basename | tr '\n' ' ')"
# shellcheck disable=SC2086
if ! PYTHONPATH="$PP" $RP -X utf8 $W/pull_learn.py fit $DATA --out $FIT --name $NAME "$@" >$B/pull-fit/$NAME.log 2>&1; then
  say "당기기 가르치기가 실패로 끝남: $B/pull-fit/$NAME.log"
  tail -3 $B/pull-fit/$NAME.log
  exit 1
fi
grep "^연습\|^떼어" $B/pull-fit/$NAME.log | while IFS= read -r l; do say "$l"; done

NOW=$(tr -d '\r\n' <$B/chosen-pull.txt 2>/dev/null)
NOW=${NOW:-unroll}
WAYS=unroll
[ "$NOW" != unroll ] && [ "$NOW" != "$NAME" ] && WAYS=$WAYS,pull=$BW/pull-fit/$NOW/q.npz
OUT=$BW/pull-ways/$NAME
if ! OMP_NUM_THREADS=1 $PY -X utf8 $W/pull_ways.py run $TOWERS --out $OUT --most 100 --jobs ${JOBS:-10} --ways "$WAYS,pull=$FIT/q.npz" >$B/pull-ways/$NAME.log 2>&1; then
  say "같은 물기 견줌이 실패로 끝남: $B/pull-ways/$NAME.log"
  tail -3 $B/pull-ways/$NAME.log
  exit 1
fi
say "지금 실물 판에 쓰는 법은 $NOW"
$PY -X utf8 $W/pull_ways.py show $OUT | tee $B/pull-ways/$NAME.show.txt
PYTHONPATH="$PP" $RP -X utf8 $W/pull_learn.py judged $FIT $OUT 2>&1 | grep -v 'View \|^$'
