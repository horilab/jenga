#!/usr/bin/env bash
# 트윈 기록을 깊이 그림(tint)까지 그린 데이터셋으로 쓴다 (`vla_twin.py write --tint`). 기록 폴더마다 데이터셋 하나를 만들고,
# 여러 프로세스가 밀기를 나눠 그린다. 움직임은 교사(값 망)가 그 걸음에서 골랐을 손짓으로 적는다.
#
#   bash vla_tint.sh <교사 (extract-fit 아래 폴더)> <이름 머리> <프로세스 수> <기록 폴더:몫 수[:쓸 몫 수]> ...
#   예: bash vla_tint.sh v4 t1 6 extract-vla1:2 extract-sr:3:1
#
# 데이터셋은 build/008/vla-twin/<이름 머리>-<기록 폴더에서 extract-를 뗀 이름>에 생기고, 기록은 build/008/vla-twin/<이름 머리>.log다.
# 끊겼다가 같은 줄로 다시 띄우면 다 쓴 밀기는 건너뛴다. 걸음마다 0.3초쯤 걸린다 (12-25, 프로세스 하나).
# SEE=1이면 본 것 연습을 그린다 (vla_twin.py write --see): 위층이 안 끌려온 밀기만 골라, 위층과 옆 블록을 걸음마다 지어낸
# 양만큼 옮겨 그린다. 이름 머리를 다르게 준다 (예: SEE=1 bash vla_tint.sh v4 see2 6 extract-vla1:2).
set -u
ROOT=/d/Study/horilab/jenga
WT=$ROOT/build/wt/008-learn-from-real
W=$WT/rnd/008-learn-from-real
BW=D:/Study/horilab/jenga/build/008
RP=$ROOT/.venv/Scripts/python.exe
TEACH=$1
SEE=${SEE:-}
HEAD=$2
JOBS=$3
shift 3
LOG=$ROOT/build/008/vla-twin/$HEAD.log
PYTHONPATH="$(ls -d $WT/base/*/src $WT/modules/*/src | sed 's#^/d/#D:/#' | tr '\n' ';')"
export PYTHONPATH PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

list=()
for spec in "$@"; do
  IFS=: read -r data n use <<<"$spec"
  use=${use:-$n}
  for ((k = 0; k < use; k++)); do list+=("$data $k/$n"); done
done
echo "$(date +%H:%M:%S) 일 ${#list[@]}개를 한 번에 $JOBS개씩 (교사 $TEACH${SEE:+, 본 것 연습})" >>"$LOG"

one() {
  data=$1
  shard=$2
  line=$("$RP" -X utf8 "$W/vla_twin.py" write "$BW/$data" --views "$BW/wrist_views.json" --dark "$BW/vla-twin" \
    --out "$BW/vla-twin/$HEAD-${data#extract-}" --tint ${SEE:+--see} --shard "$shard" --relabel "$BW/extract-fit/$TEACH/q.npz" 2>&1 | tail -n 1)
  echo "$(date +%H:%M:%S) $data $shard: $line" >>"$LOG"
}
export -f one
export RP W BW HEAD TEACH LOG SEE

printf '%s\n' "${list[@]}" | xargs -P "$JOBS" -L 1 bash -c 'one "$0" "$1"'
for spec in "$@"; do
  data=${spec%%:*}
  "$RP" -X utf8 "$W/vla_twin.py" index "$BW/vla-twin/$HEAD-${data#extract-}" >>"$LOG" 2>&1
done
echo "$(date +%H:%M:%S) 끝" >>"$LOG"
