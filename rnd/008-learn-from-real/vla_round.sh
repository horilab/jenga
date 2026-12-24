#!/bin/bash
# SmolVLA가 트윈 안에서 직접 미는 판을 돌린다 (갈래 008): 서버(vla_act.py)를 띄우고, 빼기 환경을 그 서버에 물려 돌리고, 표를 찍는다.
# 밀기는 손목 카메라 그림을 본 SmolVLA가, 옆에서 보기와 당기기는 값 망이 고른다.
#
#   bash vla_round.sh <가중치 폴더> <값 망 npz> <첫 씨앗> <판 수> <결과 폴더> [일꾼 수]
#
# 견줄 탑(씨앗 900000 ~ 900119)으로 돌린 것은 build/008/extract-eval 아래에, 배울 판은 build/008/extract-vla<k>/<PC> 아래에 둔다.
set -u
WEIGHTS=$1 Q=$2 FIRST=$3 SEEDS=$4 OUT=$5 JOBS=${6:-8}
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
PY=$ROOT/build/008/speed/.venv4/Scripts/python.exe # 물리 (MuJoCo)
VP=$ROOT/build/vla/.venv/Scripts/python.exe        # SmolVLA (torch)
export PYTHONUTF8=1 HF_HUB_OFFLINE=1
NAME=jenga-vla-$$
mkdir -p "$OUT"
$VP -X utf8 $W/vla_act.py "$WEIGHTS" --name $NAME --out "$OUT" --idle 300 >"$OUT/serve.log" 2>&1 &
for _ in $(seq 120); do
  grep -q '^주소: ' "$OUT/serve.log" 2>/dev/null && break
  sleep 2
done
ADDR=$(grep '^주소: ' "$OUT/serve.log" | head -1 | sed 's/^주소: //' | tr -d '\r')
if [ -z "$ADDR" ]; then
  echo "서버가 뜨지 않았다"
  tail -5 "$OUT/serve.log"
  exit 1
fi
echo "$(date +%H:%M:%S) 서버 $ADDR"
# Git Bash가 "\\.\pipe\..."가 든 인자를 경로로 보고 바꿔 버린다: 이 명령만 바꾸지 않게 하고 경로를 D:/ 꼴로 준다
WW=$(echo $W | sed 's#^/d/#D:/#')
MSYS_NO_PATHCONV=1 $PY -X utf8 $WW/extract.py run --seeds $SEEDS --first $FIRST --jobs $JOBS --chunk 40 --tries 5 \
  --who "vla|$ADDR|$Q" --out "$OUT" >"$OUT/run.log" 2>&1
grep -v 'messagestream\|Traceback\|TypeError\|Exception ignored' "$OUT/run.log" | tail -2
$PY -X utf8 $W/extract.py show "$OUT" >"$OUT/show.txt" 2>&1
tail -6 "$OUT/show.txt"
wait
tail -1 "$OUT/serve.log"
echo "$(date +%H:%M:%S) 끝"
