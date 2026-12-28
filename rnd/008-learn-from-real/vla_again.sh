#!/bin/bash
# 실물 판 뒤에 SmolVLA를 다시 가르친다 (갈래 008): 값 망(강화학습)이 실물 판에서 배운 것을 그림을 보는 쪽(VLA)으로 넘기는 걸음.
# 판 뒤 한 줄(after.sh)이 값 망을 다시 가르친 뒤에 부른다. 따로 돌릴 수도 있다.
#
#   bash vla_again.sh <이름> [교사 값 망의 이름]
#
#   1. 장부(build/008/real-runs.json)의 실물 판 가운데 아직 안 모은 판의 밀기를 판 폴더에서 바로 모은다 (vla_data.py --book →
#      build/008/vla-real/raw: 그림과 읽은 숫자, 실물에서 한 대로의 움직임). 판마다 한 번이다: 판 폴더를 PC에서 지워도 남는다.
#   2. 실물 밀기 모두(12-23의 여섯 vla-real/many-first + 모은 것)의 걸음마다 교사(값 망)가 그 자리에서 골랐을 손짓을 답으로 붙인다
#      (vla_data.py --teach → build/008/vla-real/<이름>). 값 망이 다시 배울 때마다 모두에 새로 붙인다.
#   3. 지금의 SmolVLA(build/008/chosen-vla.txt)가 배운 적 없는 판의 걸음을 맞혀 본다 (vla_fit.py marks --fresh): 본 적 없는 실물
#      그림에서 교사와 같은 쪽을 고른 걸음의 몫이다. 판마다 남는 실물 숫자다: 앞 판까지 배운 것이 이번 판의 그림에서 통하는지.
#      지금의 SmolVLA가 본 것을 말하는 꼴이면(아래 4의 꼴로 가르친 것) 위층이 간 양을 말한 틀림도 같이 남는다.
#   4. 실물 + 트윈 그림으로 다시 가르친다 (vla_fit.py fit. 끝나면 스스로 MLflow에 올리고, 3의 숫자도 같은 실행에 남는다).
#      새 가중치를 지금 것으로 적는다 (chosen-vla.txt): SmolVLA는 실물 판에서 아직 밀지 않는다.
#      가르치는 꼴 (12-25 밤, `vla_look.sh`의 sight+real): 깊이를 입힌 그림(tint)을 보고, 상태는 밀대가 간 깊이·층·칸만 받고
#      (눈이 읽은 숫자와 휨은 가린다), 움직임과 함께 본 것(미는 블록·위층·옆·아래가 간 양)을 말한다. 본 것의 답은 트윈은 참값,
#      실물은 믿을 읽기(끝면이 보이는 층에서 블록들이 서로 맞게 읽힌 값)다: 실물 판이 들어올 때마다 실물 그림을 읽는 답이 는다.
#      트윈 재료는 build/008/vla-twin/<머리>-* 이다 (TWIN, 기본 t2: 물리로 나온 밀기). 본 것 연습(see2)은 기본으로 넣지
#      않는다: 넣어 가르쳐도 실물 그림의 틀림은 그대로였고(75걸음 2.14 → 2.24) 트윈 쪽이 조금 나빠졌다 (12-25 밤 look4).
#      실물 숫자를 움직인 것은 실물 밀기의 답뿐이었다 (빼 둔 run2-10의 틀림 3.77 → 2.03, 실물 밀기 다섯 개로).
#
# - 교사는 주지 않으면 가장 새로 가르친 값 망이다: 실물 판의 끝(빼냄, 무너짐)을 가장 많이 본 것이다.
# - 빼 두는 밀기는 늘 12-23의 10층(run2-10)이다: 가르칠 때마다 같은 실물 밀기에서 교사와 같은 답을 내는지 본다.
# - GPU를 쓴다 (가르칠 때 3.3 GB, 12-25에 잼). 쓰는 메모리가 GPU_MOST_MB(기본 7000)를 넘으면 시작하지 않는다: 실물 묶음이나
#   다른 학습이 GPU에 있을 때다. 2,000걸음을 가르치고 재는 데 27분쯤 걸린다 (12-25 밤 look3: 1,625초. 새 판이 있으면 모으기와
#   맞혀 보기에 1분 46초쯤 더).
# - 지금의 SmolVLA가 배운 적 없는 판의 밀기가 없으면(새 판에 걸음 기록이나 손목 카메라 장이 없다, 스스로 끝낸 밀기가 없다)
#   가르치지 않고 끝난다 (끝 코드 0). ALWAYS=1이면 그래도 가르친다 (교사만 바뀌었을 때).
# - FOLDER=<폴더>를 주면 장부를 거기서 읽고 결과도 거기에 둔다 (돌려 볼 때. 지금 것(chosen-vla.txt)은 고치지 않는다).
#   STEPS=<걸음 수>는 가르치는 걸음 수다 (기본 2000). TWIN에 see2를 더하면 SEE_SHARE(기본 0.35)가 트윈 걸음 가운데 본 것
#   연습에서 뽑는 몫이다.
set -u
NAME=${1:?이름}
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
OUT=${FOLDER:-$BW}
RP=$ROOT/.venv/Scripts/python.exe     # 값 망과 기록
VP=$ROOT/build/vla/.venv/Scripts/python.exe # SmolVLA (torch, lerobot)
F='View \|http'
export PYTHONUTF8=1 HF_HUB_OFFLINE=1 MLFLOW_DISABLE_AGENT_HINT=1
say() { echo "$(date +%H:%M:%S) [vla $NAME] $*"; }

TEACH=${2:-$(ls -t $B/extract-fit/v*/q.npz 2>/dev/null | head -1 | sed -E 's#.*/(v[^/]+)/q\.npz#\1#')}
Q=$BW/extract-fit/$TEACH/q.npz
if [ ! -f $B/extract-fit/$TEACH/q.npz ]; then
  say "교사 값 망이 없다: $TEACH"
  exit 1
fi
if [ ! -f "$OUT/real-runs.json" ]; then
  say "장부가 없다: $OUT/real-runs.json"
  exit 1
fi
# NOW_DIR(지금의 가중치 폴더)와 FIRST_SET(첫 실물 데이터셋)은 돌려 볼 때만 준다
NOWDIR=${NOW_DIR:-$BW/vla-twin/$(cat $B/chosen-vla.txt 2>/dev/null || echo hold-run2-10-act4)}
NOW=$(basename "$NOWDIR")
if [ ! -f "$NOWDIR/expert.safetensors" ]; then
  say "지금의 SmolVLA 가중치가 없다: $NOWDIR"
  exit 1
fi
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
if [ -z "$USED" ] || [ "$USED" -gt "${GPU_MOST_MB:-7000}" ]; then
  say "GPU가 비지 않았다 (쓰는 메모리 ${USED:-?} MB): 시작하지 않는다. 비면 다시: bash vla_again.sh $NAME $TEACH"
  exit 2
fi

# 1. 아직 안 모은 실물 판의 밀기를 모은다 (한 대로)
FIRST=${FIRST_SET:-$BW/vla-real/many-first}
RAW=$OUT/vla-real/raw
mkdir -p "$OUT/vla-real"
if ! $RP -X utf8 $W/vla_data.py --out "$RAW" --book "$OUT/real-runs.json" --skip-in $FIRST \
  >"$OUT/vla-real/$NAME.gather.log" 2>&1; then
  say "실물 판의 밀기를 모으지 못함"
  grep -v "$F" "$OUT/vla-real/$NAME.gather.log" | tail -3
  exit 1
fi
grep -v "$F" "$OUT/vla-real/$NAME.gather.log" | tail -4 | while IFS= read -r l; do say "$l"; done

# 2. 실물 밀기 모두에 교사의 답을 붙인다
DATA=$OUT/vla-real/$NAME
SRC=$FIRST
[ -f "$RAW/dataset.json" ] && SRC="$SRC $RAW"
# shellcheck disable=SC2086
if ! $RP -X utf8 $W/vla_data.py --out "$DATA" --again --teach $SRC --relabel $Q >"$OUT/vla-real/$NAME.teach.log" 2>&1; then
  say "교사의 답을 붙이지 못함"
  grep -v "$F" "$OUT/vla-real/$NAME.teach.log" | tail -3
  exit 1
fi
grep -v "$F" "$OUT/vla-real/$NAME.teach.log" | tail -1 | while IFS= read -r l; do say "$l"; done

# 3. 지금의 SmolVLA가 배운 적 없는 판의 걸음을 맞혀 본다 (가르치기 전)
MARKS=$OUT/vla-real/$NAME-before-$NOW
mkdir -p "$MARKS"
if ! $VP -X utf8 $W/vla_fit.py marks --fresh --weights "$NOWDIR" --data "$DATA" --out "$MARKS" >"$MARKS/run.log" 2>&1; then
  say "맞혀 보기가 실패로 끝남"
  grep -v "$F" "$MARKS/run.log" | tail -3
  exit 1
fi
FRESH=$(
  $RP -X utf8 - "$MARKS/marks.json" "$NOW" "$TEACH" <<'PY'
import json
import sys

f = json.load(open(sys.argv[1], encoding="utf-8"))["fresh"]
if f:
    # 본 것을 말하는 가중치면 처음 보는 실물 그림에서 위층이 간 양을 말한 틀림도 남긴다 (믿을 읽기가 있는 걸음에서)
    above = (f.get("said") or {}).get("above_mm") or {}
    seen = ""
    if above.get("steps"):
        seen = (
            f" | 위층이 간 양을 말한 틀림 {above['mae_mm']} mm (믿을 읽기가 있는 {above['steps']}걸음."
            f" 늘 평균을 말하면 {above.get('usual_mae_mm')})"
        )
    print(
        f"가르치기 전({sys.argv[2]})이 배운 적 없는 실물 판 {len(f['games'])}개의 걸음 {f['steps']}개(밀기 {f['pushes']}개)에서"
        f" 교사({sys.argv[3]})와 같은 쪽을 고른 몫: 그만·밀기 {f['same_stop']}, 좁은 밀기·넓은 밀기·그만 {f['same_move']}{seen}"
    )
PY
)
BEFORE=
if [ -n "$FRESH" ]; then
  say "$FRESH"
  BEFORE="--before $MARKS/marks.json"
elif [ "${ALWAYS:-0}" != 1 ]; then
  say "지금의 SmolVLA($NOW)가 배운 적 없는 실물 판의 밀기가 없다: 가르치지 않는다 (그래도 가르치려면 ALWAYS=1)"
  exit 0
else
  say "지금의 SmolVLA($NOW)가 배운 적 없는 실물 판의 밀기는 없다: 교사($TEACH)의 답만 새로 붙여 가르친다"
fi

# 4. 실물 + 트윈 그림으로 다시 가르친다 (끝나면 vla_fit.py가 스스로 MLflow에 올린다. 못 올리면 여기서 실패로 끝난다)
SETS="$DATA"
for t in ${TWIN:-t2}; do
  for d in "$BW"/vla-twin/"$t"-*/; do
    [ -f "$d/dataset.json" ] && SETS="$SETS ${d%/}"
  done
done
WEIGHTS=$OUT/vla-twin
# shellcheck disable=SC2086
if ! $VP -X utf8 $W/vla_fit.py fit --data $SETS --out "$WEIGHTS" --hold run2-10 --hold-sim 5 --name $NAME \
  --steps ${STEPS:-2000} --every ${EVERY:-500} --most-held ${MOST_HELD:-300} --save \
  --view tint --keep at_mm layer index --say --say-real --see-share ${SEE_SHARE:-0.35} \
  $BEFORE >"$OUT/vla-real/$NAME.fit.log" 2>&1; then
  say "가르치기가 실패로 끝남"
  grep -v "$F" "$OUT/vla-real/$NAME.fit.log" | tail -3
  exit 1
fi
grep "그림이 없어 뺀 밀기" "$OUT/vla-real/$NAME.fit.log" | while IFS= read -r l; do say "$l"; done
NEW=hold-run2-10-$NAME
R="$WEIGHTS/$NEW/result.json"
$RP -X utf8 - "$R" "$NEW" "$(cut -c1-8 "$WEIGHTS/$NEW/mlflow_run.txt" 2>/dev/null)" "$TEACH" <<'PY' | while IFS= read -r l; do say "$l"; done
import json
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
print(
    f"다시 가르침 ({sys.argv[2]}, {d['total_s']}초, 실물 판 {len(d['real_games'])}개의 걸음 {d['learn_real_steps']}"
    f" + 트윈 걸음 {d['learn_sim_steps']}, 실물 걸음의 답은 {sys.argv[4]}, MLflow {sys.argv[3] or '안 올라감'})"
)
for side, said in (("held", "빼 둔 실물 밀기(run2-10)"), ("learn", "배운 실물 걸음")):
    s = d[side]
    stops = ""
    if side == "held":
        stops = f" (교사가 그만이라고 한 걸음 {s['told_stop_at']}, SmolVLA가 그만이라고 한 걸음 {s['guess_stop_at']})"
    print(
        f"{said} {s['steps']}걸음: 교사와 같은 쪽을 고른 몫은 그만·밀기 {s.get('same_stop')},"
        f" 좁은 밀기·넓은 밀기·그만 {s.get('same_move')}{stops}"
    )
    above = (s.get("said") or {}).get("above_mm")
    if above and above.get("steps"):
        print(
            f"{said}에서 위층이 간 양을 말한 틀림 {above['mae_mm']} mm (믿을 읽기가 있는 {above['steps']}걸음."
            f" 늘 평균을 말하면 {above.get('usual_mae_mm')})"
        )
sim = d.get("held_sim")
if sim and (sim.get("said") or {}).get("above_mm"):
    a = sim["said"]["above_mm"]
    print(
        f"빼 둔 트윈 걸음 {sim['steps']}개: 위층 틀림 {a['mae_mm']} mm, 상태만 알고 말하기보다 덜 틀린 양 {a.get('state_gain_mm')},"
        f" 바꾼 그림을 따라간 기울기 {a.get('across_slope')}"
    )
PY
if [ -z "${FOLDER:-}" ]; then
  echo "$NEW" >$B/chosen-vla.txt
  say "지금의 SmolVLA를 $NEW로 적음 (chosen-vla.txt)"
fi
