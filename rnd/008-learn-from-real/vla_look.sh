#!/usr/bin/env bash
# SmolVLA가 그림에서 읽는지 견준다: 같은 기록으로 후보들을 차례로 가르치고 (그래픽카드는 한 번에 하나), 빼 둔 걸음의 표를 짝지어 견준다.
#
#   bash vla_look.sh <이름 머리> <걸음 수> <후보> [후보 ...]
#
# 후보 (셋 다 같은 기록, 같은 빼 둔 걸음):
#   color  컬러 그림 + 가린 상태(밀대가 간 깊이, 휨, 층, 칸만) + 본 것 말하기
#   tint   밀기 시작 뒤로 달라진 깊이를 입힌 그림 + 가린 상태 + 본 것 말하기
#   sight  tint에서 휨까지 가린 것 (밀대가 간 깊이, 층, 칸만). tint는 실물에서 위층이 간 양을 그림이 아니라 휨으로 짐작했다
#          (12-25 밤: 칠을 다 지운 그림에도 같은 값을 말하고, 휨을 0.05로 주면 그림을 읽는다. `log.md`)
#   full   컬러 그림 + 상태 다 (눈이 깊이에서 읽은 숫자까지), 움직임만 (지금 판 뒤에 가르치는 꼴: 견줄 바탕)
#   끝에 +real을 붙이면(tint+real) 실물 걸음에서도 본 것을 가르친다. 답은 눈의 읽기인데, 위층·아래층은 믿을 읽기만 쓴다
#   (끝면이 보이는 층 가운데 블록들이 서로 맞게 읽힌 층: `vla_data.sure_of`. 실물 재료의 meta에 sure가 있을 때. 없는 걸음은 안 가르친다)
#
# 재료: 실물 build/008/vla-real/$REAL (기본 tint-v4: 12-23의 여섯 밀기에 v4의 답) + 트윈 build/008/vla-twin/$TWIN-* (기본 t1:
# `vla_tint.sh`가 그린 것. 머리를 여럿 적으면 다 넣는다: TWIN="t2 see2"는 물리로 나온 밀기와 본 것 연습을 같이 가르친다).
# 실물 run2-10과 트윈의 탑 다섯에 하나를 빼 둔다. 결과는 build/008/vla-look/hold-run2-10-<이름 머리>-<후보>/
# (끝나면 `vla_fit.py`가 스스로 MLflow에 올린다). 이미 끝난 후보(result.json이 있다)는 건너뛴다. 끝에 후보를 둘씩 짝지어 견준 것을
# build/008/vla-look/<이름 머리>.compare.json에 쓴다.
# MORE에 `vla_fit.py fit`에 더 줄 인자를 적는다 (예: MORE="--real-share 0.1").
set -u
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
BW=D:/Study/horilab/jenga/build/008
RP=$ROOT/.venv/Scripts/python.exe           # 표 견주기 (numpy)
VP=$ROOT/build/vla/.venv/Scripts/python.exe # SmolVLA (torch, lerobot)
HEAD=${1:?이름 머리}
STEPS=${2:?걸음 수}
shift 2
OUT=$BW/vla-look
mkdir -p "$OUT"
SETS="$BW/vla-real/${REAL:-tint-v4}"
for t in ${TWIN:-t1}; do
  for d in "$BW"/vla-twin/"$t"-*/; do
    [ -f "$d/dataset.json" ] && SETS="$SETS ${d%/}"
  done
done
echo "$(date +%H:%M:%S) 재료: $SETS" | tee -a "$OUT/$HEAD.log"

for WHO in "$@"; do
  NAME=$HEAD-$WHO
  DIR=$OUT/hold-run2-10-$NAME
  if [ -f "$DIR/result.json" ]; then
    echo "$(date +%H:%M:%S) $WHO: 이미 끝났다" | tee -a "$OUT/$HEAD.log"
    continue
  fi
  KIND=${WHO%+real}
  SAY="--say"
  [ "$KIND" != "$WHO" ] && SAY="$SAY --say-real"
  HIDE="--keep at_mm flex_mm layer index $SAY"
  case $KIND in
    color) LOOK="--view wrist $HIDE" ;;
    tint) LOOK="--view tint $HIDE" ;;
    sight) LOOK="--view tint --keep at_mm layer index $SAY" ;;
    full) LOOK="--view wrist" ;;
    *)
      echo "모르는 후보: $WHO" | tee -a "$OUT/$HEAD.log"
      exit 2
      ;;
  esac
  echo "$(date +%H:%M:%S) $WHO: 가르친다 ($STEPS걸음)" | tee -a "$OUT/$HEAD.log"
  # shellcheck disable=SC2086
  $VP -X utf8 $W/vla_fit.py fit --data $SETS --out "$OUT" --hold run2-10 --hold-sim 5 --name "$NAME" \
    --steps "$STEPS" --every "${EVERY:-500}" --most-held "${MOST_HELD:-300}" --save $LOOK ${MORE:-} >"$OUT/$NAME.log" 2>&1
  code=$?
  echo "$(date +%H:%M:%S) $WHO: 끝 코드 $code" | tee -a "$OUT/$HEAD.log"
  [ $code -ne 0 ] && exit $code
done

# 후보를 둘씩 짝지어 견준다 (같은 걸음에서 그만·밀기를 답과 같게 고른 걸음)
{
  echo "["
  first=1
  for A in "$@"; do
    for B in "$@"; do
      [ "$A" \< "$B" ] || continue
      [ $first -eq 1 ] || echo ","
      first=0
      $RP -X utf8 $W/vla_marks.py compare "$OUT/hold-run2-10-$HEAD-$A" "$OUT/hold-run2-10-$HEAD-$B"
    done
  done
  echo "]"
} >"$OUT/$HEAD.compare.json"
echo "$(date +%H:%M:%S) 견줌 → $OUT/$HEAD.compare.json" | tee -a "$OUT/$HEAD.log"
