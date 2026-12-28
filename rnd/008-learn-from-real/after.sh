#!/bin/bash
# 실물 판 하나가 끝난 뒤에 치는 한 줄 (갈래 008): 배우고 → 실물에서 해 보고 → 다시 배우는 순환의 돌아오는 쪽을 끝까지 한다.
#
#   bash after.sh <판 폴더> [cycle.py after에 넘길 것: --fell 9/0, --stood ...]
#
#   1. 판 기록을 장부와 학습 기록으로 옮기고, 실물 당기기 걸음을 트윈·값 망과 견주고, 다음에 얻을 것을 다시 셈한다 (cycle.py after)
#      이어서 그 판을 한 꼴의 시도 기록으로 옮기고(ingest.py → build/008/episodes), 관절 기록을 팔 모형의 재료로 뽑아 둔다
#      (arm_motion.py read → build/008/motion-data). 사람이 따로 치지 않아도 판마다 들어온다
#   2. 요구 목록을 다시 낸다 (asks.py): 아직 안 된 줄만 보인다
#   3. 인식: 앞 판 뒤에 넣은 다시 가르치기가 끝났으면 그 모델을 받아 견준다 (vision.sh take). 그 판의 먼 보기 장에 그때의 탑
#      트윈으로 정답을 그리고(vision_again.py labels: 인식 모델을 다시 가르칠 재료다), 판에 쓰는 인식 모델이 그 정답 면을 몇 개
#      찾나 잰다 (score). 다시 가르친 인식 모델이 있으면 (build/008/vision-real/candidate.txt에 그 폴더) 같은 장에서 같이 재서
#      나란히 찍는다: 둘 다 그 판의 장을 본 적이 없다. 그 판의 먼 보기를 판 중 인식 그대로 다시 돌려, 모델마다 낸 블록을
#      트윈과도 견준다 (vision_seen.py: 정답을 그린 장은 그 장의 깊이에 맞춘 트윈과 견주고, 낸 블록으로 푼 탑 자리의 차도
#      잰다): 판에 쓰는 인식 모델을 바꿀지는 이 줄을 보고 사람이 정한다 (바꾸기는 vision.sh use,
#      되돌리기는 back). 바꾼 뒤에는 앞서 쓰던 모델(previous.txt)도 같이 재서, 바꾼 것이 맞았는지가 판마다 남는다
#      끝으로 판의 눈이 밀기마다 읽은 위층의 간 양을 층의 꼴마다 다시 낸다 (eye_layers.py: 끝면이 보이는 층만 / 그 가운데
#      서로 맞게 읽힌 층만 / 긴 옆면이 보이는 층만). 긴 옆면은 무늬가 없어 깊이가 틀리게 읽힌다 (log 12-25 저녁 "판의 눈"):
#      판의 눈을 끝면 층만 읽게 바꿀지는 판마다 남는 이 표로 정한다
#   4. 팔 모형을 다시 가르친다 (arm_motion.py fit): 이 판은 빼 두고 그 전 판들의 관절 기록으로 가르쳐, 처음 보는 이 판에서
#      팔이 간 길을 맞힌 정도를 남긴다. 다음 판 뒤에는 이 판도 재료에 든다 (build/008/motion-a/arm-<판의 때>)
#      그 실물 기록을 넣어 값 망을 다시 가르치고 견준다 (loop.sh. 바퀴 번호는 있는 값 망의 다음 번호다). 견줌의 차례는
#      실물 판과 같은 조합의 탑 48개(다음 판에 쓸지를 이 줄로 정한다: 지금 쓰는 값 망의 같은 줄이 나란히 찍힌다)
#      → 처음 보는 탑 120개 → 실물 차례·눈의 탑 48개
#      이어서 당기기의 값 망도 다시 가르친다 (pull_loop.sh): 1이 그 판에서 당긴 것을 연습과 같은 꼴로 옮겨 두었다
#      (build/008/pull-practice/real). 지금 실물 판에 쓰는 법(build/008/chosen-pull.txt)과 같은 물기 100개에서 짝으로 견준다
#   5. 그 판의 밀기 걸음 그림에 방금 가르친 값 망의 답을 붙여 SmolVLA를 다시 가르친다 (vla_again.sh): 실물 판에서 값 망이 배운
#      것이 그림을 보는 쪽으로 간다. 가르치기 전의 SmolVLA가 그 판의 처음 보는 그림에서 값 망과 같은 쪽을 고른 몫이 판마다 남는다.
#      그 판의 밀기에서 믿을 만하게 읽힌 위층의 간 양은 실물 그림을 읽는 답으로 들어간다 (12-25 밤: SmolVLA가 실물 그림에서
#      위층이 간 양을 말한 틀림을 줄인 것은 실물 밀기의 답뿐이었다)
#   6. 3이 그린 정답을 더해 인식 모델을 다시 가르치는 일을 넣는다 (vision.sh train). 넣기만 하고 기다리지 않는다: 집 PC의
#      일꾼이 GPU로 가르치고, 다음 판 뒤의 3이 받아 견준다
#   끝. 4 ~ 6을 건너뛸 때도 한다: 판 폴더를 NAS에 올리고(horilab_archive upload: 올린 파일은 건너뛰고 PC의 것은 지우지 않는다),
#      학습 폴더를 다 훑어 실물 기록이 어느 학습에 쓰였는지를 다시 적는다 (lineage.py scan → build/008/lineage/table.md).
#      어느 학습에도 안 쓰인 기록, 무엇으로 배웠는지 확인하지 못한 학습, 안 옮긴 판 폴더, NAS 목록에 없는 판이 몇 줄로 찍힌다
#      (lineage/gaps.txt). 훑으며 확인한 것은 학습 폴더에 적어 둔다: 1이 입력 파일을 다시 쓰기 전의 답이 남는다
#
# - 다른 셈이 없을 때 돌린다: 이 PC는 CPU가 12/20 넘게 차면 가르치기 걸음이 서너 배 느려진다 (log 12-25).
# - NO_UPLOAD=1이면 NAS에 올리지 않는다.
# - NO_FIT=1이면 4 ~ 6을 건너뛴다. FOLDER=<폴더>를 주면 장부와 옮긴 기록을 거기에 두고 4 ~ 6을 건너뛴다 (리허설 기록으로 돌려 볼 때).
# - 3의 정답 그리기는 CPU 일이다: 장마다 카메라 자세를 그 장의 깊이에 맞춰 고친다 (프로세스 여섯으로 나눠 돈다. 걸리는 시간은
#   log 12-25 "판 뒤에 인식도 다시 배우게"). 모델을 재는 데 GPU를 30초쯤 쓴다.
# - 4는 통째로 46분쯤이다 (12-25에 빈 PC에서 잼: 가르치기 5분, 실물 판과 같은 조합 16분, 탑 120개 18분, 실물 차례·눈 7분).
#   QUICK=1이면 다음 판에 쓸지를 정하는 줄(실물 판과 같은 조합)까지만 하고 끝낸다 (22분쯤). 남은 견줌과 당기기, 5, 6은 PC가 빌 때
#   끝에 찍힌 줄(REST=1 ... loop.sh, vla_again.sh, vision.sh train)로 잇는다.
# - 6이 넣은 일은 GPU를 75분 넘게 쓴다 (12-08의 같은 크기 학습이 74분). 그 사이에 실물 판을 띄워도 된다: 판의 묶음이 GPU를
#   붙잡아(push-tower.toml의 hold-gpu) 일꾼이 학습을 비켰다가 마지막 저장 지점부터 잇는다. 이 줄도 도는 동안 GPU를 붙잡는다
#   (아래 HOLD): 3의 재기와 5의 SmolVLA가 GPU를 쓰고, 4의 가르치기는 다른 셈과 겹치면 느려진다. 판마다 넣으면 판 수만큼 학습이
#   줄을 서므로 QUICK(다음 판을 곧 한다)이면 넣지 않고, 그날 판을 다 한 뒤에 한 번 넣는다.
# - 5는 GPU를 쓰고 27분쯤 걸린다 (2,000걸음. 12-25 밤에 같은 꼴의 학습이 1,625초). 판 폴더의 밀기는 여기서 한 번 모아 둔다
#   (build/008/vla-real/raw): 5가 끝나기 전에는 판 폴더를 지우지 않는다.
# - 트윈의 기록은 묶어 둔다 (DROP, FETCH, BASE. 아래 4의 주석): 새 값 망이 같은 트윈 기록으로 가르친 값 망(BASE)과 다른 것은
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
# 한 꼴의 시도 기록과 계보, 팔 모형의 재료를 두는 곳 (FOLDER를 주면 그 안에). LINB는 셸이 쓰는 길이다
EPI=${FOLDER:-$BW}/episodes
LIN=${FOLDER:-$BW}/lineage
LINB=${FOLDER:-$B}/lineage
JOINTS=${FOLDER:-$BW}/motion-data

# 끝에 하는 일 (머리글의 "끝")
closing() {
  mkdir -p "$LINB"
  if [ -z "${FOLDER:-}" ] && [ "${NO_UPLOAD:-0}" != 1 ]; then
    echo "$(date +%H:%M:%S) 판 폴더를 NAS에 올린다 (기록은 $B/upload.log)"
    if PYTHONPATH="$PP" $RP -X utf8 -m horilab_archive upload "$RUN" >"$B/upload.log" 2>&1; then
      grep '올렸다' "$B/upload.log"
    else
      echo "NAS에 올리지 못했다 (기록은 $B/upload.log). 다시: python -m horilab_archive upload $RUN"
    fi
    PYTHONPATH="$PP" $RP -X utf8 -m horilab_archive list --kind games --limit 5000 2>/dev/null | grep 'records/games/' >"$LINB/archive.new" &&
      mv "$LINB/archive.new" "$LINB/archive.txt"
  fi
  ARCHIVE=
  [ -f "$LINB/archive.txt" ] && ARCHIVE="--archive $LIN/archive.txt"
  echo "$(date +%H:%M:%S) 실물 기록이 어느 학습에 쓰였나 (표는 $LINB/table.md)"
  # shellcheck disable=SC2086
  if PYTHONPATH="$PP" $RP -X utf8 $W/lineage.py scan "${FOLDER:-$BW}" --episodes "$EPI" --out "$LIN" --games "$(dirname "$RUN")" $ARCHIVE >"$LINB/scan.log" 2>&1; then
    cat "$LINB/gaps.txt"
    [ -z "${FOLDER:-}" ] && PYTHONPATH="$PP" $RP -X utf8 $W/lineage.py publish "$LIN" 2>&1 | grep -v "$F" | tail -1
  else
    echo "학습 폴더를 훑지 못했다: $LINB/scan.log"
  fi
}

# 이 줄이 도는 동안 집 PC 일꾼의 GPU 일(앞 판 뒤에 6이 넣은 인식 모델 학습)을 비켜 둔다. 비킨 학습은 시도 수에 세지 않고 마지막
# 저장 지점부터 잇는다 (horilab_pipeline.gpu). 깃발 파일을 지우면 풀린다 (끝나거나 6 앞에서). 이 줄이 죽어 깃발이 남아도 세 시간
# 뒤에는 스스로 풀린다. 가상환경의 python.exe는 진짜 파이썬을 자식으로 띄워서, 프로세스를 죽여서 푸는 길은 쓰지 않는다
HOLD=$B/after.hold
release() { rm -f "$HOLD"; }
if [ -z "${FOLDER:-}" ]; then
  date >"$HOLD"
  trap release EXIT
  PYTHONPATH="$PP" $RP -X utf8 -c '
import sys, time
from pathlib import Path
from horilab_pipeline.gpu import hold_gpu
flag = Path(sys.argv[1])
hold_gpu("판 뒤 다시 배우기", stop=lambda: not flag.exists() or time.time() - flag.stat().st_mtime > 3 * 3600)
' "$BW/after.hold" >/dev/null 2>&1 &
fi

echo "$(date +%H:%M:%S) 1. 판 기록 옮기기: $RUN"
# shellcheck disable=SC2086
PYTHONPATH="$PP" $RP -X utf8 $W/cycle.py after "$RUN" "$@" ${FOLDER:+--folder "$FOLDER"} >"$LOG" 2>&1
code=$?
grep -v "$F" "$LOG"
if [ $code != 0 ]; then
  echo "판 기록을 옮기지 못했다 (코드 $code): 위의 글대로 --fell <층/자리>나 --stood를 붙여 다시 친다"
  exit 1
fi
echo "$(date +%H:%M:%S) 1. 한 꼴의 시도 기록으로 옮긴다 ($EPI)"
PYTHONPATH="$PP" $RP -X utf8 $W/ingest.py run "$RUN" --out "$EPI" 2>&1 | grep -v "$F" | tail -3
echo "$(date +%H:%M:%S) 1. 관절 기록을 팔 모형의 재료로 뽑는다 ($JOINTS. 이미 뽑은 판은 건너뛴다)"
PYTHONPATH="$PP" $RP -X utf8 $W/arm_motion.py read "$RUN" --out "$JOINTS" 2>&1 | grep -v "$F" | tail -1

echo "$(date +%H:%M:%S) 2. 아직 안 된 요구"
PYTHONPATH="$PP" $RP -X utf8 $W/asks.py 2>&1 | grep -v "$F" | grep '안 됨' | cut -d'|' -f2,4 | cut -c1-330

VIS=${FOLDER:-$B}/vision-real
mkdir -p "$VIS"
if [ -z "${FOLDER:-}" ] && [ -f "$B/vision-real/train.json" ]; then
  echo "$(date +%H:%M:%S) 3. 인식: 앞서 넣은 다시 가르치기가 끝났으면 그 모델을 받아 견준다 (아직이면 넘어간다)"
  bash $W/vision.sh take | grep "정답 면\|같은 면끼리\|후보로\|받지 못했다\|이미 받아\|다른 데이터셋\|견줄 판"
fi
echo "$(date +%H:%M:%S) 3. 인식: 이 판의 먼 보기 장에 탑 트윈으로 정답을 그린다 (기록은 $VIS/after.log)"
PYTHONPATH="$PP" $RP -X utf8 $W/vision_again.py labels "$RUN" --out "$VIS" >"$VIS/after.log" 2>&1
grep -v "$F" "$VIS/after.log" | sed 's/ → .*//'
BUNDLE=$VIS/$(basename "$RUN")
# 재는 모델: (앞서 쓰던 것,) 판에 쓰는 것(, 후보). 이웃한 둘끼리 짝지어 견준다
MODELS="--model $ROOT/models/far-view"
[ -s "$B/vision-real/previous.txt" ] && MODELS="--model $(cat "$B/vision-real/previous.txt") $MODELS"
[ -s "$B/vision-real/candidate.txt" ] && MODELS="$MODELS --model $(cat "$B/vision-real/candidate.txt")"
if [ -f "$BUNDLE/index.json" ] && grep -q '"name"' "$BUNDLE/index.json"; then
  # shellcheck disable=SC2086
  PYTHONPATH="$PP" $RP -X utf8 $W/vision_again.py score "$BUNDLE" $MODELS >"$VIS/score.log" 2>&1
  FOUND=$(grep "정답 면\|같은 면끼리" "$VIS/score.log")
  if [ -n "$FOUND" ]; then echo "$FOUND"; else echo "인식 모델을 재지 못했다: $VIS/score.log"; fi
fi
# 같은 판의 먼 보기를 판 중 인식 그대로 다시 돌려, 모델마다 낸 블록을 그때의 탑 트윈과 견준다 (vision_seen.py). 인식 모델을
# 바꿔도 되는지는 이 줄로 본다: 조각을 더 찾아도 블록 꼴의 상자가 안 되면 판에는 없는 것과 같고, 없는 블록을 내면 판을 막는다.
# 방금 그린 정답 묶음(--bundles)을 줘서, 정답을 그린 장은 그 장의 깊이에 맞춘 트윈과 견주고 블록으로 푼 탑 자리의 차도 잰다
# shellcheck disable=SC2086
PYTHONPATH="$PP" $RP -X utf8 $W/vision_seen.py "$RUN" $MODELS --params $WT/params --bundles "$VIS" --out "$BUNDLE/seen.json" >"$VIS/seen.log" 2>&1
SEEN=$(grep "블록 .*개를 냄\|같은 트윈 블록끼리" "$VIS/seen.log" | grep -v "^판 1개 모두")
if [ -n "$SEEN" ]; then echo "$SEEN"; else echo "판 중 인식을 다시 돌리지 못했다 (온전한 탑의 먼 보기가 없으면 그렇다): $VIS/seen.log"; fi
# 판의 눈이 밀기마다 읽은 위층의 간 양을 층의 꼴마다 다시 낸다. 판 기록(걸음마다 블록별로 읽은 간 양)을 읽기만 한다
PYTHONPATH="$PP" $RP -X utf8 $W/eye_layers.py "$RUN" >"$VIS/eye.log" 2>&1
EYE=$(grep '^|' "$VIS/eye.log")
if [ "$(echo "$EYE" | wc -l)" -gt 2 ]; then echo "$EYE"; else echo "밀기의 눈 기록이 없다 (밀기까지 가지 않은 판이면 그렇다): $VIS/eye.log"; fi

if [ "${NO_FIT:-0}" = 1 ] || [ -n "${FOLDER:-}" ]; then
  echo "$(date +%H:%M:%S) 다시 배우기는 건너뛴다"
  closing
  exit 0
fi
# 팔 모형: 이 판을 빼 두고 그 전 판들의 관절 기록으로 다시 가르친다. 빼 둔 판에서 잰 것이 처음 보는 판을 맞힌 정도다.
# 12-23까지의 13판으로 47초가 걸렸다 (GPU). 이미 가르친 판은 건너뛴다
GAME=$(basename "$RUN")
ARM=arm-${GAME:0:19}
if [ -f "$B/motion-data/$GAME.npz" ] && [ ! -f "$B/motion-a/$ARM/motion.json" ]; then
  echo "$(date +%H:%M:%S) 4. 팔 모형 다시 배우기: $ARM (이 판은 빼 두고 맞혀 본다. 기록은 $B/motion-a/$ARM.log)"
  PYTHONPATH="$PP" $RP -X utf8 $W/arm_motion.py fit $BW/motion-data --out $BW/motion-a/$ARM --name $ARM --hold "$GAME" >"$B/motion-a/$ARM.log" 2>&1 ||
    echo "팔 모형을 가르치지 못했다: $B/motion-a/$ARM.log"
  [ -f "$B/motion-a/$ARM/motion.json" ] && $RP -X utf8 $W/arm_motion.py said $BW/motion-a/$ARM
fi
# 바퀴 번호는 cycle.py의 next_round와 같은 셈이다: 가르치기를 끝낸(fit.json이 있는) v<번호>의 가장 큰 것 다음
LAST=$(ls $B/extract-fit/v*/fit.json 2>/dev/null | sed -E 's#.*/v([0-9]+)[^/]*/fit\.json#\1#' | sort -n | tail -1)
N=$((${LAST:-0} + 1))
# 눈: 새 값 망은 지금 쓰는 값 망과 같은 눈으로 가르친다. 판 프로그램은 값 망이 배운 눈으로 위층을 읽어 준다 (끝면이 보이는 층만 /
# 위층 모두: q.npz의 ends). 견줄 값 망(BASE)도 같은 눈의 것이라야 새 값 망과 다른 것이 실물 판의 기록뿐이다
ENDS=$($RP -X utf8 -c "import sys, numpy as np; z = np.load(sys.argv[1]); print('--ends' if 'ends' in z.files and bool(z['ends']) else '')" \
  $BW/extract-fit/$(cat $B/chosen-fit.txt)/q.npz) || {
  echo "지금 쓰는 값 망을 읽지 못했다: $B/chosen-fit.txt"
  exit 1
}
# 휨이 끝까지 안 읽히는 트윈 시도를 섞는 몫도 지금 쓰는 값 망과 같게 한다 (12-27 실물 판의 둘째 도구 차례는 표식을 못 읽었다)
BLIND=$($RP -X utf8 -c "import json, sys; v = json.load(open(sys.argv[1], encoding='utf-8')).get('blind_share', 0.0); print(f'--blind {v}' if v else '')" \
  $BW/extract-fit/$(cat $B/chosen-fit.txt)/fit.json)
# 물기부터는 실물 판 프로그램이 당긴 끝으로 배웠으면(--pulled, 다시 당긴 끝을 적은 폴더) 새 값 망도 그렇게 배운다
PULLED=$($RP -X utf8 -c "import json, sys; v = json.load(open(sys.argv[1], encoding='utf-8'))['args'].get('pulled') or []; print(' '.join(['--pulled', *v]) if v else '')" \
  $BW/extract-fit/$(cat $B/chosen-fit.txt)/fit.json)
echo "$(date +%H:%M:%S) 4. 다시 배우기: v$N (지금 쓰는 값 망 $(cat $B/chosen-fit.txt)${ENDS:+, 위층은 끝면이 보이는 층만으로 읽는다}, 기록은 $B/loop-v$N.log)"
# 되풀이 25: 같은 기록에서 60과 견줘 나쁘지 않고(탑 120개: 29 / 36 / −0.373 대 32 / 40 / −0.426, 29 / 43 / −0.470) 가르치기가
# 짧다 (시도 14,570개로 25는 10분, 60은 31 ~ 40분이었다. 아래처럼 묶어 둔 기록 6,601개로는 4분 33초. log 12-25 "값 망 고르기")
# 트윈의 기록은 v5-noq4·v5-noq4b와 같게 묶어 둔다 (지문이 같다):
#   FETCH=0: 다른 PC가 그 뒤에 모은 판은 여기서 가져오지 않는다 (같은 탑에서 따로 견준 뒤에 넣는다)
#   DROP=extract-q4: v4가 스스로 둔 판을 넣어 가르친 값 망 셋은 v4보다 뚜렷이 더 떨어뜨렸고(짝 견줌 0.01 밑), 뺀 v5-noq4는
#     v4와 갈리지 않았다 (0.10). 까닭은 모른다 (log 12-25 "기록이 늘자 값 망이 더 떨어뜨린다")
#   BASE: 같은 트윈 기록에 실물 판만 뺀 값 망. 새 값 망을 지금 쓰는 값 망과 이것 둘 다와 짝지어 견준다. 끝면 층만 읽는 눈이면
#     같은 기록을 그 눈으로 가르친 v5-noq4b-ends다 (log 12-26 새벽)
DROP=${DROP-extract-q4} FETCH=${FETCH:-0} BASE=${BASE-v5-noq4b${ENDS:+-ends}} EYES=real GATHER=0 JOBS=${JOBS:-10} UNTIL=${QUICK:+4b} \
  bash $W/loop.sh $N --real $BW/real_tries.json --procs 5 --threads 1 --rounds 25 $ENDS $BLIND $PULLED >$B/loop-v$N.log 2>&1
grep -v "$F" $B/loop-v$N.log | grep "\[v$N\]" | sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
echo "$(date +%H:%M:%S) 값 망 쪽 끝: 표는 $B/loop.md"
PULLS="bash $W/pull_loop.sh pull-v$N"
if [ -n "${QUICK:-}" ]; then
  echo "$(date +%H:%M:%S) 당기기 다시 배우기는 건너뜀 (QUICK). PC가 빌 때: $PULLS"
else
  echo "$(date +%H:%M:%S) 당기기도 다시 배운다: pull-v$N (연습에 이 판에서 당긴 것이 들었다. 기록은 $B/pull-fit/pull-v$N.log)"
  JOBS=${JOBS:-10} $PULLS 2>&1 | grep -v "$F"
fi

# 교사는 방금 가르친 값 망이다: 이 판의 실물 끝을 본 값 망은 이것뿐이다. SmolVLA는 실물 판에서 아직 밀지 않으므로, 이 값 망을
# 다음 판에 안 쓰기로 해도 판을 망치지 않는다 (그때는 쓰기로 한 값 망의 이름으로 아래 줄을 다시 친다)
AGAIN="bash $W/vla_again.sh real-v$N v$N"
VTRAIN="bash $W/vision.sh train"
if [ -n "${QUICK:-}" ]; then
  echo "$(date +%H:%M:%S) 5. SmolVLA 다시 가르치기는 건너뜀 (QUICK). PC와 GPU가 빌 때: $AGAIN"
  echo "$(date +%H:%M:%S) 6. 인식 모델 다시 가르치기도 건너뜀 (QUICK). 오늘 판을 다 한 뒤에: $VTRAIN"
  closing
  exit 0
fi
echo "$(date +%H:%M:%S) 5. SmolVLA 다시 가르치기: 이 판의 밀기 걸음 그림에 v$N의 답을 붙인다 (기록은 $B/vla-real/real-v$N.*.log)"
$AGAIN 2>&1 | grep -v "$F" | sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
code=${PIPESTATUS[0]}
if [ "$code" = 2 ]; then
  echo "GPU가 비면 다시: $AGAIN"
elif [ "$code" != 0 ]; then
  echo "SmolVLA 다시 가르치기가 실패로 끝남 (코드 $code). 값 망 쪽 결과는 그대로다. 다시: $AGAIN"
fi

echo "$(date +%H:%M:%S) 6. 인식 모델 다시 가르치기: 이 판의 정답을 더해 일을 넣는다 (집 PC의 일꾼이 GPU로 가르친다. 다음 판 뒤에 받아 견준다)"
release # GPU 붙잡기를 풀어야 일꾼이 넣은 일을 잡는다
$VTRAIN
code=$?
if [ "$code" != 0 ]; then
  echo "인식 모델 다시 가르치기를 넣지 못함 (코드 $code). 다시: $VTRAIN"
fi
closing
echo "$(date +%H:%M:%S) 끝"
