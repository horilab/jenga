#!/bin/bash
# 인식 모델(먼 보기 분할)을 실물 판의 장으로 다시 가르치는 쪽 (갈래 008, vision_again.py를 008의 꾸러미 길로 부른다).
#
#   bash vision.sh train     # 실물 판의 정답 묶음(build/008/vision-real/<판>)을 더해 다시 가르치는 일을 파이프라인에 넣는다
#   bash vision.sh take      # 그 일이 끝난 모델을 받아, 가르칠 때 넣지 않은 판의 장에서 판에 쓰는 모델과 견준다
#   bash vision.sh use [<모델 폴더>]   # 판에 쓰는 모델(models/far-view)을 바꾼다. 폴더를 안 주면 후보(take가 적은 것)다
#   bash vision.sh back      # 앞서 쓰던 모델로 되돌린다
#   bash vision.sh labels <판 폴더…> --out <폴더> | score <정답 묶음…> --model <모델 폴더>   # 그대로 넘긴다
#
# - 판 뒤에는 after.sh가 부른다: 3단계 앞에서 take(앞 판 뒤에 넣은 일이 끝났으면 받아 견준다), 끝에서 train.
# - train은 넣기만 하고 기다리지 않는다. 집 PC의 일꾼이 GPU로 가르친다 (12-08의 같은 크기 학습이 74분). 그동안 실물 판을
#   띄워도 된다: 판의 묶음이 GPU를 붙잡아(push-tower.toml의 hold-gpu) 일꾼이 학습을 비켰다가 마지막 저장 지점부터 잇는다.
# - take는 GPU를 30초쯤 쓴다. 넣은 일이 아직 안 끝났으면 받지 못했다고 하고 코드 1로 끝난다.
# - train과 take는 판에 쓰는 모델(models/far-view)을 바꾸지 않는다. 바꾸는 것은 견준 숫자를 보고 정한 뒤의 use뿐이다: 쓰던
#   것은 옆에 models/far-view-<지문>으로 남고(back으로 되돌린다), 판 뒤의 after.sh가 그 판의 새 장에서 둘을 나란히 잰다.
#   판이 도는 동안에는 치지 않는다 (인식 모듈은 뜰 때 모델을 한 번 읽는다).
set -u
ROOT=/d/Study/horilab/jenga
WT=$ROOT/build/wt/008-learn-from-real
W=$WT/rnd/008-learn-from-real
BW=D:/Study/horilab/jenga/build/008
RP=$ROOT/.venv/Scripts/python.exe
export PYTHONUTF8=1 MLFLOW_DISABLE_AGENT_HINT=1
PP=$(ls -d $WT/base/*/src $WT/modules/*/src | sed 's#^/d/#D:/#' | tr '\n' ';')
DO=${1:?labels | score | train | take | use | back}
shift
case $DO in
  train) set -- --bundles $BW/vision-real "$@" ;;
  take) set -- --bundles $BW/vision-real --base D:/Study/horilab/jenga/models/far-view "$@" ;;
  use) set -- --bundles $BW/vision-real --live D:/Study/horilab/jenga/models/far-view "$@" ;;
  back)
    DO=use
    set -- --bundles $BW/vision-real --live D:/Study/horilab/jenga/models/far-view --back
    ;;
esac
# 집 안 주소가 찍힌 줄은 내지 않는다
PYTHONPATH="$PP" $RP -X utf8 $W/vision_again.py "$DO" "$@" 2>&1 | grep -v 'View \|http' |
  sed 's/[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}\.[0-9]\{1,3\}/<addr>/g'
exit "${PIPESTATUS[0]}"
