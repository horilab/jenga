#!/bin/bash
# 사람이 지켜보지 않아도 배우는 고리가 이어 돌게 하는 줄 셋 (갈래 008). 줄마다 따로 띄운다 (나란히 돌아도 된다).
#
#   bash night.sh value <첫 바퀴> <끝 바퀴>          # 값 망: loop.sh를 바퀴마다 (SmolVLA가 둔 판과 실물 판의 밀기도 기록에 든다)
#   bash night.sh vla <첫 바퀴 k> <끝 바퀴>          # SmolVLA: act<k>가 트윈에서 민 판 모으기 → 그 걸음에 값 망의 답 붙이기(d<k>)
#                                                    #   → act<k+1> 가르치기 → 견줄 탑 첫 40개에서 견주기
#   bash night.sh motion <이름> <follow> <shake> ...  # 팔 움직임 정책: (이름, 따라가기 몫, 떨림 벌점) 셋씩 차례로
#
# - 멈추기: build/008/night.stop 파일을 만들면 지금 걸음이 끝난 뒤 멈춘다 (실물 판 전에는 이 PC의 뒤 작업을 멈춘다).
# - 이미 끝난 걸음(결과 파일이 있는 것)은 건너뛴다: 끊긴 뒤 같은 명령으로 다시 띄우면 이어 간다.
# - SmolVLA 학습은 vla 줄에서만 하므로 한 번에 하나다 (그래픽카드 12 GB).
# - 밀기 밖의 단계를 고르고 답을 붙이는 값 망은 TEACH(기본 v2)로 고정한다: SmolVLA 바퀴끼리 같은 잣대로 견주려는 것이다.
# - 일꾼 수: 값 망 견주기 JOBS(기본 8), SmolVLA 판 VJOBS(기본 8). 셋을 나란히 돌려도 논리 CPU 16 안이다.
set -u
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
RP=$ROOT/.venv/Scripts/python.exe           # 학습과 기록
VP=$ROOT/build/vla/.venv/Scripts/python.exe # SmolVLA
TEACH=${TEACH:-v2}
Q=$BW/extract-fit/$TEACH/q.npz
export PYTHONUTF8=1 HF_HUB_OFFLINE=1
say() { echo "$(date +%H:%M:%S) [$KIND] $*"; }
stop() { [ -f $B/night.stop ] && say "night.stop이 있어 멈춘다" && exit 0; }
act() { if [ "$1" = 1 ]; then echo act; else echo "act$1"; fi; }

KIND=$1
shift
case $KIND in
value)
  for n in $(seq "$1" "$2"); do
    stop
    say "바퀴 $n 시작"
    # 실물 판의 밀기 기록(real_judge.py tries가 쓴 파일)이 있으면 같이 배운다
    REAL=
    [ -f $B/real_tries.json ] && REAL="--real $BW/real_tries.json"
    # shellcheck disable=SC2086
    GATHER=${GATHER:-1} JOBS=${JOBS:-8} bash $W/loop.sh "$n" $REAL >$B/loop-$n.log 2>&1
    say "$(tail -1 $B/loop-$n.log)"
  done
  ;;
vla)
  for k in $(seq "$1" "$2"); do
    NOW=$BW/vla-twin/hold-run2-10-$(act "$k")
    NEXT=$(act $((k + 1)))
    stop
    if [ ! -f $B/extract-vla$k/desktop/summary.json ]; then
      say "바퀴 $k: $(act "$k")가 트윈에서 미는 판 40개"
      bash $W/vla_round.sh $NOW $Q $((4900000 + k * 100000)) 40 $BW/extract-vla$k/desktop ${VJOBS:-8} >$B/extract-vla$k.log 2>&1
      say "$(grep '둘 넘게' $B/extract-vla$k/desktop/show.txt | tail -1)"
    fi
    stop
    if [ ! -f $B/vla-twin/d$k/dataset.json ]; then
      say "바퀴 $k: 그 걸음에 $TEACH의 답을 붙인다"
      $RP -X utf8 $W/vla_twin.py write $BW/extract-vla$k --views $BW/wrist_views.json --dark $BW/vla-twin \
        --out $BW/vla-twin/d$k --who vla --relabel $Q >$B/vla-twin/d$k.log 2>&1
      say "$(tail -1 $B/vla-twin/d$k.log)"
      # 답을 못 붙였으면 멈춘다: 그대로 넘어가면 앞 바퀴와 같은 재료로 다시 배운다 (12-24 밤에 두 바퀴가 그렇게 돌았다)
      [ -f $B/vla-twin/d$k/dataset.json ] || { say "d$k를 못 만들어 멈춘다"; exit 1; }
    fi
    stop
    if [ ! -f $B/vla-twin/hold-run2-10-$NEXT/expert.safetensors ]; then
      say "바퀴 $k: $NEXT 가르치기 (실물 + 트윈 v1 + d1 ~ d$k)"
      DATA="$BW/vla-a/dataset $BW/vla-twin/v1"
      for j in $(seq 1 "$k"); do DATA="$DATA $BW/vla-twin/d$j"; done
      # shellcheck disable=SC2086
      $VP -X utf8 $W/vla_fit.py fit --data $DATA --out $BW/vla-twin --hold run2-10 --name $NEXT --steps 600 --save \
        >$B/vla-twin/$NEXT-run2-10.log 2>&1
      say "$(grep -c . $B/vla-twin/$NEXT-run2-10.log)줄, 실행 $(cut -c1-8 $B/vla-twin/hold-run2-10-$NEXT/mlflow_run.txt 2>/dev/null)"
    fi
    stop
    if [ ! -f $B/extract-eval/vla-$NEXT/summary.json ]; then
      say "바퀴 $k: $NEXT를 견줄 탑 첫 40개에서"
      bash $W/vla_round.sh $BW/vla-twin/hold-run2-10-$NEXT $Q 900000 40 $BW/extract-eval/vla-$NEXT ${VJOBS:-8} \
        >$B/extract-eval/vla-$NEXT.log 2>&1
      say "$(grep '둘 넘게' $B/extract-eval/vla-$NEXT/show.txt | tail -1)"
    fi
  done
  ;;
motion)
  while [ $# -ge 3 ]; do
    stop
    if [ ! -f $B/motion-b/$1/motion.json ]; then
      say "$1: 따라가기 몫 $2, 떨림 벌점 $3"
      $RP -X utf8 $W/arm_motion.py learn $BW/motion-b/model-1 $BW/motion-servo-data --out $BW/motion-b/$1 --name servo-$1 \
        --iterations 120 --every 10 --follow "$2" --shake "$3" --init $BW/motion-b/clone-1 --warm 5 >$B/motion-b-$1.log 2>&1
      say "$(grep -v 'View ' $B/motion-b-$1.log | tail -1 | cut -c1-200)"
    fi
    shift 3
  done
  ;;
*)
  echo "모르는 줄: $KIND"
  exit 1
  ;;
esac
say "끝"
