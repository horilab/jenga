#!/bin/bash
# 배우는 고리 한 바퀴 (갈래 008, 빼기 환경의 값 망).
#
#   모은 판 가져오기 → 값 망 다시 가르치기(끝나면 스스로 MLflow에 올린다) → 12-23 실물 밀기 여섯에 대 보기
#   → 다른 PC들이 새 정책으로 모으게 바꾸기 → (EYES=real이면) 실물 판과 같은 조합으로 탑 48개에서 견주기
#   → 처음 보는 탑 120개에서 견주기(MLflow에 덧붙임) → 표에 한 줄
#
#   bash loop.sh <바퀴 번호> [extract_fit.py fit에 더 넘길 것...]
#   TAG=t70 GATHER=0 bash loop.sh 2 --tau 0.7     # 같은 바퀴의 다른 설정: 이름은 v2-t70, 다른 PC는 그대로 둔다
#   EYES=real GATHER=0 bash loop.sh 5 ...         # 바로 문 시도의 당기기를 실물 판 프로그램의 눈으로 읽어 배우고(senses.Senses),
#                                                 # 그 차례와 눈으로 도는 탑 48개에서도 견준다 (extract-eval/<이름>-sr,
#                                                 # 실물 판과 같은 조합은 extract-eval/tap6-<이름>-program)
#   DROP='extract-q4' bash loop.sh 6 ...          # 이 정규식에 걸리는 기록 폴더는 빼고 가르친다
#   FETCH=0 bash loop.sh 6 ...                    # 다른 PC에서 가져오지 않는다: 이 PC에 있는 기록 그대로 가르친다
#   BASE=v5-noq4b bash loop.sh 6 ...              # 지금 쓰는 값 망 말고 이 값 망과도 같은 탑끼리 짝지어 견준다
#   UNTIL=4b EYES=real bash loop.sh 6 ...         # 실물 판과 같은 조합의 견줌(다음 판에 쓸지를 정하는 줄)까지만 하고 끝낸다
#   REST=1 EYES=real bash loop.sh 6               # 가르치기는 건너뛰고 남은 견줌만 잇는다 (끝난 조각은 다시 두지 않는다)
#   REST=1 MORE=1 UNTIL=4b EYES=real bash loop.sh 6   # 실물 판과 같은 조합을 다른 탑 72개에서 더 두고(23 ~ 25분) 합친 120개로 짝 견줌
#
# 견줄 탑(씨앗 900000 ~ 900119)은 모으기에 쓰지 않는다. 다른 PC의 씨앗은 바퀴마다 다르다.
set -u
N=$1
shift
NAME=v$N${TAG:+-$TAG}
ROOT=/d/Study/horilab/jenga
W=$ROOT/build/wt/008-learn-from-real/rnd/008-learn-from-real
B=$ROOT/build/008
BW=D:/Study/horilab/jenga/build/008
PY=$B/speed/.venv4/Scripts/python.exe # 물리 (MuJoCo)
RP=$ROOT/.venv/Scripts/python.exe     # 학습과 기록
CODE=build/wt/008-learn-from-real/rnd/008-learn-from-real/extract.py
F='pq.html\|upgraded\|store now\|post-quantum'
export PYTHONUTF8=1
say() { echo "$(date +%H:%M:%S) [$NAME] $*"; }

if [ "${REST:-0}" = 1 ]; then
  if [ ! -f $B/extract-fit/$NAME/q.npz ]; then
    say "값 망이 없다: REST 없이 먼저 돌린다"
    exit 1
  fi
  say "가르치기는 건너뛰고 남은 견줌만 잇는다"
else
  # 1. 가져오기 (꺼진 PC는 건너뛴다)
  # extract-a는 돌림판을 넣기 전의 연습 판, extract-t0은 돌림판이 든 환경의 연습 판, extract-q<k>는 k째 정책이 둔 판이다
  # extract-s0과 extract-sq는 옆에서 보지 않고 바로 무는 판이다 (실물 판 프로그램의 차례, straight.sh가 이 PC에서 모은다)
  # extract-sr은 바로 물고 당기기를 실물 판 프로그램의 눈으로 읽으며 둔 판이다 (노트북, build/008/run-straight.cmd)
  if [ "${FETCH:-1}" = 1 ]; then
    for h in macbook laptop; do
      bash $W/fetch.sh $h extract-a $B/extract-a/$h
      bash $W/fetch.sh $h extract-t0 $B/extract-t0/$h
      bash $W/fetch.sh $h extract-sr $B/extract-sr/$h
      for k in $(seq 1 $((N - 1))); do bash $W/fetch.sh $h extract-q$k $B/extract-q$k/$h; done
    done
  fi
  DATA=$(ls -d $B/extract-a/*/ $B/extract-t[0-9]*/*/ $B/extract-q*/*/ $B/extract-vla*/*/ $B/extract-demo/*/ $B/extract-s0/*/ $B/extract-sq/*/ $B/extract-sr/*/ 2>/dev/null | while read -r d; do
    ls "$d" | grep -q '^part-.*npz$' && echo "${d%/}" | grep -v -E "${DROP:-^$}" | sed 's#^/d/#D:/#'
  done)
  say "기록 폴더 $(echo "$DATA" | wc -l)곳${DROP:+ (빼 둔 것: $DROP)}$([ "${FETCH:-1}" = 1 ] || echo ' (다른 PC에서 가져오지 않음)')"

  # 2. 가르치기: 끝나면 extract_fit.py가 스스로 MLflow에 올린다. 못 올리면 여기서 실패로 끝난다
  mkdir -p $B/extract-fit
  if ! $RP -X utf8 $W/extract_fit.py fit $DATA --out $BW/extract-fit/$NAME --name $NAME-iql --how iql --rounds 60 \
    --jobs 6 --threads 6 ${EYES:+--eyes $EYES} "$@" >$B/extract-fit/$NAME.log 2>&1; then
    say "학습이 실패로 끝남"
    tail -3 $B/extract-fit/$NAME.log
    exit 1
  fi
  say "$(tail -2 $B/extract-fit/$NAME.log | grep -v View | tail -1)"

  # 3. 실물 밀기 여섯의 읽기에 대 보기 (같은 실행에 덧붙는다)
  $RP -X utf8 $W/extract_fit.py real $BW/extract-fit/$NAME/q.npz $BW/real_drive.json >$B/extract-fit/$NAME.real.txt 2>&1
  say "$(grep '실물과 같은 쪽' $B/extract-fit/$NAME.real.txt)"

  # 4. 다른 PC들이 이 정책으로 모으게 바꾼다 (거의 그대로 고르는 쪽과 더 헤매는 쪽)
  if [ "${GATHER:-1}" = 1 ]; then
    Q=$B/extract-fit/$NAME/q.npz
    if timeout 60 scp -q -o ConnectTimeout=5 $Q macbook:horilab-exp/008/q/$NAME.npz 2>&1 | grep -v "$F"; then :; fi
    timeout 60 ssh -o ConnectTimeout=5 macbook "cd ~/horilab-exp/008 && test -f q/$NAME.npz && { for p in \$(pgrep -f 'extract.py run'); do pkill -P \$p; kill \$p; done; sleep 1; mkdir -p out/extract-q$N; nohup .venv/bin/python -X utf8 $CODE run --seeds 40000 --first $((1000000 + N * 100000)) --jobs 7 --chunk 21 --tries 5 --who 'q|q/$NAME.npz|0.05|0' --out out/extract-q$N > out/extract-q$N/run.log 2>&1 < /dev/null & echo started; }" 2>&1 | grep -v "$F" | sed 's/^/맥북: /'
    CMD=$B/run-extract.cmd
    printf '@echo off\r\ncd /d %%USERPROFILE%%\\horilab-exp\\008\r\nset PYTHONUTF8=1\r\nif not exist out\\extract-q%s mkdir out\\extract-q%s\r\n.venv\\Scripts\\python.exe -X utf8 %s run --seeds 40000 --first %s --jobs 12 --chunk 24 --tries 5 --who "q|q/%s.npz|0.1|-0.5" --out out\\extract-q%s >> out\\extract-q%s\\run.log 2>&1\r\n' \
      $N $N "$(echo $CODE | tr / '\\')" $((1050000 + N * 100000)) $NAME $N $N >$CMD
    if timeout 60 scp -q -o ConnectTimeout=5 $Q laptop:horilab-exp/008/q/$NAME.npz 2>&1 | grep -v "$F"; then :; fi
    timeout 60 scp -q -o ConnectTimeout=5 $CMD laptop:horilab-exp/008/run-extract.cmd 2>&1 | grep -v "$F"
    timeout 90 ssh -o ConnectTimeout=5 laptop "if exist horilab-exp\\008\\q\\$NAME.npz (powershell -NoProfile -ExecutionPolicy Bypass -File horilab-exp\\008\\stop-exp.ps1 & powershell -NoProfile -ExecutionPolicy Bypass -File horilab-exp\\008\\start-extract.ps1)" 2>&1 | grep -v "$F" | tr -d '\r' | sed 's/^/노트북: /'
  fi
fi

E=$B/extract-eval
# 4b. 실물 판 프로그램과 같은 조합으로 같은 탑 첫 48개에서: 톡 여섯으로 고르고, 밀기만 이 값 망이 하고, 바로 물고, 당기기는 실물 판
#     프로그램의 법이다 (extract.Program: 뜬 만큼 낮추고, 위층이 따라오면 도로 넣고 다시 당긴다). 12-27까지는 당기기가 3 mm씩 곧게 당기는
#     환경의 규칙이었고 그 견줌의 이름은 tap6-<이름>-push-sr이다: 이 줄과 견주지 않는다. 다음 실물 판에 이 값 망을 쓸지는 이 줄로 정하므로
#     먼저 돌린다
if [ "${EYES:-}" = real ]; then
  T=tap6-$NAME-program
  $PY -X utf8 $W/extract.py run --seeds 48 --first 900000 --jobs ${JOBS:-10} --chunk 24 --tries 5 --straight --eyes real \
    --who "tap|$BW/extract-fit/$NAME/q.npz|6|push|program" --out $BW/extract-eval/$T >$E/$T.log 2>&1
  $PY -X utf8 $W/extract.py show $BW/extract-eval/$T >$E/$T.show.txt 2>&1
  cp $E/$T.show.txt $E/$T/show.txt
  if [ ! -f $E/$T/mlflow_run.txt ]; then # 이어 돌릴 때 같은 줄을 MLflow에 두 번 올리지 않는다
    $RP -X utf8 $W/track.py baseline $T $BW/extract-eval/$T --param fit=$NAME --param who="tap|$BW/extract-fit/$NAME/q.npz|6|push|program" \
      --param straight=1 --param eyes=real 2>&1 | grep -v 'View \|^$'
  fi
  line() { echo "$(grep '둘을 빼낼 때까지' $1 | tail -1) | $(grep -o '탑이 선 채 둘 넘게 빼낸 판 [0-9/]*' $1 | tail -1) | $(grep -o '블록이 떨어져 끝난 판.*' $1 | tail -1)"; }
  say "실물 판과 같은 조합: $(line $E/$T.show.txt)"
  NOW=$(cat $B/chosen-fit.txt 2>/dev/null)
  if [ -n "$NOW" ] && [ -f $E/tap6-$NOW-program.show.txt ]; then say "지금 쓰는 $NOW의 같은 줄: $(line $E/tap6-$NOW-program.show.txt)"; fi
  # 같은 탑끼리 짝지어: 한쪽만 해낸 탑의 수와, 두 값 망이 같은데도 우연히 그만큼 갈릴 확률 (pairs.py)
  for o in $(echo $NOW ${BASE:-} | tr ' ' '\n' | awk '!seen[$0]++'); do
    if [ "$o" != "$NAME" ] && [ -d $E/tap6-$o-program ]; then
      $RP -X utf8 $W/pairs.py $BW/extract-eval/$T $BW/extract-eval/tap6-$o-program 2>&1 | while IFS= read -r l; do say "$l"; done
    fi
  done
  # 탑 48개에서 새 값 망이 뚜렷이 진 것으로 나오면(0.05 밑) 버리기 전에 다른 탑 72개(씨앗 900048 ~)를 더 둬서 합친 120개로 본다
  # (MORE=1). 12-25에 같은 두 값 망(v4, v5-noq4b)이 앞 48개에서는 v4 쪽으로, 뒤 72개에서는 반대쪽으로(0.04) 갈리고 합치면 같았다.
  # 합친 조각은 build/008/joined/에 둔다: extract-*가 아닌 자리라 표와 요구 목록의 셈에 같은 판이 두 번 들어가지 않는다
  if [ "${MORE:-0}" = 1 ]; then
    $PY -X utf8 $W/extract.py run --seeds 72 --first 900048 --jobs ${JOBS:-10} --chunk 24 --tries 5 --straight --eyes real \
      --who "tap|$BW/extract-fit/$NAME/q.npz|6|push|program" --out $BW/extract-eval/$T-b >$E/$T-b.log 2>&1
    $PY -X utf8 $W/extract.py show $BW/extract-eval/$T-b >$E/$T-b.show.txt 2>&1
    cp $E/$T-b.show.txt $E/$T-b/show.txt
    if [ ! -f $E/$T-b/mlflow_run.txt ]; then
      $RP -X utf8 $W/track.py baseline $T-b $BW/extract-eval/$T-b --param fit=$NAME --param who="tap|$BW/extract-fit/$NAME/q.npz|6|push|program" \
        --param straight=1 --param eyes=real 2>&1 | grep -v 'View \|^$'
    fi
    say "실물 판과 같은 조합, 다른 탑 72개: $(line $E/$T-b.show.txt)"
    join() { mkdir -p $B/joined/$1-120 && cp $E/$1/part-*.npz $E/$1-b/part-*.npz $B/joined/$1-120/; }
    join $T
    for o in $(echo $NOW ${BASE:-} | tr ' ' '\n' | awk '!seen[$0]++'); do
      if [ "$o" != "$NAME" ] && [ -d $E/tap6-$o-program ] && [ -d $E/tap6-$o-program-b ]; then
        join tap6-$o-program
        $RP -X utf8 $W/pairs.py $BW/joined/$T-120 $BW/joined/tap6-$o-program-120 2>&1 | while IFS= read -r l; do say "$l"; done
      fi
    done
  fi
fi

if [ "${UNTIL:-}" = 4b ]; then
  say "여기까지 (UNTIL=4b). 남은 견줌은 PC가 빌 때: REST=1 ${TAG:+TAG=$TAG }EYES=${EYES:-} BASE=${BASE:-} JOBS=${JOBS:-10} bash loop.sh $N"
  if [ "${MORE:-0}" != 1 ]; then
    say "새 값 망이 진 쪽이면서 0.05 밑이면 버리기 전에 탑 72개를 더 본다: REST=1 MORE=1 UNTIL=4b ${TAG:+TAG=$TAG }EYES=${EYES:-} BASE=${BASE:-} JOBS=${JOBS:-10} bash loop.sh $N"
  fi
  exit 0
fi

# 5. 처음 보는 탑 120개 × 다섯 번에서 견주기
$PY -X utf8 $W/extract.py run --seeds 120 --first 900000 --jobs ${JOBS:-10} --chunk 40 --tries 5 \
  --who "q|$BW/extract-fit/$NAME/q.npz" --out $BW/extract-eval/$NAME >$E/$NAME.log 2>&1
$PY -X utf8 $W/extract.py show $BW/extract-eval/$NAME >$E/$NAME.show.txt 2>&1
cp $E/$NAME.show.txt $E/$NAME/show.txt
$RP -X utf8 $W/track.py eval $BW/extract-fit/$NAME $BW/extract-eval/$NAME 2>&1 | grep -v 'View \|^$'
say "처음 보는 탑 120개: $(grep '둘 넘게' $E/$NAME.show.txt | tail -1) | $(grep -o '블록이 떨어져 끝난 판.*' $E/$NAME.show.txt | tail -1)"
NOW=$(cat $B/chosen-fit.txt 2>/dev/null)
for o in $(echo $NOW ${BASE:-} | tr ' ' '\n' | awk '!seen[$0]++'); do
  if [ "$o" != "$NAME" ] && [ -d $E/$o ]; then
    $RP -X utf8 $W/pairs.py $BW/extract-eval/$NAME $BW/extract-eval/$o 2>&1 | while IFS= read -r l; do say "$l"; done
  fi
done

# 5b. 실물 판 프로그램의 차례와 눈으로 (바로 물고, 당기기는 걸음마다 따라온 양만 읽는다) 같은 탑 첫 48개에서
if [ "${EYES:-}" = real ]; then
  $PY -X utf8 $W/extract.py run --seeds 48 --first 900000 --jobs ${JOBS:-10} --chunk 24 --tries 5 --straight --eyes real \
    --who "q|$BW/extract-fit/$NAME/q.npz" --out $BW/extract-eval/$NAME-sr >$E/$NAME-sr.log 2>&1
  $PY -X utf8 $W/extract.py show $BW/extract-eval/$NAME-sr >$E/$NAME-sr.show.txt 2>&1
  cp $E/$NAME-sr.show.txt $E/$NAME-sr/show.txt
  if [ ! -f $E/$NAME-sr/mlflow_run.txt ]; then
    $RP -X utf8 $W/track.py baseline $NAME-sr $BW/extract-eval/$NAME-sr --param fit=$NAME --param straight=1 --param eyes=real 2>&1 |
      grep -v 'View \|^$'
  fi
  say "실물 차례와 눈: $(grep '둘 넘게' $E/$NAME-sr.show.txt | tail -1)"
fi

# 6. 표
$RP -X utf8 $W/track.py table $BW/extract-fit $BW/extract-eval >$B/loop.md 2>/dev/null
say "$(tail -1 $B/loop.md)"
