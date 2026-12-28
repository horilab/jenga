#!/bin/bash
# 실물 판을 도는 저녁에 Claude가 쓰는 명령. 뿌리 폴더의 가상환경과 판 폴더를 쓴다.
#   launch <이름> [table|desk] [인자 …]  실물 묶음을 띄운다 (로그 build/evening/<이름>.log). "준비됐다" 뒤에도 go가 생기기 전에는 움직이지 않는다.
#                                      탑은 돌림판 위에 있다고 본다 (table). desk면 책상 위의 탑이다. 그 뒤의 낱말은 판 프로그램(push_tower.py)의
#                                      명령 끝에 붙인다: 배운 값 망과 톡은 `table --learned <008 폴더> <q.npz> --tap 6` (경로는 D:/… 꼴)
#   stack <이름> [table|desk] [인자 …]   띄우지 않고 그 묶음 파일만 만들어 판 프로그램의 줄을 보인다
#   watch <이름> [로그]                답하거나 사람을 부르거나 알릴 줄만 낸다 (Monitor로 연다)
#   state                              컨트롤러 상태와 게임패드를 본다 (움직이지 않는다)
#   mark <go|fresh|pause|last|solo|stop>  가장 새 실물 판 폴더에 표시 파일을 만든다
#   mark fell [push|pull|place]        탑이 무너졌다: 그때 하던 일(모르면 비워 둔다)을 판 폴더의 fell 파일에 적고 판을 멈춘다.
#                                      갈래 008의 real_notes.py가 읽어, 그때 손대던 블록의 시도를 "무너뜨림"으로 배운다
#   say <NN> <답> [값 …]               그 판의 물음 NN에 답한다
#   cell                               표준 입력의 파이썬 칸 하나를 판에 보내고 (--hands, by_hand.py), 끝나면 나온 글을 보인다
# 리허설에 답할 때는 RUN=sim-<이름>을 앞에 붙인다.
set -u
ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "$ROOT" || exit 1

newest() {
    local run
    run="$(ls -d records/games/*_"${RUN:-real-push-tower}" 2>/dev/null | sort | tail -n 1)"
    [ -n "$run" ] || { echo "판 폴더가 없다: *_${RUN:-real-push-tower}" >&2; exit 1; }
    echo "$run"
}

# 판 묶음 파일의 자리를 낸다. 책상 위의 탑이면 --table을 빼고, 더할 낱말이 있으면 판 프로그램의 명령 끝에 붙여 build/evening/<이름>.toml로 쓴다
stack_of() {
    local stack=build/wt/007-tools/rnd/007-tools/push-tower.toml name="$1" where="${2:-table}" more="" drop="" word
    case "$where" in table | desk) ;; *) echo "table이나 desk (더할 낱말은 그 뒤에 적는다)" >&2; return 1 ;; esac
    for word in "${@:3}"; do more="$more, \"$word\""; done
    if [ "$where" = table ] && [ -z "$more" ]; then
        echo "$stack"
        return 0
    fi
    mkdir -p build/evening
    [ "$where" = desk ] && drop='s/"--table", //;'
    sed "${drop}s|\"--with-person\"\\]|\"--with-person\"$more]|" "$stack" > "build/evening/$name.toml" || return 1
    if [ -n "$more" ] && ! grep -qF -- "\"--with-person\"$more]" "build/evening/$name.toml"; then
        echo "더할 낱말을 넣지 못했다: $stack의 판 프로그램 줄이 바뀌었다" >&2
        return 1
    fi
    echo "build/evening/$name.toml"
}

case "${1:-}" in
launch)
    mkdir -p build/evening
    export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
    stack="$(stack_of "${2:?이름}" "${@:3}")" || exit 1
    uv run --no-sync horilab-launch "$stack" > "build/evening/$2.log" 2>&1
    echo "launcher exit $?" >> "build/evening/$2.log"
    ;;
stack)
    stack="$(stack_of "${2:?이름}" "${@:3}")" || exit 1
    echo "$stack" && grep -n 'push_tower.py' "$stack"
    ;;
watch)
    # 끝에 cut이나 head를 붙이지 않는다: 줄을 쥐고 있어 물음이 제때 오지 않는다 (12-23 총연습 D1은 물음 넷을 다 놓쳤다)
    tail -n +1 -F "${3:-build/evening/$2.log}" 2>/dev/null | grep -E --line-buffered 'push-tower\].*(정해 주세요|앞에 섰다|모르는 답|준비됐다|사람 차례다|사람이 둔 수|무너졌다|도구를 기다린다|못 물었다|다시 문다|도구를 돌려준다|손가락을 모았다|건넨다|잠금을 풀기|손을 치우기|팔을 움직일 수 없다|팔이 선|뺐다|못 뺐다|놓았다|떨어졌|접는다|다 둘러본다|더 밀 수 있는|놓을 자리가 없다|나온 블록이 없다|거치대: (도구를|스스로|두고|넣었다|벌려|뽑기|내리기|통 속|통이|바로 위|앞에서|멀리서)|연습 끝|뜨거워진다|뜨겁다|식었다|결과|Traceback|Error)|보호 정지|과열|수동 모드|launcher exit|\[띄우개\].*끝났다'
    ;;
state)
    timeout 20 ../horibot/target/release/horibot-remote.exe --url ws://hori1.local:5700/api state
    ssh -o ConnectTimeout=8 hori1 'ls /dev/input/js* 2>/dev/null || echo "게임패드 꺼짐"'
    ;;
mark)
    case "${2:-}" in go | fresh | pause | last | solo | stop | fell) ;; *) echo "go, fresh, pause, last, solo, stop, fell 가운데 하나" >&2; exit 1 ;; esac
    run="$(newest)" || exit 1
    if [ "$2" = fell ]; then
        case "${3:-}" in "" | push | pull | place) ;; *) echo "push, pull, place 가운데 하나 (모르면 비워 둔다)" >&2; exit 1 ;; esac
        printf '%s' "${3:-}" > "$run/fell" && : > "$run/stop" && echo "$run/fell (${3:-하던 일 모름}), $run/stop"
        exit 0
    fi
    : > "$run/$2" && echo "$run/$2"
    ;;
say)
    n="${2:?물음 번호}" && shift 2
    [ $# -gt 0 ] || { echo "답이 없다" >&2; exit 1; }
    run="$(newest)" || exit 1
    [ -f "$run/tool/ask/$n.json" ] || { echo "물음 $n이 없다: $run/tool/ask" >&2; exit 1; }
    # 다 쓴 뒤에 이름을 바꾼다: 로봇이 쓰다 만 글을 읽지 않는다
    printf '%s\n' "$*" > "$run/tool/ask/$n.tmp" && mv "$run/tool/ask/$n.tmp" "$run/tool/ask/$n.txt"
    echo "$run/tool/ask/$n.txt: $*"
    ;;
cell)
    run="$(newest)" || exit 1
    dir="$run/tool/hand" && mkdir -p "$dir"
    n="$(printf '%03d' $(($(ls "$dir" | grep -cE '^[0-9]{3}\.py$') + 1)))"
    cat > "$dir/$n.new" && mv "$dir/$n.new" "$dir/$n.py"
    for _ in $(seq 1 "${WAIT_S:-100}0"); do [ -f "$dir/$n.json" ] && break; sleep 0.1; done
    [ -f "$dir/$n.json" ] || { echo "칸 $n: 아직 돈다 ($dir)"; exit 1; }
    cat "$dir/$n.out"
    ;;
*)
    sed -n '2,14p' "$ROOT/build/wt/007-tools/rnd/007-tools/evening.sh"
    exit 1
    ;;
esac
