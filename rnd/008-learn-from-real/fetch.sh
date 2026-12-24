#!/bin/bash
# 다른 PC에서 모은 조각 가운데 아직 없는 것만 가져온다: fetch.sh <host> <그 PC의 out 아래 폴더> <이 PC의 폴더>
#
# 받는 동안에는 <이 PC의 폴더>/.incoming에 두고, 끝까지 온 것(npz로 열리고 안의 값이 맞는 것)만 제자리로 옮긴다.
# scp가 조각 하나에서 멈추면 반쪽 파일이 남고, 그 파일을 읽는 가르치기가 깨진다 (12-25 04:12에 한 번 겪음: 그때는 손으로 지웠다).
# 버린 조각은 다음에 다시 가져온다 (제자리에 없으니 다시 청한다).
host=$1; name=$2; dest=$3
F='pq.html\|upgraded\|store now\|post-quantum'
PY=/d/Study/horilab/jenga/.venv/Scripts/python.exe
mkdir -p "$dest"
if [ "$host" = laptop ]; then
  list=$(timeout 30 ssh -o ConnectTimeout=5 laptop "dir /b horilab-exp\\008\\out\\$name\\part-*.npz" 2>/dev/null | tr -d '\r' | grep -v "$F")
else
  list=$(timeout 30 ssh -o ConnectTimeout=5 "$host" "ls horilab-exp/008/out/$name/ | grep '^part-'" 2>/dev/null | grep -v "$F")
fi
want=()
for f in $list; do
  case "$f" in *.tmp.npz) continue;; part-*.npz) [ -f "$dest/$f" ] || want+=("$host:horilab-exp/008/out/$name/$f");; esac
done
n=${#want[@]}
ok=0; bad=0
if [ "$n" -gt 0 ]; then
  tmp="$dest/.incoming"
  rm -rf "$tmp"; mkdir -p "$tmp"
  for ((i = 0; i < n; i += 40)); do
    timeout 300 scp -q -o ConnectTimeout=5 "${want[@]:i:40}" "$tmp/" 2>&1 | grep -v "$F"
  done
  got=$($PY -I -X utf8 - "$tmp" "$dest" <<'PYEOF'
import os
import sys
import zipfile
from pathlib import Path

tmp, dest = Path(sys.argv[1]), Path(sys.argv[2])
ok = bad = 0
for f in sorted(tmp.glob("part-*.npz")):
    try:
        with zipfile.ZipFile(f) as z:
            whole = z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        whole = False
    if whole:
        os.replace(f, dest / f.name)
        ok += 1
    else:
        f.unlink()
        bad += 1
print(ok, bad)
PYEOF
  )
  ok=${got% *}; bad=${got#* }
  rm -rf "$tmp"
fi
if [ "$bad" != 0 ]; then
  echo "$host: 새로 $ok (반쪽으로 와서 버린 것 $bad), 모두 $(ls "$dest" | grep -c '^part-')"
else
  echo "$host: 새로 $ok, 모두 $(ls "$dest" | grep -c '^part-')"
fi
