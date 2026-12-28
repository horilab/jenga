"""대화를 그대로 옮긴 줄이 공개 저장소에 들어가지 않게 커밋 앞에서 막는다 (CLAUDE.md의 "문서 쓰는 법").

    uv run tools/quotes.py install                    # 이 저장소에 훅을 건다 (PC마다 한 번. worktree에도 같이 걸린다)
    uv run tools/quotes.py install --repo ../horibot  # 다른 저장소에 건다
    uv run tools/quotes.py scan [경로 ...]            # 따라가는 파일에서 지금 걸리는 줄을 본다

훅은 커밋에 더해지는 줄과 커밋 글을 두 가지로 본다.
- 꼴: 따옴표 안이 8자 넘는 한글 글이고, 따옴표 밖 가까이에 `사용자`가 있거나(`사용자에게` 한 말은 빼고) 안이 입말 투다.
- 겹침: 이 PC의 Claude Code 채팅 기록에서 사람이 친 글과 이어서 같다. 따옴표 안이나 입말 투의 글은 14자부터, 그 밖의
  글은 40자부터 막는다. 기록은 12자 조각의 해시로만 git 밖의 캐시에 두고, 훅이 돌 때마다 새로 늘어난 줄만 읽는다.
  기록이 없는 PC에서는 꼴만 본다.

걸리면 줄을 보여 주고 커밋을 막는다. 누가 정했는지와 뜻만 남게 고쳐 쓴다. 사람 말이 아닌데 걸린 줄(프로그램이 띄우는
글, 문서 제목, 로그)이면 `QUOTES_OK=1 git commit ...`으로 넘긴다. 합치는 커밋은 보지 않는다: 그 줄은 그 브랜치의
커밋에서 이미 봤다. 표준 라이브러리만 쓴다: 훅은 이 파일의 사본을 `.git/hooks/`에 두고 돈다.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from array import array
from collections.abc import Iterable, Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path

WHO = re.compile(r"사용자(?!에게|한테|께)")
"""따옴표 밖 가까이에 이 낱말이 있으면 그 사람의 말로 본다. 그 사람에게 한 말(알린 글, 물은 글)은 아니다"""
LEAST = 8
"""따옴표 안이 이보다 짧거나 한글이 그 절반이 안 되면 보지 않는다 (낱말, 단추 이름, 설정 값)"""
BEFORE, AFTER = 40, 20
"""따옴표 밖에서 `WHO`를 찾는 거리 (글자): 앞, 뒤"""
SPOKEN = re.compile(r"잖아|거든|냐고|할게|해줘|건데|거야|너가 |니가 |내가 |ㅋㅋ|;;")
"""따옴표 안을 입말로 보는 투"""
CLOSES = {'"': '"', "“": "”", "「": "」", "『": "』"}
HANGUL = re.compile(r"[가-힣]")
SPACES = re.compile(r"\s+")

N = 12
"""채팅과 견주는 조각의 길이 (글자)"""
DENSE = 8
"""조각에 든 한글이 이보다 적으면 견주지 않는다 (경로, 명령, 숫자)"""
ECHO = 14
"""따옴표 안이나 입말 투의 글이 채팅과 이 길이부터 이어서 같으면 옮긴 글로 본다 (글자)"""
LONG = 40
"""따옴표도 입말 투도 없는 글은 이 길이부터 같아야 옮긴 글로 본다. 채팅에 붙여 넣은 문서 글과 같은 줄을 막지 않으려는
것이다. 문턱 둘은 2026-12-28에 이 저장소의 모든 브랜치로 쟀다: 손으로 가려낸 옮긴 줄 221개 가운데 220개를 잡았고(꼴만으로
162개), 채팅과 조금 겹치지만 옮긴 글이 아니라고 본 줄 219개 가운데 11개가 걸렸다 (겹침 3, 꼴 8)"""
CASUAL = re.compile(
    r"잖아|거든|냐고|냐\?|할게|해줘|건데|거야|거지|너가|니가|내가|ㅋㅋ|ㅇㅇ|ㄱㄱ|;;|\.\.\.|좀 |같아|같은데|같긴"
    r"|하자|해봐|할래|되나\?|인가\?|아냐|뭐야|뭐지|어때|맞아\?|맞지|않아|싶어|싶긴|보여줘|구만|하라고|말고 |안돼"
)
"""채팅과 같은 글을 입말로 보는 투. 채팅과 같다는 증거가 있을 때만 쓰므로 `SPOKEN`보다 넓다"""
ORG = "horilab"
"""채팅 기록 폴더 가운데 이름에 이 글이 든 프로젝트만 읽는다"""
LONGEST = 3000
"""사람이 친 글이 이보다 길면 붙여 넣은 문서로 보고 뺀다 (글자)"""
BIGGEST = 20_000_000
"""채팅 기록의 한 줄이 이보다 크면 읽지 않는다 (바이트. 붙인 그림이 든 줄)"""
VERSION = 1
"""캐시 꼴의 판. 조각을 만드는 법을 바꾸면 올린다"""

TYPED = re.compile(r'"type":\s*"(?:user|queue-operation|attachment)"')
TAGS = re.compile(
    r"<(system-reminder|ide_opened_file|ide_selection|pasted_content|command-name|command-message"
    r"|command-args|local-command-stdout|local-command-stderr|local-command-caveat|task-notification"
    r"|fork-boilerplate|user-prompt-submit-hook)\b[^>]*>.*?</\1>",
    re.S,
)
"""사람이 친 글에 프로그램이 끼워 넣는 토막"""
NOT_TYPED = (
    "This session is being continued",
    "Caveat:",
    "[Request interrupted",
    "Your directive:",
    "The user sent a new message while you were working",
)
"""프로그램이 사람 차례에 넣는 글의 첫머리"""

SKIP_NAMES = ("uv.lock", "pnpm-lock.yaml", "package-lock.json", "Cargo.lock")
SKIP_ENDS = (".lock", ".json", ".svg")
SKIP_SELF = ("tools/quotes.py", "tests/test_quotes.py")
"""보지 않는 파일: 잠금 파일, 뽑아 만든 파일, 그리고 지어낸 보기 글을 든 이 도구와 그 시험"""

MARK = "horilab-quotes"
"""이 도구가 쓴 훅의 표시. 표시가 없는 훅은 덮어쓰지 않는다"""
WRAPPER = """\
#!/bin/sh
# {mark}: tools/quotes.py install이 썼다. 대화를 그대로 옮긴 줄을 커밋 앞에서 막는다.
PY='{python}'
if [ ! -x "$PY" ]; then
    echo "quotes 훅: 파이썬이 없다 ($PY). jenga에서 tools/quotes.py install을 다시 돌린다." >&2
    exit 1
fi
exec "$PY" -X utf8 -I "$(dirname "$0")/quotes.py" {call}
"""
HELP = """\
공개 저장소에는 누가 정했는지와 뜻만 적는다 (CLAUDE.md의 "문서 쓰는 법"). 줄을 고쳐 다시 커밋한다.
사람 말이 아닌데 걸린 줄(프로그램이 띄우는 글, 문서 제목, 로그)이면: QUOTES_OK=1 git commit ..."""
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def spans(text: str) -> list[tuple[int, int]]:
    """따옴표 묶음마다 (여는 자리, 닫는 자리). 세 겹 따옴표는 문서 글의 테두리라 따옴표로 치지 않는다."""
    flat = text.replace('"""', "   ")
    found: list[tuple[int, int]] = []
    i = 0
    while i < len(flat):
        close = CLOSES.get(flat[i])
        j = -1 if close is None else flat.find(close, i + 1)
        if j < 0:
            i += 1
            continue
        found.append((i, j))
        i = j + 1
    return found


def said(line: str) -> str | None:
    """줄이 말을 옮긴 꼴이면 그 따옴표 안의 글을 낸다."""
    found = spans(line)
    outside = list(line)
    for a, b in found:
        outside[a : b + 1] = " " * (b + 1 - a)
    bare = "".join(outside)
    for a, b in found:
        inner = line[a + 1 : b]
        if len(inner) < LEAST or len(HANGUL.findall(inner)) < LEAST // 2:
            continue
        near = WHO.search(bare[max(a - BEFORE, 0) : a]) or WHO.search(bare[b + 1 : b + 1 + AFTER])
        if near or SPOKEN.search(inner):
            return inner
    return None


def pieces(text: str) -> Iterator[tuple[int, int]]:
    """글의 조각마다 (자리, 해시). 한글이 적은 조각은 건너뛴다."""
    marks = [1 if "가" <= c <= "힣" else 0 for c in text]
    count = sum(marks[:N])
    for i in range(len(text) - N + 1):
        if i:
            count += marks[i + N - 1] - marks[i - 1]
        if count >= DENSE:
            digest = hashlib.blake2b(text[i : i + N].encode("utf-8"), digest_size=8).digest()
            yield i, int.from_bytes(digest, "little")


def grams(text: str) -> Iterator[int]:
    """글에서 견줄 조각의 해시들. 빈칸 묶음은 빈칸 하나로 본다."""
    return (piece for _, piece in pieces(SPACES.sub(" ", text)))


def runs(text: str, known: AbstractSet[int]) -> list[tuple[int, int]]:
    """채팅과 이어서 같은 구간마다 (첫 자리, 끝 다음 자리). 한글이 적어 견주지 않은 조각은 구간을 끊지 않는다."""
    found: list[tuple[int, int]] = []
    start = last = -1
    for i, piece in pieces(text):
        if piece in known:
            if start >= 0 and i - last > N:
                found.append((start, last + N))
                start = -1
            if start < 0:
                start = i
            last = i
        elif start >= 0:
            found.append((start, last + N))
            start = -1
    if start >= 0:
        found.append((start, last + N))
    return found


def echo(line: str, known: AbstractSet[int]) -> str | None:
    """줄에서 채팅을 옮긴 것으로 볼 만큼 같은 글. 없으면 None.

    - 따옴표 안이 `ECHO`자부터 같다.
    - 따옴표 밖이라도 입말 투가 든 글이 `ECHO`자부터, 아니면 `LONG`자부터 같다.
    - 따옴표가 줄을 넘어가고, 넘어간 쪽(첫 따옴표 앞, 마지막 따옴표 뒤)의 글이 같다.
    """
    text = SPACES.sub(" ", line)
    same = runs(text, known)
    for a, b in spans(text):
        for start, end in same:
            low, high = max(start, a + 1), min(end, b)
            if high - low >= ECHO:
                return text[low:high]
    for start, end in same:
        piece = text[start:end]
        if end - start >= LONG or (end - start >= ECHO and CASUAL.search(piece)):
            return piece
    flat = text.replace('"""', "   ")
    if same and flat.count('"') % 2 == 1:
        first, final = flat.find('"'), flat.rfind('"')
        for start, end in same:
            if end <= first or start > final:
                return text[start:end]
    return None


def typed(row: str) -> Iterator[str]:
    """채팅 기록의 한 줄(JSON)에서 사람이 친 글만 낸다. 도구 결과, 요약, 곁가지, 프로그램이 끼운 토막은 뺀다."""
    if '"toolUseResult"' in row or TYPED.search(row) is None:
        return
    try:
        data = json.loads(row)
    except ValueError:
        return
    if not isinstance(data, dict):
        return
    texts: list[object] = []
    kind = data.get("type")
    if kind == "user":
        if data.get("isCompactSummary") or data.get("isMeta") or data.get("isSidechain"):
            return
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            blocks = [block for block in content if isinstance(block, dict)]
            if any(block.get("type") == "tool_result" for block in blocks):
                return
            texts.extend(block.get("text") for block in blocks if block.get("type") == "text")
    elif kind == "queue-operation":
        texts.append(data.get("content"))
    elif kind == "attachment":
        inner = data.get("attachment")
        texts.append(inner.get("prompt") if isinstance(inner, dict) else None)
    for text in texts:
        if not isinstance(text, str):
            continue
        text = SPACES.sub(" ", TAGS.sub(" ", text)).strip()
        if text and len(text) <= LONGEST and not text.startswith(NOT_TYPED):
            yield text


def chats() -> Path:
    """Claude Code가 프로젝트마다 채팅 기록을 두는 폴더."""
    return Path(os.environ.get("QUOTES_CHATS") or Path.home() / ".claude" / "projects")


def cache() -> Path:
    """조각 해시를 두는 곳. git 밖이고 PC마다 따로다."""
    given = os.environ.get("QUOTES_CACHE")
    if given:
        return Path(given)
    local = os.environ.get("LOCALAPPDATA")
    return (Path(local) if local else Path.home() / ".cache") / "horilab" / "quotes"


def known() -> set[int]:
    """이 PC의 채팅 기록에서 사람이 친 글의 조각 해시. 지난번 뒤로 늘어난 줄만 읽어 캐시에 더한다."""
    store = cache()
    offsets: dict[str, int] = {}
    seen: set[int] = set()
    try:
        state = json.loads((store / "state.json").read_text(encoding="utf-8"))
        if state["version"] == VERSION:
            stored = array("Q")
            stored.frombytes((store / "grams.bin").read_bytes())
            offsets, seen = dict(state["files"]), set(stored)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    before, moved = len(seen), False
    root = chats()
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if ORG not in folder.name or not folder.is_dir():
            continue
        for log in sorted(folder.glob("*.jsonl")):
            start = offsets.get(str(log), 0)
            size = log.stat().st_size
            if size < start:
                start = 0
            if size == start:
                continue
            with open(log, "rb") as f:
                f.seek(start)
                for raw in f:
                    if not raw.endswith(b"\n"):
                        break  # 덜 쓴 줄은 다 쓰인 뒤에 읽는다
                    start += len(raw)
                    if len(raw) <= BIGGEST:
                        for text in typed(raw.decode("utf-8", errors="replace")):
                            seen.update(grams(text))
            if offsets.get(str(log)) != start:
                offsets[str(log)] = start
                moved = True
    if moved or len(seen) != before:
        try:
            store.mkdir(parents=True, exist_ok=True)
            fresh = {
                "grams.bin": array("Q", sorted(seen)).tobytes(),
                "state.json": json.dumps({"version": VERSION, "files": offsets}).encode("utf-8"),
            }
            for name, data in fresh.items():
                (store / f"{name}.new").write_bytes(data)
                os.replace(store / f"{name}.new", store / name)
        except OSError:
            pass  # 캐시를 못 써도 이번에 읽은 것으로 본다. 다음에 다시 읽는다
    return seen


def remembered() -> set[int]:
    """`known`과 같되, 채팅 기록을 읽지 못하면 알리고 꼴만 보게 빈 것을 낸다."""
    try:
        return known()
    except OSError as error:
        print(f"quotes: 채팅 기록을 읽지 못해 꼴만 본다 ({error})", file=sys.stderr)
        return set()


def added(diff: str) -> Iterator[tuple[str, int, str]]:
    """`git diff -U0`의 글에서 더해진 줄마다 (경로, 줄 번호, 줄)."""
    path: str | None = None
    number = 0
    inside = False
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            path, inside = None, False
        elif not inside and line.startswith("+++ "):
            name = line[4:].rstrip("\r\t").strip('"')
            path = name[2:] if name.startswith("b/") else None
        elif (hunk := HUNK.match(line)) is not None:
            number, inside = int(hunk[1]), True
        elif inside and line.startswith("+"):
            if path is not None:
                yield path, number, line[1:].rstrip("\r")
            number += 1


def skipped(path: str) -> bool:
    """보지 않는 파일인가."""
    name = path.rsplit("/", 1)[-1]
    return name in SKIP_NAMES or path.endswith(SKIP_ENDS) or path in SKIP_SELF


def check(rows: Iterable[tuple[str, int, str]], known: AbstractSet[int]) -> list[str]:
    """(경로, 줄 번호, 줄)마다 보고, 걸린 줄마다 보여 줄 글 한 줄을 낸다."""
    found: list[str] = []
    for path, number, line in rows:
        if HANGUL.search(line) is None:
            continue
        inner = said(line)
        if inner is not None:
            found.append(f"  {path}:{number}: 말을 옮긴 꼴: {inner[:80]}")
        elif known and (piece := echo(line, known)) is not None:
            found.append(f"  {path}:{number}: 채팅과 같은 글: {piece[:80]}")
    return found


def report(found: list[str], where: str) -> int:
    if not found:
        return 0
    print(f"quotes: 대화를 그대로 옮긴 것으로 보이는 줄이 {where}에 있다 ({len(found)}줄).")
    print("\n".join(found))
    print(HELP)
    return 1


def git(*args: str, repo: Path | None = None) -> subprocess.CompletedProcess[bytes]:
    at = [] if repo is None else ["-C", str(repo)]
    return subprocess.run(["git", *at, *args], capture_output=True, check=False)


def staged() -> int:
    """커밋에 더해지는 줄을 본다 (pre-commit 훅)."""
    if os.environ.get("QUOTES_OK") == "1":
        return 0
    if git("rev-parse", "-q", "--verify", "MERGE_HEAD").returncode == 0:
        return 0
    diff = git(
        *("-c", "core.quotepath=false", "diff", "--cached", "-U0", "--no-color", "--no-ext-diff"),
        *("--src-prefix=a/", "--dst-prefix=b/"),
    )
    if diff.returncode != 0:
        print(f"quotes: 더해지는 줄을 읽지 못했다: {diff.stderr.decode('utf-8', errors='replace')}")
        return 1
    rows = added(diff.stdout.decode("utf-8", errors="replace"))
    return report(check((row for row in rows if not skipped(row[0])), remembered()), "이 커밋")


def message(file: Path) -> int:
    """커밋 글을 본다 (commit-msg 훅). `#` 줄과 가위표 아래(붙여 보여 준 diff)는 글이 아니다."""
    if os.environ.get("QUOTES_OK") == "1":
        return 0
    rows: list[tuple[str, int, str]] = []
    lines = file.read_text(encoding="utf-8", errors="replace").split("\n")
    for number, line in enumerate(lines, 1):
        if line.startswith("# ------------------------ >8"):
            break
        if not line.startswith("#"):
            rows.append(("커밋 글", number, line.rstrip("\r")))
    return report(check(rows, remembered()), "커밋 글")


def tracked(repo: Path, paths: list[str]) -> Iterator[tuple[str, int, str]]:
    """따라가는 글 파일의 줄마다 (경로, 줄 번호, 줄)."""
    listed = git("-c", "core.quotepath=false", "ls-files", "-z", "--", *paths, repo=repo)
    for name in listed.stdout.decode("utf-8", errors="replace").split("\0"):
        if not name or skipped(name):
            continue
        try:
            raw = (repo / name).read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if b"\0" in raw[:8000]:
            continue
        for number, line in enumerate(text.split("\n"), 1):
            yield name, number, line.rstrip("\r")


def scan(repo: Path, paths: list[str]) -> int:
    """따라가는 파일에서 지금 걸리는 줄을 본다."""
    return report(check(tracked(repo, paths), remembered()), "따라가는 파일")


def install(repo: Path) -> int:
    """저장소의 훅 폴더에 이 도구의 사본과 훅 둘을 쓴다. 남이 쓴 훅은 건드리지 않는다."""
    top = git("rev-parse", "--git-common-dir", repo=repo)
    if top.returncode != 0:
        print(f"quotes: git 저장소가 아니다: {repo}")
        return 1
    custom = git("config", "--get", "core.hooksPath", repo=repo).stdout.decode("utf-8").strip()
    if custom:
        print(f"quotes: core.hooksPath({custom})를 쓰는 저장소라 걸지 않았다.")
        return 1
    common = Path(top.stdout.decode("utf-8").strip())
    hooks = (common if common.is_absolute() else repo / common).resolve() / "hooks"
    calls = {"pre-commit": "staged", "commit-msg": 'message "$1"'}
    for name in calls:
        old = hooks / name
        if old.exists() and MARK not in old.read_text(encoding="utf-8", errors="replace"):
            print(f"quotes: 이 도구가 쓰지 않은 훅이 있어 걸지 않았다: {old}")
            return 1
    hooks.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve()
    if (hooks / "quotes.py").resolve() != here:
        shutil.copyfile(here, hooks / "quotes.py")
    python = Path(sys.executable).as_posix()
    for name, call in calls.items():
        text = WRAPPER.format(mark=MARK, python=python, call=call)
        (hooks / name).write_text(text, encoding="utf-8", newline="\n")
        (hooks / name).chmod(0o755)
    print(
        f"quotes: 훅을 걸었다: {hooks} (pre-commit, commit-msg). 채팅 조각 {len(remembered())}개."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="대화를 그대로 옮긴 줄을 커밋 앞에서 막는다")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("staged", help="커밋에 더해지는 줄을 본다 (pre-commit 훅이 부른다)")
    one = commands.add_parser("message", help="커밋 글을 본다 (commit-msg 훅이 부른다)")
    one.add_argument("file", type=Path)
    one = commands.add_parser("scan", help="따라가는 파일에서 지금 걸리는 줄을 본다")
    one.add_argument("paths", nargs="*", help="저장소 안의 경로 (없으면 모두)")
    one.add_argument("--repo", type=Path, default=Path.cwd())
    one = commands.add_parser("install", help="저장소에 훅을 건다")
    one.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # 터미널 글자 판에 없는 글자로 죽지 않게
    if args.command == "staged":
        return staged()
    if args.command == "message":
        return message(args.file)
    if args.command == "scan":
        return scan(args.repo, args.paths)
    return install(args.repo)


if __name__ == "__main__":
    sys.exit(main())
