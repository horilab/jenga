"""대화를 그대로 옮긴 줄을 커밋 앞에서 막는 도구(`tools/quotes.py`)의 시험. 보기 글은 모두 지어낸 문장이다."""

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "quotes.py"


def load() -> Any:
    """도구는 꾸러미가 아니라 파일 하나다: 훅이 사본 하나만 들고 돌게 하려는 것이라 경로로 읽어 올린다."""
    spec = importlib.util.spec_from_file_location("quotes_tool", TOOL)
    assert spec is not None and spec.loader is not None, "도구가 없다: tools/quotes.py"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


quotes = load()

CARRIED = '- 사용자: "받침대가 너무 높아 보이는데 좀 낮출 수 없어"'
SAID = "받침대가 자꾸 흔들리는데 나사를 하나 더 박으면 괜찮아질 것 같아"
PLAIN = (
    "받침대는 높이를 사십 밀리로 줄이고 바닥에는 고무 발을 네 개 붙여서 책상에서 밀리지 않게 만든다"
)
LATER = "뚜껑은 파란색으로 다시 뽑아서 내일 아침에 끼워 보면 어떨까 싶어"
ELSEWHERE = "화분 물받이는 조금 더 깊게 만들어서 물이 넘치지 않게 해 보자"


@pytest.mark.parametrize(
    "line",
    [
        CARRIED,
        '- 받침대를 낮춘다 ("이건 너무 높아 보이는데 다시 그려봐", 사용자 12-01)',
        '- 그날 들은 말: "그냥 알아서 다 해줘 제발"',
        "- 사용자 말 그대로: “받침대가 흔들리는 건 나사 때문이야”",
    ],
)
def test_said_catches_carried_words(line: str) -> None:
    assert quotes.said(line) is not None


@pytest.mark.parametrize(
    "line",
    [
        '- 화면에 "블록을 빼서 위에 놓았나요"를 띄운다',
        '- 사용자가 "시작"을 누르면 판이 돈다',
        '- 사용자 설정은 "robot.pose.ready_height_mm"에서 읽는다',
        "- 받침대는 사용자가 정한 높이 40 mm로 만든다",
        '- 화면 글 "사용자 차례입니다, 블록을 고르세요"는 그대로 둔다',
        '- 18시에 사용자에게 "스무 시 반쯤 끝난다"고 알렸다',
    ],
)
def test_said_passes_other_lines(line: str) -> None:
    """프로그램이 띄우는 글, 짧은 낱말, 한글 없는 값, 따옴표 없는 줄, 그 낱말이 따옴표 안에만 있는 줄, 그 사람에게 한 말."""
    assert quotes.said(line) is None


DIFF = """\
diff --git a/docs/a.md b/docs/a.md
index 1111111..2222222 100644
--- a/docs/a.md
+++ b/docs/a.md
@@ -3,0 +4,2 @@ 머리글
+첫 줄
+++ 더하기로 시작하는 줄
@@ -9 +11 @@
-옛 줄
+새 줄
diff --git a/old.md b/old.md
deleted file mode 100644
index 3333333..0000000
--- a/old.md
+++ /dev/null
@@ -1 +0,0 @@
-지운 줄
diff --git a/uv.lock b/uv.lock
index 4444444..5555555 100644
--- a/uv.lock
+++ b/uv.lock
@@ -1,0 +2 @@
+잠금 파일의 줄
"""


def test_added_reads_only_new_lines() -> None:
    assert list(quotes.added(DIFF)) == [
        ("docs/a.md", 4, "첫 줄"),
        ("docs/a.md", 5, "++ 더하기로 시작하는 줄"),
        ("docs/a.md", 11, "새 줄"),
        ("uv.lock", 2, "잠금 파일의 줄"),
    ]


def test_skipped_files() -> None:
    """잠금 파일과 뽑아 만든 파일, 그리고 보기 글을 든 이 도구와 시험은 보지 않는다."""
    for path in (
        "uv.lock",
        "web/pnpm-lock.yaml",
        "schema/jenga-msgs.json",
        "docs/tower.svg",
        "tools/quotes.py",
        "tests/test_quotes.py",
    ):
        assert quotes.skipped(path), path
    for path in ("docs/status.md", "modules/game/src/jenga_game/game.py", "rnd/001-sample/log.md"):
        assert not quotes.skipped(path), path


def row(kind: str = "user", **more: object) -> str:
    return json.dumps({"type": kind, **more}, ensure_ascii=False)


def test_typed_takes_only_what_the_person_typed() -> None:
    plain = row(message={"role": "user", "content": "받침대 높이를 조금만 낮춰 볼까"})
    assert list(quotes.typed(plain)) == ["받침대 높이를 조금만 낮춰 볼까"]
    parts = [
        {"type": "text", "text": "<ide_selection>고른 코드</ide_selection>나사는 네 개만 쓰자"}
    ]
    assert list(quotes.typed(row(message={"content": parts}))) == ["나사는 네 개만 쓰자"]
    queued = row("queue-operation", content="잠깐 그 전에 사진부터 찍자")
    assert list(quotes.typed(queued)) == ["잠깐 그 전에 사진부터 찍자"]
    # 도구 결과, 요약, 도우미의 글은 사람이 친 글이 아니다
    assert (
        list(quotes.typed(row(message={"content": "도구가 낸 글"}, toolUseResult={"ok": 1}))) == []
    )
    assert list(quotes.typed(row(message={"content": "요약한 글"}, isCompactSummary=True))) == []
    result = [{"type": "tool_result", "content": "결과"}]
    assert list(quotes.typed(row(message={"content": result}))) == []
    assert list(quotes.typed(row("assistant", message={"content": "도우미가 쓴 글"}))) == []


def test_echo_weighs_where_and_how_the_words_match() -> None:
    known = set(quotes.grams(SAID)) | set(quotes.grams(PLAIN))
    # 따옴표 안이 채팅과 같다
    inside = quotes.echo('- 받침대: "자꾸 흔들리는데 나사를 하나 더 박으면" 된다는 생각', known)
    assert inside == "자꾸 흔들리는데 나사를 하나 더 박으면"
    # 따옴표 밖이라도 입말 투가 든 글이 같다. 빈칸 묶음이 달라도 같은 글로 본다
    casual = "- 받침대:  나사를 하나 더   박으면 괜찮아질 것 같아 보인다고 했다"
    assert quotes.echo(casual, known) is not None
    # 입말 투가 없는 글은 길게 같아야 한다: 채팅에 붙여 넣은 문서 글과 같은 줄을 막지 않는다
    assert quotes.echo("- 받침대가 자꾸 흔들리는데 나사를 하나 더 박으면 된다", known) is None
    assert quotes.echo(f"- 정한 것: {PLAIN}", known) is not None
    # 따옴표가 줄을 넘어가면 넘어간 쪽의 글을 본다
    assert quotes.echo('  의견 "받침대가 자꾸 흔들리는데 나사를', known) is not None
    assert quotes.echo('  흔들리는데 나사를 하나 더 박으면" (12-01)', known) is not None
    # 짧게 같은 것은 우연으로 본다
    assert quotes.echo("- 받침대가 자꾸 흔들리는데 까닭은 바닥이 고르지 않아서다", known) is None


def test_said_ignores_docstring_borders() -> None:
    """세 겹 따옴표는 문서 글의 테두리다: 그 안의 따옴표만 본다."""
    assert quotes.said('"""받침대의 높이를 정한다 (사용자가 정한 값, 12-01)."""') is None
    assert (
        quotes.said('"""받침대 높이 (사용자: "이건 너무 높아 보이는데 다시 그려봐")."""')
        is not None
    )


def test_known_reads_only_this_project_and_only_new_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chats = tmp_path / "projects"
    ours = chats / "d--work-horilab-sample"
    other = chats / "d--work-garden"
    ours.mkdir(parents=True)
    other.mkdir()
    log = ours / "one.jsonl"
    log.write_text(row(message={"content": SAID}) + "\n", encoding="utf-8")
    (other / "two.jsonl").write_text(row(message={"content": ELSEWHERE}) + "\n", encoding="utf-8")
    monkeypatch.setenv("QUOTES_CHATS", str(chats))
    monkeypatch.setenv("QUOTES_CACHE", str(tmp_path / "cache"))

    first = quotes.known()
    assert set(quotes.grams(SAID)) <= first
    assert not set(quotes.grams(ELSEWHERE)) & first, "다른 프로젝트의 채팅은 읽지 않는다"
    for stored in (tmp_path / "cache").iterdir():
        assert "받침대".encode() not in stored.read_bytes(), "캐시에는 글이 아니라 해시만 둔다"

    # 덜 쓴 줄은 다 쓰인 뒤에 읽는다
    more = row(message={"content": LATER})
    with open(log, "a", encoding="utf-8") as f:
        f.write(more[:-5])
    assert not set(quotes.grams(LATER)) <= quotes.known()
    with open(log, "a", encoding="utf-8") as f:
        f.write(more[-5:] + "\n")
    assert set(quotes.grams(SAID)) | set(quotes.grams(LATER)) <= quotes.known()
    state = json.loads((tmp_path / "cache" / "state.json").read_text(encoding="utf-8"))
    assert state["files"][str(log)] == log.stat().st_size


def git(repo: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, **env},
        check=False,
    )


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """훅을 걸어 볼 빈 저장소. 이 PC의 git 설정과 채팅 기록은 보지 않게 한다."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("QUOTES_CHATS", str(tmp_path / "no-chats"))
    monkeypatch.setenv("QUOTES_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUOTES_OK", raising=False)
    path = tmp_path / "repo"
    path.mkdir()
    assert git(path, "init", "-q").returncode == 0
    for key, value in (("user.name", "sample"), ("user.email", "sample@example.invalid")):
        assert git(path, "config", key, value).returncode == 0
    return path


def put(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text + "\n", encoding="utf-8")
    assert git(repo, "add", name).returncode == 0


def test_hook_blocks_a_carried_line(repo: Path) -> None:
    assert quotes.main(["install", "--repo", str(repo)]) == 0
    put(repo, "note.md", "- 받침대를 40 mm로 낮췄다\n" + CARRIED)
    blocked = git(repo, "commit", "-m", "문서: 받침대 메모")
    assert blocked.returncode != 0
    assert "note.md:2" in blocked.stdout + blocked.stderr
    # 사람 말이 아닌데 걸린 줄은 넘길 수 있다
    assert git(repo, "commit", "-m", "문서: 받침대 메모", QUOTES_OK="1").returncode == 0


def test_hook_blocks_a_carried_commit_message(repo: Path) -> None:
    assert quotes.main(["install", "--repo", str(repo)]) == 0
    put(repo, "note.md", "- 받침대를 40 mm로 낮췄다")
    said = '문서: 받침대 (사용자 "이건 너무 높아 보이는데 다시 그려봐")'
    assert git(repo, "commit", "-m", said).returncode != 0
    assert git(repo, "commit", "-m", "문서: 받침대를 낮춘 까닭").returncode == 0


def test_hook_blocks_words_found_in_the_chat(repo: Path, tmp_path: Path) -> None:
    """따옴표도 그 낱말도 없지만 채팅에서 친 입말과 같은 줄."""
    chats = tmp_path / "no-chats" / "d--work-horilab-sample"
    chats.mkdir(parents=True)
    (chats / "one.jsonl").write_text(row(message={"content": SAID}) + "\n", encoding="utf-8")
    assert quotes.main(["install", "--repo", str(repo)]) == 0
    put(repo, "note.md", f"- 받침대 (12-01): {SAID} 보인다고 했다")
    blocked = git(repo, "commit", "-m", "문서: 받침대 메모")
    assert blocked.returncode != 0
    assert "note.md:1" in blocked.stdout + blocked.stderr


def test_hook_skips_merges(repo: Path) -> None:
    """합칠 때는 다른 브랜치의 줄이 통째로 더해진 것으로 보인다: 그 줄은 그 브랜치의 커밋에서 이미 봤다."""
    put(repo, "a.md", "- 처음")
    assert git(repo, "commit", "-m", "처음").returncode == 0
    assert git(repo, "checkout", "-q", "-b", "side").returncode == 0
    put(repo, "b.md", CARRIED)
    assert git(repo, "commit", "-m", "곁가지").returncode == 0
    assert git(repo, "checkout", "-q", "-").returncode == 0
    assert quotes.main(["install", "--repo", str(repo)]) == 0
    assert git(repo, "merge", "--no-ff", "--no-commit", "side").returncode == 0
    assert git(repo, "commit", "-m", "곁가지를 합친다").returncode == 0


def test_install_leaves_hooks_it_did_not_write(repo: Path) -> None:
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "pre-commit").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert quotes.main(["install", "--repo", str(repo)]) == 1
    assert (hooks / "pre-commit").read_text(encoding="utf-8") == "#!/bin/sh\nexit 0\n"
    assert not (hooks / "commit-msg").exists()


def test_install_leaves_a_custom_hooks_path(repo: Path) -> None:
    assert git(repo, "config", "core.hooksPath", "elsewhere").returncode == 0
    assert quotes.main(["install", "--repo", str(repo)]) == 1
    assert not (repo / ".git" / "hooks" / "quotes.py").exists()


def test_install_twice_is_fine(repo: Path) -> None:
    assert quotes.main(["install", "--repo", str(repo)]) == 0
    assert quotes.main(["install", "--repo", str(repo)]) == 0


def test_scan_lists_lines_in_tracked_files(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(repo, "a.md", "- 받침대를 낮췄다\n" + CARRIED)
    put(repo, "b.md", "- 나사는 네 개다")
    assert quotes.main(["scan", "--repo", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "a.md:2" in out and "b.md" not in out
    assert quotes.main(["scan", "--repo", str(repo), "b.md"]) == 0
