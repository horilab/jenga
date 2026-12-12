"""실험 단계: 레포의 한 커밋에서 실험 폴더를 꺼내, NAS의 입력을 받아 uv 스크립트를 돌리고, 결과 폴더를 NAS에 올린다.

NAS는 임시 폴더로 흉내 낸다. 레포는 임시 git 레포에 커밋 하나를 만든다 (일꾼의 작업 트리는 건드리지 않는다).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from horilab_pipeline.experiment import run_experiment
from horilab_pipeline.steps import StepContext

SCRIPT = """# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
text = (src / "clip" / "note.txt").read_text(encoding="utf-8")
print("읽었다", text)
if "fail" in sys.argv[3:]:
    (out / "partial.txt").write_text("반쯤", encoding="utf-8")
    sys.exit(3)
(out / "result.json").write_text(json.dumps({"chars": len(text)}), encoding="utf-8")
"""


class FolderNas:
    """NAS 공유 폴더 대신 쓰는 PC 폴더 (horilab_archive.nas.Nas의 copy_down, copy_up, missing_up만)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def copy_down(self, rel: str, local: Path, files: list[str] | None = None) -> None:
        local.mkdir(parents=True, exist_ok=True)
        source = self.root / rel
        if source.is_dir():
            shutil.copytree(source, local, dirs_exist_ok=True)
        else:
            shutil.copy2(source, local / source.name)

    def copy_up(self, local: Path, rel: str) -> None:
        shutil.copytree(local, self.root / rel, dirs_exist_ok=True)

    def missing_up(self, local: Path, rel: str) -> list[str]:
        return [
            path.relative_to(local).as_posix()
            for path in local.rglob("*")
            if path.is_file() and not (self.root / rel / path.relative_to(local)).exists()
        ]


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, str]:
    """실험 폴더 rnd/001-x에 스크립트 하나를 커밋한 레포와 그 커밋."""
    root = tmp_path / "jenga"
    (root / "rnd" / "001-x").mkdir(parents=True)
    (root / "rnd" / "001-x" / "count.py").write_text(SCRIPT, encoding="utf-8")
    (root / "README.md").write_text("레포의 다른 파일", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "실험")
    return root, git(root, "rev-parse", "HEAD")


@pytest.fixture
def nas(tmp_path: Path) -> FolderNas:
    store = tmp_path / "nas"
    (store / "jenga" / "records" / "clip").mkdir(parents=True)
    (store / "jenga" / "records" / "clip" / "note.txt").write_text("블록 셋", encoding="utf-8")
    return FolderNas(store)


def args(commit: str, *extra: str) -> dict[str, object]:
    return {
        "commit": commit,
        "folder": "rnd/001-x",
        "script": "count.py",
        "argv": ["{in}", "{out}", *extra],
        "inputs": {"clip": "jenga/records/clip"},
        "out": "jenga/experiments/001-x/7",
    }


def test_the_script_runs_from_the_commit_and_its_results_reach_the_nas(
    repo: tuple[Path, str], nas: FolderNas, tmp_path: Path
) -> None:
    root, commit = repo
    ctx = StepContext(job_id=7, attempt=1, worker="macbook")
    done = run_experiment(args(commit), ctx, nas=nas, repo=root, work=tmp_path / "work")
    assert done["result"] == {"chars": 4}  # "블록 셋"
    assert done["out"] == "jenga/experiments/001-x/7"
    assert done["worker"] == "macbook" and done["commit"] == commit
    up = nas.root / "jenga" / "experiments" / "001-x" / "7"
    assert json.loads((up / "result.json").read_text(encoding="utf-8")) == {"chars": 4}
    assert "읽었다 블록 셋" in (up / "log.txt").read_text(encoding="utf-8")
    # 커밋의 실험 폴더만 꺼낸다 (레포의 다른 파일은 없다)
    assert not (tmp_path / "work" / "code" / "README.md").exists()


def test_a_failing_script_still_uploads_what_it_wrote_and_fails_the_job(
    repo: tuple[Path, str], nas: FolderNas, tmp_path: Path
) -> None:
    root, commit = repo
    ctx = StepContext(job_id=7, attempt=1, worker="laptop")
    with pytest.raises(RuntimeError, match="끝 코드 3"):
        run_experiment(args(commit, "fail"), ctx, nas=nas, repo=root, work=tmp_path / "work")
    up = nas.root / "jenga" / "experiments" / "001-x" / "7"
    assert (up / "partial.txt").read_text(encoding="utf-8") == "반쯤"
    assert "읽었다" in (up / "log.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "bad",
    [{"folder": "../outside"}, {"script": "../count.py"}, {"folder": "/abs"}, {"commit": "main"}],
)
def test_paths_outside_the_folder_and_branch_names_are_refused(
    repo: tuple[Path, str], nas: FolderNas, tmp_path: Path, bad: dict[str, str]
) -> None:
    root, commit = repo
    ctx = StepContext(job_id=7, attempt=1, worker="home-pc")
    with pytest.raises(ValueError):
        run_experiment(args(commit) | bad, ctx, nas=nas, repo=root, work=tmp_path / "work")
