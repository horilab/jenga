"""레포 구조 검사: 바탕(horilab_*)과 젠가(jenga_*), horibot과의 경계 (horibot 0046의 4).

uv 워크스페이스에서는 모든 패키지가 한 가상환경에 깔려서, 경계를 어기는 import도 PC에서는 그냥 돈다.
그래서 소스를 읽어 import를 확인한다. 경계 규칙의 원본은 이 파일이다. 아직 없는 패키지의 규칙도 미리 둔다.
설계 쪽(design/)은 따로 된 uv 프로젝트이고, 그 검사(horibot 설계 라이브러리 허용 목록)는 설계 코드를 옮길 때 더한다.
"""

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# 폴더마다 패키지 import 이름의 앞머리: platform/은 여러 응용이 같이 쓸 바탕, modules/는 젠가 실행 모듈이다.
PREFIXES = {"platform": "horilab_", "modules": "jenga_"}

# 실행 쪽이 horibot에서 부를 수 있는 것은 버스 패키지뿐이다. 모듈과는 Zenoh 메시지로만 말한다 (경계 1).
HORIBOT_ALLOWED = {"horibot_bus"}
# 시뮬레이션 입구는 탑만 환경과 평가 도구만 쓴다 (경계 4).
SIM_ENTRY = "horibot_sim"
SIM_ENTRY_USERS = {"jenga_sim", "horilab_learn"}
# 실행 쪽은 설계 쪽을 부르지 않는다 (설계는 따로 된 프로젝트다, 0046의 6).
DESIGN = {"jenga_design"}

# 정책은 통신하지 않는다: 받은 값에서 낼 값만 계산하고, 통신과 기록은 정책 실행기가 한다 (경계 7).
POLICY_PACKAGES = {"jenga_policy"}
POLICY_BANNED = {"zenoh", "horibot_bus", "horilab_runtime", "horilab_gateway", "jenga_skills"}

# 대결 중 도는 모듈은 NAS의 DB와 MLflow를 부르지 않는다. 게임이 도는 길에 NAS가 없다 (경계 10).
LIVE_PACKAGES = {
    "horilab_runtime",
    "jenga_game",
    "jenga_skills",
    "jenga_perception",
    "jenga_policy",
}
NAS_LIBRARIES = {"psycopg", "sqlalchemy", "mlflow"}


def _projects() -> dict[str, Path]:
    """platform/과 modules/ 아래 pyproject.toml이 있는 폴더를 import 이름으로 찾는다."""
    found: dict[str, Path] = {}
    for folder, prefix in PREFIXES.items():
        base = ROOT / folder
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            if (path / "pyproject.toml").exists():
                found[prefix + path.name.replace("-", "_")] = path
    return found


PROJECTS = _projects()
BASE = sorted(name for name in PROJECTS if name.startswith("horilab_"))


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _source_files(name: str) -> list[Path]:
    return sorted((PROJECTS[name] / "src" / name).rglob("*.py"))


def _imports(name: str) -> dict[Path, set[str]]:
    return {path: _top_level_imports(path) for path in _source_files(name)}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


_DISTRIBUTIONS = importlib.metadata.packages_distributions()


def test_packages_live_under_their_import_name() -> None:
    """platform/<이름>은 horilab_<이름>, modules/<이름>은 jenga_<이름>을 src/ 아래에 둔다."""
    for name, path in PROJECTS.items():
        assert (path / "src" / name).is_dir(), f"{path.relative_to(ROOT)}: src/{name}/가 없다"


@pytest.mark.parametrize("name", BASE)
def test_base_does_not_know_jenga(name: str) -> None:
    for path, imports in _imports(name).items():
        found = {n for n in imports if n.startswith("jenga_")}
        assert not found, (
            f"{path.relative_to(ROOT)}: {sorted(found)}. 바탕은 젠가를 모른다 (경계 6)"
        )


@pytest.mark.parametrize("name", sorted(PROJECTS))
def test_run_side_uses_only_the_bus_from_horibot(name: str) -> None:
    allowed = HORIBOT_ALLOWED | ({SIM_ENTRY} if name in SIM_ENTRY_USERS else set())
    for path, imports in _imports(name).items():
        horibot = {n for n in imports if n.startswith("horibot_")} - allowed
        assert not horibot, f"{path.relative_to(ROOT)}: {sorted(horibot)}. horibot은 버스로만 쓴다"
        design = imports & DESIGN
        assert not design, (
            f"{path.relative_to(ROOT)}: {sorted(design)}. 실행 쪽은 설계 쪽을 부르지 않는다"
        )


@pytest.mark.parametrize("name", sorted(POLICY_PACKAGES & set(PROJECTS)))
def test_policy_does_not_communicate(name: str) -> None:
    for path, imports in _imports(name).items():
        found = imports & POLICY_BANNED
        assert not found, f"{path.relative_to(ROOT)}: {sorted(found)}. 정책은 계산만 한다 (경계 7)"


@pytest.mark.parametrize("name", sorted(LIVE_PACKAGES & set(PROJECTS)))
def test_live_modules_stay_off_the_nas(name: str) -> None:
    for path, imports in _imports(name).items():
        found = imports & NAS_LIBRARIES
        assert not found, (
            f"{path.relative_to(ROOT)}: {sorted(found)}. 대결 중에는 NAS를 부르지 않는다"
        )


@pytest.mark.parametrize("name", sorted(PROJECTS))
def test_packages_declare_their_imports(name: str) -> None:
    """한 환경에 다 깔린 PC에서는 적지 않은 의존성이 드러나지 않는다. 바탕은 떼어 낼 때 그대로 옮긴다."""
    project = PROJECTS[name]
    data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    declared: set[str] = set()
    for requirement in data["project"].get("dependencies", []):
        match = re.match(r"[A-Za-z0-9._-]+", requirement)
        assert match, f"{project.name}/pyproject.toml: {requirement}"
        declared.add(_normalize(match.group(0)))
    for path, imports in _imports(name).items():
        for module in imports - set(sys.stdlib_module_names) - {name}:
            if module.startswith(("horibot_", "horilab_", "jenga_")):
                distributions = {_normalize(module)}
            else:
                distributions = {_normalize(d) for d in _DISTRIBUTIONS.get(module, [])}
            where = f"{path.relative_to(ROOT)}: {module}"
            assert distributions, f"{where}을 내는 배포판을 찾지 못했다"
            assert distributions & declared, f"{where}이 {project.name}/pyproject.toml에 없다"
