"""레포 구조 검사: 바탕(horilab_*)과 젠가(jenga_*), horibot과의 경계 (horibot 0046의 4, jenga 0003의 1).

uv 워크스페이스에서는 모든 패키지가 한 가상환경에 깔려서, 경계를 어기는 import도 PC에서는 그냥 돈다.
그래서 소스를 읽어 import를 확인한다. 경계 규칙의 원본은 이 파일이다. 아직 없는 패키지의 규칙도 미리 둔다.
설계 쪽(design/)은 따로 된 uv 프로젝트이고, 그 검사(horibot 설계 라이브러리 허용 목록)는 설계 코드를 옮길 때 더한다.
"""

import ast
import importlib.metadata
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# 폴더마다 패키지 import 이름의 앞머리: base/는 여러 응용이 같이 쓸 바탕, modules/는 젠가 실행 모듈이다.
PREFIXES = {"base": "horilab_", "modules": "jenga_"}

# 실행 쪽이 horibot에서 부를 수 있는 것은 버스 패키지뿐이다. 모듈과는 Zenoh 메시지로만 말한다 (경계 1).
HORIBOT_ALLOWED = {"horibot_bus"}
# 시뮬레이션 입구는 탑만 환경과 평가 도구만 쓴다 (경계 4).
SIM_ENTRY = "horibot_sim"
SIM_ENTRY_USERS = {"jenga_sim", "horilab_learn"}
# 실행 쪽은 설계 쪽을 부르지 않는다 (설계는 따로 된 프로젝트다, 0046의 6).
DESIGN = {"jenga_design"}

# 패키지마다 부를 수 있는 레포 안 패키지(horibot_*, horilab_*, jenga_*)의 허용 목록 (0003의 1의 표).
# 새 패키지는 여기에 먼저 넣는다. 바탕이 젠가를 부르지 않는 것(경계 6)도 이 목록이 막는다.
ALLOWED = {
    "horilab_msgs": set(),
    "horilab_runtime": {"horilab_msgs"},
    "horilab_record": {"horilab_msgs", "horilab_runtime"},
    "horilab_archive": {"horilab_msgs"},
    "horilab_robot": {"horilab_msgs", "horibot_bus"},
    "horilab_policy": {"horilab_msgs"},
    "horilab_runner": {"horilab_msgs", "horilab_policy", "horilab_runtime"},
    "horilab_vision": {"horilab_msgs"},
    "horilab_learn": {
        "horilab_msgs",
        "horilab_policy",
        "horilab_record",
        "horilab_vision",
        "horibot_sim",
    },
    "horilab_pipeline": {"horilab_archive", "horilab_learn"},
    # 정답 도구(CVAT) 잇기. 파이프라인에는 entry points로 걸린다 (jenga 0010)
    "horilab_annotate": {"horilab_archive", "horilab_pipeline"},
    "horilab_gateway": {"horilab_msgs", "horilab_runtime"},
    "jenga_msgs": {"horilab_msgs"},
    "jenga_tower": {"horilab_msgs", "jenga_msgs"},
    # 장면: 본 것과 한 일을 모아 블록마다 자세·꼴·관계를 든다. 계산만 한다 (0003의 1, 걸음 2)
    "jenga_scene": {"horilab_msgs", "jenga_msgs", "jenga_tower"},
    "jenga_policy": {"horilab_msgs", "horilab_policy", "jenga_msgs", "jenga_scene", "jenga_tower"},
    "jenga_skills": {"horilab_msgs", "horilab_robot", "jenga_msgs", "jenga_tower"},
    "jenga_perception": {
        "horibot_bus",
        "horilab_msgs",
        "horilab_runtime",
        "horilab_vision",
        "jenga_msgs",
        "jenga_tower",
    },
    "jenga_game": {
        "horibot_bus",
        "horilab_msgs",
        "horilab_policy",
        "horilab_robot",
        "horilab_runner",
        "horilab_runtime",
        "jenga_msgs",
        "jenga_scene",
        "jenga_skills",
        "jenga_tower",
    },
    "jenga_sim": {"horibot_sim", "horilab_msgs", "horilab_runtime", "jenga_msgs", "jenga_tower"},
    # 재생 벤치: 지난 판의 기록을 보기에 다시 넣는다. 대결 밖에서 돈다 (0003의 9의 걸음 0)
    "jenga_replay": {
        "horibot_bus",
        "horilab_msgs",
        "horilab_policy",
        "horilab_vision",
        "jenga_msgs",
        "jenga_perception",
        "jenga_policy",
        "jenga_scene",
        "jenga_tower",
    },
    # 탑 모양으로 정답 그리기, 손끝 환경의 강화학습 (0007의 1). 파이프라인에는 entry points로 이름만 걸린다 (바탕은
    # 젠가를 부르지 않는다). 지금 손 규칙(jenga_skills)은 기준선으로만 부른다
    "jenga_learn": {
        "horilab_archive",
        "horilab_learn",
        "horilab_pipeline",
        "horilab_policy",
        "horilab_vision",
        "jenga_msgs",
        "jenga_policy",
        "jenga_sim",
        "jenga_skills",
        "jenga_tower",
    },
    "jenga_backend": {"horilab_gateway", "horilab_msgs", "horilab_runtime", "jenga_msgs"},
}

# 계산만 하는 패키지: 통신(Zenoh, 버스, 모듈 틀, 로봇, 실행기, 출입구)을 부르지 않는다 (0003의 1).
PURE_PACKAGES = {
    "horilab_msgs",
    "horilab_policy",
    "jenga_msgs",
    "jenga_tower",
    "jenga_scene",
    "jenga_policy",
}
COMMUNICATION = {
    "zenoh",
    "horibot_bus",
    "horilab_gateway",
    "horilab_robot",
    "horilab_runner",
    "horilab_runtime",
}

# 정책은 통신하지 않는다: 받은 값에서 낼 값만 계산하고, 통신과 기록은 정책 실행기가 한다 (경계 7).
POLICY_PACKAGES = {"jenga_policy"}
POLICY_BANNED = COMMUNICATION | {"horilab_learn", "jenga_skills"}

# 대결 중 도는 패키지는 NAS의 DB와 MLflow를 부르지 않는다. 게임이 도는 길에 NAS가 없다 (경계 10, 0003의 1).
LIVE_PACKAGES = {
    "horilab_msgs",
    "horilab_policy",
    "horilab_record",
    "horilab_robot",
    "horilab_runner",
    "horilab_runtime",
    "horilab_vision",
    "jenga_backend",
    "jenga_game",
    "jenga_msgs",
    "jenga_perception",
    "jenga_policy",
    "jenga_scene",
    "jenga_skills",
    "jenga_tower",
}
NAS_LIBRARIES = {"psycopg", "sqlalchemy", "mlflow"}
# 대결 중 도는 패키지는 학습과 파이프라인을 부르지 않는다. 모델은 `models/`의 파일로만 읽는다 (jenga 0008의 8).
LEARNING_SIDE = {"horilab_learn", "horilab_pipeline"}

INTERNAL_PREFIXES = ("horibot_", "horilab_", "jenga_")

# 사람 확인을 보내는 곳은 horilab_gateway의 잠금 풀기 하나다 (경계 9, jenga 0005의 4). 로봇 쪽 포트의 `confirm`을
# 부르는 호출을 센다. 라우터의 접근 규칙으로도 막는 것은 horibot에 붙일 때 더한다 (0005의 7의 차례 5).
CONFIRM_SENDER = "horilab_gateway"

# 화면 꾸러미 (경계 8, 6): 화면은 백엔드의 REST와 WSS만 안다. 바탕 화면 조각은 젠가 화면을 모른다.
WEB_PACKAGES = (".", "base/web", "web")
WEB_BANNED = ("zenoh", "@eclipse-zenoh/", "@horibot/", "horibot")
WEB_BASE = "base/web"
WEB_JENGA = "@jenga/"


def _projects() -> dict[str, Path]:
    """base/와 modules/ 아래 pyproject.toml이 있는 폴더를 import 이름으로 찾는다."""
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
    """base/<이름>은 horilab_<이름>, modules/<이름>은 jenga_<이름>을 src/ 아래에 둔다."""
    for name, path in PROJECTS.items():
        assert (path / "src" / name).is_dir(), f"{path.relative_to(ROOT)}: src/{name}/가 없다"


@pytest.mark.parametrize("name", sorted(PROJECTS))
def test_packages_have_an_allow_list(name: str) -> None:
    assert name in ALLOWED, f"{name}: 새 패키지는 ALLOWED에 먼저 넣는다 (0003의 1의 표)"


@pytest.mark.parametrize("name", sorted(set(PROJECTS) & set(ALLOWED)))
def test_packages_import_only_what_they_may(name: str) -> None:
    for path, imports in _imports(name).items():
        internal = {n for n in imports if n.startswith(INTERNAL_PREFIXES)} - {name}
        found = internal - ALLOWED[name]
        assert not found, (
            f"{path.relative_to(ROOT)}: {sorted(found)}. {name}이 부를 수 있는 것은 "
            f"{sorted(ALLOWED[name])}다 (0003의 1)"
        )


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


@pytest.mark.parametrize("name", sorted(PURE_PACKAGES & set(PROJECTS)))
def test_pure_packages_do_not_communicate(name: str) -> None:
    for path, imports in _imports(name).items():
        found = imports & COMMUNICATION
        assert not found, f"{path.relative_to(ROOT)}: {sorted(found)}. 이 패키지는 계산만 한다"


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
        found = imports & LEARNING_SIDE
        assert not found, (
            f"{path.relative_to(ROOT)}: {sorted(found)}. 대결 중에는 학습과 파이프라인을 부르지 않는다"
        )


@pytest.mark.parametrize("name", sorted(PROJECTS))
def test_packages_declare_their_imports(name: str) -> None:
    """한 환경에 다 깔린 PC에서는 적지 않은 의존성이 드러나지 않는다. 바탕은 떼어 낼 때 그대로 옮긴다."""
    project = PROJECTS[name]
    data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    declared: set[str] = set()
    # 따로 까는 묶음(optional-dependencies)도 적은 것이다: 그 꾸러미는 쓰는 함수 안에서 부른다
    extras = [
        r for group in data["project"].get("optional-dependencies", {}).values() for r in group
    ]
    for requirement in [*data["project"].get("dependencies", []), *extras]:
        match = re.match(r"[A-Za-z0-9._-]+", requirement)
        assert match, f"{project.name}/pyproject.toml: {requirement}"
        declared.add(_normalize(match.group(0)))
    for path, imports in _imports(name).items():
        for module in imports - set(sys.stdlib_module_names) - {name}:
            if module.startswith(INTERNAL_PREFIXES):
                distributions = {_normalize(module)}
            else:
                distributions = {_normalize(d) for d in _DISTRIBUTIONS.get(module, [])}
            where = f"{path.relative_to(ROOT)}: {module}"
            assert distributions, f"{where}을 내는 배포판을 찾지 못했다"
            assert distributions & declared, f"{where}이 {project.name}/pyproject.toml에 없다"


def _confirm_calls(path: Path) -> int:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "confirm"
    )


def test_only_the_gateway_sends_the_human_confirm() -> None:
    """사람 확인 키에 쓰는 함수는 horilab_gateway에만 두고, 부르는 곳은 누름 받는 곳 하나다 (horibot 0046의 8)."""
    for name in sorted(set(PROJECTS) - {CONFIRM_SENDER}):
        for path in _source_files(name):
            assert _confirm_calls(path) == 0, (
                f"{path.relative_to(ROOT)}: 사람 확인은 horilab_gateway의 잠금 풀기만 보낸다 (경계 9)"
            )
    if CONFIRM_SENDER in PROJECTS:
        calls = sum(_confirm_calls(path) for path in _source_files(CONFIRM_SENDER))
        assert calls == 1, (
            f"horilab_gateway에서 사람 확인을 보내는 곳은 잠금 풀기 하나다 ({calls}곳)"
        )


def _web_dependencies(folder: str) -> set[str]:
    data = json.loads((ROOT / folder / "package.json").read_text(encoding="utf-8"))
    return {
        name
        for field in ("dependencies", "devDependencies", "peerDependencies")
        for name in data.get(field, {})
    }


@pytest.mark.parametrize("folder", WEB_PACKAGES)
def test_screens_know_only_the_backend(folder: str) -> None:
    found = {d for d in _web_dependencies(folder) if d.startswith(WEB_BANNED)}
    assert not found, (
        f"{folder}/package.json: {sorted(found)}. 화면은 백엔드의 REST와 WSS만 안다 (경계 8)"
    )


def test_the_base_screen_parts_do_not_know_jenga() -> None:
    found = {d for d in _web_dependencies(WEB_BASE) if d.startswith(WEB_JENGA)}
    assert not found, (
        f"{WEB_BASE}/package.json: {sorted(found)}. 바탕 화면 조각은 젠가 화면을 모른다 (경계 6)"
    )


# 갈래 폴더(rnd/)의 학습 코드는 끝날 때 스스로 실험 기록(NAS의 MLflow, 0008의 1)에 올린다. 따로 부르는 걸음으로 두면
# 빠진다 (2026-12-24: 값 망과 SmolVLA 학습 여덟이 기록 없이 돌았다). 학습하는 파일은 기울기로 가중치를 고치는
# 파일(`.backward()`)과 바탕의 학습 고리(`rl.train`)를 부르는 파일이다.
TRAINING_CALLS = {"backward", "rl.train"}
TRACKING_CALLS = {"log_training", "track.after_training"}


def _calls(path: Path) -> set[str]:
    """파일이 부르는 것들의 이름: `f()`는 f, `a.f()`는 f와 a.f."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
            if isinstance(node.func.value, ast.Name):
                names.add(f"{node.func.value.id}.{node.func.attr}")
    return names


def test_branch_training_code_logs_to_the_experiment_tracker() -> None:
    silent = [
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "rnd").glob("*/*.py"))
        if (calls := _calls(path)) & TRAINING_CALLS and not calls & TRACKING_CALLS
    ]
    assert not silent, f"학습하고도 실험 기록에 올리지 않는 갈래 코드: {silent}"
