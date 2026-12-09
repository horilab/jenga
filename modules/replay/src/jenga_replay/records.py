"""기록 읽기: 지난 실물 판의 버티기를 보기로 다시 연다.

- 버티기 파일은 R1 도구(horibot `build/jenga-r1/r1.py hold`)가 판 폴더 `r1/<날짜>/holds/<이름>.json`에 쓴 꼴이다: 색 장의
  경로, 팔이 셈한 카메라 자리(`T_cam` = 로봇 상태의 링크 5 × 손-눈), 관절 각, 렌즈 값. 장은 판 중과 같은 셈
  (`jenga_perception.hold.recorded_hold`)으로 읽는다.
- 카메라 자리는 판 중처럼 사진마다 깊이의 책상 평면으로 기울기와 높이를 고친다 (`horilab_vision.table`,
  `horibot_bus.calibration.table_fix`). 자세 표(남은 어긋남 표)는 넣지 않는다: 2026-12-08 판에서 낡아 먼 보기를
  8.1 mm 어긋나게 했다 (jenga 0006의 1).
- 2026-12-08 판은 버티기와 가까운 보기 이름이 후보와 다시 띄운 판마다 겹쳐 덮어썼다. 남은 파일만 읽는다: 장은 카메라
  기록에 다 있지만, 덮어쓴 보기의 팔 자세는 없다. 같은 이름의 판 중 답은 장 이름이 버티기와 같을 때만 쓴다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from horibot_bus.calibration import TableFix, table_fix

from horilab_vision.table import table_plane
from jenga_perception.hold import Hold, recorded_hold
from jenga_perception.near import TOP, Shot
from jenga_replay.plane import median_depth, median_gray

FRAMES = 5
"""버티기에서 쓸 가운데 장 수 (params의 [look] frames와 같다: 버티기는 3장이라 모두)"""
CAMERA = re.compile(r"[\\/]records[\\/](camera[\\/].+)$")
DIGITS = re.compile(r"\D")


@dataclass(frozen=True)
class Target:
    """먼 보기가 낸 과녁 블록: 셀 좌표 가운데 [mm]와 길이 방향 [°]."""

    xy_mm: tuple[float, float]
    yaw_deg: float

    @property
    def xy(self) -> np.ndarray:
        return np.array(self.xy_mm) / 1000.0


@dataclass(frozen=True)
class View:
    """다시 연 버티기 하나."""

    run: str
    """판 폴더 이름 (날짜)"""
    name: str
    """버티기 이름"""
    group: str
    """견줌 묶음 (같은 블록, 같은 단계)"""
    hold: Hold
    q_deg: tuple[float, ...]
    fix: TableFix
    """책상 평면 고침 (`camera`가 고친 카메라 → 셀)"""
    target: Target | None
    result: dict[str, Any] | None
    """판 중 셈의 답 (가까운 보기 파일, 있으면)"""

    def shot(self, top: float = TOP, one: bool = False) -> Shot:
        """버티기의 장들의 가운데 값으로 (걸음 0), one이면 가운데 장 하나로 (보기 v1, 걸음 1: 책상 평면 고침도 그 장으로)."""
        if not one:
            return Shot(
                median_gray(self.hold.images),
                median_depth(self.hold.depths),
                self.fix.camera,
                self.hold.K,
                top,
            )
        k = len(self.hold.images) // 2
        depth = self.hold.depths[k]
        plane = table_plane([depth], self.hold.K, self.hold.T_cam)
        camera = table_fix(self.hold.T_cam, self.q_deg, plane.n, plane.d).camera
        return Shot(
            median_gray([self.hold.images[k]]), median_depth([depth]), camera, self.hold.K, top
        )


class Records:
    """horibot `records/` 폴더 (판 폴더 `r1/<날짜>`, 카메라 기록 `camera/<폴더>`)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def locate(self, path: str) -> Path:
        """버티기 파일에 적힌 장 경로를 이 PC의 records 폴더로 옮긴다."""
        found = CAMERA.search(path)
        return self.root / found.group(1).replace("\\", "/") if found else Path(path)

    def day(self, run: str) -> Path:
        return self.root / "r1" / run

    def load(
        self,
        path: Path,
        *,
        run: str,
        group: str,
        target: Target | None = None,
        result: dict[str, Any] | None = None,
    ) -> View:
        poses = json.loads(path.read_text(encoding="utf-8"))
        held = poses["holds"][0]
        hold = recorded_hold(poses, held, FRAMES, locate=self.locate)
        q = tuple(float(v) for v in held["q_deg"])
        plane = table_plane(hold.depths, hold.K, hold.T_cam)
        fix = table_fix(hold.T_cam, q, plane.n, plane.d)
        return View(run, path.stem, group, hold, q, fix, target, result)


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _target(block: dict[str, Any]) -> Target:
    return Target(
        (float(block["center_mm"][0]), float(block["center_mm"][1])), float(block["yaw_deg"])
    )


def near_1207(rec: Records) -> Iterator[View]:
    """2026-12-07 판 1의 가까운 보기 버티기 67개 (블록 둘: 손목 뒤집음 d1-b1 40개, 안 뒤집음 d1-b2 27개). 그리퍼를
    벌린 장(`-g숫자-`)과 풀기 뒤(`-after`)는 뺀다 (12-07 견주기와 같게)."""
    run = "2026-12-07"
    day = rec.day(run)
    plans = {"d1-b1": "grasp-d1-pick-9", "d1-b2": "grasp-d1-pick-9-b2"}
    for group, plan in plans.items():
        target = _target(_json(day / "plans" / f"{plan}.json")["block"])
        for path in sorted((day / "holds").glob(f"{group}-*.json")):
            if re.search(r"-g\d+-", path.stem) or path.stem.endswith("-after"):
                continue
            yield rec.load(path, run=run, group=group, target=target)


def _same_frames(hold_file: Path, result: dict[str, Any]) -> bool:
    held = _json(hold_file)["holds"][0]["frames"]
    stamps = [DIGITS.sub("", Path(f.replace("\\", "/")).name) for f in held]
    answered = [DIGITS.sub("", f) for f in result.get("frames", [])]
    return stamps == answered


TARGET_LINE = re.compile(
    r"과녁 \[\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\] mm, 길이 방향 ([-0-9.]+)°"
)
HOLD_LINE = re.compile(r"버티기 (\S+): 장")


def log_targets(folder: Path) -> dict[str, Target]:
    """쌓기 순서 도구의 판 기록(`*.log`, 쓴 차례로)에서 가까운 보기 버티기마다 그 앞의 과녁 (`8. ]`처럼 숫자 뒤에 빈칸이 오는 줄도 읽는다). 블록을 못 찾은 보기는
    계획 파일을 쓰지 않아 과녁이 여기에만 있다 (2026-12-08 판 뒤 확인과 같은 셈). 같은 이름은 마지막 것이 남는다."""
    out: dict[str, Target] = {}
    current: Target | None = None
    for log in sorted(folder.glob("*.log"), key=lambda f: f.stat().st_mtime):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            found = TARGET_LINE.search(line)
            if found:
                current = Target(
                    (float(found.group(1)), float(found.group(2))), float(found.group(4))
                )
            held = HOLD_LINE.match(line)
            if held and current is not None and re.search(r"-n\d+$", held.group(1)):
                out[held.group(1)] = current
    return out


def near_1208(rec: Records) -> Iterator[View]:
    """2026-12-08 쌓기 판의 가까운 보기 가운데 버티기 파일이 남은 것. 과녁(먼 보기, 자세 표 옮김이 든 자리)은 쌓기
    순서 도구의 판 기록(horibot `build/stack-2026-12-08/*.log`)에서 그 버티기 바로 앞의 것을 읽는다: 블록을 못 찾은
    보기는 계획 파일을 쓰지 않아, 같은 이름의 계획 파일은 앞 판의 것일 수 있다. 판 기록이 없을 때만 계획 파일을 쓴다."""
    run = "2026-12-08"
    day = rec.day(run)
    from_logs = log_targets(rec.root.parent / "build" / "stack-2026-12-08")
    for path in sorted((day / "holds").glob("s*-t*-n*.json")):
        name = path.stem
        if not re.fullmatch(r"s\d{2}-t\d+-n\d+", name):
            continue
        plan = day / "plans" / f"near-{name}.json"
        target = from_logs.get(name)
        if target is None and plan.exists():
            target = _target(_json(plan)["target"])
        answer = day / "near" / f"{name}.json"
        result = _json(answer) if answer.exists() else None
        if result is not None and not _same_frames(path, result):
            result = None
        yield rec.load(path, run=run, group=name[:3], target=target, result=result)


def far_1208(rec: Records) -> Iterator[View]:
    """2026-12-08 쌓기 판의 먼 보기 버티기 (집는 자리 보기 자세 pick-9에서, 시도마다)."""
    run = "2026-12-08"
    day = rec.day(run)
    for path in sorted((day / "holds").glob("s*-t*-far.json")):
        yield rec.load(path, run=run, group=path.stem[:3])


def placed_1208(rec: Records) -> Iterator[tuple[View, dict[str, Any]]]:
    """2026-12-08 쌓기 판에서 블록을 놓고 올라와 찍은 버티기와 그 블록의 쌓기 기록 (`stack.json`의 한 줄)."""
    run = "2026-12-08"
    day = rec.day(run)
    entries = {e["name"]: e for e in _json(day / "stack.json")["placed"]}
    for path in sorted((day / "holds").glob("s*-t*-placed.json")):
        name = path.stem.removesuffix("-placed")
        entry = entries.get(name)
        if entry is None:
            continue
        yield rec.load(path, run=run, group=name[:3]), entry
