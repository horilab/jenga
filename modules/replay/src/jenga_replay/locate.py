"""실험 locate (2026-12-12, 실물 묶음 할 일 1): 지난 실물 판의 여러 각도 탑 재기 버티기에서 먼 보기(분할 모델 + 깊이
상자)로 블록을 내고, 그 블록들로 탑 자리를 손 고르기 없이 푼다 (`jenga_tower.locate`). 그 판에서 내가 숫자를 보고 손으로
넣은 자리(`place --at`)와 견준다.

- 카메라 자리는 판 중처럼 사진마다 책상 평면으로 고친다 (`Records.load`).
- 볼 곳은 값 파일의 설계 탑 자리 둘레다 (`tower_region`): 손 고른 자리가 설계 자리에서 20 mm 안팎이라 들어간다.
- 보기마다 따로 푼 자리와, 모든 보기의 블록을 모아 푼 자리를 낸다.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from jenga_replay.records import Records

RUNS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "2026-12-12": ("looks-13-v*.json", (176.05, 164.6, 2.905)),
}
"""판 → (탑 재기 버티기 꼴, 그 판에서 손으로 넣은 탑 자리 x, y [mm], 방향 [°])"""


def run_locate(rec: Records, out: Path, model_dir: Path) -> dict[str, Any]:
    from horilab_vision.models import load_seg
    from jenga_perception.far import see_far, tower_region
    from jenga_tower import TowerGeometry, load_params
    from jenga_tower.locate import locate_tower

    params = load_params(Path("params") / "jenga.toml")
    _, model = load_seg(model_dir)
    region = tower_region(TowerGeometry(params), params)

    def segment(image: np.ndarray) -> Any:
        return model.predict(image, threshold=params.look.min_score)

    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    lines = ["# 탑 찾기 (locate)", ""]
    for run, (pattern, hand) in RUNS.items():
        day = rec.day(run)
        everything = []
        rows = []
        for path in sorted((day / "holds").glob(pattern)):
            view = rec.load(path, run=run, group="looks")
            hold = replace(view.hold, T_cam=view.fix.camera)
            far = see_far(hold, segment, params, region)
            blocks = list(far.seen.blocks)
            everything += blocks
            found = locate_tower(params, blocks)
            rows.append((view.name, len(blocks), found))
        found = locate_tower(params, everything)
        lines += [
            f"## {run} (손으로 넣은 자리 {hand[0]:.2f}, {hand[1]:.2f} mm, {hand[2]:.3f}°)",
            "",
            "| 보기 | 블록 | x [mm] | y [mm] | 방향 [°] | 손 자리와 차 [mm] | 쓴 블록 (홀·짝) | 남은 차 [mm] |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, n, f in [*rows, ("모두", len(everything), found)]:
            if f is None:
                lines.append(f"| {name} | {n} | 못 찾음 | | | | | |")
                continue
            x, y = (v * 1000 for v in f.place.center)
            yaw = math.degrees(f.place.yaw)
            d = math.hypot(x - hand[0], y - hand[1])
            lines.append(
                f"| {name} | {n} | {x:.2f} | {y:.2f} | {yaw:.3f} | {d:.2f} | {f.used} ({f.odd}·{f.even}) | {f.rms_mm:.2f} |"
            )
        report[run] = {
            "hand": hand,
            "views": [
                {
                    "view": name,
                    "blocks": n,
                    "found": None
                    if f is None
                    else {
                        "x_mm": f.place.center[0] * 1000,
                        "y_mm": f.place.center[1] * 1000,
                        "yaw_deg": math.degrees(f.place.yaw),
                        "used": f.used,
                        "rms_mm": f.rms_mm,
                    },
                }
                for name, n, f in rows
            ],
            "all": None
            if found is None
            else {
                "x_mm": found.place.center[0] * 1000,
                "y_mm": found.place.center[1] * 1000,
                "yaw_deg": math.degrees(found.place.yaw),
                "used": found.used,
                "odd": found.odd,
                "even": found.even,
                "rms_mm": found.rms_mm,
                "yaw_spread_deg": found.yaw_spread_deg,
            },
        }
        lines.append("")
    (out / "locate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "locate.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return report
