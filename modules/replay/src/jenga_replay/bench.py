"""실험을 돌리고 숫자표를 쓴다 (걸음 0, Fable 설계 3절의 실험).

실험 1 `near`: 가까운 보기에서 블록을 찾는 첫 걸음을 견준다. 마지막 맞춤은 셋 다 12-07 가장자리 셈(E)이다.
- D+E: 깊이 상자로 찾고 맞춘다 (12-07 견주기의 후보 1).
- S+E: 분할 모델의 윗면 조각으로 찾고 맞춘다 (보기 v1의 안).
- G+E: 영상의 홈 입구로 찾고 맞춘다.
과녁 홈을 찾았다 = 받는 조건(`near.accepted`)을 지나고, 홈이 먼 보기 과녁에서 15 mm 안, 방향이 10° 안이다 (판 중 셈의
과녁 창과 같은 값, R1 `near.py`의 MATCH_MM, MATCH_DEG). 2026-12-08은 판 중 셈(C)의 답도 같이 적는다.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from horilab_vision.plane import grid_pixels, heights, make_grid
from jenga_perception.near import (
    BLOCK_L,
    BLOCK_W,
    SLOT_C,
    SLOT_HW,
    TOP,
    TOUCH_SHARE,
    Guess,
    NearSeen,
    Shot,
    accepted,
    depth_box,
    edge_fit,
    nearest,
    reject_reason,
    see_near,
    seg_blocks,
    yaw_gap_deg,
)
from jenga_perception.placed import PlacedSeen, Slot, measure_placed
from jenga_replay.near import grooves
from jenga_replay.records import (
    Records,
    View,
    far_1208,
    near_1207,
    near_1208,
    placed_1208,
)

MATCH_MM = 15.0
MATCH_DEG = 10.0
GUESS_WITHIN = 0.025
"""첫 걸음이 낸 어림 가운데 과녁에서 이 안의 가장 가까운 것을 맞춘다 [m]"""

Segment = Callable[[np.ndarray], list[tuple[np.ndarray, float]]]
"""BGR 사진 한 장 → 윗면 조각 (사진 크기 bool, 점수)"""


def load_segment(model_dir: Path) -> Segment:
    """분할 모델을 한 번 읽어 둔다 (판 중과 같은 `models/far-view`)."""
    from horilab_vision.models import load_seg

    _, model = load_seg(model_dir)
    top = model.classes.index("top")
    model.predict(np.zeros((720, 1280, 3), np.uint8), threshold=0.5)  # 데우기

    def segment(image: np.ndarray) -> list[tuple[np.ndarray, float]]:
        return [(p.mask, p.score) for p in model.predict(image, threshold=0.5) if p.cls == top]

    return segment


def _fit(shot: Shot, guess: Guess | None, span: float) -> dict[str, Any]:
    if guess is None:
        return {"ok": False, "why": "no_guess", "sec": 0.0}
    try:
        return edge_fit(shot, guess.xy, guess.yaw, turn_span_deg=span)
    except (ValueError, np.linalg.LinAlgError) as error:
        return {"ok": False, "why": f"{type(error).__name__}: {error}", "sec": 0.0}


def _found(e: dict[str, Any], view: View) -> bool:
    if not accepted(e) or view.target is None:
        return False
    far = np.linalg.norm(np.asarray(e["groove_xy"]) - view.target.xy) * 1000
    return bool(
        far <= MATCH_MM and yaw_gap_deg(e["yaw"], math.radians(view.target.yaw_deg)) <= MATCH_DEG
    )


def _clean(e: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in e.items():
        if isinstance(v, np.ndarray):
            out[k] = (v * 1000).round(2).tolist() if k.endswith("_xy") else v.tolist()
        elif isinstance(v, float):
            out[k] = round(v, 4)
        else:
            out[k] = v
    if "yaw" in out:
        out["yaw_deg"] = round(math.degrees(float(e["yaw"])), 2)
        del out["yaw"]
    return out


def near_one(view: View, segment: Segment | None) -> dict[str, Any]:
    """버티기 하나에 세 길을 돌린다."""
    row: dict[str, Any] = {
        "run": view.run,
        "group": view.group,
        "name": view.name,
        "fix": {
            "tilt_deg": round(view.fix.tilt_total_deg, 3),
            "dz_mm": round(view.fix.dz_mm, 2),
            "too_large": view.fix.too_large,
        },
    }
    if view.target is not None:
        row["target"] = {"xy_mm": list(view.target.xy_mm), "yaw_deg": view.target.yaw_deg}
    if view.result is not None:
        c = view.result
        row["C"] = {
            "warnings": c.get("warnings", []),
            "groove_xy": c.get("groove_mm", [None, None])[:2],
            "yaw_deg": c.get("yaw_deg"),
        }
    if view.target is None:
        row["skip"] = "no_target"
        return row
    t0 = time.perf_counter()
    shot = view.shot()
    row["shot_sec"] = round(time.perf_counter() - t0, 3)
    target_xy, target_yaw = view.target.xy, math.radians(view.target.yaw_deg)

    t = time.perf_counter()
    d = depth_box(shot, target_xy, target_yaw)
    d_sec = time.perf_counter() - t
    e = _fit(shot, d, 2.5)
    row["D+E"] = {**_clean(e), "first_sec": round(d_sec, 3), "found": _found(e, view)}
    if d is not None:
        row["D+E"]["guess_yaw_deg"] = round(math.degrees(d.yaw), 2)

    if segment is not None:
        t = time.perf_counter()
        image = view.hold.images[len(view.hold.images) // 2]
        masks = segment(image)
        s_guesses = seg_blocks(shot, masks)
        s = nearest(s_guesses, target_xy, GUESS_WITHIN)
        s_sec = time.perf_counter() - t
        e = _fit(shot, s, 2.5)
        row["S+E"] = {
            **_clean(e),
            "first_sec": round(s_sec, 3),
            "found": _found(e, view),
            "tops": len(masks),
            "blocks": len(s_guesses),
        }

    t = time.perf_counter()
    g_guesses = grooves(shot)
    g = nearest(g_guesses, target_xy, GUESS_WITHIN)
    g_sec = time.perf_counter() - t
    e = _fit(shot, g, 8.0)
    row["G+E"] = {
        **_clean(e),
        "first_sec": round(g_sec, 3),
        "found": _found(e, view),
        "grooves": len(g_guesses),
    }

    # 보기 v1 (걸음 1): 분할 조각 → (안 받히면) 깊이 상자 → 가장자리 맞춤 → 받는 조건(붙은 변). 장 가운데 값과 장 하나로
    if segment is not None:
        k = len(view.hold.images) // 2
        t = time.perf_counter()
        tops_k = segment(view.hold.images[k])
        seg_sec = time.perf_counter() - t
        for name, s in (("V1", shot), ("V1 장 하나", view.shot(one=True))):
            t = time.perf_counter()
            v = see_near(s, target_xy, target_yaw, tops_k)
            row[name] = _v1(v, seg_sec, time.perf_counter() - t)
    return row


def _v1(v: NearSeen, seg_sec: float, sec: float) -> dict[str, Any]:
    out = _clean(v.fit) if v.fit else {}
    out.update(
        found=v.found, why=v.why, first=v.first, first_sec=round(seg_sec, 3), sec=round(sec, 3)
    )
    if v.found and v.groove_xy is not None:
        out["groove_xy"] = (v.groove_xy * 1000).round(2).tolist()
    return out


def _q(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, float), q)) if len(values) else float("nan")


def _fmt(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return f"{_q(values, 0.5):.2f} / {_q(values, 0.9):.2f} / {max(values):.2f}"


METHODS = ("D+E", "S+E", "G+E", "V1", "V1 장 하나")


def near_tables(rows: Sequence[dict[str, Any]]) -> str:
    """숫자표 (마크다운)."""
    lines: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {
        "2026-12-07 d1-b1 (손목 뒤집음)": [],
        "2026-12-07 d1-b2 (손목 안 뒤집음)": [],
        "2026-12-08": [],
    }
    for r in rows:
        if r.get("skip"):
            continue
        key = (
            f"2026-12-07 {r['group']} (손목 {'뒤집음' if r['group'] == 'd1-b1' else '안 뒤집음'})"
            if r["run"] == "2026-12-07"
            else "2026-12-08"
        )
        groups[key].append(r)
    methods = [m for m in METHODS if any(m in r for r in rows)]
    lines.append("| 묶음 | 장 | " + " | ".join(f"{m} 찾음" for m in methods) + " |")
    lines.append("|---|---|" + "---|" * len(methods))
    for key, rs in groups.items():
        cells = [f"{sum(r[m]['found'] for r in rs if m in r)}/{len(rs)}" for m in methods]
        lines.append(f"| {key} | {len(rs)} | " + " | ".join(cells) + " |")
    lines.append("")
    # 견줌: 같은 장에서 둘 다 받은 홈의 차
    lines.append(
        "| 견줌 (둘 다 찾은 장) | 장 | 홈 차 가운데 / 90 % / 가장 큰 [mm] | 방향 차 가운데 / 90 % / 가장 큰 [°] |"
    )
    lines.append("|---|---|---|---|")
    for m in methods:
        if m == "D+E":
            continue
        dxy, dyaw = [], []
        for r in rows:
            if m in r and "D+E" in r and r[m]["found"] and r["D+E"]["found"]:
                a, b = np.asarray(r[m]["groove_xy"]), np.asarray(r["D+E"]["groove_xy"])
                dxy.append(float(np.linalg.norm(a - b)))
                dyaw.append(abs(((r[m]["yaw_deg"] - r["D+E"]["yaw_deg"]) + 90.0) % 180.0 - 90.0))
        lines.append(f"| {m} − D+E | {len(dxy)} | {_fmt(dxy)} | {_fmt(dyaw)} |")
    lines.append("")
    # 흩어짐: 12-07은 블록마다 같은 블록을 여러 보기에서 봤다 (보기 사이 흩어짐: 블록마다 가운데 값에서의 거리)
    lines.append("| 흩어짐 (2026-12-07, 같은 블록) | " + " | ".join(methods) + " |")
    lines.append("|---|" + "---|" * len(methods))
    for group in ("d1-b1", "d1-b2"):
        cells = []
        for m in methods:
            pts = np.array(
                [
                    r[m]["groove_xy"]
                    for r in rows
                    if r["group"] == group and m in r and r[m]["found"]
                ]
            )
            if len(pts) < 3:
                cells.append("-")
                continue
            dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
            cells.append(f"{_fmt(dist.tolist())} mm ({len(pts)}장)")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines.append("")
    # 시간
    lines.append("| 시간 [s] (가운데 / 90 % / 가장 큰) | 첫 걸음 | 가장자리 맞춤 |")
    lines.append("|---|---|---|")
    for m in methods:
        first = [r[m]["first_sec"] for r in rows if m in r]
        fit = [r[m]["sec"] for r in rows if m in r and r[m].get("sec")]
        lines.append(f"| {m} | {_fmt(first)} | {_fmt(fit)} |")
    shots = [r["shot_sec"] for r in rows if "shot_sec" in r]
    lines.append(f"| 장 가운데 값 (영상·깊이) | {_fmt(shots)} | |")
    lines.append("")
    # 2026-12-08 판 중 셈과 장마다
    lines.append("| 2026-12-08 보기 | 판 중 셈 (C) 경고 | " + " | ".join(methods) + " |")
    lines.append("|---|---|" + "---|" * len(methods))
    for r in groups["2026-12-08"]:
        c = r.get("C", {})
        warn = ", ".join(c.get("warnings", [])) or ("-" if c else "답 없음 (덮어씀)")
        cells = []
        for m in methods:
            e = r.get(m, {})
            if e.get("found"):
                cells.append("찾음")
            elif e.get("ok"):
                far = np.linalg.norm(np.asarray(e["groove_xy"]) - np.asarray(r["target"]["xy_mm"]))
                cells.append(f"다른 자리 ({far:.0f} mm)" if accepted_row(e) else "받지 않음")
            else:
                cells.append(str(e.get("why", "-")))
        lines.append(f"| {r['name']} | {warn} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def accepted_row(e: dict[str, Any]) -> bool:
    """정리한 답(mm)으로 받는 조건을 다시 본다 (보기 v1의 조건, 붙은 변 포함)."""
    return reject_reason(e) is None


INLIER_M = 0.0015
"""평면 맞춤에 쓰는 점: 기대한 높이(윗면 18.17 mm, 책상 0)에서 이 안 (그리퍼·이웃 블록 같은 다른 면을 뺀다)"""


def run_depth(rec: Records, out: Path) -> list[dict[str, Any]]:
    """실험 5: 깊이의 고르기. 2026-12-07 가까운 보기 버티기(보기 높이 셋 × 노출 다섯이 섞였다)마다, 실험 1의 D+E가
    맞춘 블록 윗면(홈과 가장자리 1.5 mm를 뺀 곳)과 그 둘레 책상 띠(블록 둘레 밖 8 ~ 20 mm)에서 깊이가 있는 몫, 기대한
    높이 ±1.5 mm 안인 몫, 그 점들에 맞춘 평면에서 떨어진 정도(1.4826 × 가운데 절대 편차)를 낸다. 실험 1의 `near.json`이
    같은 --out 폴더에 있어야 한다."""
    fits = {
        r["name"]: r["D+E"]
        for r in json.loads((out / "near.json").read_text(encoding="utf-8"))
        if r["run"] == "2026-12-07" and r.get("D+E", {}).get("ok")
    }
    rows = []
    for view in near_1207(rec):
        e = fits.get(view.name)
        if e is None:
            continue
        shot = view.shot()
        center = np.asarray(e["block_xy"], float) / 1000.0
        yaw = math.radians(float(e["yaw_deg"]))
        parts = view.name.split("-")
        row: dict[str, Any] = {
            "name": view.name,
            "pose": parts[2],
            "exposure": parts[3] if len(parts) > 3 else "e20",
        }
        for part, z, inside in (
            ("top", shot.top, "top"),
            ("table", 0.0, "ring"),
        ):
            g = make_grid(center, yaw, (0.060, 0.035), 0.0005, z)
            A, B = np.meshgrid(g.a, g.b)
            if inside == "top":
                da = np.maximum(np.abs(A) - SLOT_C, 0.0)
                keep = (np.abs(A) <= BLOCK_L / 2 - 0.0015) & (np.abs(B) <= BLOCK_W / 2 - 0.0015)
                keep &= da * da + B * B > (SLOT_HW + 0.0015) ** 2
            else:
                outside = (np.abs(A) > BLOCK_L / 2 + 0.008) | (np.abs(B) > BLOCK_W / 2 + 0.008)
                keep = (
                    outside
                    & (np.abs(A) <= BLOCK_L / 2 + 0.020)
                    & (np.abs(B) <= BLOCK_W / 2 + 0.020)
                )
            u, v, _ = grid_pixels(g, shot.T, shot.K)
            h = heights(shot.depth, shot.K, shot.T, u, v)[keep]
            valid = np.isfinite(h)
            row[f"{part}_valid"] = round(float(valid.mean()), 3)
            with np.errstate(invalid="ignore"):
                near_z = valid & (np.abs(h - z) <= INLIER_M)
            row[f"{part}_inlier"] = round(float(near_z.mean()), 3)
            if near_z.sum() >= 30:
                pts = np.stack([A[keep][near_z], B[keep][near_z], h[near_z]], -1)
                M = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
                coef, *_ = np.linalg.lstsq(M, pts[:, 2], rcond=None)
                res = pts[:, 2] - M @ coef
                mad = float(np.median(np.abs(res - np.median(res))))
                row[f"{part}_sigma_mm"] = round(1.4826 * mad * 1000, 3)
                row[f"{part}_height_mm"] = round(float(np.median(pts[:, 2])) * 1000, 2)
        rows.append(row)
    (out / "depth.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    kinds: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        pose = r["pose"]
        if pose in ("c40", "c70", "c100"):
            key = f"{pose} {r['exposure']}"
        elif pose.endswith("70"):
            key = "70 mm 옆·기울기 (x, y, j4, j5) e10·e20"
        else:
            key = "40 mm 맞춤·작은 걸음 (n, s) e20"
        kinds.setdefault(key, []).append(r)
    lines = [
        "| 보기 (손끝이 홈 위 높이, 노출) | 장 | 윗면: 깊이 있는 몫 / ±1.5 mm 안 몫 / 평면에서 흩어짐 [mm] / 높이 [mm] | 책상 띠: 깊이 있는 몫 / ±1.5 mm 안 몫 / 흩어짐 [mm] |",
        "|---|---|---|---|",
    ]
    for kind in sorted(kinds, key=lambda k: (k.split()[0], k)):
        rs = kinds[kind]

        def med(key: str, rs: list[dict[str, Any]] = rs) -> str:
            vals = [r[key] for r in rs if key in r]
            return f"{np.median(vals):.2f}" if vals else "-"

        lines.append(
            f"| {kind} | {len(rs)} | {med('top_valid')} / {med('top_inlier')} / {med('top_sigma_mm')} / "
            f"{med('top_height_mm')} | {med('table_valid')} / {med('table_inlier')} / {med('table_sigma_mm')} |"
        )
    (out / "depth.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


RELIABLE_OUTER = 200
"""둘레 가장자리 점이 이것보다 적은 맞춤은 표에 "(약함)"으로 적는다 (받는 조건의 넷째와 같은 값)"""


def run_placed(rec: Records, out: Path) -> list[dict[str, Any]]:
    """실험 4: 2026-12-08 쌓기에서 블록을 놓고 올라와 찍은 장마다, 놓은 블록과 그 층에 먼저 놓인 이웃을 그 층의 윗면
    평면에서 가장자리 셈(E)으로 맞춘다. 셀 좌표의 겨눈 자리와의 차(카메라 자리 오차가 든다)와, 같은 사진 안의 이웃과의
    차(카메라 자리 오차가 거의 빠진다)를 낸다. 처음 자리는 그 자리의 겨눈 자세다."""
    rows: list[dict[str, Any]] = []
    placed: list[tuple[int, Slot]] = []
    for view, entry in placed_1208(rec):
        slot = entry["slot"]
        top = float(slot["surface_mm"]) / 1000.0 + TOP
        me = Slot(
            np.array(slot["center_mm"][:2]) / 1000.0,
            math.radians(float(slot["yaw_deg"])),
            entry["name"],
        )
        layer = int(slot["layer"])
        neighbours = [s for lay, s in placed if lay == layer]  # 같은 층이라 같은 윗면 평면이다
        row: dict[str, Any] = {
            "name": entry["name"],
            "layer": layer,
            "side": int(slot["side"]),
            "fix": {
                "tilt_deg": round(view.fix.tilt_total_deg, 3),
                "dz_mm": round(view.fix.dz_mm, 2),
            },
        }
        for key, one in (("가운데 값", False), ("장 하나", True)):
            seen = measure_placed(view.shot(top, one=one), me, neighbours)
            row[key] = _placed_row(seen)
        if entry.get("measured"):
            row["measured_then"] = {
                k: entry["measured"].get(k) for k in ("d_box_mm", "d_groove_mm", "d_yaw_deg")
            }
        rows.append(row)
        placed.append((layer, me))
        print(
            f"{entry['name']} 층 {layer} 자리 {row['side']:+d}: {row['장 하나']}",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "placed.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = [
        "| 블록 | 층, 자리 | 장 | 받음 | 겨눈 자리와 (길이 쪽, 가로 쪽) [mm], 돌림 [°] | 둘레 점 (쓸 수 있는 점), 붙은 변 | 같은 사진의 이웃과, 겨눈 차를 뺀 것 (길이 쪽, 가로 쪽, 돌림) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for key in ("가운데 값", "장 하나"):
            p = r[key]
            nb = "; ".join(
                f"{n['name']}: {n['along_mm']:+.1f}, {n['across_mm']:+.1f} mm, {n['turn_deg']:+.1f}°"
                + ("" if n["reliable"] else " (약함)")
                for n in p["neighbours"]
            )
            aim = p.get("to_aim_mm")
            touch = ",".join(k for k, v in (p.get("touch") or {}).items() if v > TOUCH_SHARE)
            lines.append(
                f"| {r['name']} | {r['layer']}, {r['side']:+d} | {key} | "
                f"{'예' if p['found'] else p['why']} | "
                f"{'-' if aim is None else f'{aim[0]:+.1f}, {aim[1]:+.1f}, {p["to_aim_deg"]:+.1f}'} | "
                f"{p.get('outer_n', '-')} ({p.get('outer_avail', '-')}) {touch or ''} | {nb or '-'} |"
            )
    (out / "placed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def _placed_row(seen: PlacedSeen) -> dict[str, Any]:
    def r2(v: tuple[float, ...] | None) -> list[float] | None:
        return None if v is None else [round(x, 2) for x in v]

    return {
        "found": seen.found,
        "why": seen.why,
        "to_aim_mm": r2(seen.to_aim_mm),
        "to_aim_deg": None if seen.to_aim_deg is None else round(seen.to_aim_deg, 2),
        "in_photo_mm": r2(seen.in_photo_mm),
        "in_photo_deg": None if seen.in_photo_deg is None else round(seen.in_photo_deg, 2),
        "neighbours": [
            {
                "name": n.name,
                "along_mm": round(n.along_mm, 2),
                "across_mm": round(n.across_mm, 2),
                "turn_deg": round(n.turn_deg, 2),
                "reliable": n.reliable,
            }
            for n in seen.neighbours
        ],
        "outer_n": seen.fit.get("outer_n"),
        "outer_avail": seen.fit.get("outer_avail"),
        "touch": seen.fit.get("touch"),
        "groove_off_block_mm": seen.fit.get("groove_off_block_mm"),
    }


SIDE_Z_M = (0.0105, 0.016)
"""옆으로 선 블록(75 × 18 mm 면이 위, 높이 25 mm)의 가운데 높이 12.5 mm 둘레 [m]"""
END_Z_M = 0.030
"""이보다 가운데가 높으면 끝으로 선 블록 (높이 75 mm, 가운데 37.5 mm) [m]"""
LEAN_DEG = 5.0
"""윗면이 이보다 기울면 기댄 블록 (Fable 설계 3절의 가정)"""
HOLE_SHARE = 0.5
"""홈 자리에서 윗면보다 3 mm 넘게 깊거나 깊이가 없는 몫이 이보다 작으면 홈이 없다 (2026-12-08 판의 홈 검사와 같은 값)"""
DOTTED = 0.9
"""홈 둘레 윗면에서 깊이가 있는 몫이 이보다 작으면 점 없는 면(뒤집힌 블록의 밑면)으로 본다. 2026-12-08 먼 보기에서
점 찍은 윗면은 0.97 ~ 1.00이었고, 점 없는 면 후보는 0.37 ~ 0.83이었다 (실험 3의 첫 돌림)"""
TOUCH_MM = 1.5
"""누운 블록 둘레 사이가 이 안이면 붙었다"""


def groove_hole(shot: Shot, xy: np.ndarray, yaw: float) -> tuple[float, float]:
    """누운 블록 윗면의 깊이 두 몫: (홈 둘레 윗면에서 깊이가 있는 몫, 홈 입구(1 mm 안쪽)에서 윗면보다 3 mm 넘게
    깊거나 깊이가 없는 몫). 점 찍은 윗면은 깊이가 고르고, 점 없는 밑면(뒤집힌 블록)은 깊이가 비어(D405는 무늬를
    쏘지 않는다) 홈 자리의 "깊이 없음"을 홈으로 셀 수 없다."""
    g = make_grid(xy, yaw, (0.035, 0.0105), 0.0005, shot.top)
    A, B = np.meshgrid(g.a, g.b)
    da = np.maximum(np.abs(A) - SLOT_C, 0.0)
    r2 = da * da + B * B
    inside = r2 <= (SLOT_HW - 0.001) ** 2
    face = r2 > (SLOT_HW + 0.0015) ** 2
    u, v, _ = grid_pixels(g, shot.T, shot.K)
    h = heights(shot.depth, shot.K, shot.T, u, v)
    with np.errstate(invalid="ignore"):
        hole = ~np.isfinite(h[inside]) | (h[inside] < shot.top - 0.003)
    face_valid = float(np.isfinite(h[face]).mean()) if face.any() else 0.0
    return face_valid, float(hole.mean()) if hole.size else 0.0


def _gap_mm(a: dict[str, Any], b: dict[str, Any]) -> float:
    """두 누운 블록 둘레 사이 거리 [mm] (b의 둘레 점을 1 mm마다 a의 블록 좌표로 옮겨 잰다, 둘 중 작은 것)."""

    def outline(r: dict[str, Any]) -> np.ndarray:
        c, s = math.cos(math.radians(r["yaw_deg"])), math.sin(math.radians(r["yaw_deg"]))
        ts = np.arange(-37.5, 37.51, 1.0)
        ws = np.arange(-12.5, 12.51, 1.0)
        local = np.concatenate(
            [
                np.stack([ts, np.full_like(ts, 12.5)], -1),
                np.stack([ts, np.full_like(ts, -12.5)], -1),
                np.stack([np.full_like(ws, 37.5), ws], -1),
                np.stack([np.full_like(ws, -37.5), ws], -1),
            ]
        )
        R = np.array([[c, -s], [s, c]])
        return local @ R.T + np.asarray(r["xy_mm"])

    def to_rect(points: np.ndarray, r: dict[str, Any]) -> float:
        c, s = math.cos(math.radians(r["yaw_deg"])), math.sin(math.radians(r["yaw_deg"]))
        d = points - np.asarray(r["xy_mm"])
        x, y = d @ np.array([c, s]), d @ np.array([-s, c])
        dx, dy = np.maximum(np.abs(x) - 37.5, 0.0), np.maximum(np.abs(y) - 12.5, 0.0)
        return float(np.hypot(dx, dy).min())

    return min(to_rect(outline(b), a), to_rect(outline(a), b))


def run_shapes(rec: Records, out: Path, model_dir: Path) -> list[dict[str, Any]]:
    """실험 3: 2026-12-08 먼 보기 장마다 지금 먼 보기로 블록을 내고, 블록마다 꼴(홈이 위, 뒤집힘, 옆으로 섬, 끝으로 섬,
    기댐)과 붙은 무리를 깊이로 가른다. 사람이 볼 겹친 그림을 --out의 shapes/에 쓴다 (up 홈이 위, flip 뒤집힘,
    side 옆으로 섬, end 끝으로 섬, lean 기댐, 붙은 무리는 같은 번호 g#)."""
    from dataclasses import replace

    import cv2

    from horilab_vision.models import load_seg
    from jenga_perception.far import pick_region, see_far
    from jenga_tower import load_params

    params = load_params(Path("params") / "jenga.toml")
    _, model = load_seg(model_dir)
    region = pick_region(params)

    def segment(image: np.ndarray) -> Any:
        return model.predict(image, threshold=params.look.min_score)

    folder = out / "shapes"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    colors = {
        "up": (0, 200, 0),
        "flip": (0, 0, 255),
        "side": (255, 128, 0),
        "end": (255, 0, 255),
        "lean": (0, 200, 255),
    }
    for view in far_1208(rec):
        hold = replace(view.hold, T_cam=view.fix.camera)
        far = see_far(hold, segment, params, region)
        shot = view.shot()
        blocks: list[dict[str, Any]] = []
        for b in far.seen.blocks:
            T = b.pose.to_matrix()
            zc = float(T[2, 3])
            tilt = math.degrees(math.acos(min(1.0, abs(float(T[2, 2])))))
            yaw = math.atan2(T[1, 0], T[0, 0])
            hole: float | None = None
            face_valid = 0.0
            if zc > END_Z_M:
                kind = "end"
            elif SIDE_Z_M[0] < zc <= SIDE_Z_M[1] and tilt < LEAN_DEG:
                kind = "side"
            elif tilt >= LEAN_DEG or zc > SIDE_Z_M[0]:
                kind = "lean"
            else:
                face_valid, hole = groove_hole(shot, T[:2, 3], yaw)
                kind = "up" if face_valid >= DOTTED and hole >= HOLE_SHARE else "flip"
            blocks.append(
                {
                    "xy_mm": [round(float(v) * 1000, 1) for v in T[:2, 3]],
                    "z_mm": round(zc * 1000, 1),
                    "yaw_deg": round(math.degrees(yaw), 1),
                    "tilt_deg": round(tilt, 1),
                    "kind": kind,
                    "hole": None if hole is None else round(hole, 2),
                    "face_valid": None if hole is None else round(face_valid, 2),
                    "confidence": round(b.confidence, 2),
                    "faces": list(b.faces),
                }
            )
        # 붙은 무리: 누운 블록끼리 둘레 사이 TOUCH_MM 안
        lying = [k for k, bl in enumerate(blocks) if bl["kind"] in ("up", "flip")]
        group = {k: k for k in lying}

        def root(k: int, group: dict[int, int] = group) -> int:
            while group[k] != k:
                k = group[k]
            return k

        for i, a in enumerate(lying):
            for b_ in lying[i + 1 :]:
                if _gap_mm(blocks[a], blocks[b_]) <= TOUCH_MM:
                    group[root(b_)] = root(a)
        sizes: dict[int, int] = {}
        for k in lying:
            sizes[root(k)] = sizes.get(root(k), 0) + 1
        names: dict[int, int] = {}
        for k in lying:
            if sizes[root(k)] > 1:
                blocks[k]["group"] = names.setdefault(root(k), len(names) + 1)
        # 겹친 그림
        image = view.hold.images[len(view.hold.images) // 2].copy()
        inv = np.linalg.inv(shot.T)
        for bl in blocks:
            c, s = math.cos(math.radians(bl["yaw_deg"])), math.sin(math.radians(bl["yaw_deg"]))
            top = TOP if bl["kind"] in ("up", "flip") else bl["z_mm"] / 1000 * 2
            corners = []
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = (
                    np.array(bl["xy_mm"]) / 1000
                    + sx * 0.0375 * np.array([c, s])
                    + sy * 0.0125 * np.array([-s, c])
                )
                q = inv[:3, :3] @ np.array([p[0], p[1], top]) + inv[:3, 3]
                corners.append(
                    [
                        shot.K[0, 0] * q[0] / q[2] + shot.K[0, 2],
                        shot.K[1, 1] * q[1] / q[2] + shot.K[1, 2],
                    ]
                )
            pts = np.round(np.array(corners)).astype(np.int32)
            cv2.polylines(image, [pts], True, colors[bl["kind"]], 2)
            label = bl["kind"] + (f" g{bl['group']}" if "group" in bl else "")
            cv2.putText(
                image,
                label,
                tuple(pts.mean(axis=0).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                colors[bl["kind"]],
                2,
            )
        cv2.imwrite(str(folder / f"{view.name}.png"), image)
        rows.append({"name": view.name, "blocks": blocks})
        kinds = [bl["kind"] for bl in blocks]
        print(
            f"{view.name}: "
            + ", ".join(f"{k} {kinds.count(k)}" for k in colors if k in kinds)
            + f", 붙은 무리 {len(names)}",
            flush=True,
        )
    (out / "shapes.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = [
        "| 먼 보기 | 블록 | 홈이 위 | 뒤집힘 | 옆으로 섬 | 끝으로 섬 | 기댐 | 붙은 무리 (블록 수) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ks = [bl["kind"] for bl in r["blocks"]]
        groups: dict[int, int] = {}
        for bl in r["blocks"]:
            if "group" in bl:
                groups[bl["group"]] = groups.get(bl["group"], 0) + 1
        lines.append(
            f"| {r['name']} | {len(ks)} | {ks.count('up')} | {ks.count('flip')} | {ks.count('side')} | "
            f"{ks.count('end')} | {ks.count('lean')} | {', '.join(str(n) for n in groups.values()) or '-'} |"
        )
    (out / "shapes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def _yaw_median(yaws: Sequence[float]) -> float:
    """길이 방향(앞뒤 같음)의 가운데: 두 배 각의 평균 방향."""
    a = np.radians(np.asarray(yaws) * 2.0)
    return math.degrees(math.atan2(float(np.sin(a).mean()), float(np.cos(a).mean()))) / 2.0


def run_views(rec: Records, out: Path, model_dir: Path) -> dict[str, Any]:
    """실험 2: 2026-12-06 판 1의 장면 다섯 × 집는 자리 보기 12곳에서, 지금 먼 보기(분할 모델 + 깊이 상자)로 블록을
    다시 내고, 같은 블록의 보기 사이 어긋남(블록마다 가장 먼 두 자리)을 책상 평면 고침만으로와, 보기마다 그 사진의
    블록으로 책상 위 옮김·돌림을 더 고친 뒤로 견준다. 고침은 그 보기를 뺀 다른 보기들의 가운데 자리에 맞춘다."""
    from dataclasses import replace

    from horilab_vision.models import load_seg
    from jenga_perception.far import pick_region, see_far
    from jenga_replay.landmarks import Mark, cluster, solve, spread
    from jenga_tower import load_params

    params = load_params(Path("params") / "jenga.toml")
    _, model = load_seg(model_dir)
    region = pick_region(params)

    def segment(image: np.ndarray) -> Any:
        return model.predict(image, threshold=params.look.min_score)

    run = "2026-12-06"
    day = rec.day(run)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "views-marks.json"
    seen: dict[str, Any] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if not seen:
        for scene in ("s1", "s2", "s3", "s4", "s5"):
            paths = sorted(
                (day / "holds").glob(f"{scene}-pick-*.json"),
                key=lambda p: int(p.stem.rsplit("-", 1)[1]),
            )
            rows = []
            for path in paths:
                view = rec.load(path, run=run, group=scene)
                hold = replace(view.hold, T_cam=view.fix.camera)
                t = time.perf_counter()
                far = see_far(hold, segment, params, region)
                sec = time.perf_counter() - t
                marks = []
                for b in far.seen.blocks:
                    if not {"x", "y"} <= set(b.measured) or b.confidence < 0.3:
                        continue
                    T = b.pose.to_matrix()
                    yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
                    marks.append([*b.pose.xyz_mm[:2], yaw, b.confidence])
                rows.append({"name": path.stem, "sec": sec, "marks": marks})
                print(f"{path.stem}: 블록 {len(marks)}, {sec:.2f} s", flush=True)
            seen[scene] = rows
        cache.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")

    report: dict[str, Any] = {"scenes": {}}
    lines = [
        "| 장면 | 짝 최소 | 고친 보기 | 모든 보기: 책상 평면만 → 고친 뒤, 가운데 / 90 % [mm] | 고친 보기끼리: 책상 평면만 → 고친 뒤 [mm] | 고친 양 가운데 [mm, °] | 먼 보기 셈 가운데 [s] |",
        "|---|---|---|---|---|---|---|",
    ]
    for scene, rows in seen.items():
        views = [
            [Mark(np.array(m[:2]), float(m[2]), float(m[3])) for m in r["marks"]] for r in rows
        ]
        groups = cluster(views)
        table_only: list[list[np.ndarray | None]] = [[m.xy for m in marks] for marks in views]
        secs = [float(r["sec"]) for r in rows]
        for min_pairs in (3, 2):
            fixes = []
            for v, marks in enumerate(views):
                scene_marks = []
                for g in groups:
                    others = [views[a][i] for a, i in g if a != v]
                    if len(others) >= 2:
                        xy = np.median(np.array([m.xy for m in others]), axis=0)
                        scene_marks.append(Mark(xy, _yaw_median([m.yaw for m in others])))
                fixes.append(solve(marks, scene_marks, min_pairs=min_pairs))
            corrected: list[list[np.ndarray | None]] = [
                [f.apply(m.xy) for m in marks] for f, marks in zip(fixes, views, strict=True)
            ]
            # 고친 보기끼리만: 고치지 못한 보기의 블록을 빼고 같은 묶음을 견준다
            only_fixed_a: list[list[np.ndarray | None]] = [
                [m.xy if f.ok else None for m in marks]
                for f, marks in zip(fixes, views, strict=True)
            ]
            only_fixed_b: list[list[np.ndarray | None]] = [
                [f.apply(m.xy) if f.ok else None for m in marks]
                for f, marks in zip(fixes, views, strict=True)
            ]
            all_a, all_b = spread(groups, table_only), spread(groups, corrected)
            fix_a, fix_b = spread(groups, only_fixed_a), spread(groups, only_fixed_b)
            pick = np.array([[170.0, -165.0]])
            shift = [float(np.linalg.norm(f.apply(pick)[0] - pick[0])) for f in fixes if f.ok]
            turns = [abs(math.degrees(math.atan2(f.R[1, 0], f.R[0, 0]))) for f in fixes if f.ok]
            report["scenes"].setdefault(scene, {"marks": [len(m) for m in views]})[
                f"min_pairs_{min_pairs}"
            ] = {
                "fixed_views": sum(f.ok for f in fixes),
                "fix_pairs": [f.pairs for f in fixes],
                "fix_rms_mm": [round(f.rms, 2) for f in fixes],
                "all_table_only_mm": all_a,
                "all_landmark_mm": all_b,
                "fixed_table_only_mm": fix_a,
                "fixed_landmark_mm": fix_b,
                "shift_at_pick_mm": shift,
                "turn_deg": turns,
            }
            lines.append(
                f"| {scene} | {min_pairs} | {sum(f.ok for f in fixes)}/{len(fixes)} | "
                f"{_q(all_a, 0.5):.1f} / {_q(all_a, 0.9):.1f} → {_q(all_b, 0.5):.1f} / {_q(all_b, 0.9):.1f} "
                f"({len(all_a)}묶음) | "
                f"{_q(fix_a, 0.5):.1f} / {_q(fix_a, 0.9):.1f} → {_q(fix_b, 0.5):.1f} / {_q(fix_b, 0.9):.1f} "
                f"({len(fix_a)}묶음) | {_q(shift, 0.5):.1f}, {_q(turns, 0.5):.2f} | {_q(secs, 0.5):.2f} |"
            )
            print(lines[-1], flush=True)
    (out / "views.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "views.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def run_near(
    rec: Records, out: Path, model_dir: Path | None, only: str = ""
) -> list[dict[str, Any]]:
    segment = load_segment(model_dir) if model_dir is not None else None
    views: Iterable[View] = (v for loader in (near_1207, near_1208) for v in loader(rec))
    rows: list[dict[str, Any]] = []
    out.mkdir(parents=True, exist_ok=True)
    for view in views:
        if only and only not in view.name:
            continue
        row: dict[str, Any]
        try:
            row = near_one(view, segment)
        except ValueError as error:  # 책상 평면을 못 찾음 등
            row = {"run": view.run, "group": view.group, "name": view.name, "skip": str(error)}
        rows.append(row)
        marks = " ".join(f"{m} {'O' if row[m]['found'] else 'x'}" for m in METHODS if m in row)
        print(f"{view.run} {view.name:<16} {marks} {row.get('skip', '')}", flush=True)
    (out / "near.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "near.md").write_text(near_tables(rows), encoding="utf-8")
    return rows
