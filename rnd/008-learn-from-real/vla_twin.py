"""트윈의 판을 실물 손목 카메라 자리에서 그려 VLA 데이터로 쓴다 (갈래 008).

VLA는 그림을 보고 움직임을 낸다. 트윈에서 배운 정책이 한 판을 그 그림으로 남기려면, 트윈 안의 카메라가 실물 카메라와 같은 자리에서
같은 렌즈로 봐야 한다. 그 자리는 셈으로 정하지 않고 12-23 실물 판의 기록에서 뽑는다.

- views: 실물 밀기 여섯의 걸음마다, 그때의 로봇 상태(링크 5 자세, 끝점)와 캘리브레이션 값(손-눈, 렌즈)으로 카메라가 밀대 끝에 견줘
  어디에 있었는지를 뽑는다. 틀은 "밀대 틀"이다: 원점은 휘지 않은 밀대 끝, x는 밀대 축을 눕힌 쪽(수평), z는 위. 카메라는 팔에 붙어
  밀대와 같이 가므로, 밀대가 블록에 비틀려 서도 이 틀에서는 그대로다. → `wrist_views.json`
- check: 실물 걸음 하나를, 그때 로봇이 믿은 탑(장면 기록)과 이 카메라 자리로 그려 실물 사진 옆에 붙인다 (카메라 자리가 맞는지 본다).
- dark: 실물 장들에서 늘 어두운 화소를 찾는다: 카메라와 같이 가는 까만 그리퍼다. 그림에 그대로 덮는다.
- write: 빼기 환경 기록(`extract.py run`)의 밀기 구간을 걸음마다 그려 `vla_data.write_episode` 꼴로 쓴다. `--tint`면 깊이를 색으로
  입힌 그림(`vla_data.tinted`)도 같이 쓴다: 그릴 때 나온 깊이를 실물 D405처럼 망친 뒤(`like_d405`) 실물 장과 같은 코드로 입힌다.
  `--see`면 본 것 연습을 쓴다: 위층이 안 끌려온 밀기만 골라, 위층과 옆 블록을 걸음마다 지어낸 양만큼 옮겨 그린다 (`see_plan`).
  트윈의 가운데 블록 밀기에서는 위층이 끌려오면 거의 블록과 같이 가서(깊이 14 ~ 26 mm에서 위층/블록의 가운데 값 0.75배),
  그림에서 양을 읽지 않고 깊이로 짐작해도 맞는다. 그렇게 배운 모델은 조금만 끌려온 실물 그림에서 두 배 넘게 말했다 (log
  12-25 밤). 이 밀기들은 끌려온 양이 깊이와 따로 놀아 그림에서 읽어야만 맞는다. 물리로 나온 것이 아니라 그린 것이다 (meta의 made).

실물 사진에는 방이 찍혀 있다. 그림의 뒤 배경은 방을 흉내 내지 않고 판마다 다른 흐린 면으로 둔다 (실물과 트윈의 그림을 섞어 가르칠
때 카메라 자리와 일의 꼴이 맞는 것이 겉모습보다 먼저다: Maddukuri 2025, sim-and-real co-training).

    python vla_twin.py views --out <wrist_views.json>
    python vla_twin.py dark --views <wrist_views.json> --out <폴더>
    python vla_twin.py check --push run2-9 --step 10 --out <그림.png>
    python vla_twin.py write <기록 폴더> --out <데이터셋 폴더> [--most 200]
"""

import argparse
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import senses as sn
import vla_data as vd
from numpy.typing import NDArray

F = NDArray[np.float64]
HERE = Path(__file__).parent
VIEWS = HERE / "wrist_views.json"
TIP_BELOW_TCP_M = 0.1145
"""그리퍼 끝점에서 밀대 끝까지 (갈래 007 `push_tower.py`의 `TIP_BELOW_TCP_MM`)"""
MODE = "1280x720@5+ir"
SHAPE = (720, 1280)
BLOCK = np.array([75.0, 25.0, 18.17]) * 1e-3
TIP = 0.004
"""밀대 끝 상자의 반 크기 (`tower_world.TIP`)"""
D405_BASE_M = 0.018
"""D405의 두 눈 사이"""
D405_NOISE_MM = (0.58, 0.10)
"""200 mm 앞의 면에서 깊이 잡음: 이웃 화소와 같이 오르내리는 몫과 화소마다 따로인 몫. 12-23 실물 밀기의 닿기 전 걸음 17장에서,
깊이를 믿는 화소(`vla_data.sure`: 눈의 그림에 가로 무늬가 있는 곳)가 밀기의 첫 장과 다르게 읽힌 양으로 쟀다 (아무것도 안
움직였으므로 모두 잡음이다. 두 장의 차라 √2로 나눈 것: 이웃 화소 사이 차의 표준편차/√2가 1화소 0.11, 4화소 0.26, 8화소 0.42,
16화소 0.54, 32화소 0.58 mm). 앞서는 한 장 안에서 평면에서 벗어난 양으로 재어 (0.85, 4화소) 블록의 들쭉날쭉함과 민무늬 면의
틀린 깊이가 섞여 있었다. 무늬가 없는 면의 깊이는 실물에서 몇 mm씩 틀리지만 그림은 그런 화소를 쓰지 않으므로 여기에 넣지 않는다.
두 눈의 어긋남으로 재는 깊이라 거리의 제곱에 비례한다"""
D405_NOISE_PX = 5.0
"""같이 오르내리는 잡음의 폭 (가우스 흐림의 시그마): 위에 적은 거리마다의 값에 맞춘 것이다"""
D405_HOLES = 0.044
"""면 안쪽에서 깊이가 빈 화소의 몫 (같은 장들의 가운데 값. 0.031 ~ 0.073)"""
D405_SHADOW_PX = 64
"""가까운 물체의 왼쪽에 생기는 못 읽는 띠가 이보다 넓지는 않다 (오른쪽 눈에서 가려지는 곳: 폭은 두 깊이의 어긋남 차다).
쓰는 가로 구간만 망칠 때 그 왼쪽으로 이만큼은 같이 본다"""
D405_EDGE_M = 0.004
"""이웃 화소와 깊이가 이만큼 넘게 끊기는 모서리는 못 읽는다"""


# ---- 자세 ----


def quat_matrix(q: Sequence[float]) -> F:
    """(x, y, z, w) → 회전 행렬."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def pose_matrix(pose: dict[str, Any]) -> F:
    """기록의 자세({xyz_mm, quat_xyzw}) → 4 × 4 [m]."""
    T = np.eye(4)
    T[:3, :3] = quat_matrix(pose["quat_xyzw"])
    T[:3, 3] = np.asarray(pose["xyz_mm"], float) * 1e-3
    return T


def tool_frame(tip: F, way: F) -> F:
    """밀대 틀: 원점은 밀대 끝, x는 밀대 축(way)을 눕힌 쪽, z는 위."""
    x = np.array([way[0], way[1], 0.0])
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = tip
    return T


# ---- 실물 기록에서 카메라 자리 뽑기 ----


def game_states(game: Path) -> tuple[F, list[dict[str, Any]], list[dict[str, Any]]]:
    """판 기록의 로봇 상태: 시각 [ms], 그때의 컨트롤러 상태. 그리고 장면(탑 블록)들."""
    from mcap.reader import make_reader

    t, states, scenes = [], [], []
    with open(game / "bus/bus.mcap", "rb") as f:
        for _, ch, m in make_reader(f).iter_messages(
            topics=["robot/horibot/state", "cell/scene/state"]
        ):
            d = json.loads(m.data)
            if ch.topic == "cell/scene/state":
                scenes.append({"t": d["t"], "objects": d["body"]["objects"]})
                continue
            c = d["body"].get("controller")
            if c and c.get("links") and c.get("tcp"):
                t.append(float(d["t"]))
                states.append({"links": c["links"], "tcp": c["tcp"], "q_deg": c["q_deg"]})
    return np.array(t), states, scenes


def views(o: argparse.Namespace) -> None:
    drive = json.loads(vd.DRIVE.read_text(encoding="utf-8"))["pushes"]
    out: dict[str, Any] = {"mode": MODE, "pushes": []}
    nth: dict[str, int] = {}
    known: dict[str, Any] = {}
    for p in drive:
        game = vd.GAMES / p["game"]
        if p["game"] not in known:
            (file,) = (game / "calibration").glob("wrist-*.json")
            values = json.loads(file.read_text(encoding="utf-8"))
            values = values.get("values", values)
            (lens,) = [
                v["lens"] for v in values["lenses"] if v["mode"] == MODE and v["stream"] == "color"
            ]
            known[p["game"]] = (*game_states(game), vd.real_frames(game), values, lens)
        t, states, scenes, frames, values, lens = known[p["game"]]
        nth[p["game"]] = nth.get(p["game"], 0) + 1
        name = f"{nth[p['game']]:02d}-{p['layer']:02d}{p['index']:+d}"
        hand_eye = pose_matrix(values["hand_eye"])
        link = int(values["mount"].rsplit("link", 1)[1])
        rows = []
        for s in p["steps"]:
            shot = frames[f"tool/{name}/{s['k']:02d}"][-1]
            at = float(shot["captured_ms"])
            i = int(np.argmin(np.abs(t - at)))
            st = states[i]
            tcp = pose_matrix(st["tcp"])
            tip = tcp[:3, 3] + tcp[:3, 2] * TIP_BELOW_TCP_M
            cam = pose_matrix(st["links"][link - 1]) @ hand_eye
            rows.append(
                {
                    "k": s["k"],
                    "sent_mm": s["sent_mm"],
                    "frame": shot["color"],
                    "late_ms": float(t[i] - at),
                    "tip": tip,
                    "axis": tcp[:3, 2],
                    "tcp": tcp,
                    "cam": cam,
                    "q_deg": st["q_deg"],
                }
            )
        way = rows[-1]["tip"] - rows[0]["tip"]
        steps = []
        for r in rows:
            P = tool_frame(r["tip"], r["axis"])
            steps.append(
                {
                    "k": r["k"],
                    "sent_mm": r["sent_mm"],
                    "frame": r["frame"],
                    "cam": (np.linalg.inv(P) @ r["cam"]).round(6).tolist(),
                    "tool": (P[:3, :3].T @ r["tcp"][:3, :3]).round(6).tolist(),
                    "cell": P.round(6).tolist(),
                    "j6_deg": r["q_deg"][5],
                }
            )
        scene = [s for s in scenes if s["t"] <= float(frames[f"tool/{name}/01"][-1]["captured_ms"])]
        blocks = [
            {"name": b["name"], "pose": pose_matrix(b["pose"]).round(6).tolist()}
            for b in (scene[-1]["objects"] if scene else [])
            if b["name"].startswith("jenga/탑/")
        ]
        tilt = np.degrees(
            np.arccos(np.clip([r["axis"] @ (way / np.linalg.norm(way)) for r in rows], -1, 1))
        )
        late = max(abs(r["late_ms"]) for r in rows)
        print(
            f"{p['name']} ({p['layer']}층): 걸음 {len(rows)}, 상태와 장의 시각 차 최대 {late:.0f} ms,"
            f" 밀대 축과 간 길의 각 {tilt.min():.1f} ~ {tilt.max():.1f}°, j6 {rows[0]['q_deg'][5]:.1f}°,"
            f" 믿은 탑 블록 {len(blocks)}개"
        )
        out["pushes"].append(
            {
                "name": p["name"],
                "game": p["game"],
                "layer": p["layer"],
                "index": p["index"],
                "lens": {k: lens[k] for k in ("fx", "fy", "cx", "cy")},
                "steps": steps,
                "blocks": blocks,
            }
        )
    Path(o.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"→ {o.out}")


# ---- 그리기 ----

GROOVES_MM = (-7.5, -1.3, 4.2, 8.1)
"""끝면의 까만 줄 네 개 (가운데에서 옆으로, 갈래 007이 12-23 실물 장에서 잰 자리)"""
GROOVE_MM = (1.2, 7.6)
"""까만 줄의 너비와 위아래 반 길이"""
TOOL_PARTS_MM = (((8.0, 8.0, 45.0), 22.5), ((73.0, 8.0, 52.0), 71.0))
"""밀대의 상자 둘: (크기, 끝에서 뒤로 가운데까지) (갈래 007 `tool_sight.tool_view`)"""


def clip_near(poly: F, near: float) -> F:
    """카메라 좌표의 다각형을 z >= near 쪽만 남긴다."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            out.append(a + (near - a[2]) / (b[2] - a[2]) * (b - a))
    return np.array(out)


class Canvas:
    """깊이를 견줘 가며 면을 칠하는 그림판 (카메라는 z가 앞, x가 오른쪽, y가 아래)."""

    def __init__(self, K: F, T_cam: F, back: NDArray[np.uint8]) -> None:
        self.K, self.R, self.eye = K, T_cam[:3, :3], T_cam[:3, 3]
        self.image = back.copy()
        self.h, self.w = back.shape[:2]
        self.depth = np.full((self.h, self.w), np.inf, np.float32)

    def fill(self, corners: F, color: F, lift: float = 0.0) -> None:
        """세계 좌표의 볼록 다각형 하나. lift만큼 카메라 쪽으로 당겨 깊이를 견준다 (면 위에 그리는 줄)."""
        cam = (corners - self.eye) @ self.R
        n = np.cross(cam[1] - cam[0], cam[2] - cam[0])
        size = float(np.linalg.norm(n))
        if size < 1e-12:
            return
        n /= size
        d = float(n @ cam[0])
        poly = clip_near(cam, 0.01)
        if len(poly) < 3:
            return
        uv = poly @ self.K.T
        uv = uv[:, :2] / uv[:, 2:]
        x0, y0 = np.maximum(np.floor(uv.min(axis=0)).astype(int), 0)
        x1 = min(int(np.ceil(uv[:, 0].max())) + 1, self.w)
        y1 = min(int(np.ceil(uv[:, 1].max())) + 1, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        at = np.rint((uv - (x0, y0)) * 16.0).astype(np.int32)
        cv2.fillConvexPoly(mask, at, 255, cv2.LINE_8, 4)
        rx = (np.arange(x0, x1) - self.K[0, 2]) / self.K[0, 0]
        ry = (np.arange(y0, y1) - self.K[1, 2]) / self.K[1, 1]
        along = n[0] * rx[None, :] + n[1] * ry[:, None] + n[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(np.abs(along) > 1e-9, d / along, np.inf).astype(np.float32) - lift
        seen = self.depth[y0:y1, x0:x1]
        hit = (mask > 0) & (z > 0.0) & (z < seen)
        seen[hit] = z[hit]
        self.image[y0:y1, x0:x1][hit] = np.clip(color, 0, 255).astype(np.uint8)

    def box(self, T: F, half: F, shade: Sequence[float], light: F, grooves: bool = False) -> None:
        """상자 하나: 보이는 면마다 빛 쪽을 보는 만큼 밝게 칠한다. grooves면 긴 쪽 끝면에 까만 줄을 긋는다."""
        for axis in range(3):
            for s in (1.0, -1.0):
                n = T[:3, axis] * s
                c = T[:3, 3] + n * half[axis]
                if float(n @ (c - self.eye)) >= 0.0:
                    continue
                a, b = (axis + 1) % 3, (axis + 2) % 3
                ea, eb = T[:3, a] * half[a], T[:3, b] * half[b]
                lit = 0.74 + 0.26 * max(float(n @ light), 0.0)
                self.fill(
                    np.array([c + ea + eb, c + ea - eb, c - ea - eb, c - ea + eb]),
                    np.asarray(shade, float) * lit,
                )
                if grooves and axis == 0:
                    wide, high = (v * 1e-3 for v in GROOVE_MM)
                    for mm in GROOVES_MM:
                        m = c + T[:3, 1] * s * mm * 1e-3
                        u, v = T[:3, 1] * wide / 2, T[:3, 2] * high
                        self.fill(
                            np.array([m + u + v, m + u - v, m - u - v, m - u + v]),
                            np.asarray(shade, float) * 0.22,
                            lift=2e-4,
                        )


def look(rng: np.random.Generator) -> dict[str, Any]:
    """판마다 뽑는 겉모습: 빛의 쪽과 세기, 블록과 뒤 배경의 밝기 (실물의 노출과 방이 날마다 다르다)."""
    light = np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), 1.0])
    return {
        "light": light / np.linalg.norm(light),
        "gain": float(rng.uniform(0.82, 1.06)),
        "block": np.array([238.0, 236.0, 230.0]) + rng.normal(0, 4.0, 3),
        "back": float(rng.uniform(60.0, 170.0)) + rng.normal(0, 8.0, 3),
        "seed": int(rng.integers(1 << 31)),
    }


def backdrop(style: dict[str, Any], shape: tuple[int, int]) -> NDArray[np.uint8]:
    """뒤 배경: 방은 그리지 않는다. 밝기가 다른 네모 몇 개와 큰 얼룩이 있는 흐린 면이다 (판마다 다르게)."""
    rng = np.random.default_rng(style["seed"])
    h, w = shape
    back = np.empty((h, w, 3), np.float32)
    back[:] = style["back"]
    for _ in range(int(rng.integers(3, 9))):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(w // 12, w // 2)), y0 + int(rng.integers(h // 12, h // 2))
        back[y0:y1, x0:x1] = float(rng.uniform(30.0, 215.0)) + rng.normal(0, 10.0, 3)
    back = cv2.GaussianBlur(back, (0, 0), 6.0)
    grey = cv2.resize(rng.normal(0.0, 1.0, (9, 16)), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(back + 14.0 * grey[:, :, None], 0, 255).astype(np.uint8)


def render(
    blocks: Sequence[F],
    K: F,
    T_cam: F,
    style: dict[str, Any],
    tool: tuple[F, F] | None = None,
    flex_m: float = 0.0,
    dark: NDArray[np.bool_] | None = None,
    shape: tuple[int, int] = SHAPE,
    back: NDArray[np.uint8] | None = None,
) -> NDArray[np.uint8]:
    """블록들(자세 4 × 4)과 밀대(휘지 않은 끝의 자리, 방향 3 × 3: z가 미는 쪽)를 카메라 T_cam에서 본 RGB 그림. 밀대의 앞 막대는
    휜 만큼(flex_m) 뒤로 물러나 있고, 틀은 팔에 붙어 그대로다. dark는 까만 그리퍼가 가리는 화소다."""
    return render_both(blocks, K, T_cam, style, tool, flex_m, dark, shape, back)[0]


def render_both(
    blocks: Sequence[F],
    K: F,
    T_cam: F,
    style: dict[str, Any],
    tool: tuple[F, F] | None = None,
    flex_m: float = 0.0,
    dark: NDArray[np.bool_] | None = None,
    shape: tuple[int, int] = SHAPE,
    back: NDArray[np.uint8] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """`render`의 그림과, 같은 화소의 깊이 [m] (카메라의 z. 아무것도 없는 화소와 까만 그리퍼가 가리는 화소는 inf)."""
    canvas = Canvas(K, T_cam, backdrop(style, shape) if back is None else back)
    light, gain = style["light"], style["gain"]
    for T in blocks:
        canvas.box(T, BLOCK / 2, style["block"] * gain, light, grooves=True)
    if tool is not None:
        tip, R = tool
        for (size, behind), back_m in zip(TOOL_PARTS_MM, (flex_m, 0.0), strict=True):
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = tip - R[:, 2] * (behind * 1e-3 + back_m)
            canvas.box(T, np.asarray(size) / 2e3, np.array([242.0, 242.0, 240.0]) * gain, light)
    out, depth = canvas.image, canvas.depth
    if dark is not None:
        rng = np.random.default_rng(style["seed"] + 1)
        out[dark] = np.clip(rng.normal(14.0, 3.0, (int(dark.sum()), 3)), 0, 255).astype(np.uint8)
        depth[dark] = np.inf  # 그리퍼는 D405가 읽기에 너무 가깝다
    return out, depth


def like_d405(
    depth: NDArray[Any],
    rng: np.random.Generator,
    fx: float = 643.0,
    columns: tuple[int, int] | None = None,
) -> NDArray[np.float32]:
    """그린 깊이 [m, 아무것도 없는 화소는 inf]를 실물 D405가 낸 것처럼 망친 것 [m, 못 읽은 화소는 0].

    - 가려서 못 읽는 띠: 깊이는 왼쪽 눈의 격자다. 오른쪽 눈에서 더 가까운 물체에 가리는 화소(가까운 물체의 왼쪽)는 못 읽는다.
      두 눈의 어긋남(fx × 두 눈 사이 / 깊이)이 x에서 s, 오른쪽 x'에서 s'일 때 s' − s > x' − x이면 가린다: s − x의 오른쪽
      가장 큰 값과 견주면 된다.
    - 깊이가 끊기는 모서리(`D405_EDGE_M`)의 화소는 못 읽는다. 아무것도 없는 곳도 못 읽은 것이다 (실물의 뒤 배경은 대부분 범위 밖이다).
    - 잡음과 면 안쪽의 빈 화소: 크기는 실물 밀기 장에서 잰 것이다 (`D405_NOISE_MM`, `D405_HOLES`).

    columns를 주면 그 가로 구간만 망치고 나머지는 못 읽은 것으로 둔다 (깊이 그림은 가운데만 쓴다: 걸음마다 0.1초를 던다)."""
    out = np.zeros(depth.shape, np.float32)
    a, b = (0, depth.shape[1]) if columns is None else columns
    a0 = max(a - D405_SHADOW_PX, 0)
    part = np.asarray(depth[:, a0:b], np.float32)
    h, w = part.shape
    nothing = ~np.isfinite(part) | (part <= 0)
    z = np.where(nothing, np.float32(0.0), part)
    shift = np.where(nothing, np.float32(0.0), np.float32(fx * D405_BASE_M) / np.maximum(z, 1e-6))
    lean = shift - np.arange(w, dtype=np.float32)
    ahead = np.maximum.accumulate(lean[:, ::-1], axis=1)[:, ::-1]
    lost = np.zeros((h, w), bool)
    lost[:, :-1] = ahead[:, 1:] > lean[:, :-1]
    far = np.where(nothing, np.float32(10.0), z)
    box = np.ones((5, 5), np.uint8)
    edge = cv2.dilate(far, box) - cv2.erode(far, box) > D405_EDGE_M
    together = cv2.GaussianBlur(rng.standard_normal((h, w), np.float32), (0, 0), D405_NOISE_PX)
    together *= D405_NOISE_MM[0] / float(together.std())
    together += D405_NOISE_MM[1] * rng.standard_normal((h, w), np.float32)
    z = z + (z / np.float32(0.2)) ** 2 * np.float32(1e-3) * together
    blobs = cv2.GaussianBlur(rng.standard_normal((h, w), np.float32), (0, 0), 3.0)
    holes = (
        blobs
        > np.partition(blobs.ravel(), -max(int(D405_HOLES * blobs.size), 1))[
            -max(int(D405_HOLES * blobs.size), 1)
        ]
    )
    z[nothing | lost | edge | holes] = 0.0
    out[:, a:b] = z[:, a - a0 :]
    return out


def lens_of(K: F) -> dict[str, float]:
    return {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])}


def seen_view(
    blocks: Sequence[F],
    K: F,
    T_cam: F,
    style: dict[str, Any],
    tool: tuple[F, F] | None = None,
    flex_m: float = 0.0,
    dark: NDArray[np.bool_] | None = None,
    back: NDArray[np.uint8] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """`render`의 그림과, 실물 D405가 낸 것처럼 망친 깊이 [mm, 못 읽은 화소는 0] (`like_d405`. `vla_data.TINT_COLUMNS` 안만).
    깊이 그림은 이것으로 실물 장에 쓰는 것과 같은 코드가 만든다 (`vla_data.face_of`, `vla_data.tinted`)."""
    image, depth = render_both(blocks, K, T_cam, style, tool, flex_m, dark, back=back)
    seen = like_d405(
        depth, np.random.default_rng(0) if rng is None else rng, float(K[0, 0]), vd.TINT_COLUMNS
    )
    return image, seen * np.float32(1e3)


def edges(image: NDArray[np.uint8], blocks: Sequence[F], K: F, T_cam: F) -> NDArray[np.uint8]:
    """사진 위에 블록의 모서리를 긋는다 (카메라 자리가 맞는지 눈으로 본다)."""
    out = image.copy()
    R, eye = T_cam[:3, :3], T_cam[:3, 3]
    half = BLOCK / 2
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(signs[i] != signs[j]) == 1]
    for T in blocks:
        cam = ((signs * half) @ T[:3, :3].T + T[:3, 3] - eye) @ R
        if cam[:, 2].min() <= 0.02:
            continue
        uv = cam @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        for i, j in pairs:
            a, b = (tuple(int(v) for v in np.rint(uv[k] * 16)) for k in (i, j))
            cv2.line(out, a, b, (255, 40, 40), 1, cv2.LINE_AA, 4)
    return out


def lens_matrix(lens: dict[str, float]) -> F:
    return np.array([[lens["fx"], 0, lens["cx"]], [0, lens["fy"], lens["cy"]], [0, 0, 1.0]])


def dark_of(folder: Path, layer: int) -> NDArray[np.bool_] | None:
    """그 층을 밀 때 까만 그리퍼가 가리는 화소 (`dark`가 쓴 것). 없으면 None."""
    file = folder / f"wrist_dark_{'odd' if layer % 2 else 'even'}.png"
    if not file.exists():
        return None
    return np.asarray(cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)) > 127


def dark(o: argparse.Namespace) -> None:
    """실물 장들에서 늘 어두운 화소를 찾는다. 팔이 홀수 층과 짝수 층을 손목을 뒤집어 밀어, 둘을 따로 낸다. 방의 어두운 곳이 섞이지 않게
    왼쪽 가장자리에 붙은 가장 큰 덩어리만 남긴다."""
    book = json.loads(Path(o.views).read_text(encoding="utf-8"))
    for side, odd in (("even", 0), ("odd", 1)):
        often: NDArray[np.float32] | None = None
        n = 0
        for p in book["pushes"]:
            if p["layer"] % 2 != odd:
                continue
            for s in p["steps"]:
                im = np.asarray(cv2.imread(str(vd.GAMES / p["game"] / "camera/wrist" / s["frame"])))
                d = (im.max(axis=2) < 60).astype(np.float32)
                often = d if often is None else often + d
                n += 1
        assert often is not None
        mask = ((often / n) > 0.97).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = max(range(1, count), key=lambda k: int(stats[k, cv2.CC_STAT_AREA]))
        keep = (labels == best).astype(np.uint8) * 255
        Path(o.out).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(o.out) / f"wrist_dark_{side}.png"), keep)
        print(f"{side}: 장 {n}, 그리퍼가 가리는 화소 {float((keep > 0).mean()):.1%}")


def check(o: argparse.Namespace) -> None:
    """실물 걸음 하나: 실물 사진에 믿은 탑의 모서리를 긋고, 같은 자리에서 그린 그림을 옆에 붙인다."""
    book = json.loads(Path(o.views).read_text(encoding="utf-8"))
    (p,) = [q for q in book["pushes"] if q["name"] == o.push]
    s = p["steps"][o.step]
    K = lens_matrix(p["lens"])
    P = np.array(s["cell"])
    T_cam = P @ np.array(s["cam"])
    blocks = [np.array(b["pose"]) for b in p["blocks"]]
    photo = np.asarray(cv2.imread(str(vd.GAMES / p["game"] / "camera/wrist" / s["frame"])))
    photo = np.asarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), np.uint8)
    tool = (P[:3, 3], P[:3, :3] @ np.array(s["tool"]))
    drawn = render(
        blocks,
        K,
        T_cam,
        look(np.random.default_rng(o.seed)),
        tool,
        dark=dark_of(Path(o.dark), p["layer"]),
    )
    both = np.concatenate([edges(photo, blocks, K, T_cam), drawn], axis=1)
    both = cv2.resize(both, (both.shape[1] // 2, both.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(o.out, cv2.cvtColor(both, cv2.COLOR_RGB2BGR))
    print(f"{o.push} 걸음 {s['k']} (보낸 깊이 {s['sent_mm']} mm) → {o.out}")


# ---- 트윈 기록을 데이터셋으로 ----

PUSH_MM = vd.PUSH_MM
TRUTH = ("block", "above", "beside", "below")
ORDER = [(layer, i) for layer in range(1, 14) for i in (-1, 0, 1)]
"""기록의 블록 자세 39칸의 차례 (`extract.ORDER`)"""
SEE_STILL_MM = 0.5
"""본 것 연습(`--see`)에 쓰는 밀기: 기록에서 위층도 옆 블록도 이만큼 안 간 밀기"""
SEE_RATIO = (0.05, 1.0)
"""지어내는 끌림: 위층이 간 양은 미는 블록이 (시작 깊이 뒤로) 간 양의 이 몫이다. 밀기마다 고르게 하나 뽑는다"""
SEE_ONSET_MM = (0.0, 12.0)
"""지어내는 끌림이 시작되는 깊이 (미는 블록이 간 양)"""
SEE_BESIDE = (0.4, 0.3, 1.0)
"""옆 블록도 같이 끌려오는 밀기의 몫과, 그때 옆 블록이 간 양이 위층의 몇 배인가의 폭"""


def see_plan(rng: np.random.Generator) -> tuple[float, float, float]:
    """본 것 연습의 밀기 하나에 지어낼 끌림: (위층의 몫, 시작 깊이 mm, 옆 블록이 위층의 몇 배인가. 안 끌려오면 0)."""
    ratio = float(rng.uniform(*SEE_RATIO))
    onset = float(rng.uniform(*SEE_ONSET_MM))
    share, low, high = SEE_BESIDE
    beside = float(rng.uniform(low, high)) if rng.random() < share else 0.0
    return ratio, onset, beside


def see_gone(block_mm: float, plan: tuple[float, float, float]) -> tuple[float, float]:
    """미는 블록이 block_mm 갔을 때 지어낸 끌림: (위층이 간 양, 옆 블록이 간 양) [mm]."""
    ratio, onset, beside = plan
    above = ratio * max(0.0, block_mm - onset)
    return above, beside * above


def shifted(
    poses: NDArray[Any], u: F, layer: int, place: int, above_m: float, beside_m: float
) -> NDArray[Any]:
    """블록 자세들(39 × 7)에서 미는 층보다 위의 블록을 모두 미는 쪽(u)으로 above_m, 미는 층의 옆 블록을 beside_m 옮긴 것.
    없는 블록(0으로 적힌 칸)과 미는 블록, 아래층은 그대로다."""
    new = np.array(poses, copy=True)
    for j, (at, i) in enumerate(ORDER):
        if np.abs(new[j, 3:]).sum() <= 0.5:
            continue
        if at > layer:
            new[j, :3] += (u * above_m).astype(new.dtype)
        elif at == layer and i != place:
            new[j, :3] += (u * beside_m).astype(new.dtype)
    return new


"""기록의 참값 칸 (`extract.COLS`) 가운데 데이터셋에 같이 적는 것: `vla_data.TRUTH`의 차례"""
"""빼기 환경의 손짓 → 더 갈 양 (`extract.PUSH1`, `PUSH4`). 물기(2)와 그만(3)은 밀기를 끝낸다"""


def mat(pose: NDArray[Any]) -> F:
    """(자리 3, 사원수 w x y z) → 4 × 4."""
    w, x, y, z = (float(v) for v in pose[3:])
    T = np.eye(4)
    T[:3, :3] = quat_matrix((x, y, z, w))
    T[:3, 3] = pose[:3]
    return T


@dataclass(frozen=True)
class Shot:
    """밀기 하나를 그리는 동안 그대로인 것: 실물 걸음에서 뽑은 카메라 자리와 렌즈, 겉모습, 뒤 배경, 까만 그리퍼가 가리는 화소,
    보낸 양을 실물의 바닥 블록 읽기로 옮기는 표. 데이터셋을 쓸 때(`write`)도 정책이 트윈 안에서 볼 때(`vla_act.py`)도 이것으로 그린다."""

    name: str
    cam: F
    tool_R: F
    K: F
    style: dict[str, Any]
    back: NDArray[np.uint8]
    shade: NDArray[np.bool_] | None
    sent: F
    base: F

    def picture(self, hand: NDArray[Any], flex_mm: float, poses: NDArray[Any]) -> NDArray[np.uint8]:
        """밀대 끝의 자세(7칸)와 휨, 블록 자세들(N × 7)에서 손목 카메라 그림 (`vla_data.SIZE`)."""
        tip = mat(hand)
        flex_m = flex_mm * 1e-3
        A = tool_frame(tip[:3, 3] + tip[:3, 0] * (TIP + flex_m), tip[:3, 0])
        blocks = [mat(q) for q in poses if np.abs(q[3:]).sum() > 0.5]
        image = render(
            blocks,
            self.K,
            A @ self.cam,
            self.style,
            (A[:3, 3], A[:3, :3] @ self.tool_R),
            flex_m,
            self.shade,
            back=self.back,
        )
        return np.asarray(cv2.resize(image, vd.SIZE, interpolation=cv2.INTER_AREA), np.uint8)

    def pictures(
        self,
        hand: NDArray[Any],
        flex_mm: float,
        poses: NDArray[Any],
        rng: np.random.Generator,
        start: vd.Face | None = None,
    ) -> tuple[dict[str, NDArray[np.uint8]], vd.Face | None]:
        """`picture`의 그림(wrist)과, 같은 자리에서 밀기 시작 뒤로 달라진 깊이를 색으로 입힌 그림(tint). start는 그 밀기의 첫 걸음이
        돌려준 것이다: 첫 걸음에는 주지 않고, 돌려받은 것을 다음 걸음들에 준다. rng는 깊이의 흠을 뽑는 데만 쓴다."""
        tip = mat(hand)
        flex_m = flex_mm * 1e-3
        A = tool_frame(tip[:3, 3] + tip[:3, 0] * (TIP + flex_m), tip[:3, 0])
        blocks = [mat(q) for q in poses if np.abs(q[3:]).sum() > 0.5]
        image, seen = seen_view(
            blocks,
            self.K,
            A @ self.cam,
            self.style,
            (A[:3, 3], A[:3, :3] @ self.tool_R),
            flex_m,
            self.shade,
            self.back,
            rng,
        )
        lens = lens_of(self.K)
        face = vd.face_of(image, seen, lens) if start is None else start
        views = {
            "wrist": np.asarray(cv2.resize(image, vd.SIZE, interpolation=cv2.INTER_AREA), np.uint8),
            vd.TINT: vd.tinted(image, seen, lens, face),
        }
        return views, face

    def state(self, read: Mapping[str, float], layer: int, place: int) -> list[float | None]:
        """정책이 읽은 숫자(`senses.READ`의 이름 → 값)에서 VLA의 상태 9칸 (`vla_data.STATE`). 못 읽은 것은 None이다."""

        def one(k: str) -> float | None:
            return None if np.isnan(read[k]) else float(read[k])

        return [
            *(one(k) for k in ("at", "flex", "block", "above", "beside")),
            float(np.interp(read["sent"], self.sent, self.base)),
            one("below"),
            layer,
            place,
        ]


class Shots:
    """실물에서 뽑은 카메라 자리들, 가리는 화소, 바닥 블록 표를 읽어 두고 밀기마다 `Shot`을 하나 뽑는다."""

    def __init__(self, views: Path, dark: Path) -> None:
        book = json.loads(views.read_text(encoding="utf-8"))
        self.sides = {odd: [p for p in book["pushes"] if p["layer"] % 2 == odd] for odd in (0, 1)}
        drive = json.loads(vd.DRIVE.read_text(encoding="utf-8"))["pushes"]
        self.base = [
            (
                np.array([s["sent_mm"] for s in p["steps"]]),
                np.array([s["base_mm"] for s in p["steps"]]),
            )
            for p in drive
        ]
        self.dark = {odd: dark_of(dark, odd) for odd in (0, 1)}

    def draw(self, layer: int, rng: np.random.Generator) -> Shot:
        side = self.sides[layer % 2]
        view = side[int(rng.integers(len(side)))]
        style = look(rng)
        sent, base = self.base[int(rng.integers(len(self.base)))]
        return Shot(
            view["name"],
            np.array(view["steps"][0]["cam"]),
            np.array(view["steps"][0]["tool"]),
            lens_matrix(view["lens"]),
            style,
            backdrop(style, SHAPE),
            self.dark[layer % 2],
            sent,
            base,
        )


def write(o: argparse.Namespace) -> None:
    """기록의 시도마다 밀기 구간을 그려 쓴다. 그림은 걸음마다 그때의 블록 자세와 밀대 자리에서, 실물과 같은 카메라 자리로 그린다.
    상태 숫자는 그 판에서 정책이 본 읽기(`reads`)다. `--relabel`을 주면 움직임을 그 값 망이 그 걸음에서 골랐을 손짓으로 바꿔 적는다:
    VLA가 제 손으로 간 걸음에 교사의 답을 붙여 다시 가르치는 길이다 (Ross 2011, DAgger)."""
    shots = Shots(Path(o.views), Path(o.dark))
    teacher = sn.QPolicy(o.relabel) if o.relabel else None
    out = Path(o.out)
    rng = np.random.default_rng(o.seed)
    flaws = np.random.default_rng(
        [o.seed, 1]
    )  # 깊이의 흠은 따로 뽑는다: --tint를 줘도 wrist 그림과 고른 것들이 그대로다
    mine, of = (int(v) for v in o.shard.split("/")) if o.shard else (0, 1)
    done = steps = skipped = changed = nth = 0
    for part in sorted(q for q in Path(o.data).rglob("part-*.npz") if ".tmp" not in q.name):
        with np.load(part) as z:
            if "reads" not in z or z["reads"].shape[0] != z["rows"].shape[0]:
                skipped += 1
                continue
            rows, reads, poses, hands, first = (
                z[k] for k in ("rows", "reads", "poses", "hands", "first")
            )
            meta = json.loads(str(z["meta"]))
            cols = json.loads(str(z["cols"]))
        c = cols.index
        for i, m in enumerate(meta):
            if o.most and done >= o.most:
                break
            if o.who and m.get("who") != o.who:
                continue
            a, b = int(first[i]), int(first[i + 1])
            push = [t for t in range(a, b) if rows[t, c("phase")] == 0.0]
            # 걸음 t에서 고른 손짓은 다음 줄에 적혀 있다
            acts = [int(rows[t + 1, c("action")]) if t + 1 < b else None for t in push]
            if acts and acts[-1] is None:
                push, acts = push[:-1], acts[:-1]
            if len(push) < 2:
                continue
            plan = None
            if o.see:
                # 본 것 연습: 위층도 옆 블록도 안 끌려온 밀기만 쓴다 (나눠 그릴 때도 같은 밀기를 세도록 몫을 가르기 전에 거른다)
                if (
                    max(abs(float(rows[t, c(k)])) for t in push for k in ("above", "beside"))
                    >= SEE_STILL_MM
                ):
                    continue
                plan = see_plan(
                    np.random.default_rng([o.seed, 4, int(m["seed"]), int(m["attempt"])])
                )
            if o.shard:
                # 여러 프로세스가 나눠 그린다: 밀기마다 제 난수를 써서, 몇으로 나누든 같은 밀기는 같은 그림과 답이 나온다
                nth += 1
                if (nth - 1) % of != mine:
                    continue
                if (out / f"{part.parent.name}-{m['seed']}-{m['attempt']}" / "meta.json").exists():
                    # 끊겼다가 다시 띄운 것: 다 쓴 밀기는 건너뛴다 (밀기마다 제 난수라 나머지는 그대로다)
                    done += 1
                    steps += len(push)
                    continue
                rng = np.random.default_rng([o.seed, 2, nth])
                flaws = np.random.default_rng([o.seed, 3, nth])
            seen = reads[a:b]
            gone = {t: (0.0, 0.0) for t in push}
            if plan is not None:
                # 지어낸 끌림을 정책이 읽은 숫자에도 더한다 (읽기의 잡음은 그대로 남는다. 못 읽은 칸은 못 읽은 채다)
                seen = np.array(seen, copy=True)
                for t in push:
                    gone[t] = see_gone(float(rows[t, c("block")]), plan)
                    seen[t - a, sn.READ.index("above")] += gone[t][0]
                    seen[t - a, sn.READ.index("beside")] += gone[t][1]
            if teacher is not None:
                if teacher.ends != bool(m.get("ends", False)):
                    raise ValueError(
                        "교사 값 망이 배운 눈과 이 기록을 읽은 눈이 다르다 (위층 칸의 뜻이 다르다): 같은 눈으로 둔 기록에만 답을 붙인다"
                    )
                told = []
                for t in push:
                    bits = int(rows[t, c("mask")])
                    mask = np.array([bool(bits >> k & 1) for k in range(len(teacher.b[0][-1]))])
                    x = sn.features(seen[: t - a + 1], m["layer"], m["place"])
                    told.append(teacher.pick(x, mask, rng))
                changed += sum(
                    PUSH_MM.get(x, 0.0) != PUSH_MM.get(y or 0, 0.0)
                    for x, y in zip(told, acts, strict=True)
                )
                acts = told
            shot = shots.draw(m["layer"], rng)
            pictures: dict[str, list[NDArray[np.uint8]]] = {"wrist": []}
            states, moves, truth = [], [], []
            start: vd.Face | None = None
            way = np.asarray(m["u"], np.float64) if plan is not None else np.zeros(3)
            for t, act in zip(push, acts, strict=True):
                flex = float(rows[t, c("flex")])
                blocks = poses[t]
                if plan is not None:
                    blocks = shifted(
                        blocks, way, m["layer"], m["place"], gone[t][0] * 1e-3, gone[t][1] * 1e-3
                    )
                if o.tint:
                    views, start = shot.pictures(hands[t], flex, blocks, flaws, start)
                    for view, image in views.items():
                        pictures.setdefault(view, []).append(image)
                else:
                    pictures["wrist"].append(shot.picture(hands[t], flex, blocks))
                truth.append(
                    [
                        float(rows[t, c(k)])
                        + {"above": gone[t][0], "beside": gone[t][1]}.get(k, 0.0)
                        for k in TRUTH
                    ]
                )
                states.append(
                    shot.state(
                        dict(zip(sn.READ, (float(v) for v in seen[t - a]), strict=True)),
                        m["layer"],
                        m["place"],
                    )
                )
                moves.append((PUSH_MM[act], 0) if act in PUSH_MM else (0, 1))
            name = f"{part.parent.name}-{m['seed']}-{m['attempt']}"
            if o.shard and (out / name).exists():
                shutil.rmtree(out / name)  # 쓰다 끊긴 밀기
            vd.write_episode(
                out / name,
                pictures,
                states,
                moves,
                vd.task_of(m["layer"], m["place"]),
                {
                    "source": "sim",
                    # 걸음마다의 참값 [mm]: 미는 블록, 위층, 옆 블록, 아래층이 간 양 (`extract.COLS`). 상태의 읽기는 눈의 잡음이 든 값이다
                    "truth": {k: [row[i] for row in truth] for i, k in enumerate(vd.TRUTH)},
                    "end": m["result"],
                    "who": m.get("who", ""),
                    "policy": part.parent.name,
                    "labels": Path(o.relabel).parent.name if o.relabel else "",
                    "world": m["world"],
                    "view": shot.name,
                    "stopped": {2: "grip", 3: "leave"}.get(acts[-1] or 0, "pushing"),
                    "block_mm": m["block_mm"],
                    **(
                        {}
                        if plan is None
                        else {"made": dict(zip(("ratio", "onset_mm", "beside"), plan, strict=True))}
                    ),
                },
            )
            done += 1
            steps += len(push)
        if o.most and done >= o.most:
            break
    said = f", 교사가 답을 바꾼 걸음 {changed}" if teacher is not None else ""
    if o.shard:
        # 나눠 그릴 때는 목록을 쓰지 않는다 (같은 파일을 여럿이 쓴다): 다 끝난 뒤 `index`로 한 번 쓴다
        print(
            f"밀기 {done}, 걸음 {steps}{said} (읽기가 없어 건너뛴 조각 {skipped}) → {out} ({o.shard})"
        )
        return
    index = vd.write_index(out)
    print(
        f"밀기 {done}, 걸음 {steps}{said} (읽기가 없어 건너뛴 조각 {skipped}) → {out} (모두 {index['steps']}걸음)"
    )


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("views")
    v.add_argument("--out", default=str(VIEWS))
    d = sub.add_parser("dark")
    d.add_argument("--views", default=str(VIEWS))
    d.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--views", default=str(VIEWS))
    c.add_argument("--dark", default=str(HERE))
    c.add_argument("--push", default="run2-9")
    c.add_argument("--step", type=int, default=10)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    w = sub.add_parser("write")
    w.add_argument("data")
    w.add_argument("--views", default=str(VIEWS))
    w.add_argument("--dark", default=str(HERE))
    w.add_argument("--out", required=True)
    w.add_argument("--most", type=int, default=0, help="쓸 밀기 수 (0이면 모두)")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument(
        "--who", default="", help="이 쪽이 고른 시도만 쓴다 (기록의 who: q, vla, habit, rule)"
    )
    w.add_argument(
        "--relabel", default="", help="움직임을 이 값 망(q.npz)이 골랐을 손짓으로 바꿔 적는다"
    )
    w.add_argument("--tint", action="store_true", help="깊이를 색으로 입힌 그림(tint)도 같이 쓴다")
    w.add_argument(
        "--see",
        action="store_true",
        help="본 것 연습: 위층이 안 끌려온 밀기만 골라, 위층과 옆 블록을 지어낸 양만큼 옮겨 그린다",
    )
    w.add_argument(
        "--shard",
        default="",
        help="k/n: 밀기를 n으로 나눈 k째 몫만 쓴다 (여러 프로세스가 같은 폴더에 나눠 그린다)",
    )
    x = sub.add_parser("index")
    x.add_argument("out")
    o = a.parse_args()
    if o.cmd == "index":
        print(f"모두 {vd.write_index(Path(o.out))['steps']}걸음 → {o.out}")
        return
    {"views": views, "dark": dark, "check": check, "write": write}[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
