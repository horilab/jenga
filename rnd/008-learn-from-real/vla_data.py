# pyright: reportMissingImports=false
"""밀기를 "걸음마다 (그림, 상태 숫자, 글 지시) → 움직임"으로 쓰고 읽는다. 실물과 시뮬레이션이 같은 꼴로 쓴다.

numpy와 PIL만 쓴다 (시뮬레이션 쪽 가상환경에서도 그대로 부를 수 있게). 배우는 쪽은 `vla_fit.py`이다.

디스크의 꼴 (데이터셋 폴더 하나에 밀기 하나마다 폴더 하나):

    <데이터셋>/
      dataset.json          칸 이름, 밀기 목록과 걸음 수, 고르게 맞출 평균·표준편차 (`write_index`가 쓴다)
      <밀기 이름>/
        <보는 자리>/000.png  걸음마다 한 장, RGB 8비트. wrist는 손목 카메라의 컬러 그림 640 x 360,
                            tint는 같은 눈의 그림에 밀기 시작 뒤로 달라진 깊이를 색으로 입힌 것 512 x 512 (`tinted`. 없는 데이터셋도 있다)
        data.npz            state (T, 9) float32, 못 읽은 칸은 NaN
                            action (T, 2) float32
        meta.json           task (글 지시, 영어 한 문장), steps, views, 그리고 쓴 쪽이 적은 것 (끝, 출처 등)
                            트윈 밀기의 truth는 걸음마다의 참값, 실물 밀기의 sure는 믿을 만하게 읽힌 값이다 (`seen_truly`)
                            마지막에 쓴다: 이것이 있으면 다 쓴 밀기다

걸음 t의 그림과 상태는 그 걸음을 밀고 멈춘 뒤에 본 것이고, 움직임은 그것을 보고 다음에 할 일이다.

상태 9칸 (`STATE`): at_mm 밀대가 간 깊이, flex_mm 밀대가 휜 양, block_mm 미는 블록이 간 양,
above_mm 위층, beside_mm 옆 블록, base_mm 맨 아래쪽, below_mm 아래층이 간 양, layer 층, index 칸(-1, 0, +1).
움직임 2칸 (`ACTION`): advance_mm 다음에 더 갈 양 (그만이면 0), stop 그만이면 1.

까닭:
- png + npz: 배우는 가상환경에 pyarrow가 없고, 파일을 바로 열어 볼 수 있다.
- 640 x 360: SmolVLA가 512 x 288로 줄여 보므로 1280 x 720 원본은 크기만 크다.
- 더 갈 양은 간 깊이가 아니라 보낸 깊이의 차다: 다음에 시킬 말이 배울 것이고, 간 깊이에는 재는 잡음이 섞인다.
- 고르게 맞추기는 평균 0, 표준편차 1이다 (SmolVLA의 기본). 못 읽은 칸은 평균(0)으로 채우고 못 읽음 표시 9칸을 뒤에 붙인다.

실물 데이터셋 만들기:

    python -X utf8 vla_data.py --out <데이터셋 폴더>                    # 12-23 실물 밀기 여섯 (real_drive.json)
    python -X utf8 vla_data.py --out <모으는 데이터셋> --book <real-runs.json> --skip-in <있는 데이터셋…>
                                        # 장부의 실물 판 가운데 아직 안 든 판의 밀기를 판 폴더에서 바로, 한 대로 적어 더한다
    python -X utf8 vla_data.py --out <데이터셋 폴더> --again --teach <실물 데이터셋…> --relabel <q.npz>
                                        # 실물 밀기들의 그림에 그 값 망의 답을 붙여 새 데이터셋으로 쓴다

뒤의 둘은 판 뒤에 SmolVLA를 다시 가르치려고 있다 (`vla_again.sh`). 판의 밀기는 한 번만 모은다 (`game_episodes`: 판 폴더가 PC에서
지워져도 데이터셋에 남는다). 답 붙이기(`teach`)는 그렇게 모은 데이터셋만 읽는다: 움직임을 걸음마다 그 값 망이 그 자리에서 골랐을
손짓으로 적는다 (`real_judge.told`. 트윈에서 `vla_twin.py write --relabel`이 하는 것과 같다). 값 망이 다시 배울 때마다 실물
밀기 모두에 새로 붙인다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import eye_layers
import numpy as np
from numpy.typing import NDArray
from PIL import Image

F = NDArray[np.float32]

STATE = (
    "at_mm",
    "flex_mm",
    "block_mm",
    "above_mm",
    "beside_mm",
    "base_mm",
    "below_mm",
    "layer",
    "index",
)
ACTION = ("advance_mm", "stop")
TRUTH = ("block_mm", "above_mm", "beside_mm", "below_mm")
"""트윈의 밀기에 참값이 같이 적히는 상태 칸 (meta의 truth: 칸 이름 → 걸음마다의 값 [mm], `vla_twin.py write`). 상태의 읽기는
눈의 잡음이 든 값이라, 그림에서 읽은 것을 잴 때는 참값과 견준다"""
SIZE = (640, 360)  # 가로, 세로
TINT = "tint"
"""밀기 시작 뒤로 달라진 깊이를 색으로 입힌 그림의 보는 자리 이름 (`tinted`)"""
TINT_SIZE = (512, 512)
TINT_COLUMNS = (280, 1000)
"""깊이 그림에 쓰는 원본(1280 x 720)의 가로 구간: 밀대와 탑이 드는 가운데 720 x 720. SmolVLA는 그림을 512 x 512에 맞춰 보므로
16:9를 통째로 주면 세로가 288줄로 줄어든다"""
TINT_FULL_MM = 12.0
"""이만큼 물러나면 색이 다 찬다 (이웃이 끌려가는 양은 0 ~ 10 mm다)"""
TINT_FAR_MM = 100.0
"""이보다 멀리 물러난 곳은 칠하지 않는다: 블록 길이(75 mm)보다 깊으면 탑 뒤 배경이다"""
TINT_LIFT = 70.0
"""밝기의 바닥: 어두운 곳에서도 색이 보이게 눈의 밝기를 이만큼 올려 쓴다"""
RED, BLUE = (1.0, 0.1, 0.1), (0.1, 0.25, 1.0)
PLANE_BAND_MM = (80.0, 450.0)
"""평면을 찾는 데 쓰는 깊이의 범위 (D405가 읽는 가까운 끝에서 탑 뒤 배경 앞까지)"""
PLANE_FIT_MM = 2.5
"""평면에서 이만큼 안의 점은 그 면의 것으로 친다. 실물 깊이는 탑 면 위에서도 0.9 mm쯤 오르내리고 블록마다 1 ~ 2 mm 들쭉날쭉하다:
0.8 mm로 두었을 때는 면의 점 다섯에 하나만 들어, 뽑는 난수에 따라 평면이 3 mm씩 달라졌다 (12-23 실물 장)"""
PLANE_SHARE = 0.3
"""값이 몰린 자리로 치는 문턱: 가장 많이 몰린 자리의 이 몫 넘게 몰려야 한다 (`crowded`)"""
PLANE_TRIES = 200
PLANE_MIN_POINTS = 300
PLANE_FACING = 0.5
"""평면의 법선이 보는 쪽과 이루는 각의 코사인이 이보다 커야 한다: 책상처럼 누운 면은 탑의 옆면이 아니다"""
FACE_CELL_MM = 0.75
FACE_CELLS = 512
"""시작 때의 면 높이를 적어 두는 격자: 면 위 자리를 이 크기의 칸으로 나눈다 (카메라 바로 앞에서 ±192 mm)"""
FACE_NEAR_MM = 8.0
"""면보다 이만큼 넘게 앞에 있는 것은 밀대나 손이다 (블록이 들쭉날쭉한 것은 3 mm 안이다): 칠하지 않고, 시작 때의 면으로도 적지 않는다"""
TOOL_GROW_PX = 3
"""밀대로 친 화소의 둘레 이만큼도 밀대로 친다 (깊이의 가장자리는 몇 화소 번진다)"""
FACE_STEEP_MM = 3.0
FACE_STEEP_PX = 4
"""이만큼 떨어진 두 쪽 이웃끼리(여덟 화소 사이) 높이가 이만큼 넘게 다르면 가파른 곳이다 (모서리, 탑의 옆면, 낮은 층에서 보이는
책상): 면 위 한 자리에 높이가 여럿이라 견줄 수 없어 칠하지 않고, 시작 때의 높이로도 적지 않는다. 책상은 7층 높이에서 화소마다
0.6 mm씩 멀어진다 (네 화소 사이로 재면 2.4 mm라 걸리지 않았고, 12-23 실물 장에서 책상이 빨갛게 칠해졌다). 면 위의 잡음은 여덟
화소 사이에서 0.8 mm쯤 다르다"""
MANY_PIXELS = 2
MANY_SHARE = 0.2
MANY_GROW = 2
"""면 위 한 칸에 높이가 여럿이라고 치는 문턱 (`many_heights`): 그 칸에 든 화소 가운데 칸의 가운데 값에서 `FACE_STEEP_MM` 넘게
벗어난 것이 이 수와 이 몫을 넘으면, 그 칸과 둘레 이만큼의 칸은 견줄 수 없다. 손목 카메라는 밀대 옆에 붙어 탑 면의 끝보다 바깥에서
보므로 (12-23 실물 여섯 밀기: 0.8 ~ 23 mm 바깥) 탑의 옆면이 비스듬히 보이고, 그 점들은 면 위 끝 칸에 깊이 0 ~ 75 mm로 겹친다.
깊이가 촘촘하면 가파른 곳으로 빠지지만 실물에서는 드문드문 읽혀 남았다: 안 움직인 곳에서 10 mm 넘게 틀리게 읽힌 화소가 닿기 전
0.81 %, 닿은 뒤 0.55 %였고 (가운데 값 40 mm), 이 규칙으로 0.012 %와 0.020 %가 되며 화소의 94 ~ 96 %가 남는다. 둘레를 넓히지
않으면 0.13 ~ 0.17 %가 남고, 화소 하나가 튄 칸까지 치면 화소의 79 ~ 88 %만 남는다 (`log.md` 12-25 밤)"""
MOVED_FIT_MM = 2.0
MOVED_SPAN_MM = 50.0
"""안 움직인 쪽(0점)을 찾을 때 한 덩이로 치는 폭과, 보는 범위 (달라진 높이). 그 장의 면은 가장 뒤에 몰린 쪽이라, 위층이 통째로
업혀 가면 안 움직인 쪽이 그 장의 면보다 간 양만큼 앞에 있다 (트윈 기록에서 가장 크게 39 mm)"""
SURE_WINDOW_PX = (15, 5)  # 가로, 세로
SURE_TEXTURE = 2.0
"""깊이를 믿는 곳: 눈의 그림에서 둘레 이 창 안의 가로 밝기 기울기(제곱 평균의 뿌리)가 이만큼 [밝기 단계 / 화소]을 넘는 화소 (`sure`).
실물 12-23 밀기의 닿기 전 걸음 17장에서 잰 것이다 (아무것도 안 움직였으므로 첫 장과 다르게 읽힌 것은 모두 깊이의 틀림이다):
기울기가 1 아래인 곳은 38 ~ 43 %가 못 읽혔고 읽힌 화소의 35 ~ 47 %가 3 mm 넘게 달랐으며, 2를 넘는 곳은 3 ~ 4 %가 못 읽혔고
3 ~ 4 %가 3 mm 넘게 달랐다. 이 문턱으로 긴 옆면만 보이는 층(민무늬)은 다 빠지고 끝면이 보이는 층은 그대로 남는다. 창이 세로로
길면 민무늬 층의 가장자리가 이웃 층의 무늬 덕에 남는데, 그 테두리는 9 %가 3 mm 넘게 달랐다 (15 x 15 창과 15 x 5 창의 차)"""
MIN_STD = 1e-3  # 표준편차가 이보다 작으면 늘 같은 칸이다 (지금은 index). 1로 나눈다

JENGA = Path("D:/Study/horilab/jenga")
DRIVE = JENGA / "build/008/real_drive.json"
GAMES = JENGA / "records/games"


def task_of(layer: int, index: int) -> str:
    """글 지시. 칸 이름은 -1 left, 0 middle, +1 right로 적는다 (왼쪽·오른쪽이 실제로 맞는지는 확인 필요: 실물 여섯은 모두 가운데)."""
    which = {-1: "left", 0: "middle", 1: "right"}[index]
    return (
        f"push the {which} block of layer {layer} out of the tower; stop if the tower above moves"
    )


@dataclass(frozen=True)
class Episode:
    """디스크의 밀기 하나. 그림은 쓸 때 읽는다."""

    folder: Path
    state: F
    action: F
    task: str
    meta: dict[str, Any]

    def __len__(self) -> int:
        return len(self.state)

    def image(self, t: int, view: str = "wrist") -> NDArray[np.uint8]:
        """걸음 t의 그림 (H, W, 3) RGB."""
        with Image.open(self.folder / view / f"{t:03d}.png") as im:
            return np.asarray(im.convert("RGB"))


def write_episode(
    folder: Path,
    images: Mapping[str, Sequence[NDArray[np.uint8]]],
    states: NDArray[Any] | Sequence[Sequence[float | None]],
    actions: NDArray[Any] | Sequence[Sequence[float]],
    task: str,
    meta: Mapping[str, Any],
) -> Path:
    """밀기 하나를 쓴다.

    images: 보는 자리 이름 → 걸음마다 한 장 (H, W, 3) RGB uint8. 크기가 다르면 `SIZE`로 줄인다 (가로세로 비는 16:9여야 한다)
    states: (T, 9) `STATE` 차례. 못 읽은 칸은 None이나 NaN
    actions: (T, 2) `ACTION` 차례. 스스로 그만둔 밀기는 마지막 줄이 (0, 1)이다. 무너지거나 끊긴 밀기는 그만 없이 끝나도 된다
    meta: json으로 쓸 수 있는 것. 적어도 source("real"이나 "sim")와 end(어떻게 끝났나)
    """
    state = np.array(states, dtype=np.float32)  # None은 NaN이 된다
    action = np.array(actions, dtype=np.float32)
    n = len(state)
    if n == 0 or state.shape != (n, len(STATE)) or action.shape != (n, len(ACTION)):
        raise ValueError(f"걸음 수나 칸 수가 다르다: 상태 {state.shape}, 움직임 {action.shape}")
    if not np.isfinite(action).all() or not np.isin(action[:, 1], (0, 1)).all():
        raise ValueError("움직임에 빈 칸이 있거나 그만 칸이 0·1이 아니다")
    if ((action[:, 1] == 1) & (action[:, 0] != 0)).any():
        raise ValueError("그만은 더 갈 양 0과 같이 적는다")
    if action[:-1, 1].any() and not meta.get("labels"):
        # 교사의 답을 걸음마다 붙인 것(labels)은 한 줄이 한 답이다: 배우는 쪽이 지나친 걸음에서도 교사는 그만이라고 답한다
        raise ValueError("그만은 마지막 걸음에만 적는다")
    if missing := {"source", "end"} - meta.keys():
        raise ValueError(f"meta에 없는 것: {sorted(missing)}")
    if not images or any(len(v) != n for v in images.values()):
        raise ValueError(
            f"그림 장 수가 걸음 수({n})와 다르다: { {k: len(v) for k, v in images.items()} }"
        )
    for view, pictures in images.items():
        for t, p in enumerate(pictures):
            if view == TINT:
                if p.dtype != np.uint8 or p.shape != (TINT_SIZE[1], TINT_SIZE[0], 3):
                    raise ValueError(
                        f"{view} {t}: {TINT_SIZE} RGB uint8이 아니다 ({p.dtype} {p.shape})"
                    )
                continue
            wide = p.ndim == 3 and p.shape[2] == 3 and p.shape[1] * SIZE[1] == p.shape[0] * SIZE[0]
            if p.dtype != np.uint8 or not wide:
                raise ValueError(f"{view} {t}: RGB uint8 16:9가 아니다 ({p.dtype} {p.shape})")
    if folder.exists():
        raise FileExistsError(folder)

    for view, pictures in images.items():
        (folder / view).mkdir(parents=True)
        for t, p in enumerate(pictures):
            im = Image.fromarray(p)
            if view != TINT and im.size != SIZE:
                im = im.resize(SIZE, Image.Resampling.BOX)
            im.save(folder / view / f"{t:03d}.png")
    np.savez(folder / "data.npz", state=state, action=action)
    words = {**meta, "task": task, "steps": n, "views": list(images)}
    (folder / "meta.json").write_text(
        json.dumps(words, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return folder


def read_episode(folder: Path) -> Episode:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with np.load(folder / "data.npz") as data:
        return Episode(folder, data["state"], data["action"], meta["task"], meta)


def read_dataset(folder: Path) -> list[Episode]:
    """다 쓴 밀기를 이름 차례로 모두 읽는다."""
    return [read_episode(p.parent) for p in sorted(folder.glob("*/meta.json"))]


@dataclass(frozen=True)
class Stats:
    """상태와 움직임을 고르게 맞추는 평균·표준편차. 시험할 밀기는 빼고 낸다."""

    state_mean: F
    state_std: F
    action_mean: F
    action_std: F

    @classmethod
    def of(cls, episodes: Sequence[Episode]) -> Stats:
        state = np.concatenate([e.state for e in episodes])
        state[:, np.isnan(state).all(axis=0)] = 0  # 한 번도 못 읽은 칸은 평균 0, 나누기 1
        action = np.concatenate([e.action for e in episodes])
        s, a = np.nanstd(state, axis=0), action.std(axis=0)
        return cls(
            np.nanmean(state, axis=0),
            np.where(s < MIN_STD, 1, s).astype(np.float32),
            action.mean(axis=0),
            np.where(a < MIN_STD, 1, a).astype(np.float32),
        )

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Stats:
        return cls(**{k: np.array(v, dtype=np.float32) for k, v in d.items()})

    def to_json(self) -> dict[str, list[float]]:
        return {k: [float(x) for x in v] for k, v in vars(self).items()}

    def state_in(self, state: F) -> F:
        """(..., 9) → (..., 18): 고르게 맞춘 9칸 (못 읽은 칸은 0) + 못 읽음 표시 9칸."""
        lost = np.isnan(state)
        z = np.where(lost, 0, (state - self.state_mean) / self.state_std)
        return np.concatenate([z, lost], axis=-1).astype(np.float32)

    def action_in(self, action: F) -> F:
        return ((action - self.action_mean) / self.action_std).astype(np.float32)

    def action_out(self, z: NDArray[Any]) -> NDArray[Any]:
        return z * self.action_std + self.action_mean


def seen_truly(e: Episode) -> F:
    """밀기의 걸음마다의 상태 (T, 9)에서, 참값이 적힌 칸(`TRUTH`)을 참값으로 바꾼 것: 본 것의 답이다.

    트윈 밀기는 meta의 truth(참값)다. 실물 밀기는 눈의 읽기 그대로인데, 믿을 읽기(meta의 sure: `sure_of`)가 적혀 있으면 그 칸은 그
    값으로 바꾼다 (못 낸 걸음은 NaN: 모르는 칸). 눈이 내는 위층·아래층의 값은 긴 옆면만 보이는 층에서 튀어 답으로 못 쓴다."""
    out = np.array(e.state, dtype=np.float32)
    for name, values in (e.meta.get("truth") or {}).items():
        out[:, STATE.index(name)] = values
    for name, values in (e.meta.get("sure") or {}).items():
        out[:, STATE.index(name)] = [np.nan if v is None else v for v in values]
    return out


def sure_of(steps: Sequence[Mapping[str, Any]], layer: int) -> dict[str, list[float | None]]:
    """실물 밀기의 걸음마다, 위층과 아래층이 간 양을 믿을 만한 층만으로 다시 낸 것 [mm] (못 내면 None).

    걸음 줄의 faces(눈이 블록마다 읽은 간 양)에서 `eye_layers`로 낸다: 끝면이 보이는 층 가운데 서로 맞는 블록이 둘 넘게 읽힌
    층만 쓴다. faces가 없던 때의 걸음은 모두 None이다."""
    out: dict[str, list[float | None]] = {}
    for name, most in (("above_mm", eye_layers.above), ("below_mm", eye_layers.below)):
        values = [most(s.get("faces"), layer, "end", eye_layers.AGREE_MM) for s in steps]
        out[name] = [round(v, 3) if np.isfinite(v) else None for v in values]
    return out


def keep_only(state: F, cells: Sequence[str]) -> F:
    """상태에서 cells의 칸만 남기고 나머지는 못 읽은 것(NaN)으로 둔 사본. 눈이 깊이에서 읽은 숫자(block, above, beside, base,
    below)를 가리고 그림에서 읽게 할 때 쓴다 (spec의 솜씨 줄: VLA는 그림, 밀대의 휨, 걸음 수, 글 지시를 받는다)."""
    if unknown := [c for c in cells if c not in STATE]:
        raise ValueError(f"상태에 없는 칸: {unknown}")
    out = np.full_like(state, np.nan)
    keep = [STATE.index(c) for c in cells]
    out[..., keep] = state[..., keep]
    return out


@dataclass(frozen=True)
class Said:
    """움직임 뒤에 붙여 같이 말하게 하는 "본 것": 상태의 어느 칸들인지와, 그 칸들을 고르게 맞추는 평균·표준편차 (배우는 밀기만으로 낸다).

    VLA가 움직임 앞에 본 것(블록·위층·옆 블록이 간 양)을 말하게 가르친다 (spec의 CoT 줄, ECoT 2407.08693). 가린 상태 칸의 값이
    답이라, 그림에서 읽어야 맞힌다. 묶음의 걸음마다 지금 걸음의 값을 적는다 (앞으로의 값이 아니다)."""

    cells: tuple[str, ...]
    mean: F
    std: F

    @classmethod
    def of(cls, cells: Sequence[str], states: Sequence[F]) -> Said:
        if unknown := [c for c in cells if c not in STATE]:
            raise ValueError(f"상태에 없는 칸: {unknown}")
        at = [STATE.index(c) for c in cells]
        seen = np.concatenate([np.asarray(s, np.float32).reshape(-1, len(STATE)) for s in states])[
            :, at
        ]
        seen[:, np.isnan(seen).all(axis=0)] = 0
        std = np.nanstd(seen, axis=0)
        return cls(
            tuple(cells),
            np.nanmean(seen, axis=0).astype(np.float32),
            np.where(std < MIN_STD, 1, std).astype(np.float32),
        )

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Said:
        return cls(
            tuple(d["cells"]), np.array(d["mean"], np.float32), np.array(d["std"], np.float32)
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "cells": list(self.cells),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    def seen(self, state: F) -> F:
        """상태 (..., 9)에서 말할 칸들 [mm] (못 읽은 칸은 NaN 그대로)."""
        return np.asarray(state, np.float32)[..., [STATE.index(c) for c in self.cells]]

    def joined(self, move: F, state: F) -> F:
        """고르게 맞춘 움직임 묶음 (n, 2) 뒤에, 그 걸음의 상태 (9,)에서 뽑은 본 것을 고르게 맞춰 줄마다 붙인다 (n, 2 + 칸 수).
        못 읽은 칸은 평균(0)이다."""
        z = (self.seen(state) - self.mean) / self.std
        z = np.where(np.isnan(z), 0, z).astype(np.float32)
        return np.concatenate([move, np.broadcast_to(z, (len(move), len(z)))], axis=1)

    def spoken(self, z: NDArray[Any]) -> NDArray[Any]:
        """모델이 말한 것 (..., 칸 수) → mm."""
        return z * self.std + self.mean


def sure(eye: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """눈의 그림(왼쪽 눈, 높이 x 너비 x 3)에서 깊이를 믿을 수 있는 화소 (높이 x 너비): 둘레 `SURE_WINDOW_PX` 창 안의 가로 밝기 기울기가
    `SURE_TEXTURE`를 넘는 곳.

    D405는 빛을 쏘지 않고 두 눈의 그림을 가로로 맞대어 깊이를 낸다. 가로로 무늬가 없는 면(블록의 긴 옆면, 밀대의 흰 면)은 맞댈
    것이 없어 못 읽거나 장마다 몇 mm씩 다르게 읽는다: 그런 화소의 깊이는 못 읽은 것으로 친다. 가로 줄(가로로는 밝기가 그대로다)과
    카메라의 잡음(화소마다 2 단계면 기울기 0.9)은 무늬가 아니다. 실물 장과 트윈의 그림에서 같은 코드다: 트윈의 깊이는 민무늬
    면에서도 반듯하게 그려지므로, 여기서 가리지 않으면 트윈의 그림에만 긴 옆면 층의 끌림이 보인다."""
    grey = np.asarray(eye[..., :3], np.float32).mean(axis=2)
    gx = np.zeros_like(grey)
    d = grey[:, 2:] - grey[:, :-2]
    gx[1:-1, 1:-1] = (d[:-2] + 2 * d[1:-1] + d[2:]) / 8  # 3 x 3 소벨 / 8: 밝기 단계 / 화소
    kx, ky = SURE_WINDOW_PX[0] // 2, SURE_WINDOW_PX[1] // 2
    nx, ny = 2 * kx + 1, 2 * ky + 1
    total = np.cumsum(
        np.cumsum(np.pad(gx * gx, ((ky + 1, ky), (kx + 1, kx))), axis=0, dtype=np.float64), axis=1
    )
    inside = total[ny:, nx:] - total[:-ny, nx:] - total[ny:, :-nx] + total[:-ny, :-nx]
    return np.asarray(inside > SURE_TEXTURE**2 * nx * ny, np.bool_)


def crowded(
    values: NDArray[Any], width: float, span: tuple[float, float], pick: str = "most"
) -> float | None:
    """값이 몰린 자리: 그 둘레 ±width 안 값들의 가운데 값. span 안의 값이 모자라면 None.

    pick이 "most"면 가장 많이 몰린 자리다. "front"면 몰린 자리들(가장 많이 몰린 자리의 `PLANE_SHARE` 넘게 몰렸고 ±width 안에서
    가장 높은 곳) 가운데 값이 가장 작은 곳, "back"이면 가장 큰 곳이다."""
    v = np.asarray(values, np.float64).ravel()
    v = v[(v > span[0]) & (v < span[1])]
    if v.size < PLANE_MIN_POINTS:
        return None
    step = width / 5
    edges = np.arange(span[0], span[1] + step, step)
    mass = np.convolve(np.histogram(v, edges)[0], np.ones(11), mode="same")
    best = int(np.argmax(mass))
    if pick != "most":
        order = range(len(mass)) if pick == "front" else range(len(mass) - 1, -1, -1)
        for i in order:
            if mass[i] >= PLANE_SHARE * mass[best] and mass[i] == mass[max(i - 5, 0) : i + 6].max():
                best = i
                break
    near = v[np.abs(v - (edges[best] + step / 2)) < width]
    if near.size == 0:
        # 값이 한 점에 다 몰려 있으면 몰린 정도가 그 둘레 열한 칸에서 같아, 고른 칸의 가운데가 값에서 width보다 조금 멀 수 있다:
        # 그 칸에 몰린 정도로 센 값들(앞뒤 다섯 칸)을 쓴다
        near = v[(v >= edges[max(best - 5, 0)]) & (v < edges[min(best + 6, len(edges) - 1)])]
    return float(np.median(near)) if near.size else None


PLANE_SPAN_MM = (0.0, PLANE_BAND_MM[1] + 50.0)


def face_plane(
    depth_mm: NDArray[Any], lens: Mapping[str, float], seed: int = 0
) -> tuple[NDArray[np.float64], float] | None:
    """깊이 장 [mm, 못 읽은 화소는 0]에서 탑의 옆면: 카메라에서 멀어지는 쪽의 단위 법선 n과 n·p = d의 d [mm] (카메라 좌표: z가
    앞). `TINT_COLUMNS` 안에서 넷째 화소마다 본다. 점이 모자라거나 카메라를 마주 보는 평면이 없으면 None.

    점이 가장 많이 놓인 평면의 방향을 찾고, 그 방향으로 점이 몰린 자리들 가운데 가장 뒤의 것을 면으로 친다: 밀대의 판은 탑 면과
    나란하고 더 넓게 보일 수도 있지만 늘 면보다 앞에 있다. 블록 자리나 층을 알 필요가 없는 셈이라 실물 장과 트윈에서 같이 쓴다."""
    a, b = TINT_COLUMNS
    vs, us = np.mgrid[0 : depth_mm.shape[0] : 4, a:b:4]
    z = np.asarray(depth_mm, np.float64)[vs, us]
    ok = (z > PLANE_BAND_MM[0]) & (z < PLANE_BAND_MM[1])
    if int(ok.sum()) < PLANE_MIN_POINTS:
        return None
    z = z[ok]
    p = np.stack(
        [(us[ok] - lens["cx"]) / lens["fx"] * z, (vs[ok] - lens["cy"]) / lens["fy"] * z, z], axis=1
    )
    pick = np.random.default_rng(seed).integers(0, len(p), (PLANE_TRIES, 3))
    n = np.cross(p[pick[:, 1]] - p[pick[:, 0]], p[pick[:, 2]] - p[pick[:, 0]])
    size = np.linalg.norm(n, axis=1)
    n = np.where(n[:, 2:] < 0, -n, n) / np.maximum(size, 1e-12)[:, None]
    good = (size > 1e-9) & (n[:, 2] > PLANE_FACING)
    if not good.any():
        return None
    n, start = n[good], p[pick[good, 0]]
    d = np.einsum("ij,ij->i", n, start)
    near = np.abs(p.astype(np.float32) @ n.T.astype(np.float32) - d.astype(np.float32))
    normal = n[int(np.argmax((near < PLANE_FIT_MM).sum(axis=0)))]
    for _ in range(3):  # 가장 뒤에 몰린 자리의 점들로 방향을 다시 맞춘다
        offset = crowded(p @ normal, PLANE_FIT_MM, PLANE_SPAN_MM, "back")
        if offset is None:
            return None
        on = p[np.abs(p @ normal - offset) < PLANE_FIT_MM]
        if len(on) < PLANE_MIN_POINTS:
            return None
        normal = np.linalg.svd(on - on.mean(axis=0), full_matrices=False)[2][2]
        normal = normal if normal[2] > 0 else -normal
    offset = crowded(p @ normal, PLANE_FIT_MM, PLANE_SPAN_MM, "back")
    return None if offset is None else (normal, offset)


@dataclass(frozen=True)
class Face:
    """밀기를 시작할 때 본 탑의 옆면: 그 뒤의 장들을 견줄 기준이다 (`face_of`, `tinted`).

    normal, right, down은 카메라 좌표의 단위 벡터다 (면에서 멀어지는 쪽, 면 위의 오른쪽과 아래). height는 면 위 자리(`FACE_CELL_MM`
    격자, 가운데가 카메라 바로 앞)마다 그때의 높이 [mm, 면에서 뒤로 물러난 쪽이 +]이고, 못 본 칸과 가파른 칸은 NaN이다. 면에서
    `FACE_NEAR_MM` 안의 것만 적는다: 밀대(카메라가 비스듬히 보므로 밀대 바로 아래의 면도 보이고, 그 칸에는 면의 높이가 든다),
    빠진 블록의 구멍, 탑 옆으로 나와 있는 블록은 탑의 옆면이 아니다."""

    normal: NDArray[np.float64]
    right: NDArray[np.float64]
    down: NDArray[np.float64]
    height: NDArray[np.float32]
    tool: NDArray[np.bool_]
    """그때 면보다 `FACE_NEAR_MM` 넘게 앞에 있던 화소 (`TINT_COLUMNS` 안): 밀대와 손은 카메라에 붙어 있어 그 뒤의 장에서도 같은 화소다"""


def face_heights(
    depth_mm: NDArray[Any],
    lens: Mapping[str, float],
    normal: NDArray[np.float64],
    right: NDArray[np.float64],
    down: NDArray[np.float64],
    trust: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.int32], NDArray[np.int32]] | None:
    """깊이 장의 화소마다 (`TINT_COLUMNS` 안): 그 장의 면에서의 높이 [mm, 뒤가 +], 쓸 수 있는 화소인가(깊이가 있고 가파르지 않고
    격자 안이다), 면 위 자리의 칸 (오른쪽, 아래). 면의 방향은 받은 것을 쓰고 거리만 그 장에서 찾는다: 방향까지 장마다 찾으면 끌려간
    쪽에 끌려 몇 도씩 달라진다 (12-23 실물 장에서 4°). 면을 못 찾으면 None.

    trust(그림 전체 크기: `sure`)를 주면 그 화소의 깊이만 믿는다: 면의 거리를 찾는 데와 쓸 수 있는 화소에 그것만 든다. 높이는 깊이가
    있는 화소 모두에서 낸다 (밀대를 적어 두는 데 쓴다: `face_of`)."""
    a, b = TINT_COLUMNS
    z = np.asarray(depth_mm[:, a:b], np.float32)
    x = ((np.arange(a, b) - lens["cx"]) / lens["fx"]).astype(np.float32)[None, :]
    y = ((np.arange(z.shape[0]) - lens["cy"]) / lens["fy"]).astype(np.float32)[:, None]

    def along(v: NDArray[np.float64]) -> NDArray[np.float32]:
        return (x * np.float32(v[0]) + y * np.float32(v[1]) + np.float32(v[2])) * z

    ok = z > 0 if trust is None else (z > 0) & trust[:, a:b]
    deep = along(normal)
    offset = crowded(deep[::4, ::4][ok[::4, ::4]], PLANE_FIT_MM, PLANE_SPAN_MM, "back")
    if offset is None:
        return None
    h = deep - np.float32(offset)
    k = FACE_STEEP_PX
    steep = np.zeros(z.shape, bool)
    steep[:, k:-k] = (
        ok[:, 2 * k :] & ok[:, : -2 * k] & (np.abs(h[:, 2 * k :] - h[:, : -2 * k]) > FACE_STEEP_MM)
    )
    steep[k:-k] |= ok[2 * k :] & ok[: -2 * k] & (np.abs(h[2 * k :] - h[: -2 * k]) > FACE_STEEP_MM)
    half = FACE_CELLS // 2
    ia = np.rint(along(right) / FACE_CELL_MM).astype(np.int32) + half
    ib = np.rint(along(down) / FACE_CELL_MM).astype(np.int32) + half
    flat = ok & ~steep & (ia >= 0) & (ia < FACE_CELLS) & (ib >= 0) & (ib < FACE_CELLS)
    return h, flat, ia, ib


def grown(mask: NDArray[np.bool_], by: int) -> NDArray[np.bool_]:
    """참인 화소의 둘레 by 화소(네모)까지 참으로 넓힌 것."""
    wide = mask.copy()
    for k in range(1, by + 1):
        wide[:, k:] |= mask[:, :-k]
        wide[:, :-k] |= mask[:, k:]
    out = wide.copy()
    for k in range(1, by + 1):
        out[k:] |= wide[:-k]
        out[:-k] |= wide[k:]
    return out


def many_heights(
    h: NDArray[np.float32], on: NDArray[np.bool_], ia: NDArray[np.int32], ib: NDArray[np.int32]
) -> NDArray[np.bool_]:
    """화소마다: 그 화소가 든 면 위 칸(과 둘레 `MANY_GROW`칸)에 높이가 여럿인가. on인 화소들의 높이 h만 보고, on이 아닌 화소는
    거짓이다. 칸의 가운데 값에서 `FACE_STEEP_MM` 넘게 벗어난 화소가 `MANY_PIXELS`개와 칸의 `MANY_SHARE`를 넘으면 여럿이다 (화소
    하나가 튄 것은 여럿이 아니다).

    비스듬히 보이는 탑의 옆면과 구멍의 벽이 그렇다: 면에 수직이라 면 위로는 한 자리인데 깊이는 제각각이다. 그런 자리는 시작 때의
    높이와 견줄 수 없다 (`FACE_STEEP_MM`은 이웃 화소끼리 견주므로, 깊이가 드문드문 읽힌 곳에서는 걸리지 않는다)."""
    out = np.zeros(on.shape, bool)
    cell = ib[on].astype(np.int64) * FACE_CELLS + ia[on]
    if cell.size == 0:
        return out
    order = np.lexsort((h[on], cell))
    cells, heights = cell[order], h[on][order]
    first = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    last = np.r_[first[1:], cells.size]
    size = last - first
    off = np.abs(heights - np.repeat(heights[(first + last) // 2], size)) > FACE_STEEP_MM
    count = np.add.reduceat(off.astype(np.int64), first)
    many = np.zeros(FACE_CELLS * FACE_CELLS, bool)
    many[cells[first][(count >= MANY_PIXELS) & (count >= MANY_SHARE * size)]] = True
    out[on] = grown(many.reshape(FACE_CELLS, FACE_CELLS), MANY_GROW).ravel()[cell]
    return out


def face_of(
    eye: NDArray[np.uint8], depth_mm: NDArray[Any], lens: Mapping[str, float], seed: int = 0
) -> Face | None:
    """밀기의 첫 장(눈의 그림과 같은 격자의 깊이)에서 `Face`. 탑의 옆면을 못 찾으면 None.

    면과 그때의 높이는 깊이를 믿을 수 있는 화소(`sure`: 눈의 그림에 가로 무늬가 있는 곳)로만 낸다. 밀대는 깊이가 있는 화소
    모두에서 적는다: 밀대의 흰 면은 무늬가 없어 깊이가 틀리지만 그래도 면보다 한참 앞이고, 밀다가 그 화소에 무늬가 생겨도(그림자,
    블록의 모서리) 면으로 치면 안 된다."""
    trust = sure(eye)
    found = face_plane(np.where(trust, depth_mm, 0), lens, seed)
    if found is None:
        return None
    normal = found[0]
    right = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    right /= np.linalg.norm(right)
    down = np.asarray(np.cross(normal, right), np.float64)
    got = face_heights(depth_mm, lens, normal, right, down, trust)
    if got is None:
        return None
    h, flat, ia, ib = got
    a, b = TINT_COLUMNS
    tool = grown((np.asarray(depth_mm[:, a:b]) > 0) & (h < -FACE_NEAR_MM), TOOL_GROW_PX)
    flat &= ~tool
    flat &= ~many_heights(h, flat, ia, ib) & (h < FACE_NEAR_MM)
    height = np.full((FACE_CELLS, FACE_CELLS), np.nan, np.float32)
    height[ib[flat], ia[flat]] = h[flat]
    return Face(normal, right, down, height, tool)


def moved_since(
    eye: NDArray[np.uint8], depth_mm: NDArray[Any], lens: Mapping[str, float], start: Face
) -> tuple[NDArray[np.float32], NDArray[np.bool_]] | None:
    """밀기의 첫 장(start)과 견줘, 화소마다 (`TINT_COLUMNS` 안) 탑의 옆면이 뒤로 물러난 양 [mm, 앞으로 나왔으면 -]과 그 값을 쓸 수
    있는 화소. eye는 그 장의 눈의 그림이고 depth_mm은 같은 격자의 깊이 [mm, 못 읽은 화소는 0]이다. 그 장에서 면을 못 찾으면 None.

    깊이는 믿을 수 있는 화소(`sure`: 눈의 그림에 가로 무늬가 있는 곳)의 것만 쓴다. 긴 옆면만 보이는 층은 무늬가 없어 실물에서
    아무것도 안 움직여도 장마다 몇 mm씩 다르게 읽힌다: 그 층은 쓸 수 없는 화소다.

    견주는 것은 면 위의 같은 자리다: 카메라는 밀대와 함께 면의 법선 쪽으로 다가가므로, 화소마다 면 위 자리와 높이를 내면 두 장을
    맞댈 수 있다 (`face_heights`). 0점은 그 장에서 달라진 높이가 몰린 자리들 가운데 가장 앞의 것이다 (밀면 카메라에서 멀어지므로
    안 움직인 쪽이 앞에 있다): 블록이 처음부터 들쭉날쭉한 것은 0이고, 면이 통째로 넓게 끌려가도 0점은 안 움직인 쪽이다. 0점은
    시작 때 면이던 자리 모두에서 찾는다: 그 장의 면(가장 뒤에 몰린 쪽)에 견줘 앞에 있는 것을 빼고 찾으면, 위층이 8 mm 넘게 통째로
    업혀 간 걸음에서 안 움직인 쪽이 빠져 0점이 끌려간 쪽에 잡힌다 (12-25 트윈 그림에서 본 흠. 실물 12-23의 117장에서는 두 셈의
    0점이 한 장(0.25 mm)만 달랐다).

    쓸 수 있는 화소는 시작 때 탑의 옆면이던 자리뿐이다. 시작 때 못 본 자리(밀대가 가렸거나 깊이가 없던 곳), 처음부터 면보다 깊던
    곳(빠진 블록의 구멍, 탑 옆으로 나와 있는 블록), 밀대(시작 때 면보다 `FACE_NEAR_MM` 넘게 앞에 있던 화소: 밀대는 카메라에 붙어
    있다), 깊이가 없는 곳, 가파른 곳, 면 위 한 칸에 높이가 여럿인 곳(`many_heights`: 시작 장에서든 그 장에서든. 탑 면의 끝 너머로
    비스듬히 보이는 옆면), `FACE_NEAR_MM` 넘게 앞으로 나온 곳, `TINT_FAR_MM`보다 멀리 물러난 곳은 뺀다: 12-23 실물
    장에서 탑 옆으로 나와 있던 블록은 시작 장에 깊이가 없다가 뒤의 장에 생겨, 견줄 것 없이 그 장의 면에 견주면 밀기와 상관없이
    25 ~ 35 mm 물러난 것으로 나왔다."""
    got = face_heights(depth_mm, lens, start.normal, start.right, start.down, sure(eye))
    if got is None:
        return None
    now, flat, ia, ib = got
    flat &= ~start.tool
    flat &= ~many_heights(now, flat & (now > -FACE_NEAR_MM), ia, ib)
    was = np.full(now.shape, np.nan, np.float32)
    was[flat] = start.height[ib[flat], ia[flat]]
    known = np.isfinite(was)
    moved = np.where(known, now - was, np.float32(0.0))
    span = (-MOVED_SPAN_MM, MOVED_SPAN_MM)
    zero = crowded(moved[::2, ::2][known[::2, ::2]], MOVED_FIT_MM, span, "front")
    moved -= np.float32(zero or 0.0)
    return moved, known & (moved > -FACE_NEAR_MM) & (moved < TINT_FAR_MM)


def tinted(
    eye: NDArray[np.uint8],
    depth_mm: NDArray[Any],
    lens: Mapping[str, float],
    start: Face | None = None,
    seed: int = 0,
) -> NDArray[np.uint8]:
    """눈의 그림(1280 x 720 RGB)에, 밀기를 시작한 뒤로 달라진 깊이를 색으로 입힌 그림 (`TINT_SIZE`). depth_mm은 같은 화소 격자의
    깊이 [mm, 못 읽은 화소는 0]이고, start는 그 밀기의 첫 장에서 낸 `face_of`다 (없으면 이 장이 첫 장이다).

    시작 때보다 뒤로 물러난 곳은 빨갛게, 앞으로 나온 곳은 파랗게 칠하고, 색의 짙기가 그 양이다 (`TINT_FULL_MM`에서 다 찬다). 밝기는
    눈의 그림 그대로다. 물러난 양과 칠하는 화소는 `moved_since`가 낸다: 시작 때 탑의 옆면이던 자리 가운데 깊이를 믿을 수 있는
    곳(눈의 그림에 가로 무늬가 있는 곳: 끝면이 보이는 층)만 칠한다. 한 장 안에서 면에
    견준 높이만으로는 끌림을 읽기 어렵다: 12-23 실물의 끌려간 위층(7 mm)이 0.4 ~ 4.5 mm로 보였고, 시작과 견주면 4 ~ 6.5 mm로
    보였다 (`log.md`)."""
    a, b = TINT_COLUMNS
    h = depth_mm.shape[0]
    if eye.shape[:2] != depth_mm.shape or depth_mm.shape[1] < b:
        raise ValueError(f"그림 {eye.shape}과 깊이 {depth_mm.shape}의 크기가 맞지 않는다")
    grey = np.asarray(eye[:, a:b, :3], np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    light = (TINT_LIFT + (1 - TINT_LIFT / 255) * grey)[..., None]
    paint = np.ones((h, b - a, 3), np.float32)
    face = face_of(eye, depth_mm, lens, seed) if start is None else start
    got = None if face is None else moved_since(eye, depth_mm, lens, face)
    if got is not None:
        moved, show = got
        deep = np.where(show, np.minimum(np.abs(moved) / TINT_FULL_MM, 1), 0).astype(np.float32)
        back = moved > 0
        for c in range(3):
            paint[..., c] = 1 - deep * np.where(
                back, np.float32(1 - RED[c]), np.float32(1 - BLUE[c])
            )
    out = np.clip(light * paint, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(out).resize(TINT_SIZE, Image.Resampling.BOX), np.uint8)


def chunk_of(action: F, t: int, n: int, alone: bool = False) -> tuple[F, NDArray[np.bool_]]:
    """걸음 t부터 n걸음의 움직임과, 모르는 칸 표시. 그만둔 뒤는 계속 그만 (0, 1)이고, 그만 없이 끊긴 뒤는 모르는 칸이다.

    alone이면 줄마다 따로 붙인 답이다 (배우는 쪽이 간 걸음에 교사가 붙인 답): 다음 줄들은 교사가 갔을 길이 아니므로 첫 걸음만 알고,
    그만이면 그 뒤도 그만이다."""
    out = np.zeros((n, action.shape[1]), dtype=np.float32)
    if alone:
        out[0] = action[t]
        if action[t, 1] == 1:
            out[1:] = (0, 1)
            return out, np.zeros(n, dtype=bool)
        return out, np.arange(n) > 0
    part = action[t : t + n]
    out[: len(part)] = part
    pad = np.zeros(n, dtype=bool)
    if len(part) < n:
        if action[-1, 1] == 1:
            out[len(part) :] = (0, 1)
        else:
            pad[len(part) :] = True
    return out, pad


def with_view(
    episodes: Sequence[Episode], view: str, hold: Collection[str] = ()
) -> tuple[list[Episode], list[str]]:
    """보는 그림(view)이 있는 밀기들과, 없어서 뺀 밀기의 이름. 빼 두고 재는 밀기(hold)에 그림이 없으면 멈춘다.

    그림이 없는 밀기 하나 때문에 학습 전체가 멈추면 실물 판의 기록이 학습에 안 들어간다 (12-28 아침에 그랬다)."""
    lacking = [e.folder.name for e in episodes if view not in e.meta["views"]]
    if blind := [n for n in lacking if n in hold]:
        raise SystemExit(f"빼 둔 밀기에 {view} 그림이 없다: {blind}")
    return [e for e in episodes if view in e.meta["views"]], lacking


def write_index(folder: Path) -> dict[str, Any]:
    """dataset.json을 쓴다. 여기 적는 평균·표준편차는 모든 밀기의 것이고, 배울 때는 배울 밀기만으로 다시 낸다."""
    episodes = read_dataset(folder)
    index = {
        "state": STATE,
        "action": ACTION,
        "image_size": SIZE,
        "episodes": {e.folder.name: len(e) for e in episodes},
        "steps": sum(len(e) for e in episodes),
        "stats": Stats.of(episodes).to_json(),
    }
    (folder / "dataset.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return index


def real_frames(game: Path) -> dict[str, list[dict[str, str]]]:
    """꼬리표 → 그때 받은 원본 장들 (찍은 차례)."""
    (table,) = (game / "camera/wrist").glob("*.csv")
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    with table.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["tag"]].append(row)
    return out


Cams = dict[Path, tuple[dict[str, float], float]]


def seen_of(
    game: Path, row: Mapping[str, str], cams: Cams
) -> tuple[NDArray[np.uint8], NDArray[np.float32], dict[str, float]] | None:
    """판 폴더의 장 한 줄(frames.csv)에서 왼쪽 눈의 그림, 같은 격자의 깊이 [mm, 못 읽은 화소는 0], 렌즈. 그 줄에 깊이나 왼쪽 눈의
    그림이 없으면 None.

    D405의 깊이는 왼쪽 눈의 격자다: 밝기는 같은 격자의 왼쪽 눈 그림(infrared 칸. D405는 이 눈도 컬러다)에서 가져온다. color 칸의
    그림은 렌즈 값이 조금 달라 깊이와 몇 화소 어긋난다. cams는 판마다 한 번 읽은 렌즈와 깊이 단위를 넣어 두는 곳이다."""
    wrist = game / "camera/wrist"
    if not row.get("depth") or not row.get("infrared"):
        return None
    depth, eye = wrist / row["depth"], wrist / row["infrared"]
    if not depth.exists() or not eye.exists() or not (wrist / "meta.json").exists():
        return None
    if wrist not in cams:
        meta = json.loads((wrist / "meta.json").read_text(encoding="utf-8"))
        lens = {k: float(meta["intrinsics"]["depth"][k]) for k in ("fx", "fy", "cx", "cy")}
        cams[wrist] = (lens, float(meta["depth_scale"]) * 1e3)
    lens, scale = cams[wrist]
    with Image.open(depth) as im:
        raw = np.asarray(im)
    mm = raw.astype(np.float32) * scale
    mm[raw >= 65535] = 0
    with Image.open(eye) as im:
        return np.asarray(im.convert("RGB")), mm, lens


def views_of(
    game: Path, rows: Sequence[Mapping[str, str]], cams: Cams, tint: bool = True
) -> dict[str, list[NDArray[np.uint8]]]:
    """걸음마다의 장(frames.csv의 줄)에서 보는 자리마다의 그림: wrist는 컬러 그림, tint는 첫 걸음의 장과 견줘 달라진 깊이를 입힌
    그림 (`tinted`. 첫 걸음에서 탑의 옆면을 못 찾으면 `START_STEPS`까지의 걸음에서 찾은 첫 옆면과 견준다). 깊이 그림은 걸음
    모두에서 만들 수 있을 때만 넣는다 (tint가 거짓이면 만들지 않는다)."""
    out: dict[str, list[NDArray[np.uint8]]] = {"wrist": []}
    tints: list[NDArray[np.uint8]] = []
    start: Face | None = None
    for row in rows[:START_STEPS] if tint else ():
        got = seen_of(game, row, cams)
        start = None if got is None else face_of(*got)
        if start is not None:
            break
    for row in rows:
        with Image.open(game / "camera/wrist" / row["color"]) as im:
            out["wrist"].append(np.asarray(im.convert("RGB")))
        got = None if start is None else seen_of(game, row, cams)
        if got is not None:
            tints.append(tinted(*got, start))
    if len(tints) == len(rows):
        out[TINT] = tints
    return out


def real_episodes(out: Path) -> None:
    """2026-12-23 실물 밀기 여섯.

    그림은 `tool/NN-LL±I-KK.png`가 아니라 `camera/wrist/`의 원본을 쓴다. tool의 것은 밀대 둘레만 자르고
    걸음 번호와 읽은 눈금을 그려 넣은 확인용이라, 배우면 답이 샌다. 둘은 장 꼬리표(`tool/NN-LL±I/KK`)로 이어진다.
    걸음마다 여러 장이면 마지막 장(움직임을 정하기 바로 앞)을 쓴다.
    """
    pushes = json.loads(DRIVE.read_text(encoding="utf-8"))["pushes"]
    nth: dict[str, int] = defaultdict(int)
    cams: Cams = {}
    frames = {g: real_frames(GAMES / g) for g in {p["game"] for p in pushes}}
    for p in pushes:
        game, steps = p["game"], p["steps"]
        nth[game] += 1
        name = f"{nth[game]:02d}-{p['layer']:02d}{p['index']:+d}"
        drawn = list((GAMES / game / "tool").glob(f"{name}-[0-9][0-9].png"))
        shots = [frames[game][f"tool/{name}/{s['k']:02d}"] for s in steps]
        taken = np.array([float(s[-1]["captured"]) for s in shots])
        late = taken - taken[0] - np.array([s["shot"] - steps[0]["shot"] for s in steps])
        if len(drawn) != len(steps) or np.abs(late).max() > 0.5:
            raise ValueError(f"{p['name']}: 장 {len(drawn)}, 걸음 {len(steps)}, 시각 차 {late}")
        sent = [s["sent_mm"] for s in steps]
        ahead = [b - a for a, b in pairwise(sent)]
        write_episode(
            out / p["name"],
            views_of(GAMES / game, [s[-1] for s in shots], cams),
            [[*(s[c] for c in STATE[:7]), p["layer"], p["index"]] for s in steps],
            [*((mm, 0) for mm in ahead), (0, 1)],
            task_of(p["layer"], p["index"]),
            {
                "source": "real",
                "end": p["verdict"],
                "game": game,
                "tag": f"tool/{name}",
                "frames": [s[-1]["color"] for s in shots],
                "sent_mm": sent,
                "exposure_us": float(shots[0][-1]["exposure_us"]),
                "sure": sure_of(steps, p["layer"]),
            },
        )
        print(
            f"{p['name']}: {len(steps)}걸음, 끝 {p['verdict']}, 시각 차 최대 {np.abs(late).max():.2f} s"
        )


TAG = re.compile(r"^tool/(\d+)-(\d+)([+-]\d+)/(\d+)$")
"""판 프로그램이 밀기 걸음의 장에 붙이는 꼬리표: tool/<시도 번호>-<층><칸>/<걸음 번호>"""
CHOSEN = ("out", "dragged")
"""정책(규칙이나 값 망)이 스스로 고른 끝: 끝까지 밀림(물기로 간다)과 그만두기. 톡(tapped)은 정해진 차례에 그친 것이고, 위험과 눈의
판정(탑이 통째로 밀림, 안 닿음, 안 보임 등)은 고른 것이 아니다: 그런 밀기의 마지막 걸음에는 움직임이 없다"""
PUSH_MM = {0: 1.0, 1: 4.0}
"""값 망의 손짓 → 더 갈 양 (`extract.PUSH1`, `PUSH4`). 물기(2)와 그만두기(3)는 밀기를 끝낸다"""
NAMED = re.compile(r"^\d{4}-(\d\d)-(\d\d)_(\d\d)-(\d\d)-\d\d_")
CLOCK_S = 2.0
"""걸음 기록의 시각과 장의 찍은 시각의 차가 판 안에서 이만큼 안에 모인다 (12-23의 두 판은 0.11초, 0.42초 안이었다). 시도 사이는
이보다 훨씬 길다"""
APART_S = 10.0
"""모인 차에서 걸음 하나가 이만큼까지 벗어나도 같은 시도의 장으로 친다: 장을 늦게 받는 걸음이 있다 (12-27 밤 판의 10층 밀기는 39걸음
가운데 하나가 2.13초였다). 같은 블록의 다른 시도와는 1분이 넘게 떨어져 있다 (그 판에서 749초)"""
START_STEPS = 2
"""달라진 깊이를 견줄 기준을 찾는 걸음 수: 첫 걸음의 장에서 탑의 옆면을 못 찾으면 둘째 걸음의 장에서 찾는다. 그 뒤는 블록이 이미
많이 밀려 기준이 못 된다"""

Shots = dict[tuple[int, int, int], dict[int, list[dict[str, str]]]]


def clock_gap(rows: Sequence[Mapping[str, Any]], seen: Shots) -> float | None:
    """걸음 기록의 시각(t: 판 프로그램의 시계)과 장의 찍은 시각(captured) 사이의 차. 한 판에서는 늘 같다.

    시도 번호를 모르는 채로 낸다: 걸음마다 같은 블록·같은 걸음 번호의 장 모두와 차를 내면, 제 짝과의 차는 걸음 수만큼 한 값에
    모이고 다른 시도의 장과의 차는 흩어진다. 가장 많이 모인 `CLOCK_S` 창의 가운데 값이다. 걸음 기록에 시각이 없거나 같은 수가
    두 군데에 모이면 None이다 (그때는 번호의 차례로만 잇는다)."""
    gaps = sorted(
        float(by_k[int(row["k"])][-1]["captured"]) - float(row["t"])
        for row in rows
        if row.get("t") is not None
        for (_, layer, index), by_k in seen.items()
        if (layer, index) == (int(row["layer"]), int(row["index"])) and int(row["k"]) in by_k
    )
    if not gaps:
        return None
    ends = [bisect_right(gaps, g + CLOCK_S) for g in gaps]
    most = max(end - i for i, end in enumerate(ends))
    firsts = [i for i, end in enumerate(ends) if end - i == most]
    if gaps[firsts[-1]] - gaps[firsts[0]] > CLOCK_S:
        return None  # 같은 수가 두 군데에 모였다: 시각으로는 가르지 못한다
    return float(np.median(gaps[firsts[0] : ends[firsts[0]]]))


def fits(
    by_k: Mapping[int, Sequence[Mapping[str, str]]],
    kept: Sequence[Mapping[str, Any]],
    gap: float | None,
) -> bool:
    """한 시도의 장들(걸음 번호 → 장들)이 쓸 걸음 모두에 있고, 찍은 시각이 걸음 기록의 시각과 맞는가 (`clock_gap`)."""
    if not all(int(s["k"]) in by_k for s in kept):
        return False
    if gap is None or any(s.get("t") is None for s in kept):
        return True
    return all(
        abs(float(by_k[int(s["k"])][-1]["captured"]) - float(s["t"]) - gap) <= APART_S for s in kept
    )


def game_pushes(game: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """실물 판 하나의 밀기들과, 걸음마다의 장을 잇지 못한 밀기의 까닭.

    걸음 기록(`tool/steps.jsonl`)을 걸음 번호가 1로 돌아가는 데서 밀기로 가르고, 걸음마다 그때 받은 원본 장
    (`camera/wrist/*.csv`의 줄들, 찍은 차례)을 붙인다. 둘은 장 꼬리표 `tool/NN-LL±I/KK`로 이어진다. NN은 판 프로그램이 센 시도
    번호라 걸음 기록에는 없다 (걸음 없이 끝난 시도도 번호를 쓴다): 걸음 기록의 차례대로, 같은 블록이고 번호가 앞 밀기보다 크고
    쓸 걸음의 장이 모두 있고 그 장들의 찍은 시각이 걸음 기록의 시각과 맞는(`clock_gap`에서 `APART_S` 안) 가장 앞 번호를 잇는다.

    쓸 걸음(kept)은 움직임이 있는 걸음이다: 정책이 스스로 끝낸 밀기(`CHOSEN`)는 모두(마지막은 그만), 그 밖의 끝(톡, 위험, 눈의
    판정, 무너짐)은 마지막 걸음을 뺀 것이다 (그 걸음 뒤에 정책이 고른 것이 없다. 트윈에서 쓰는 것과 같다)."""
    rows = [
        json.loads(s)
        for s in (game / "tool/steps.jsonl").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    seen: Shots = defaultdict(dict)
    for table in sorted((game / "camera/wrist").glob("*.csv")):
        with table.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if m := TAG.match(row["tag"]):
                    n, layer, index, k = (int(v) for v in m.groups())
                    seen[n, layer, index].setdefault(k, []).append(row)
    gap = clock_gap(rows, seen)
    first = [i for i, row in enumerate(rows) if row["k"] == 1] + [len(rows)]
    pushes: list[dict[str, Any]] = []
    lost: list[str] = []
    last = 0
    for a, b in pairwise(first):
        part = rows[a:b]
        layer, index = int(part[0]["layer"]), int(part[0]["index"])
        verdict = part[-1]["verdict"]
        kept = part if verdict in CHOSEN else part[:-1]

        n = next(
            (
                n
                for n, la, ix in sorted(seen)
                if kept
                and n > last
                and (la, ix) == (layer, index)
                and fits(seen[n, la, ix], kept, gap)
            ),
            None,
        )
        if n is None:
            why = (
                "걸음마다의 장을 못 찾았다" if kept else "걸음이 하나뿐이고 스스로 끝낸 것이 아니다"
            )
            lost.append(f"{game.name} {layer}층 {index:+d} ({len(part)}걸음, {verdict}): {why}")
            continue
        last = n
        pushes.append(
            {
                "game": game.name,
                "n": n,
                "layer": layer,
                "index": index,
                "verdict": verdict,
                "steps": part,
                "kept": len(kept),
                "shots": [seen[n, layer, index][int(s["k"])] for s in kept],
            }
        )
    return pushes, lost


def push_name(game: str, n: int, layer: int, index: int) -> str:
    """밀기의 이름: 판의 날짜와 시각, 시도 번호, 블록. 예: 1225-1030-07-09+0 (판 폴더 이름이 날짜 꼴이 아니면 그 이름을 그대로 쓴다)."""
    m = NAMED.match(game)
    when = f"{m[1]}{m[2]}-{m[3]}{m[4]}" if m else game
    return f"{when}-{n:02d}-{layer:02d}{index:+d}"


def game_episodes(
    out: Path, games: Sequence[Path], skip: Collection[str] = (), tint: bool = True
) -> dict[str, Any]:
    """실물 판들의 밀기를 판 폴더에서 바로 데이터셋으로 쓴다 (쓴 밀기 수, 걸음 수, 그 가운데 스스로 끝낸 밀기 수, 뺀 밀기와 까닭).

    - 밀기는 어떻게 끝났든 모은다 (톡, 위험이나 눈의 판정으로 끝난 것, 무너진 것도): 판 폴더는 PC에서 지우므로 여기서 한 번에
      모으고, 무엇을 가르칠지는 답을 붙이는 쪽이 정한다. 쓸 걸음(`game_pushes`)이 둘보다 적은 것, 걸음마다의 장을 못 이은 것은 뺀다.
    - 그림은 `camera/wrist/`의 원본 장이다 (걸음마다 여러 장이면 움직임을 정하기 바로 앞의 마지막 장. `real_episodes`와 같다).
      장의 찍은 시각이 걸음 차례와 어긋나면 꼬리표가 잘못 이어진 것이라 뺀다. 같은 장의 깊이가 있으면 깊이를 색으로 입힌 그림
      (tint)도 같이 쓴다 (`views_of`): 판 폴더를 지운 뒤에는 만들 수 없다. tint가 거짓이면 만들지 않는다 (걸음마다 0.3초쯤 든다).
    - 움직임은 실물에서 한 대로다: 다음 걸음에 보낸 깊이의 차. 스스로 끝낸 밀기는 마지막이 그만이고, 그 밖의 끝은 그만 없이
      끝난다. 교사의 답은 `teach`가 붙인다.
    - skip에 든 판(폴더 이름)은 건너뛴다: 이미 데이터셋에 든 판이다.
    """
    done = steps = chosen = 0
    left: list[str] = []
    cams: Cams = {}
    for game in games:
        if game.name in skip:
            continue
        if not (game / "tool/steps.jsonl").exists() or not (game / "camera/wrist").is_dir():
            left.append(f"{game.name}: 걸음 기록이나 손목 카메라 장이 없다")
            continue
        pushes, lost = game_pushes(game)
        left += lost
        for p in pushes:
            shots = p["shots"]
            part = p["steps"][: p["kept"]]
            said = f"{game.name} {p['layer']}층 {p['index']:+d} ({p['verdict']})"
            if len(part) < 2:
                left.append(f"{said}: 쓸 걸음이 하나뿐이다")
                continue
            taken = [float(s[-1]["captured"]) for s in shots]
            if any(b <= a for a, b in pairwise(taken)):
                left.append(f"{said}: 장의 찍은 시각이 걸음 차례와 다르다")
                continue
            ahead = [
                (float(b["sent_mm"]) - float(a["sent_mm"]), 0) for a, b in pairwise(p["steps"])
            ]
            write_episode(
                out / push_name(game.name, p["n"], p["layer"], p["index"]),
                views_of(game, [s[-1] for s in shots], cams, tint),
                [[*(s.get(c) for c in STATE[:7]), p["layer"], p["index"]] for s in part],
                [*ahead, (0, 1)] if p["verdict"] in CHOSEN else ahead,
                task_of(p["layer"], p["index"]),
                {
                    "source": "real",
                    "end": p["verdict"],
                    "game": game.name,
                    "tag": f"tool/{p['n']:02d}-{p['layer']:02d}{p['index']:+d}",
                    "frames": [s[-1]["color"] for s in shots],
                    "sent_mm": [float(s["sent_mm"]) for s in part],
                    "exposure_us": float(shots[0][-1]["exposure_us"]),
                    # 걸음 줄의 pick: 그 걸음에서 값 망이 고른 손짓 (규칙이 민 판에는 없다)
                    "who": "q"
                    if any(s.get("pick") is not None and s["pick"] >= 0 for s in part)
                    else "rule",
                    "sure": sure_of(part, p["layer"]),
                },
            )
            done += 1
            steps += len(part)
            chosen += p["verdict"] in CHOSEN
    return {"pushes": done, "steps": steps, "chosen": chosen, "left": left}


def games_in(folders: Sequence[Path]) -> set[str]:
    """데이터셋들에 이미 든 실물 판의 이름 (없는 폴더는 빈 데이터셋으로 친다)."""
    return {
        str(e.meta["game"])
        for folder in folders
        if folder.exists()
        for e in read_dataset(folder)
        if e.meta.get("game")
    }


def rows_of(e: Episode) -> list[dict[str, Any]]:
    """데이터셋의 실물 밀기 하나를 걸음 기록의 줄 꼴로 되돌린다 (`real_judge.told`가 읽는 칸만): 답을 붙이는 데 판 폴더가 없어도 된다.

    걸음 줄의 블록마다의 읽기(faces)는 데이터셋에 없다. 거기서 낸 믿을 읽기(meta의 sure: 끝면이 보이는 층만)가 적혀 있으면 그
    위층 값을 `seen_above_mm`으로 싣는다: 그 눈으로 배운 교사가 판 폴더의 걸음 줄에서와 같은 값을 받는다 (`real_judge.push_read`)."""
    rows = []
    seen = (e.meta.get("sure") or {}).get("above_mm")
    for t, sent in enumerate(e.meta["sent_mm"]):
        row: dict[str, Any] = {
            "k": t + 1,
            "layer": int(e.state[t, STATE.index("layer")]),
            "index": int(e.state[t, STATE.index("index")]),
            "sent_mm": float(sent),
        }
        for c, col in enumerate(STATE[:7]):
            row[col] = None if np.isnan(e.state[t, c]) else float(e.state[t, c])
        if seen is not None:
            row["seen_above_mm"] = seen[t]
        rows.append(row)
    return rows


def teach(out: Path, sources: Sequence[Path], teacher: Any, labels: str) -> dict[str, int]:
    """실물 밀기들의 그림에 교사(값 망, `senses.QPolicy`)의 답을 붙여 새 데이터셋으로 쓴다 (밀기 수, 걸음 수, 답이 바뀐 걸음 수).

    sources의 데이터셋들에서 실물 밀기(한 대로 적힌 것: `real_episodes`와 `game_episodes`가 쓴 것)를 읽어, 그림과 상태는 그대로
    두고 움직임만 걸음마다 그 값 망이 그 자리에서 골랐을 손짓으로 바꾼다 (meta의 labels에 그 값 망의 이름). 끝까지 밀려 끝난
    밀기의 마지막 걸음은 그만으로 둔다: 그 걸음은 규칙이 끝낸다 (값 망은 그 걸음에서 고르지 않는다, `real_judge.SAFETY`).
    어떻게 끝난 밀기든 답을 붙인다: 답은 실물에서 한 것이 아니라 그 그림과 읽기에서 교사가 할 것이라, 톡이나 위험으로 끊긴
    밀기의 걸음도 가르칠 수 있다. 바뀐 걸음은 한 대로와 답이 다른 걸음이다: 그만과 밀기가 바뀌었거나, 좁은 걸음과 넓은 걸음이
    바뀌었다."""
    import real_judge as rj  # 값 망 쪽: 답을 붙일 때만 읽는다

    done = steps = changed = 0
    for folder in sources:
        for e in read_dataset(folder):
            if e.meta.get("source") != "real":
                continue
            if e.meta.get("labels"):
                raise ValueError(
                    f"{e.folder}: 이미 답이 붙은 밀기다. 한 대로 적힌 데이터셋에서 읽는다"
                )
            if rj.ends_of(teacher) and "above_mm" not in (e.meta.get("sure") or {}):
                raise ValueError(
                    f"{e.folder}: 믿을 읽기(끝면이 보이는 층만으로 낸 위층 값)가 없는 데이터셋이다. 이 교사는 위층을 그 눈으로"
                    " 읽는다: 판 폴더에서 데이터셋을 다시 만든다"
                )
            told = [k if k in PUSH_MM else None for k in rj.told(teacher, rows_of(e))]
            if e.meta["end"] == "out":
                told[-1] = None
            did = [None if stop else int(mm >= rj.STEP_SPLIT_MM) for mm, stop in e.action]
            changed += sum(x != y for x, y in zip(did, told, strict=True))
            write_episode(
                out / e.folder.name,
                {view: [e.image(t, view) for t in range(len(e))] for view in e.meta["views"]},
                e.state,
                [(0, 1) if k is None else (PUSH_MM[k], 0) for k in told],
                e.task,
                {
                    **{k: v for k, v in e.meta.items() if k not in ("task", "steps", "views")},
                    "labels": labels,
                },
            )
            done += 1
            steps += len(e)
    return {"pushes": done, "steps": steps, "changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser(description="실물 밀기를 데이터셋으로 쓴다")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--again", action="store_true", help="있는 데이터셋 폴더를 지우고 다시 쓴다")
    ap.add_argument(
        "--games", type=Path, nargs="*", default=[], help="판 폴더들 (판 폴더에서 바로 쓴다)"
    )
    ap.add_argument(
        "--book", type=Path, help="실물 판의 장부 (real-runs.json): 거기 적힌 판들을 쓴다"
    )
    ap.add_argument(
        "--skip-in",
        type=Path,
        nargs="*",
        default=[],
        help="이 데이터셋들에 이미 든 판은 건너뛴다 (--out에 이미 든 판은 늘 건너뛴다)",
    )
    ap.add_argument(
        "--teach", type=Path, nargs="*", default=[], help="이 데이터셋들의 실물 밀기에 답을 붙인다"
    )
    ap.add_argument(
        "--relabel",
        default="",
        help="--teach의 답을 낼 값 망 (q.npz): 그것이 골랐을 손짓으로 적는다",
    )
    a = ap.parse_args()
    if bool(a.teach) != bool(a.relabel) or (a.teach and (a.games or a.book)):
        raise SystemExit(
            "--teach와 --relabel은 같이 주고, 판 폴더(--games, --book)와는 같이 주지 않는다"
        )
    if a.again and a.out.exists():
        # 데이터셋 폴더만 지운다: 밀기 폴더(그림 폴더나 meta.json이 든 폴더)와 dataset.json 말고 다른 것이 있으면 지우지 않는다
        other = [
            p.name
            for p in a.out.iterdir()
            if p.name != "dataset.json"
            and not (p.is_dir() and ((p / "meta.json").exists() or (p / "wrist").is_dir()))
        ]
        if other:
            raise SystemExit(f"{a.out}: 데이터셋 폴더가 아니다 ({other[0]}이 있다). 지우지 않는다")
        shutil.rmtree(a.out)
    if a.teach:
        import senses as sn

        name = Path(a.relabel).parent.name
        done = teach(a.out, a.teach, sn.QPolicy(a.relabel), name)
        if done["pushes"]:
            write_index(a.out)
        print(
            f"실물 밀기 {done['pushes']}개, 걸음 {done['steps']}개에 교사({name})의 답을 붙임:"
            f" 한 대로와 다른 걸음 {done['changed']} → {a.out}"
        )
        return
    games = list(a.games)
    if a.book:
        games += [Path(r["game"]) for r in json.loads(a.book.read_text(encoding="utf-8"))]
    if not games:
        real_episodes(a.out)
        index = write_index(a.out)
        print(f"모두 {index['steps']}걸음 → {a.out}")
        return
    skip = games_in([*a.skip_in, a.out])
    done = game_episodes(a.out, games, skip)
    for line in done["left"]:
        print(f"  뺌: {line}")
    if done["pushes"]:
        index = write_index(a.out)
        said = f"데이터셋에는 모두 밀기 {len(index['episodes'])}, 걸음 {index['steps']}"
    else:
        said = "더한 것이 없다"
    print(
        f"새 실물 판 {len({g.name for g in games} - skip)}개에서 밀기 {done['pushes']}(스스로 끝낸 것 {done['chosen']}),"
        f" 걸음 {done['steps']}, 뺀 것 {len(done['left'])} ({said}) → {a.out}"
    )


if __name__ == "__main__":
    main()
