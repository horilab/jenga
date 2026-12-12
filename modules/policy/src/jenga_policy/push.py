"""2층 밀기 걸음 (0007의 1, 2026-12-12): 보며 밀기에서 걸음마다 더 밀지(얼마나)·그만둘지 정한다.

- `observation`: 받은 것(`PushStepRequest`)을 정책 입력(숫자 OBS_NAMES)으로 바꾼다. 시뮬레이션 학습(`jenga_learn.push_rl`)도
  같은 물음을 만들어 이 셈을 쓰므로 학습과 실물의 입력이 같다. 읽기는 실물처럼 시도의 처음 장 대비 쌓인 움직임이다
  (`jenga_perception.change`가 처음 장에 대어 잰다). 못 읽은 장은 앞서 읽은 값을 이어 쓰고 seen을 0으로 둔다.
- 정책 0판 `PushRule` (`params/policies/push-0.toml`): 지금 손 규칙(`jenga_skills.tap.watch_stop`)을 끝까지 밀기로 넓힌
  것이다. 과녁이 command_mm 넘게 가기 전에는 probe_mm씩 더듬는다. 과녁·기준을 못 봤거나(unseen), 위층이 같이 밀렸거나
  (resisted), 이웃이 끌렸거나(dragged), 기준이 움직였는데 과녁은 아직이면(unsure) 그만둘 수 있을 때 그만둔다. 과녁이
  loose_mm 넘게 갔으면 push_mm씩 밀어 낸다. 정책은 jenga_skills를 부르지 못해(경계) 같은 문턱을 명세 값으로 든다.
- 배운 정책 `PushNet` (학습한 판의 명세): 학습이 내보낸 numpy 파일(`horilab_learn.rl.export_policy`, `models/push/`)을 읽어
  torch 없이 같은 셈을 한다. 파일의 관측 이름과 걸음 깊이가 이 모듈과 다르면 읽지 않는다.
"""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from horilab_policy import PolicySpec, value
from jenga_msgs import PushReading, PushStepAnswer, PushStepRequest

OBS_NAMES = (
    "target_mm", "upper_mm", "neighbor_mm", "reference_mm", "target_seen", "seen",
    "target_1", "upper_1", "neighbor_1", "target_2", "upper_2", "neighbor_2",
    "last_step_mm", "pushed_mm", "steps", "layer", "middle", "must_extract",
)  # fmt: skip
"""정책 입력의 차례: 지금 읽기(처음 장 대비, 기준 옮김 포함)와 보였나, 한 걸음·두 걸음 앞 읽기, 마지막으로 더 민 깊이,
믿은 끝면에서 간 깊이, 걸음 수(MAX_STEPS로 나눔), 층(LAYERS로 나눔), 가운데 블록인가, 꼭 빼야 하나"""
STEPS_MM = (1.0, 2.0, 5.0, 10.0)
"""배운 정책의 행동 1 ~ 4가 더 미는 깊이 [mm]. 행동 0은 그만"""
MAX_STEPS = 30
LAYERS = 13.0
ROOT = Path(__file__).resolve().parents[4]


def carried(readings: list[PushReading]) -> list[tuple[float, float, float, float]]:
    """걸음마다 (과녁, 위층, 이웃, 기준) 읽기: 못 읽은 장은 앞서 읽은 값을 이어 쓴다 (처음부터 못 읽었으면 0)."""
    out: list[tuple[float, float, float, float]] = []
    last = (0.0, 0.0, 0.0, 0.0)
    for r in readings:
        if r.seen:
            last = (r.target_mm, r.upper_mm, r.neighbor_mm, r.reference_mm)
        out.append(last)
    return out


def observation(request: PushStepRequest) -> NDArray[np.float32]:
    """받은 것 → 정책 입력 (OBS_NAMES 차례)."""
    zero = (0.0, 0.0, 0.0, 0.0)
    values = [zero, zero, zero, *carried(request.readings)]
    now, before, earlier = values[-1], values[-2][:3], values[-3][:3]
    if request.readings:
        r = request.readings[-1]
        flags = (float(r.target_seen), float(r.seen))
    else:
        flags = (0.0 if request.middle else 1.0, 1.0)
    return np.array(
        [
            *now, *flags, *before, *earlier,
            request.steps_mm[-1] if request.steps_mm else 0.0,
            request.pushed_mm,
            len(request.readings) / MAX_STEPS,
            request.slot.layer / LAYERS,
            float(request.middle),
            float(request.must_extract),
        ],
        dtype=np.float32,
    )  # fmt: skip


class PushRule:
    """정책 0판 (모듈 설명)."""

    request = PushStepRequest
    answer = PushStepAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        self.probe_mm = value(spec, "probe_mm")
        self.push_mm = value(spec, "push_mm")
        self.command_mm = value(spec, "command_mm")
        self.tower_move_mm = value(spec, "tower_move_mm")
        self.drag_ratio = value(spec, "drag_ratio")
        self.loose_mm = value(spec, "loose_mm")

    def reason(self, r: PushReading) -> str:
        """`jenga_skills.tap.watch_stop`과 같은 차례의 까닭 (없으면 "")."""
        if not (r.seen and r.target_seen):
            return "unseen"
        if r.upper_mm > self.tower_move_mm:
            return "resisted"
        if r.neighbor_mm >= self.drag_ratio * self.command_mm:
            return "dragged"
        if r.target_mm >= self.command_mm:
            return "pushed"
        if r.reference_mm > self.tower_move_mm:
            return "unsure"
        return ""

    def decide(self, request: PushStepRequest, rng: np.random.Generator) -> PushStepAnswer:
        if not request.readings:
            return PushStepAnswer(action="push", step_mm=self.probe_mm)
        r = request.readings[-1]
        if (
            self.reason(r) in ("unseen", "resisted", "dragged", "unsure")
            and not request.must_extract
        ):
            return PushStepAnswer(action="stop")
        if r.seen and r.target_seen and r.target_mm > self.loose_mm:
            return PushStepAnswer(action="push", step_mm=self.push_mm)
        return PushStepAnswer(action="push", step_mm=self.probe_mm)


class PushNet:
    """배운 정책: 숨은 층이 tanh인 작은 망 (`horilab_learn.rl`의 ActorCritic의 고르기 쪽)."""

    request = PushStepRequest
    answer = PushStepAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        model = spec.values.get("model")
        if not isinstance(model, str):
            raise ValueError(f"{spec.name}의 values.model은 정책 파일 자리다: {model!r}")
        path = Path(model) if Path(model).is_absolute() else ROOT / model
        data = np.load(path)
        self.mean, self.var = data["obs_mean"], data["obs_var"]
        self.layers = [(data[f"w{k}"], data[f"b{k}"]) for k in range(3)]
        info = json.loads(str(data["meta"]))
        if tuple(info.get("obs", ())) != OBS_NAMES:
            raise ValueError(f"{path}의 관측 이름이 이 모듈과 다르다: {info.get('obs')}")
        if tuple(float(v) for v in info.get("steps_mm", ())) != STEPS_MM:
            raise ValueError(f"{path}의 걸음 깊이가 이 모듈과 다르다: {info.get('steps_mm')}")

    def scores(self, request: PushStepRequest) -> NDArray[np.float64]:
        x = np.clip((observation(request) - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)
        for k, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if k < len(self.layers) - 1:
                x = np.tanh(x)
        return np.asarray(x, dtype=np.float64)

    def decide(self, request: PushStepRequest, rng: np.random.Generator) -> PushStepAnswer:
        s = self.scores(request)
        if request.must_extract:
            s[0] = -np.inf
        k = int(np.argmax(s))
        if k == 0:
            return PushStepAnswer(action="stop")
        return PushStepAnswer(action="push", step_mm=STEPS_MM[k - 1])


def make_rule(spec: PolicySpec) -> PushRule:
    return PushRule(spec)


def make_net(spec: PolicySpec) -> PushNet:
    return PushNet(spec)
