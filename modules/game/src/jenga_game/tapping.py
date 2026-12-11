"""톡 고리 흐름 (2026-12-11, jenga CLAUDE.md "큰 방향" 2·3번): 과녁 블록마다 보고, 판단(`TapJudgeRequest`,
`jenga_policy.tap_judge`)이 톡·다시 보기·넘기기를 고르고, 다시 본 장의 트윈 옮김으로 탑 트윈을 고쳐(`jenga_scene.apply_fix`)
톡을 친다. 목표 수의 블록에 닿을 때까지 이어 간다.

- 과녁: 그리퍼 톡 자세가 있는 블록을 위층부터. 닿은 블록과 넘긴 블록은 다시 하지 않는다.
- 처음 보기: 톡 자세에 서서 본다 (`Look` twin). 그 장이 잘 보였으면 트윈 옮김을 장면에 더한다.
- 다시 보기 후보 (흐름이 내고 판단이 고른다): 톡 자세에서 장을 더 겹치기(frames), 톡 자세에서 카메라 축으로 물러나기
  (back, 40·80 mm), 그 블록의 밀기 출발 자세(end, 끝면 앞), 여러 각도 탑 재기 자세(corner). 후보마다 카메라 자세를 알면
  (톡 자세에서 물러나기, 한 번 가 본 자세) 트윈으로 거리와 미는 쪽이 잡힐 몫을 셈하고(`jenga_scene.view_estimate`), 모르면
  방식의 어림(GUESS)이다. 노출은 판단이 다룰 수 있지만 좋은 고정 값을 아직 몰라 후보로 내지 않는다.
- 다시 본 장마다 시도로 남긴다 (잘 보였나 = depth_sparse가 아니고 트윈 옮김이 났다). 잘 보였으면 트윈 옮김을 장면에
  더하고(params `[look] fix_support_min`), 로봇 모듈의 탑 묶음도 고친 자리로 바꾼다.
- 톡: 보며 밀기 (`push_watched`, 2026-12-11 걸음 0: 톡을 따로 완성하지 않고 밀기의 처음 1 ~ 2 mm로 합친다). 자세 표의 톡
  자세에서 고친 트윈만큼 옮겨 서서, 그리퍼는 그대로 팔을 미는 쪽으로 조금씩 보내고, 걸음마다 출발 자리로 돌아와 앞 장과
  같은 카메라 자리에서 본다. 기준은 과녁보다 아래층이다 (`jenga_skills.watch`, 2026-12-12 판 1). 기준을 뺀 과녁의
  움직임이 TOUCH_MM 넘으면 닿았다. 위층이 과녁과 같이 밀렸으면 resisted(빡빡한 블록), 이웃이 끌리면 neighbor다. 아래층까지
  같이 움직였는데 층끼리는 그대로면 unsure다: 카메라가 비켜 섰는지 탑이 통째로 미끄러졌는지 그 장으로는 모르니 더 밀지
  않고 넘긴다. 못 본 걸음 뒤에는 더 가지 않는다. 뗀 뒤 장도 걸음 장과 같이 읽는다.
- 더듬어 치기(지킴이 없이 6·12 mm 더 들어가기)는 쓰지 않는다: 보며 밀기가 걸음마다 보며 트윈 끝면 너머 `[tap] reach_mm`까지
  간다. 그래도 못 닿으면 다시 보기로 트윈을 고친다.
- 길이 막히면(`Blocked`) 그 시도를 남겨 같은 장면에서 되풀이하지 않고 이어 간다. 막힌 것은 잘 보였나·톡 성공 어림에는
  넣지 않는다 (닿을 수 없는 것과 잘 보이는지는 다른 일이다). 보호 정지(`Stopped`)는 흐름 밖으로 올린다: 판 도구가 쉬는
  자세로 보내고 토크를 끈다 (멈추는 것은 위험할 때뿐이다).
- 장을 못 받은 보기와 톡(카메라·인식 오류)은 위험이 아니다: 실패로 남기고 다른 길로 이어 간다. 보기가 LOOK_FAILS_END번
  잇달아 장을 못 받으면 카메라가 장을 보내지 않는 것이라 어느 길로도 볼 수 없다: 까닭(`TapReport.ended`)을 남기고 판을
  끝낸다 (사람 손이 필요하다).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from horilab_msgs import Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Done,
    Grip,
    Gripped,
    Margin,
    Moved,
    Named,
    PathTo,
    SceneSet,
    Stopped,
    ToPose,
)
from jenga_msgs import (
    Choice,
    JudgeAnswer,
    Look,
    SceneBlock,
    SceneState,
    Seen,
    Slot,
    TapJudgeRequest,
    TapRecord,
    Tried,
    TwinFix,
    ViewOption,
)
from jenga_scene import apply_fix, fingerprint, view_estimate
from jenga_skills import (
    TOWER,
    push_start,
    push_watched,
    scene_layers,
    slot_name,
    tap_view,
    watch,
    watch_stop,
)
from jenga_skills.scene import block_box
from jenga_tower import JengaParams, TowerGeometry

MM = 1e-3
TOUCH_MM = 0.5
"""과녁이 장에서 이만큼 넘게 움직였으면 손가락이 닿았다 (가정: 판 기록으로 고친다)"""
BACK_MM = (40.0, 80.0)
"""톡 자세에서 카메라 축으로 물러나 볼 거리"""
FRAMES = 10
"""장 더 겹치기의 장 수 (보통은 3)"""
GUESS: dict[str, tuple[float, float]] = {"end": (123.0, 0.8), "corner": (240.0, 0.3)}
"""카메라 자세를 모르는 이름 자세의 (거리 [mm], 미는 쪽 잡힐 몫) 어림: 12-09 끝면 앞 121 ~ 156 mm, 12-10 먼 보기
228 ~ 253 mm에서 과녁 둘레 잡힐 몫 0 ~ 1 (`build/loop-2026-12-11/estimate_check.py`)"""
DECISIONS = 8
"""과녁 하나에서 판단에 묻는 수의 끝 (같은 과녁에서 돌기만 하지 않게)"""
SIGMA_MM = 1.4
"""장면 블록 자리의 흩어짐 (12-09 여러 각도 탑 재기 셋이 ±1.4 mm)"""
PROBE_STEP_MM = 6.0
"""더듬어 치기 한 번에 출발을 미는 쪽으로 더 보내는 양: 톡 출발의 틈(params [tap] gap_mm)과 같아, 앞 톡이 가 본 끝(셈한
끝면 너머 3 mm)보다 3 mm 앞에서 다시 출발한다"""
FULL_SHORT_MM = 1.0
"""손가락이 갈 수 있는 끝(그리퍼 끝 폭)에서 이만큼 안이면 끝까지 간 것이다: 그리퍼를 끝까지 벌려도 손가락은 9 mm가 아니라
8.5 mm 갔다 (12-10 실물 톡, 12-11 시뮬레이션 리허설). 처음 0.25 mm로 두어 리허설에서 못 닿은 톡을 "섰다"로 갈라 더듬기가
나오지 않았다"""
PROBE_RESET_MM = 1.0
"""다시 본 장이 과녁 자리를 미는 쪽으로 이만큼 넘게 고쳤을 때만 더듬기를 처음부터 한다 (자리만 확인한 보기는 더듬기를
되돌리지 않는다)"""
PROBE_MAX_MM = 12.0
"""더듬어 치기로 더 보내는 양의 끝: 셈한 끝면 너머 15 mm까지 닿는다 (12-10 가설 10 mm를 덮는다)"""
LOOK_FAILS_END = 5
"""보기(톡 안의 장 포함)가 이만큼 잇달아 장을 못 받으면 판을 끝낸다: 12-11 리허설에서 카메라가 장을 안 보내게 되자
자리를 바꾼 보기 다섯이 다 0장이었다. 한 번씩 모자란 것(장 10장 가운데 3장)은 잇달지 않았다 (가정: 판 기록으로 고친다)"""


class CameraGone(Exception):
    """보기가 LOOK_FAILS_END번 잇달아 장을 못 받았다: 카메라가 장을 보내지 않는다."""


@dataclass(frozen=True)
class Plan:
    """다시 보기 후보 하나와 가는 법."""

    option: ViewOption
    pose: str | None = None
    """갈 이름 자세 (없으면 톡 자세에서)"""
    back_mm: float = 0.0
    """톡 자세에서 카메라 축으로 물러날 거리"""
    frames: int | None = None


@dataclass
class TapReport:
    touched: list[str] = field(default_factory=list)
    """닿은 블록 이름 (차례대로)"""
    skipped: list[str] = field(default_factory=list)
    taps: int = 0
    views: int = 0
    reasons: dict[str, list[str]] = field(default_factory=dict)
    """넘긴 블록마다 판단의 까닭"""
    look_errors: list[str] = field(default_factory=list)
    """장을 못 받은 보기와 톡 (카메라·인식 오류): 실패로 남기고 이어 갔다"""
    ended: str | None = None
    """판을 일찍 끝낸 까닭 (없으면 과녁을 다 돌았거나 목표에 닿았다)"""


class TapLoop:
    """톡 고리. tower는 장면 이름 → 블록 자세(4×4, m)이고 자세 표를 셈한 탑이다 (고친 자리는 따로 든다)."""

    def __init__(
        self,
        params: JengaParams,
        geom: TowerGeometry,
        taps: Iterable[tuple[int, int, int]],
        poses: Iterable[str],
        tower: dict[str, np.ndarray],
        far_views: list[str],
        cameras: dict[str, np.ndarray] | None = None,
        goal: int = 5,
    ) -> None:
        self.p = params
        self.geom = geom
        self.taps = sorted(set(taps), key=lambda t: (-t[0], t[1], t[2]))
        self.poses = set(poses)
        self.table = {n: np.asarray(T, float).copy() for n, T in tower.items()}
        self.tower = {n: T.copy() for n, T in self.table.items()}
        self.names = sorted(self.tower)
        self.ids = {n: k for k, n in enumerate(self.names)}
        self.far_views = list(far_views)
        self.cameras = {n: np.asarray(T, float) for n, T in (cameras or {}).items()}
        self.goal = goal
        b = params.block
        self.half = np.array([b.length, b.width, b.thickness]) / 2
        self.tried: list[Tried] = []
        self.report = TapReport()
        self.t_ms = 0
        self.probe_base: dict[str, np.ndarray] = {}
        """더듬어 치기 앞의 과녁 블록 자리 (더듬기 깊이는 여기서 잰다)"""
        self.tcp: dict[str, Pose] = {}
        """톡 자세 이름 → 그 자세에 섰을 때의 끝점 (물러나 보기에 쓴다)"""
        self.look_fails = 0
        """잇달아 장을 못 받은 보기 수 (장을 받으면 0)"""

    # ---- 장면 --------------------------------------------------------------------------------------

    @staticmethod
    def layer_of(name: str) -> int:
        """탑 묶음 이름의 층 (`slot_name`의 두 자리 수). 탑 위에 놓은 블록은 가장 위(99), 떨어진 블록은 −1이다."""
        part = name.removeprefix(f"{TOWER}/").split("/")[0]
        if part.isdigit():
            return int(part)
        return 99 if part == "위" else -1

    def state(self) -> SceneState:
        blocks = []
        for name in self.names:
            slot = self._slot(name)
            blocks.append(
                SceneBlock(
                    id=self.ids[name],
                    pose=Pose.from_matrix(self.tower[name]),
                    sigma_mm=SIGMA_MM,
                    sigma_deg=0.5,
                    shape="unknown",
                    shape_from="none",
                    seen=1,
                    last_seen_ms=self.t_ms,
                    slot=slot,
                )
            )
        return SceneState(t_ms=self.t_ms, blocks=blocks)

    def _slot(self, name: str) -> Slot | None:
        for layer in range(1, self.geom.layers + 3):
            for index in (-1, 0, 1):
                if slot_name(layer, index) == name:
                    return Slot.model_validate({"layer": layer, "index": index})
        return None

    def tower_boxes(self) -> SceneSet:
        return SceneSet(
            group=TOWER, boxes={n: block_box(T, self.p) for n, T in sorted(self.tower.items())}
        )

    def take(self, seen: Seen) -> Steps[bool]:
        """본 장을 장면에 넣는다: 잘 보였으면(depth_sparse가 아니고 트윈 옮김이 났으면, 또는 층 띠로 맞춘 트윈 옮김이면)
        트윈 옮김을 더하고 로봇 모듈의 탑 묶음을 고친다. 잘 보였나를 낸다."""
        self.t_ms = max(self.t_ms, seen.t_ms)
        self.report.views += 1
        good = seen.fix is not None and (
            "depth_sparse" not in seen.warnings or seen.fix.source == "bands"
        )
        if good and seen.fix is not None:
            fixed = apply_fix(self.state(), seen.fix, self.p.look.fix_support_min)
            for b in fixed.blocks:
                self.tower[self.names[b.id]] = b.pose.to_matrix()
            yield from ask(self.tower_boxes(), Done)
        return good

    # ---- 후보 --------------------------------------------------------------------------------------

    def push(self, layer: int, sign: int) -> np.ndarray:
        return np.asarray(self.geom.axis(layer), float) * sign

    def estimate(
        self, camera: np.ndarray | None, name: str, push: np.ndarray, kind: str
    ) -> tuple[float, float]:
        if camera is None:
            return GUESS[kind]
        d, held = view_estimate(camera, self.state(), self.ids[name], push, self.half)
        return max(d, 1.0), held

    def plans(self, layer: int, index: int, sign: int) -> list[Plan]:
        name, push = slot_name(layer, index), self.push(layer, sign)
        view = tap_view(layer, index, sign)
        out: list[Plan] = []
        here = self.cameras.get(view)
        d, held = self.estimate(here, name, push, "end") if here is not None else (83.0, 0.0)
        out.append(
            Plan(
                ViewOption(name=f"{view}#장{FRAMES}", kind="frames", distance_mm=d, push_held=held),
                frames=FRAMES,
            )
        )
        if here is not None and view in self.tcp:
            for back in BACK_MM:
                camera = here.copy()
                camera[:3, 3] -= camera[:3, 2] * back * MM
                d, held = self.estimate(camera, name, push, "end")
                out.append(
                    Plan(
                        ViewOption(
                            name=f"{view}#뒤{back:.0f}", kind="back", distance_mm=d, push_held=held
                        ),
                        back_mm=back,
                    )
                )
        end = push_start(layer, index, sign)
        if end in self.poses:
            d, held = self.estimate(self.cameras.get(end), name, push, "end")
            out.append(Plan(ViewOption(name=end, kind="end", distance_mm=d, push_held=held), end))
        for far in self.far_views:
            d, held = self.estimate(self.cameras.get(far), name, push, "corner")
            out.append(
                Plan(ViewOption(name=far, kind="corner", distance_mm=d, push_held=held), far)
            )
        return out

    # ---- 흐름 --------------------------------------------------------------------------------------

    def run(self) -> Steps[TapReport]:
        try:
            for layer, index, sign in self.taps:
                if len(self.report.touched) >= self.goal:
                    break
                name = slot_name(layer, index)
                if name not in self.tower or name in self.report.touched:
                    continue
                yield from self.target(layer, index, sign)
        except CameraGone as gone:
            self.report.ended = str(gone)
        return self.report

    def look_failed(self, what: str, error: Exception) -> None:
        """장을 못 받은 보기·톡을 남긴다. LOOK_FAILS_END번 잇달면 `CameraGone`을 올린다."""
        self.report.look_errors.append(f"{what}: {type(error).__name__}: {error}")
        self.look_fails += 1
        if self.look_fails >= LOOK_FAILS_END:
            raise CameraGone(
                f"보기가 {self.look_fails}번 잇달아 장을 못 받았다: 카메라가 장을 보내지 않는다"
                f" (마지막: {what}: {error})"
            )

    def target(self, layer: int, index: int, sign: int) -> Steps[None]:
        name, push = slot_name(layer, index), self.push(layer, sign)
        view = tap_view(layer, index, sign)
        best: tuple[TwinFix, str] | None = None
        seen = yield from self.stand_and_look(view, None, 0.0)
        if seen is not None:
            good = yield from self.take(seen)
            self.remember(f"view:{view}", "tap_view", good, seen)
            best = self.better(best, seen, "tap_view", push)
        probe: float | None = None
        """다음 더듬어 치기에서 출발을 미는 쪽으로 모두 더 보낼 양 (없으면 그 후보가 없다)"""
        for _ in range(DECISIONS):
            plans = self.plans(layer, index, sign)
            answer = yield from ask(
                TapJudgeRequest(
                    target=self.ids[name],
                    slot=Slot.model_validate({"layer": layer, "index": index}),
                    push=[float(v) for v in push],
                    scene=self.state(),
                    fix=None if best is None else best[0],
                    fix_kind=None if best is None else best[1],  # type: ignore[arg-type]
                    views=[p.option for p in plans],
                    tried=list(self.tried),
                    probe_mm=probe,
                ),
                JudgeAnswer,
            )
            choice = answer.ranked[0]
            if answer.cannot or choice.kind == "skip":
                self.report.skipped.append(name)
                self.report.reasons[name] = list(answer.reasons)
                return
            if choice.kind == "view":
                plan = next(p for p in plans if p.option.name == choice.view)
                seen = yield from self.stand_and_look(view, plan, plan.back_mm)
                if seen is None:
                    # 길이 막혔다: 같은 장면에서 다시 가지 않게 남기되, 잘 보였나의 어림(상황 칸)에는 넣지 않는다
                    self.remember(f"view:{plan.option.name}", "", False, None)
                    continue
                before = float(self.tower[name][:3, 3] @ push)
                good = yield from self.take(seen)
                self.remember(f"view:{plan.option.name}", choice.situation, good, seen)
                best = self.better(best, seen, plan.option.kind, push)
                if abs(float(self.tower[name][:3, 3] @ push) - before) / MM > PROBE_RESET_MM:
                    probe = None  # 과녁 자리를 미는 쪽으로 고쳤으니 더듬기는 고친 자리에서 처음부터
                    self.probe_base.pop(name, None)
                continue
            if choice.kind == "tap":
                extra = probe if choice.situation == "probe" and probe is not None else 0.0
                result = yield from self.tap(layer, index, sign, choice, extra)
                if result == "touched":
                    self.report.touched.append(name)
                    return
                if result == "resisted":
                    # 위쪽 탑이 같이 밀렸다: 빡빡한 블록이다. 다시 치지 않고 넘긴다 (사용자가 두는 법: 이웃이 같이
                    # 움직이면 그만두고 다른 후보를 찾는다. C7 가짜 리허설: 다시 본 뒤 또 쳐서 탑을 두 번 밀었다)
                    self.report.skipped.append(name)
                    self.report.reasons[name] = [
                        "보며 밀기에서 위쪽 탑이 과녁과 같이 밀렸다 (빡빡한 블록)"
                    ]
                    return
                if result == "unsure":
                    # 아래층까지 같이 움직였다: 카메라가 비켜 섰는지 탑이 통째로 미끄러졌는지 이 장으로는 모른다. 더
                    # 밀지 않고 넘긴다. 다음 과녁의 보기가 탑을 다시 재 장면을 고친다
                    self.report.skipped.append(name)
                    self.report.reasons[name] = [
                        "보며 밀기에서 아래층까지 같이 움직였다 (카메라가 비켜 섰는지 탑이 미끄러졌는지 모름)"
                    ]
                    return
                probe = None  # 보며 밀기는 걸음마다 보며 끝면 너머 reach까지 간다: 지킴이 없는 더듬기를 내지 않는다
                continue
        self.report.skipped.append(name)
        self.report.reasons[name] = [f"판단을 {DECISIONS}번 물어도 닿지 못했다"]

    def better(
        self, best: tuple[TwinFix, str] | None, seen: Seen, kind: str, push: np.ndarray
    ) -> tuple[TwinFix, str] | None:
        """과녁 끝면 자리를 가장 잘 잡은 트윈 옮김 (미는 쪽을 잡아 준 점이 많은 것)."""
        if seen.fix is None or "depth_sparse" in seen.warnings:
            return best
        p = [float(v) for v in push]
        if best is None or seen.fix.support(p) >= best[0].support(p):
            return seen.fix, kind
        return best

    def remember(self, key: str, situation: str, ok: bool, seen: Seen | None) -> None:
        outcome = "good" if ok else ("blocked" if seen is None else "not_seen")
        if seen is not None and "depth_sparse" in seen.warnings:
            outcome = "depth_sparse"
        self.tried.append(
            Tried(
                key=key,
                fingerprint=fingerprint(self.state(), None),
                situation=situation,
                ok=ok,
                outcome=outcome,
                t_ms=self.t_ms,
            )
        )

    def stand_and_look(self, view: str, plan: Plan | None, back_mm: float) -> Steps[Seen | None]:
        """보는 자리에 서서 본다 (`Look` twin). 길이 막히면 None."""
        try:
            if plan is not None and plan.pose is not None:
                yield from ask(PathTo(to=Named(name=plan.pose), precise=True), Moved)
                look_name = plan.pose
            else:
                yield from ask(Grip(action="move", width_mm=self.p.tap.open / MM), Gripped)
                moved = yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
                if moved.tcp is not None:
                    self.tcp[view] = moved.tcp
                look_name = view
                if back_mm > 0.0:
                    camera = self.cameras[view]
                    tcp = self.tcp[view].to_matrix()
                    tcp[:3, 3] -= camera[:3, 2] * back_mm * MM
                    yield from ask(
                        PathTo(to=ToPose(pose=Pose.from_matrix(tcp)), precise=True), Moved
                    )
                    look_name = f"{view}#뒤{back_mm:.0f}"
        except Blocked:
            return None
        try:
            seen = yield from ask(
                Look(
                    view=look_name,
                    what="twin",
                    scene=self.state(),
                    frames=None if plan is None else plan.frames,
                ),
                Seen,
            )
        except Stopped:
            raise
        except Exception as error:
            # 장을 못 받은 보기는 위험이 아니다: 실패로 남기고 이어 간다. 12-11 리허설: 장 10장 겹치기에서 카메라가 기다림 상한 안에 3장만 보내 판 도구가 죽었다
            self.look_failed(look_name, error)
            return None
        self.look_fails = 0
        if seen.camera is not None:
            self.cameras[look_name] = seen.camera.to_matrix()
        return seen

    def tap(self, layer: int, index: int, sign: int, choice: Choice, extra_mm: float) -> Steps[str]:
        """고친 트윈으로 보며 밀기를 한다 (extra_mm은 옛 더듬어 치기의 몫이라 쓰지 않는다). 결과를 낸다: touched(기준 층을
        뺀 과녁이 움직였다), resisted(기준 층이 움직였다: 탑이 통째로 밀렸다), neighbor(이웃이 끌렸다),
        no_contact(끝까지 가도 아무것도 안 움직였다), stopped(못 봤거나 지킴이에 섰다), blocked(길이 막혔다), look_error(톡
        중에 장을 못 받았다)."""
        del extra_mm
        name = slot_name(layer, index)
        push = self.push(layer, sign)
        here = self.tower[name][:3, 3].copy()
        shift = (here - self.table[name][:3, 3]) / MM
        state = self.state()
        tp = self.p.tap
        fp = choice.fingerprint or fingerprint(state, self.ids[name])
        yield from ask(self.tower_boxes(), Done)
        try:
            record: TapRecord = yield from push_watched(
                layer,
                index,
                sign,
                self.report.taps + 1,
                self.ids[name],
                state,
                (float(push[0]), float(push[1]), float(push[2])),
                tp.command / MM,
                tp.gap / MM,
                tp.reach / MM,
                tp.open / MM,
                tp.free / MM,
                tp.step / MM,
                tp.push_speed / MM,
                tp.guard_percent,
                [Margin(other=TOWER, mm=tp.probe_tower_margin / MM)],
                shift_mm=(float(shift[0]), float(shift[1]), float(shift[2])),
            )
        except Blocked:
            # 길이 막혔다: 같은 장면에서 다시 치지 않게 남기되, 톡 성공 어림(상황 칸)에는 넣지 않는다
            self.tried.append(
                Tried(
                    key=choice.key,
                    fingerprint=fp,
                    situation="",
                    ok=False,
                    outcome="blocked",
                    t_ms=self.t_ms,
                )
            )
            return "blocked"
        except Stopped:
            raise
        except Exception as error:
            # 톡 중에 장을 못 받았다 (카메라·인식 오류): 위험이 아니다. 솜씨가 출발 자리로 나왔다. 보기 오류로만 남기고
            # 시도에는 넣지 않는다 (한 번 끊긴 카메라 때문에 같은 장면에서 그 톡을 다시 못 치면 과녁을 잃는다)
            self.look_failed(f"{tap_view(layer, index, sign)} 톡", error)
            return "look_error"
        self.look_fails = 0
        self.report.taps += 1
        self.t_ms = max(self.t_ms, record.t_after)
        layers = scene_layers(state)
        settled = watch(record.after, layers, record.block)
        # 뗀 뒤 장(손가락이 떨어지고 팔이 출발 자리에 선 장)도 걸음 장과 같이 읽는다: 걸음 장의 읽기가 흩어져 버려졌을 때
        # 남는 읽기다 (12-12 판 1 톡 1)
        reads = [watch(s.moves, layers, record.block) for s in record.steps if s.aligned]
        reads.append(settled)
        stops = [watch_stop(w, record.command_mm) for w in reads]
        touched = max((w.target for w in reads if w is not None), default=0.0) >= TOUCH_MM
        travel = (tp.gap + tp.reach) / MM
        if "resisted" in stops:
            result = "resisted"  # 위쪽 탑이 같이 밀렸다: 과녁이 기준보다 더 갔어도 닿음으로 세지 않는다 (위험 신호가 먼저)
        elif touched:
            result = "touched"
        elif "dragged" in stops:
            result = "neighbor"
        elif "unsure" in stops:
            result = (
                "unsure"  # 아래층까지 같이 움직였다: 카메라가 비켜 섰는지 탑이 미끄러졌는지 모른다
            )
        elif (
            record.finger_mm >= travel - FULL_SHORT_MM
            and not any(s.blocked for s in record.steps)
            and all(s.aligned for s in record.steps)
        ):
            result = "no_contact"
        else:
            result = "stopped"
        if settled is not None and settled.target > 0.0:
            # 뗀 뒤(앞 장과 같은 자세) 아래층을 뺀 과녁 움직임을 미는 쪽으로 장면에 옮긴다
            self.tower[name][:3, 3] += push * settled.target * MM
        if settled is not None and settled.upper > TOUCH_MM:
            # 위쪽 탑이 같이 밀렸다: 과녁 층의 다른 자리와 위층 자리도 그만큼 옮긴다
            for other, T in self.tower.items():
                if other != name and self.layer_of(other) >= layer:
                    T[:3, 3] += push * settled.upper * MM
        self.tried.append(
            Tried(
                key=choice.key,
                fingerprint=fp,
                situation=choice.situation,
                ok=result == "touched",
                outcome=result,
                t_ms=self.t_ms,
            )
        )
        return result
