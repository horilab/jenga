"""톡 치고 보기 (jenga `build/push-2026-12-09/analysis-2026-12-10.md`의 "톡 치고 보기", 2026-12-10 사용자 동의).

손가락을 끝면 gap 앞에 두고 앞 장을 찍은 뒤, 손가락을 걸음마다 조금 더 보내며 카메라가 같은 자세로 찍은 장을 앞
장과 견줘(`Look` before·change) 블록마다 움직인 양을 받는다. 과녁이 처음 움직인 걸음이 닿은 때다: 트윈의 끝면은
1 ~ 3 mm 틀리고(트윈 점검), 부하로는 닿음을 모른다 (2026-12-07·12-09). 과녁이 command만큼 움직였거나, 막혔거나, 갈 수
있는 데까지 갔으면 그친다. 과녁이 아닌 블록이 command만큼 움직여도 그친다: 손가락이 과녁 대신 이웃을 미는 중이다
(2026-12-11, 더듬어 치기로 손가락이 셈보다 깊이 들어갈 때의 안전). 문턱으로 가르지 않고 걸음마다 `TapRecord`로 남긴다: 판단이 응답과 결과를 짝지어 배우는
재료다.

그리퍼 톡 (`tap_gripper`): 자세 표의 톡 자세(`tap_view`: 손가락 바깥 면이 설계 끝면 6 mm 앞, 열림 32 mm)로 가서 앞
장 → 그리퍼를 step씩 벌려 잡기(`expand`)로 넓히며 손가락이 민 채로 장 → 처음 폭으로 되돌려 뗀 뒤 장. 넓히기는 벌려
잡기라 손가락이 막혀 서면 그 폭으로 답한다 (그냥 옮기기 `move`는 막히면 실패다, horibot 컨트롤러). 막혀 섰으면 쥔 것
풀기(`release`)로, 아니면 옮기기로 되돌린다. 카메라는 링크 5에 있어 팔이 선 동안 같은 자리다. 과녁의 긴 옆면이 보이는
옆 블록만 한다 (가운데 블록은 옆 블록 뒤에 가린다). 더듬어 치기(2026-12-11)는 고친 톡 자세에서 미는 쪽으로 곧게 더
들어가 같은 톡을 치고 곧게 나온다. 그 두 직선만 탑 묶음 여유를 줄인다: 6 mm 더 들어가면 손가락이 끝면 줄을 지나 아래층
블록과 2.9 mm라 장면의 여유(3 mm)로는 막힌다 (12-11 시뮬레이션 리허설, 줄이기는 사용자). 톡 중에 장을 못 받으면
(카메라·인식 오류) 손가락을 처음 폭으로 되돌리고, 더듬기면 곧게 나온 뒤 오류를 올린다: 벌린 손가락이 블록을 누른 채나
깊은 자리에 남은 채로 다음 길을 떠나지 않게 한다.

팔 톡 (`tap_arm`): 밀기와 같은 길로 끝면 gap 앞에 선다(`Pusher.approach`) → 앞 장 → 걸음마다 그 걸음의 깊이까지
갔다가 곧장 출발 자리로 돌아와 장 (같은 카메라 자세) → 끝면 앞으로 나온다. 밀 때는 카메라가 팔과 같이 움직여, 장은
돌아온 뒤에만 본다. 첫 걸음 free(끝면에 닿지 않을 거리)와 앞 걸음까지 이미 가 본 깊이는 지킴이 없이 가고, 지킴이 직선은
걸음마다 새로 미는 step만 간다. 지킴이는 안전 그물인데, 출발 자리에서 1초 넘게 가는 지킴이 직선은 헛걸리기 쉽다: 12-09
컨트롤러 기록에서 3 mm/s 지킴이 직선의 헛걸림 셋은 다 다가가기를 시작하고 1.0 ~ 1.2초 뒤 J2·J3가 15.6 %였고, 끝면에서
2 mm씩 민 0.85초 토막 125개는 10.4 %를 넘지 않았다. 가운데 블록과 그리퍼 톡 자세가 없는 블록에 쓴다.
"""

import itertools
import math
import statistics
from dataclasses import dataclass
from typing import Literal

from horilab_msgs import Noted, Pose, Steps, ask
from horilab_robot import (
    Blocked,
    Contact,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Line,
    Margin,
    Moved,
    Named,
    PathTo,
    Stopped,
    ToPose,
)
from jenga_msgs import (
    BlockMove,
    Look,
    PushReading,
    PushStepAnswer,
    PushStepRequest,
    SceneState,
    Seen,
    Slot,
    TapRecord,
    TapStep,
)
from jenga_skills.names import WAIT, slot_name, tap_view
from jenga_skills.push import MM, Pusher

MIN_PIXELS = 300
"""걸음 장에서 블록이 이만큼 넘는 화소로 보여야 그 움직임을 믿는다: 12-11 실물 첫 톡에서 255화소 조각이 손가락이 간 거리
안으로 2.5 mm 움직였다고 잘못 잡혔고, 사용자가 본 실제 밀기(11층 −1)는 390 ~ 640화소 조각에 잡혔다 (가정: 판 기록으로
고친다)"""
SLACK_MM = 0.5
"""블록은 손가락이 출발에서 간 거리보다 더 밀릴 수 없다: 그보다 이만큼 넘게 움직였다고 본 것은 잘못 본 것이다 (12-11 실물
첫 톡: 손가락 2.5 mm에 과녁 3.6 mm)"""


def trusted_moves(moves: list[BlockMove], finger_mm: float) -> list[BlockMove]:
    """믿을 만한 움직임: 충분히 보였고(MIN_PIXELS) 손가락이 간 거리(finger_mm) 안인 것 (2026-12-11 실물 톡)."""
    return [
        m
        for m in moves
        if m.pixels >= MIN_PIXELS and math.hypot(m.u_mm, m.v_mm) <= finger_mm + SLACK_MM
    ]


def _moved(moves: list[BlockMove], block: int) -> float:
    """장면 번호 block이 움직인 양 [mm] (보이지 않았으면 0)."""
    return next((math.hypot(m.u_mm, m.v_mm) for m in moves if m.block == block), 0.0)


def _others(moves: list[BlockMove], block: int) -> float:
    """과녁이 아닌 블록 가운데 가장 많이 움직인 양 [mm]."""
    return max((math.hypot(m.u_mm, m.v_mm) for m in moves if m.block != block), default=0.0)


def _offset(tcp: Pose, mm: tuple[float, float, float]) -> Pose:
    """끝점 자세 tcp를 자세 그대로 mm(셀)만큼 옮긴 자세."""
    x, y, z = tcp.xyz_mm
    return Pose(xyz_mm=[x + mm[0], y + mm[1], z + mm[2]], quat_xyzw=tcp.quat_xyzw)


def stand_again(back: Line, start: Pose) -> Steps[None]:
    """민 뒤 출발 자리(start)로 곧게 돌아와(back) 앞 장과 같은 마지막 움직임으로 다시 선다 (정밀하게 서기). 걸음 장은 앞
    장과 같은 카메라 자리에서 봐야 블록 움직임이 나오는데, 앞 장은 정밀하게 서서 찍고 걸음 장은 직선으로 돌아와 찍으면
    마지막 움직임이 달라 관절 헐거움만큼 카메라가 비켜 선다: 12-12 실물 톡 18걸음의 아래층 옮김은 가운데 0.2 mm, 넷이
    0.5 mm 넘었고 가장 큰 것이 1.37 mm다 (`build/run1-2026-12-12/steps_replay.py`). 같은 마지막 움직임으로 서면 같은 자리로
    돌아오는 흩어짐이 보드에서 0.88 → 0.26 mm로 준다 (horibot `kinematics::precise::APPROACH_DEG`). 직선 이동은 정밀하게
    서지 못해(horibot 컨트롤러) 곧게 돌아온 뒤 길 찾아 다시 선다."""
    yield from ask(back, Moved)
    yield from ask(PathTo(to=ToPose(pose=start), precise=True), Moved)


def _ladder(start: float, end: float, free: float, step: float) -> list[float]:
    """start에서 end까지 갈 자리: 첫 걸음은 free(끝면에 닿지 않을 만큼, 0이면 step), 그다음은 step씩, 마지막은 end."""
    out: list[float] = []
    x = start + (free if free > 0 else step)
    while x < end - 1e-9:
        out.append(x)
        x += step
    out.append(end)
    return out


def tap_gripper(
    layer: int,
    index: int,
    sign: int,
    n: int,
    block: int,
    scene: SceneState,
    command_mm: float,
    gap_mm: float,
    open_mm: float,
    max_open_mm: float,
    free_mm: float,
    step_mm: float,
    shift_mm: tuple[float, float, float] | None = None,
    probe_mm: tuple[float, float, float] | None = None,
    probe_margins: list[Margin] | None = None,
) -> Steps[TapRecord]:
    """옆 블록(장면 번호 block)을 그리퍼로 톡 치고 응답을 기록한다. 톡 자세의 손가락은 끝면 gap_mm 앞이고, 그리퍼는
    open_mm에서 max_open_mm까지 넓힌다: 미는 손가락이 처음에 free_mm, 그 뒤 step_mm씩 간다 (폭은 그 두 배).
    shift_mm이 있으면 자세 표의 톡 자세에 선 뒤 끝점을 그만큼(셀) 더 옮겨 선다: 자세 표를 셈한 뒤 다시 본 장들로 고친
    과녁 자리의 차다 (트윈 옮김, 2026-12-11). probe_mm이 있으면(더듬어 치기) 거기서 그만큼(셀, 미는 쪽) 곧게 더
    들어가 치고, 뗀 뒤 장까지 찍고 곧게 나온다. 그 두 직선은 probe_margins(탑 묶음 여유)로 간다. 장면(scene)은 이미
    고친 것이다 (더듬기면 과녁 블록도 그만큼 옮긴 것)."""
    view = tap_view(layer, index, sign)
    yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
    moved = yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
    start = moved.tcp
    if shift_mm is not None and math.hypot(*shift_mm) > 0.05:
        if start is None:
            raise ValueError(f"{view}의 끝점을 모른다: 트윈 옮김만큼 옮겨 설 수 없다")
        start = _offset(start, shift_mm)
        yield from ask(PathTo(to=ToPose(pose=start), precise=True), Moved)
    deep: Pose | None = None
    margins = list(probe_margins or [])
    if probe_mm is not None and math.hypot(*probe_mm) > 0.05:
        if start is None:
            raise ValueError(f"{view}의 끝점을 모른다: 더듬어 칠 만큼 곧게 들어갈 수 없다")
        deep = _offset(start, probe_mm)
        yield from ask(Line(to=deep, margins=margins, exit_to=start), Moved)
    steps: list[TapStep] = []
    held = False
    try:
        before = yield from ask(Look(view=view, what="before", scene=scene), Seen)
        for width in _ladder(open_mm, max_open_mm, 2 * free_mm, 2 * step_mm):
            gripped = yield from ask(Grip(action="expand", width_mm=width), Gripped)
            held = gripped.holding
            seen = yield from ask(Look(view=view, what="change", scene=scene), Seen)
            aligned = "unaligned" not in seen.warnings
            finger = max(0.0, (gripped.width_mm - open_mm) / 2)
            steps.append(
                TapStep(
                    finger_mm=finger,
                    blocked=held,
                    t_ms=seen.t_ms,
                    aligned=aligned,
                    moves=seen.moves,
                )
            )
            good = trusted_moves(seen.moves, finger) if aligned else []
            if (
                held
                or not aligned
                or _moved(good, block) >= command_mm
                or _others(good, block) >= command_mm
            ):
                # 막혀 섰다 (아주 빡빡하다), 움직임을 모른다, 과녁이 정한 만큼 갔다, 또는 이웃을 미는 중이다. 못 본
                # 걸음 뒤에는 더 가지 않는다: 12-11 판 중에 "못 맞춰도 끝까지"로 바꿨다가, 못 맞춘 까닭이 실제로는 팔이
                # 밀려 카메라가 돈 것(닿음)이었다 (걸음 0 검토 2.5의 4)
                break
        yield from ask(Grip(action="release" if held else "move", width_mm=open_mm), Gripped)
        after = yield from ask(Look(view=view, what="change", scene=scene), Seen)
    except Stopped:
        raise  # 보호 정지: 판 도구가 쉬는 자세로 보내고 토크를 끈다
    except Exception:
        # 장을 못 받았다 (카메라·인식 오류, 12-11 리허설): 위험은 아니다. 손가락을 처음 폭으로 되돌리고, 더듬기면 곧게
        # 나온 뒤 올린다 (흐름이 실패한 톡으로 남기고 이어 간다)
        yield from ask(Grip(action="release" if held else "move", width_mm=open_mm), Gripped)
        if deep is not None and start is not None:
            yield from ask(Line(to=start, margins=margins, exit_to=start), Moved)
        raise
    if deep is not None and start is not None:
        yield from ask(Line(to=start, margins=margins, exit_to=start), Moved)  # 곧게 나온다
    record = TapRecord(
        n=n,
        block=block,
        slot=Slot.model_validate({"layer": layer, "index": index}),
        sign=1 if sign > 0 else -1,
        method="gripper",
        command_mm=command_mm,
        gap_mm=gap_mm,
        finger_mm=max((s.finger_mm for s in steps), default=0.0),
        camera=after.camera,
        still=bool(before.still),
        t_before=before.t_ms,
        steps=steps,
        t_after=after.t_ms,
        after=after.moves,
        scene=scene,
        shift_mm=None if shift_mm is None else list(shift_mm),
        probe_mm=None if deep is None or probe_mm is None else list(probe_mm),
    )
    yield from ask(record, Noted)
    return record


TOWER_MOVE_MM = 0.5
"""보며 밀기의 걸음 장에서 기준(과녁보다 아래층)을 뺀 위층(과녁 층보다 위)이 이만큼 넘게 움직였으면 위쪽 탑이 과녁과 같이
밀렸다 (빡빡한 블록): 그친다. 12-12 판 1 뗀 뒤 장: 10층 −1은 10 ~ 12층이 8·9층보다 1.1 mm, 7층 −1은 7·8층이 6층보다
0.9 mm, 12층 −1은 13층이 11층보다 1.4 mm 같이 움직였다. 기준 자체가 이만큼 넘게 움직였으면 카메라가 비켜 섰는지 탑이
통째로 미끄러졌는지 그 장만으로는 모른다 (unsure: 9층 −1, 5층 −1은 보이는 층이 다 같이 1.0 ~ 1.5 mm였다). 층끼리의
흔들림은 0.1 ~ 0.3 mm였다 (12-12 판 1 뗀 뒤 장, 과녁만 움직인 톡의 다른 층)"""
SPREAD_MAX_MM = 1.0
"""블록 읽기의 창끼리 흩어짐이 이것 넘으면 그 읽기를 믿지 않는다: 12-12 판 1 톡 1(12층 −1)의 첫 걸음 장은 13·11층 창이
1.1 mm 갈려 두 층이 반대로 0.7 mm씩 움직인 것으로 읽혔고, 바로 뒤 같은 자세의 장(갈림 없음)에서는 둘이 같은 쪽이었다"""


def scene_layers(scene: SceneState) -> dict[int, int]:
    """장면 블록 번호 → 층 (1부터, 블록 높이로 센다)."""
    zs = sorted(b.pose.xyz_mm[2] for b in scene.blocks)
    gaps = [b - a for a, b in itertools.pairwise(zs) if b - a > 5.0]
    pitch = statistics.median(gaps) if gaps else 18.0
    base = zs[0] if zs else 0.0
    return {b.id: round((b.pose.xyz_mm[2] - base) / pitch) + 1 for b in scene.blocks}


@dataclass(frozen=True)
class Watch:
    """보며 밀기 한 걸음의 읽기 [mm]. 기준은 과녁보다 아래층 블록들의 옮김 가운데 값이다: 밀면 과녁과 그 위층만 움직일 수
    있으니 아래층은 가만있어야 한다 (아래층이 안 보이면 과녁 밖의 모든 블록). 카메라가 비켜 서면 모든 층이 같이 움직여
    기준을 빼면 사라진다 (12-12 판 1: 출발 자리로 돌아온 카메라가 1 ~ 1.5 mm 다른 자리에 섰다)."""

    target: float
    """기준을 뺀 과녁 움직임"""
    upper: float
    """기준을 뺀 위층(과녁 층보다 높은 층) 블록 옮김 가운데 값의 크기: 과녁과 같이 위쪽 탑이 밀렸는가 (위층이나 아래층이
    안 보이면 0)"""
    neighbor: float
    """기준을 뺀 다른 블록(과녁과 기준 밖) 움직임의 가장 큰 값"""
    neighbor_block: int | None
    reference: float
    """기준 자체의 옮김: 카메라가 비켜 섰거나 탑이 통째로 미끄러졌다 (이 장만으로는 못 가린다)"""
    references: int
    below: bool = True
    """기준이 아래층인가 (아니면 아래층이 안 보여 과녁 밖의 모든 블록을 기준으로 썼다)"""


def watch(moves: list[BlockMove], layers: dict[int, int], block: int) -> Watch | None:
    """걸음 장의 블록 움직임(앞 장 대비)에서 기준(아래층)을 뺀 읽기. 창끼리 SPREAD_MAX_MM 넘게 갈린 읽기는 버린다. 과녁이나
    기준이 안 보이면 None (모름)."""
    if block not in layers:
        return None
    home = layers[block]
    sure = [m for m in moves if m.spread_mm <= SPREAD_MAX_MM]
    target = next((m for m in sure if m.block == block), None)
    others = [m for m in sure if m.block != block]
    below = [m for m in others if layers.get(m.block, home) < home]
    above = [m for m in others if layers.get(m.block, home) > home]
    ref = below or others
    if target is None or not ref:
        return None
    ru = statistics.median(m.u_mm for m in ref)
    rv = statistics.median(m.v_mm for m in ref)
    upper = 0.0
    if below and above:
        upper = math.hypot(
            statistics.median(m.u_mm for m in above) - ru,
            statistics.median(m.v_mm for m in above) - rv,
        )
    rest = [(math.hypot(m.u_mm - ru, m.v_mm - rv), m.block) for m in others if m not in ref]
    neighbor, which = max(rest, default=(0.0, None))
    return Watch(
        math.hypot(target.u_mm - ru, target.v_mm - rv),
        upper,
        neighbor,
        which,
        math.hypot(ru, rv),
        len(ref),
        bool(below),
    )


def watch_stop(w: Watch | None, command_mm: float) -> str:
    """보며 밀기의 걸음 뒤(출발 자리로 돌아와 본 장)에 그칠 까닭 (없으면 ""), 위험한 것부터: unseen(과녁이나 기준을 못 봄),
    resisted(위층이 TOWER_MOVE_MM 넘게 과녁과 같이 밀림: 빡빡한 블록), dragged(이웃이 command의 반 넘게 끌림),
    pushed(과녁이 command만큼 감), unsure(기준이 TOWER_MOVE_MM 넘게 움직였는데 층끼리는 그대로: 카메라가 비켜 섰는지 탑이
    통째로 미끄러졌는지 모른다. 더 밀지 않고 안 움직이는 것이 같이 보이는 눈으로 다시 본다)."""
    if w is None:
        return "unseen"
    if w.upper > TOWER_MOVE_MM:
        return "resisted"
    if w.neighbor >= 0.5 * command_mm:
        return "dragged"
    if w.target >= command_mm:
        return "pushed"
    if w.reference > TOWER_MOVE_MM:
        return "unsure"
    return ""


def push_watched(
    layer: int,
    index: int,
    sign: int,
    n: int,
    block: int,
    scene: SceneState,
    push_mm: tuple[float, float, float],
    command_mm: float,
    gap_mm: float,
    reach_mm: float,
    open_mm: float,
    free_mm: float,
    step_mm: float,
    speed_mm_s: float,
    guard_percent: float,
    margins: list[Margin],
    shift_mm: tuple[float, float, float] | None = None,
) -> Steps[TapRecord]:
    """보며 밀기 (2026-12-11 사용자: 톡을 따로 완성하지 않고 밀기의 처음 1 ~ 2 mm로 합친다). 옆 블록(장면 번호 block)의
    그리퍼 톡 자세(손가락이 트윈 끝면 gap_mm 앞, 카메라가 탑 옆면을 본다)에 서서 앞 장을 찍고, 그리퍼는 open_mm 그대로 팔을
    미는 쪽(push_mm, 셀 단위 벡터)으로 처음 free_mm, 그 뒤 step_mm씩 트윈 끝면 너머 reach_mm까지 보낸다. 걸음마다 출발
    자리로 곧게 돌아와 앞 장과 같은 마지막 움직임으로 다시 서서(`stand_again`) 장을 보고(`watch`: 기준 층을 빼면 과녁·이웃이
    민 양이 나온다) `watch_stop`의 까닭이 있으면 그친다. 못 본 걸음 뒤에는 더 가지 않는다. 첫 걸음 뒤는 앞 걸음까지 간
    깊이를 지킴이 없이, 새로 미는 step만 지킴이 직선(안전 그물)으로 간다. 마지막 걸음 장이 뗀 뒤 장이다. shift_mm은 톡
    자세에 선 뒤 더 옮겨 설 트윈 고침이다."""
    view = tap_view(layer, index, sign)
    yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
    moved = yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
    start = moved.tcp
    if shift_mm is not None and math.hypot(*shift_mm) > 0.05:
        if start is None:
            raise ValueError(f"{view}의 끝점을 모른다: 트윈 옮김만큼 옮겨 설 수 없다")
        start = _offset(start, shift_mm)
        yield from ask(PathTo(to=ToPose(pose=start), precise=True), Moved)
    if start is None:
        raise ValueError(f"{view}의 끝점을 모른다: 미는 쪽으로 곧게 갈 수 없다")
    layers = scene_layers(scene)
    allowed = [Contact(part="fingers", other=slot_name(layer, index))]
    back = Line(to=start, margins=margins, allowed=allowed, exit_to=start)

    def at(depth: float) -> Pose:
        return _offset(start, (push_mm[0] * depth, push_mm[1] * depth, push_mm[2] * depth))

    before = yield from ask(Look(view=view, what="before", scene=scene), Seen)
    steps: list[TapStep] = []
    try:
        reached = 0.0
        for k, depth in enumerate(_ladder(0.0, gap_mm + reach_mm, free_mm, step_mm)):
            tripped = False
            if k == 0:  # 끝면에 닿지 않을 거리
                yield from ask(
                    Line(to=at(depth), speed_mm_s=speed_mm_s, margins=margins, exit_to=start), Moved
                )
            else:
                if reached > 0.0:  # 앞 걸음까지 이미 가 본 깊이는 지킴이 없이
                    yield from ask(
                        Line(
                            to=at(reached),
                            speed_mm_s=speed_mm_s,
                            allowed=allowed,
                            margins=margins,
                            exit_to=start,
                        ),
                        Moved,
                    )
                done = yield from ask(
                    GuardedLine(
                        to=at(depth),
                        speed_mm_s=speed_mm_s,
                        load_change_percent=guard_percent,
                        allowed=allowed,
                        margins=margins,
                        exit_to=start,
                    ),
                    Guarded,
                )
                tripped = done.tripped
            reached = depth
            # 출발 자리로 돌아와 앞 장과 같은 카메라 자리에서 본다: 민 채로 보면 카메라가 탑 옆면을 비스듬히 보며 같이
            # 움직여 장 안의 자리마다 옮김이 달라, 가만있는 과녁도 움직인 것으로 읽혔다 (C7 가짜 리허설, 10 mm 갈 때 0.9 mm)
            yield from stand_again(back, start)
            seen = yield from ask(Look(view=view, what="change", scene=scene), Seen)
            aligned = "unaligned" not in seen.warnings
            steps.append(
                TapStep(
                    finger_mm=depth,
                    blocked=tripped,
                    t_ms=seen.t_ms,
                    aligned=aligned,
                    moves=seen.moves,
                )
            )
            w = watch(seen.moves, layers, block) if aligned else None
            if tripped or watch_stop(w, command_mm):
                break
    except Stopped:
        raise  # 보호 정지: 판 도구가 쉬는 자세로 보내고 토크를 끈다
    except Exception:
        # 길이 막혔거나 장을 못 받았다: 출발 자리로 곧게 나온 뒤 올린다 (흐름이 실패한 시도로 남기고 이어 간다)
        yield from ask(back, Moved)
        raise
    after = yield from ask(Look(view=view, what="change", scene=scene), Seen)
    record = TapRecord(
        n=n,
        block=block,
        slot=Slot.model_validate({"layer": layer, "index": index}),
        sign=1 if sign > 0 else -1,
        method="arm",
        command_mm=command_mm,
        gap_mm=gap_mm,
        finger_mm=max((s.finger_mm for s in steps), default=0.0),
        camera=after.camera,
        still=bool(before.still),
        t_before=before.t_ms,
        steps=steps,
        t_after=after.t_ms,
        after=after.moves,
        scene=scene,
        shift_mm=None if shift_mm is None else list(shift_mm),
    )
    yield from ask(record, Noted)
    return record


MIN_STEP_MM = 0.5
"""정책에 묻는 보며 밀기에서 한 걸음의 가장 작은 깊이 [mm] ([tap] step_mm과 같다)"""


def push_reading(w: Watch | None) -> PushReading:
    """걸음 장의 읽기(`watch`)를 2층 밀기 걸음 정책이 받는 꼴로. 못 맞춘 장이나 과녁·기준이 안 보인 장은 못 읽은 것이다."""
    if w is None:
        return PushReading()
    return PushReading(
        target_mm=w.target,
        upper_mm=w.upper,
        neighbor_mm=w.neighbor,
        reference_mm=w.reference,
        target_seen=True,
        seen=True,
    )


@dataclass(frozen=True)
class Stand:
    """정책에 묻는 보며 밀기의 출발: 톡 자세(트윈 옮김만큼 옮긴 자리)와 거기서 찍은 앞 장."""

    view: str
    start: Pose
    before: Seen
    shift_mm: tuple[float, float, float] | None = None


def leave_stand(
    at: Pose,
    push_mm: tuple[float, float, float],
    leave_mm: float,
    margins: list[Margin],
    allowed: list[Contact] | None = None,
) -> Steps[None]:
    """톡 자세(at)에서 미는 쪽(push_mm, 셀의 단위 벡터) 반대로 leave_mm 곧게 물러난다 (at과 같은 직선 위면 어디서든). 그리퍼
    톡 자세는 그리퍼가 미는 쪽으로 벌어지는 자세라(horibot studies/jenga.py `tap_pose`), 그 자리에서 그리퍼를 더 벌리면 미는
    손가락이 끝면 줄(과녁, 옆 블록, 위아래 층 블록의 옆면)로 들어간다: 12-12 리허설에서 보며 밀기 뒤 다음 블록의 밀기가 톡
    자세에 선 채 그리퍼를 32에서 58 mm로 벌려 손가락이 과녁 안으로 7 mm 들어갔다 (실물이면 지킴이 없이 민다). 보며 밀기는
    톡 자세를 떠날 때 늘 여기까지 물러나, 다음 솜씨가 그리퍼를 벌려도 되는 자리에 둔다 (밀기 길의 standoff와 같은 몫).
    곧게 못 나오면 길을 찾아 대기 자세로 간다."""
    away = _offset(at, (-push_mm[0] * leave_mm, -push_mm[1] * leave_mm, -push_mm[2] * leave_mm))
    try:
        yield from ask(Line(to=away, margins=margins, allowed=allowed or [], exit_to=away), Moved)
    except Blocked:
        yield from ask(PathTo(to=Named(name=WAIT)), Moved)


def watched_stand(
    layer: int,
    index: int,
    sign: int,
    scene: SceneState,
    open_mm: float,
    shift_mm: tuple[float, float, float] | None = None,
    *,
    base: Pose | None = None,
    push_mm: tuple[float, float, float] | None = None,
    leave_mm: float = 0.0,
    margins: list[Margin] | None = None,
) -> Steps[Stand]:
    """그리퍼를 open_mm으로 하고 옆 블록의 톡 자세(`tap_view`)에 서서(shift_mm은 자세 표를 셈한 뒤 다시 본 장들로 고친
    과녁 자리의 차) 앞 장을 찍는다. 여기까지는 블록에 닿지 않는다: 여기서 막히면 건드리지 않은 것이다 (0003의 2). 톡 자세에
    선 뒤 옮겨 서기가 막히거나 장을 못 받으면 미는 쪽(push_mm) 반대로 leave_mm 물러난 뒤 올린다 (`leave_stand`).

    base(자세 표 톡 자세의 끝점, 로봇 모듈 FK `ToolPoses`)가 있으면 옮겨 서기와 미는 직선을 이것에서 셈한다. 없으면 섰을 때
    잰 끝점이다: 팔이 다 서기 전에 재면 어긋난다 (12-12 리허설 2: 시뮬레이션 팔의 끝점을 2.5 mm 낮게 받아, 옮겨 선 자리에서
    미는 손가락이 아래층 블록과 0.4 mm가 되어 막혔다)."""
    view = tap_view(layer, index, sign)
    yield from ask(Grip(action="move", width_mm=open_mm), Gripped)
    moved = yield from ask(PathTo(to=Named(name=view), precise=True), Moved)
    here = base or moved.tcp
    """팔이 선 톡 자세 (떠날 때 여기서 물러난다)"""
    try:
        start = here
        if shift_mm is not None and math.hypot(*shift_mm) > 0.05:
            if start is None:
                raise ValueError(f"{view}의 끝점을 모른다: 트윈 옮김만큼 옮겨 설 수 없다")
            start = _offset(start, shift_mm)
            yield from ask(PathTo(to=ToPose(pose=start), precise=True), Moved)
            here = start
        if start is None:
            raise ValueError(f"{view}의 끝점을 모른다: 미는 쪽으로 곧게 갈 수 없다")
        before = yield from ask(Look(view=view, what="before", scene=scene), Seen)
    except Stopped:
        raise  # 보호 정지: 판 도구가 쉬는 자세로 보내고 토크를 끈다
    except Exception:
        if here is not None and push_mm is not None:
            yield from leave_stand(here, push_mm, leave_mm, margins or [])
        raise
    return Stand(view=view, start=start, before=before, shift_mm=shift_mm)


PushEnd = Literal["stopped", "reached", "tripped"]
"""정책에 묻는 보며 밀기가 그친 까닭: 정책이 그만이라 했다, 톡 자세에서 갈 수 있는 끝까지 갔다, 지킴이(안전 그물)가
걸렸다"""


@dataclass(frozen=True)
class Pushed:
    record: TapRecord
    end: PushEnd


def push_steps(
    stand: Stand,
    layer: int,
    index: int,
    sign: int,
    n: int,
    block: int,
    scene: SceneState,
    push_mm: tuple[float, float, float],
    gap_mm: float,
    reach_mm: float,
    free_mm: float,
    max_step_mm: float,
    speed_mm_s: float,
    guard_percent: float,
    margins: list[Margin],
    *,
    rules: str,
    must_extract: bool,
    leave_mm: float = 0.0,
) -> Steps[Pushed]:
    """정책에 묻는 보며 밀기 (0007의 1, 2026-12-12 걸음 2). `watched_stand`에 선 뒤 `push_watched`와 같은 길로 밀되, 걸음마다
    그 걸음 장의 읽기(처음 장 대비, 아래층 기준)를 붙여 2층 밀기 걸음 정책에 묻고(`PushStepRequest`) 답한 깊이만큼 더
    민다. 정책이 그만이라 하면 그친다 (꼭 빼야 하는 블록이면 그만을 받지 않고 가장 작은 걸음을 민다). 첫 걸음 free_mm(닿지
    않을 거리)은 묻지 않고 간다: 시뮬레이션 학습도 거기서 처음 묻는다. 한 걸음은 max_step_mm으로, 깊이는 트윈 끝면 너머
    reach_mm로 자른다 (안전 틀, 0007의 8). 지킴이가 걸리면(안전 그물) 그 걸음을 남기고 그친다. 기록의 command_mm은 한
    걸음의 끝(max_step_mm)이다. 걸음마다의 물음과 답은 정책 실행기의 결정 기록에 남는다. 끝나면(막히거나 장을 못 받아
    올릴 때도) 톡 자세에서 leave_mm 물러난다 (`leave_stand`)."""
    view, start, before = stand.view, stand.start, stand.before
    layers = scene_layers(scene)
    allowed = [Contact(part="fingers", other=slot_name(layer, index))]
    back = Line(to=start, margins=margins, allowed=allowed, exit_to=start)
    slot = Slot.model_validate({"layer": layer, "index": index})

    def at(depth: float) -> Pose:
        return _offset(start, (push_mm[0] * depth, push_mm[1] * depth, push_mm[2] * depth))

    end_why: PushEnd = "reached"
    steps: list[TapStep] = []
    readings: list[PushReading] = []
    pushed: list[float] = []
    end = gap_mm + reach_mm
    out = False
    """손가락이 출발 자리를 떠나 있다"""
    try:
        yield from ask(
            Line(to=at(free_mm), speed_mm_s=speed_mm_s, margins=margins, exit_to=start), Moved
        )
        out, reached = True, free_mm
        while reached < end - 1e-9:
            answer = yield from ask(
                PushStepRequest(
                    rules=rules,
                    slot=slot,
                    must_extract=must_extract,
                    middle=index == 0,
                    readings=list(readings),
                    steps_mm=list(pushed),
                    pushed_mm=reached - gap_mm,
                ),
                PushStepAnswer,
            )
            if answer.action == "stop" and not must_extract:
                end_why = "stopped"
                break
            step = MIN_STEP_MM if answer.action == "stop" else answer.step_mm
            depth = min(reached + min(max(step, MIN_STEP_MM), max_step_mm), end)
            if not out:  # 앞 걸음까지 이미 가 본 깊이는 지킴이 없이
                yield from ask(
                    Line(
                        to=at(reached),
                        speed_mm_s=speed_mm_s,
                        allowed=allowed,
                        margins=margins,
                        exit_to=start,
                    ),
                    Moved,
                )
            done = yield from ask(
                GuardedLine(
                    to=at(depth),
                    speed_mm_s=speed_mm_s,
                    load_change_percent=guard_percent,
                    allowed=allowed,
                    margins=margins,
                    exit_to=start,
                ),
                Guarded,
            )
            pushed.append(depth - reached)
            reached = depth
            # 출발 자리로 돌아와 앞 장과 같은 카메라 자리에서 본다 (`push_watched`와 같은 까닭)
            yield from stand_again(back, start)
            out = False
            seen = yield from ask(Look(view=view, what="change", scene=scene), Seen)
            aligned = "unaligned" not in seen.warnings
            steps.append(
                TapStep(
                    finger_mm=depth,
                    blocked=done.tripped,
                    t_ms=seen.t_ms,
                    aligned=aligned,
                    moves=seen.moves,
                )
            )
            readings.append(push_reading(watch(seen.moves, layers, block) if aligned else None))
            if done.tripped:
                end_why = "tripped"
                break
        if out:
            yield from stand_again(back, start)
            out = False
        after = yield from ask(Look(view=view, what="change", scene=scene), Seen)
    except Stopped:
        raise  # 보호 정지: 판 도구가 쉬는 자세로 보내고 토크를 끈다
    except Exception:
        # 길이 막혔거나 장을 못 받았다: 미는 쪽 반대로 곧게(출발 자리를 지나) 물러난 뒤 올린다 (흐름이 실패한 시도로 남기고
        # 이어 간다)
        yield from leave_stand(start, push_mm, leave_mm, margins, allowed)
        raise
    record = TapRecord(
        n=n,
        block=block,
        slot=slot,
        sign=1 if sign > 0 else -1,
        method="arm",
        command_mm=max_step_mm,
        gap_mm=gap_mm,
        finger_mm=max((s.finger_mm for s in steps), default=free_mm),
        camera=after.camera,
        still=bool(before.still),
        t_before=before.t_ms,
        steps=steps,
        t_after=after.t_ms,
        after=after.moves,
        scene=scene,
        shift_mm=None if stand.shift_mm is None else list(stand.shift_mm),
    )
    yield from ask(record, Noted)
    if leave_mm > 0.0:
        yield from leave_stand(start, push_mm, leave_mm, margins)
    return Pushed(record=record, end=end_why)


def tap_arm(
    pusher: Pusher,
    T_block,
    n: int,
    block: int,
    scene: SceneState,
    command_mm: float,
    gap_mm: float,
    reach_mm: float,
    free_mm: float,
    step_mm: float,
    approach_speed_mm_s: float,
    push_speed_mm_s: float,
    guard_percent: float,
) -> Steps[TapRecord]:
    """블록(장면 번호 block, 본 자세 T_block)을 팔로 톡 치고 응답을 기록한다. 손가락은 (본) 끝면 gap_mm 앞에 서서
    처음에 free_mm(닿지 않을 거리, 지킴이 없이), 그 뒤 step_mm씩(지킴이 직선) 더 깊이, 끝면 너머 reach_mm까지 민다."""
    if not 0.0 < free_mm < gap_mm:
        raise ValueError(
            f"첫 걸음 free_mm {free_mm}은 0과 gap_mm {gap_mm} 사이다 (끝면에 닿지 않는다)"
        )
    view = tap_view(pusher.layer, pusher.index, pusher.sign)
    start = -gap_mm * MM
    yield from pusher.approach(T_block, approach_speed_mm_s, until=start)
    home = pusher.tcp(start)
    before = yield from ask(Look(view=view, what="before", scene=scene), Seen)
    steps: list[TapStep] = []
    after = before
    for k, depth in enumerate(_ladder(start, reach_mm * MM, free_mm * MM, step_mm * MM)):
        tripped = False
        if k == 0:
            yield from pusher.go(depth, push_speed_mm_s)  # 닿지 않을 거리
        else:
            yield from pusher.go(pusher.at, push_speed_mm_s)  # 앞 걸음까지 이미 가 본 깊이
            done = yield from pusher.push(depth, push_speed_mm_s, guard_percent)
            tripped = done.tripped
        reached = (pusher.at - start) / MM
        yield from ask(
            Line(to=home, allowed=pusher.fingers, margins=pusher.tower, exit_to=pusher.standoff),
            Moved,
        )
        after = yield from ask(Look(view=view, what="change", scene=scene), Seen)
        aligned = "unaligned" not in after.warnings
        steps.append(
            TapStep(
                finger_mm=max(0.0, reached),
                blocked=tripped,
                t_ms=after.t_ms,
                aligned=aligned,
                moves=after.moves,
            )
        )
        if (
            tripped
            or not aligned
            or _moved(after.moves, block) >= command_mm
            or _others(after.moves, block) >= command_mm
        ):
            break  # 지킴이가 걸렸다, 움직임을 모른다, 과녁이 정한 만큼 갔다, 또는 이웃을 미는 중이다
    yield from pusher.retract()
    record = TapRecord(
        n=n,
        block=block,
        slot=Slot.model_validate({"layer": pusher.layer, "index": pusher.index}),
        sign=1 if pusher.sign > 0 else -1,
        method="arm",
        command_mm=command_mm,
        gap_mm=gap_mm,
        finger_mm=max((s.finger_mm for s in steps), default=0.0),
        camera=after.camera,
        still=bool(before.still),
        t_before=before.t_ms,
        steps=steps,
        t_after=after.t_ms,
        after=after.moves,
        scene=scene,
    )
    yield from ask(record, Noted)
    return record
