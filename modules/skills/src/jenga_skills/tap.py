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

import math

from horilab_msgs import Noted, Pose, Steps, ask
from horilab_robot import Grip, Gripped, Line, Margin, Moved, Named, PathTo, Stopped, ToPose
from jenga_msgs import BlockMove, Look, SceneState, Seen, Slot, TapRecord, TapStep
from jenga_skills.names import tap_view
from jenga_skills.push import MM, Pusher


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
            steps.append(
                TapStep(
                    finger_mm=max(0.0, (gripped.width_mm - open_mm) / 2),
                    blocked=held,
                    t_ms=seen.t_ms,
                    aligned=aligned,
                    moves=seen.moves,
                )
            )
            if (
                held
                or not aligned
                or _moved(seen.moves, block) >= command_mm
                or _others(seen.moves, block) >= command_mm
            ):
                break  # 막혀 섰다 (아주 빡빡하다), 움직임을 모른다, 과녁이 정한 만큼 갔다, 또는 이웃을 미는 중이다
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
