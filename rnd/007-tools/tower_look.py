"""한두 곳에서 보고 이어 가기 (갈래 007, 2026-12-22): 실물 판마다 둘러보기와 자세 옮기기에 3 ~ 4분을 쓰던 것을 없앤다.

12-12 ~ 12-22 실물 판 열 개의 기록에서 본 것:
- 아홉 곳을 도는 데 125초가 들었는데, 탑 자리는 거의 둘레/03 한 곳의 블록으로 정해졌다 (그 한 곳으로 푼 자리가 아홉 곳과 2.1 mm·1.7° 안).
- 탑 자리를 옮긴 뒤 표의 자세 100여 개를 하나하나 길까지 보느라 팔이 선 채 46 ~ 83초가 갔다. 판이 쓰는 자세는 그 가운데 열이 안 된다.

그래서:
1. 한 곳에서 볼 때마다 탑 자리를 두 방법으로 푼다: 인식 모델의 블록(`locate_tower`)과 깊이 장(`tower_depth`). 둘이 맞으면 거기서 그만
   본다. 안 맞거나 못 보면 다음 자리로 간다. 끝내 인식이 못 찾으면 깊이로 푼 자리로 간다 (층의 방향은 믿던 것).
2. 나온 블록은 깊이로 안다 (`Out`). 판 처음(`hunting`)에는 두 곳에서 본다: 어느 쪽으로 나온 블록이든 둘 가운데 하나에는 보인다.
3. 자세는 쓰기 직전에 그것만 본다 (`secure`): 물어 빼서 위에 놓기까지를 움직이지 않고 해 보고, 안 되는 자세는 빼고 다음 것을 본다.
4. 도구를 돌려준 뒤에는 한 곳의 깊이 장만 본다: 같은 자리에서 앞에 푼 탑 자리와 견주므로, 자리마다 다르게 틀리는 것(2 ~ 5 mm)이 빠진다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
from dry_run import grab_steps, place_steps  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray
from tower_place import (  # pyright: ignore[reportMissingImports]
    NEED_MM,
    ToolGame,
    level,
    pull_at,
)

from horilab_msgs import Pose, Steps, ask
from horilab_robot import Blocked, ChainStep, Done, Moved, Named, PathTo
from jenga_game.game import PLACE_DEG, PLACE_MM
from jenga_msgs import Block, PlaceTower, TowerPlaced, TowerState
from jenga_skills import TOUR_MARGINS, LookFailed, Reach, look
from jenga_skills.names import grab_start, place_start, slot_name
from jenga_skills.scene import game_scene
from jenga_tower import (
    TowerGeometry,
    believe,
    carried,
    carry_state,
    locate_tower,
    moved,
    moved_by,
    observe,
    tower_state,
)
from jenga_tower.locate import Located
from jenga_tower.params import TowerPlace
from jenga_tower.state import height_layers

F = NDArray[np.float64]
MM = 1e-3
VIEWS = ("03", "04", "01", "05", "08", "06", "02", "07")
"""보는 차례: 둘레/03은 실물 판 열 개에서 블록이 늘 가장 많이 보인 곳(6 ~ 9개), 둘레/04는 03에서 안 보이는 두 쪽이 보이는 곳이다"""
AGREE_MM, AGREE_DEG = 6.0, 4.0
"""두 방법으로 푼 탑 자리가 이 안이면 맞은 것이다 (실물 판 열 개의 둘레/03·04: 4.9 mm·3.1° 안)"""
BUMPED_MM, BUMPED_DEG = 4.0, 1.5
"""같은 곳에서 다시 본 탑이 앞에 본 것보다 이보다 옮겨졌으면 다시 다 둘러본다. 안이면 믿던 자리를 그대로 쓴다 (12-12·13 실물 아홉
판: 네 곳으로 찾은 자리는 0.8 mm·0.5° 안으로 되풀이되고, 게임은 2 mm·0.7° 안의 차를 고치지 않는다)"""
SEEN_MM = 2.0
"""깊이로 잰 나온 길이의 틀림 (12-05 실물 사진: 40 mm를 40 ~ 41로 읽음). 짧은 것은 길을 볼 때(`secure`) 걸러진다"""
OUT_MM = 38.0
"""아직 안 민 블록은 이만큼 밀려 나온 것으로 두고 무는 길을 본다"""


def off_by(a: td.Place, b: td.Place) -> tuple[float, float]:
    """두 자리의 차 (거리 [mm], 각 [°])."""
    return math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm), abs(a.yaw_deg - b.yaw_deg)


class QuickGame(ToolGame):
    """한두 곳에서 보고 이어 가는 게임."""

    cloud: Callable[[str, Pose | None], tuple[F, F] | None] = staticmethod(
        lambda view, camera: None
    )
    """지금 선 자리에서 찍은 깊이 장의 (점들, 카메라 자리) [mm, 셀]. 찍을 수 없으면 None이다. camera는 인식이 책상으로 바로잡은 카메라
    자세다 (있으면 그것을 쓴다)"""
    dry_grab: Callable[[str, list[ChainStep]], str] = staticmethod(lambda name, steps: "")
    """그 이름의 물기 출발 자세까지 길이 있고 거기서 걸음들을 다 지나는지 움직이지 않고 본다: 되면 빈 글, 안 되면 까닭"""
    dry_place: Callable[[str, Pose | None, list[ChainStep]], str] = staticmethod(
        lambda name, hover, steps: ""
    )
    """든 채로 그 이름의 놓기 출발 자세 위(hover)까지 가서 걸음들을 다 지나는지 (같다)"""
    hunting = True
    """참이면 두 곳에서 본다: 사람이 밀어 둔 블록이 있는지 찾는다"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.outs: dict[tuple[int, int], td.Out] = {}
        """마지막 보기에서 깊이로 찾은, 나와 있는 블록"""
        self.depth_at: dict[str, td.Place] = {}
        """보기 자세 → 거기서 마지막으로 깊이로 푼 탑 자리"""
        self.stacked: float | None = None
        """마지막 깊이 장에서 센, 탑 위에 놓인 블록 수"""
        self.clouds: list[tuple[F, td.Place]] = []
        """마지막 보기의 깊이 장들: (점들, 거기서 푼 탑 자리)"""
        self.fell: list[Pose] = []
        """위에 놓았다고 믿었는데 마지막 보기에서 그 자리에 없던 블록 (떨어졌다)"""
        self.secured: set[tuple[str, int]] = set()
        """탑이 지금 그대로일 때 되는 것을 확인한 (자세, 블록이 나온 길이 [mm])"""
        self.secured_for: object = None

    # ---- 보기 ----

    def views(self) -> list[str]:
        """볼 차례의 보기 자세: 둘레(VIEWS 차례), 마지막에 맨 위."""

        def order(view: str) -> int:
            n = view.rsplit("/", 1)[-1]
            return VIEWS.index(n) if n in VIEWS else len(VIEWS)

        top = self.reach.top_view_for(height_layers(self.geom, self.p, self.state))
        return sorted(self.reach.tour, key=order) + ([] if top is None else [top])

    def depth_look(self, view: str, camera: Pose | None, guess: TowerPlace) -> td.Place | None:
        """선 자리의 깊이 장으로 탑 자리를 풀고, 나온 블록과 위에 놓인 블록을 적어 둔다."""
        cloud = self.cloud(view, camera)
        if cloud is None:
            return None
        points, eye = cloud
        near = (guess.center[0] / MM, guess.center[1] / MM, math.degrees(guess.yaw))
        place = td.fit_place(points, eye, near, self.geom.layers)
        if place is None:
            self.say(f"{view}: 깊이 장에서 탑을 못 찾았다")
            return None
        self.depth_at[view] = place
        for out in td.sticking_out(points, place, self.geom.layers):
            self.outs[(out.layer, out.index)] = out
        self.stacked = td.on_top(points, place, self.geom.layers)
        self.clouds.append((points, place))
        return place

    def look_around(self) -> Steps[TowerState]:
        """한 곳씩 보며, 두 방법으로 푼 탑 자리가 맞거나 앞에 본 그대로면(`still`) 그만 본다 (`_Game.look_around`와 같은 일을 한다: 탑이
        믿는 자리에서 벗어났으면 탑 자리와 응용 자세를 옮긴다)."""
        margins = TOUR_MARGINS if self.tower_scene else None
        self.outs, self.clouds = {}, []
        blocks: list[Block] = []
        found: Located | None = None
        depths: list[td.Place] = []
        looked, still = 0, False
        last: Exception | None = None
        for view in self.views():
            try:
                seen = yield from look(view, "whole", margins=margins)
            except (Blocked, LookFailed) as error:
                self.report.look_errors.append(f"{view}: {error}")
                last = error
                continue
            looked += 1
            self.t_ms = max(self.t_ms, seen.t_ms)
            blocks.extend(seen.blocks)
            found = locate_tower(self.p, blocks)
            guess = self.p.tower if found is None else found.place
            before = self.depth_at.get(view)
            place = self.depth_look(view, seen.camera, guess)
            if place is not None:
                depths.append(place)
            fits = found is not None and place is not None and self.agree(found.place, place)
            still = not fits and self.still(found, place, before)
            self.say(
                f"{view.split('/', 1)[-1]}: 블록 {len(seen.blocks)}개, 인식 {self.told(found)},"
                f" 깊이 {'못 풂' if place is None else f'({place.x_mm:.1f}, {place.y_mm:.1f}) {place.yaw_deg:.2f}°'}"
                f"{' (서로 다르지만 앞에 여기서 본 그대로다)' if still else ''}"
            )
            if (fits or still) and looked >= (2 if self.hunting else 1):
                break
        if not looked and last is not None:
            raise last
        if found is None and depths:
            found = self.from_depth(depths)
        # 다 보지 않았다: 못 본 자리와 못 본 탑 위 블록은 믿던 그대로 둔다
        self.look_complete, self.last_seen = False, None
        if found is not None and not still:
            yield from self.move_to(found, blocks)
        if not self.tcps:
            yield from self.tool_poses()
        return observe(self.state, tower_state(self.geom, self.p, blocks, self.t_ms))

    @staticmethod
    def told(found: Located | None) -> str:
        if found is None:
            return "못 풂"
        x, y = (v / MM for v in found.place.center)
        return f"({x:.1f}, {y:.1f}) {math.degrees(found.place.yaw):.2f}°"

    @staticmethod
    def agree(a: TowerPlace, b: td.Place) -> bool:
        off = math.hypot(a.center[0] / MM - b.x_mm, a.center[1] / MM - b.y_mm)
        return off <= AGREE_MM and abs(math.degrees(a.yaw) - b.yaw_deg) <= AGREE_DEG

    def still(self, found: Located | None, now: td.Place | None, before: td.Place | None) -> bool:
        """탑이 앞에 본 그대로다: 깊이로 푼 자리가 앞에 같은 곳에서 푼 것과 같고, 인식한 자리도 믿는 탑과 같다. 팔이 틀리게 서면 두 방법은
        볼 때마다 같은 만큼 서로 다르다: 한 번 다 둘러본 뒤에는 더 봐도 같다."""
        if found is None or now is None or before is None:
            return False
        off, turn = off_by(before, now)
        d, angle = moved_by(self.p.tower, found.place)
        return (
            off <= BUMPED_MM
            and turn <= BUMPED_DEG
            and d <= AGREE_MM * MM
            and angle <= math.radians(AGREE_DEG)
        )

    def from_depth(self, depths: list[td.Place]) -> Located:
        """인식이 탑을 못 찾았을 때 깊이로 푼 자리 (보기마다의 가운데 값)."""
        x, y, yaw = np.median(np.array([[d.x_mm, d.y_mm, d.yaw_deg] for d in depths]), axis=0)
        place = TowerPlace(
            center=(float(x) * MM, float(y) * MM),
            yaw=math.radians(float(yaw)),
            layers=self.geom.layers,
        )
        self.say(f"인식이 탑을 못 찾아 깊이로 푼 자리를 쓴다: ({x:.1f}, {y:.1f}) {yaw:.2f}°")
        return Located(place, 0.0, 0, 0, 0, 0.0)

    def move_to(self, found: Located, blocks: list[Block]) -> Steps[None]:
        """탑이 믿는 자리에서 벗어났으면 탑 자리와 응용 자세를 옮긴다."""
        d, turn = moved_by(self.p.tower, found.place)
        if d <= PLACE_MM * MM and turn <= math.radians(PLACE_DEG):
            return
        self.state = carry_state(self.state, carried(self.p.tower, found.place))
        self.p = found.params(self.p)
        self.geom = TowerGeometry(self.p)
        self.report.places.append(found)
        seen = observe(self.state, tower_state(self.geom, self.p, blocks, self.t_ms))
        yield from ask(game_scene(believe(self.state, seen), self.p), Done)
        self.tower_scene = True
        yield from self.fit_poses(found.place)

    def fit_poses(self, place: TowerPlace) -> Steps[None]:
        """응용 자세를 그 탑 자리로 옮긴다."""
        x, y = place.center
        placed = yield from ask(
            PlaceTower(center_mm=[x / MM, y / MM], yaw_deg=math.degrees(place.yaw)), TowerPlaced
        )
        # 탑에 맞춰 옮기지 못한 보기 자세는 표의 자세 그대로 쓴다: 탑이 25 mm 옆에 있어도 거기서 다 보인다 (12-22 실물 판 1의 둘레/03)
        views = [n for n in placed.dropped if n in self.reach.tour]
        self.reach = Reach.from_names([*placed.kept, *views])
        self.tcps = {}
        self._spots = None

    def take_up(self) -> Steps[None]:
        """앞 판이 본 탑을 장면에 넣고, 응용 자세를 그 자리로 옮긴다."""
        yield from super().take_up()
        yield from self.fit_poses(self.p.tower)
        yield from self.tool_poses()
        self.push_by_tool()

    def accept(self, state: TowerState, drop=frozenset(), complete=None) -> Steps[None]:
        yield from super().accept(state, drop, complete)
        if self.outs:
            yield from self.put_outs()
        yield from self.drop_fallen()

    def drop_fallen(self) -> Steps[None]:
        """위에 놓았다고 믿는 블록이 그 자리에 없으면 (떨어졌다) 믿는 탑에서 뺀다. 한 장에서라도 있으면 있는 것이다."""
        self.fell, kept = [], []
        for block in self.state.top:
            T = block.pose.to_matrix()
            seen = {
                td.is_there(points, place, T, self.geom.layers) for points, place in self.clouds
            }
            if False in seen and True not in seen:
                self.fell.append(block.pose)
                where = [round(v) for v in block.pose.xyz_mm]
                self.say(f"위에 놓은 블록이 그 자리에 없다: 떨어졌다 ({where} mm)")
            else:
                kept.append(block)
        self.clouds = []
        if self.fell:
            self.state = self.state.model_copy(update={"top": kept})
            yield from ask(game_scene(self.state, self.p), Done)

    def put_outs(self) -> Steps[None]:
        """깊이로 찾은 나온 블록을 믿는 탑과 장면에 넣는다. 인식이 그 블록을 "떨어진 블록"으로 읽었으면 그것은 같은 블록이다."""
        slots = [
            self.moved_out(b, self.outs[b.slot.key()])
            if b.slot is not None and b.slot.key() in self.outs
            else b
            for b in self.state.slots
        ]
        self.state = self.without_ghosts(self.state.model_copy(update={"slots": slots}))
        yield from ask(game_scene(self.state, self.p), Done)

    def moved_out(self, block: Block, out: td.Out) -> Block:
        """제자리에서 나온 만큼(길이, 옆, 도는 각) 옮긴 블록."""
        T = self.geom.T_cell_slot(out.layer, out.index, out.sign * out.out_mm * MM)
        T[:3, 3] += self.geom.across(out.layer) * out.side_mm * MM
        c, s = math.cos(math.radians(out.turn_deg)), math.sin(math.radians(out.turn_deg))
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
        pose = Pose.from_matrix(level(T, out.layer))
        return block.model_copy(update={"pose": pose, "protrusion_mm": out.sign * out.out_mm})

    def end_turn(self) -> Steps[bool]:
        """놓은 뒤 대기 자세에 들르지 않는다: 다음 보기로 바로 간다 (블록마다 10초)."""
        yield from ()
        return True

    # ---- 나와 있는 블록 ----

    def ready_blocks(self) -> list[tuple[int, int, int]]:
        """이미 나와 있어 도구 없이 뺄 수 있는 블록 (층, 자리, 나온 쪽): 위층부터. 뺄 수 없는 것은 까닭을 말한다."""
        need = NEED_MM
        legal = self.engine.candidates(self.turn, self.state)
        found = []
        for key, out in sorted(self.outs.items(), reverse=True):
            why = ""
            if self.believed(key) is None:
                continue
            if out.out_mm < need - SEEN_MM:
                why = f"{need:.0f} mm는 나와야 문다"
            elif key not in legal:
                why = "규칙이 허락하지 않는 층이다"
            elif not any(s == out.sign for s, _ in self.ways(*key)):
                why = "그쪽으로는 물어서 놓을 자세가 없다"
            self.say(
                f"{key[0]}층 {key[1]:+d}: {'+' if out.sign > 0 else '-'}쪽으로 {out.out_mm:.0f} mm 나와 있다"
                f"{f' ({why})' if why else ''}"
            )
            if not why:
                found.append((*key, out.sign))
        return found

    # ---- 쓸 자세만 길까지 보기 ----

    def lose_poses(self, names: Iterable[str]) -> None:
        """못 가는 자세를 이 탑 자리에서 뺀다."""
        gone = set(names)
        if not gone:
            return
        push = self.reach.push  # 미는 것은 도구라 손가락으로 미는 자세와 상관없다
        self.reach = replace(Reach.from_names(self.reach.names - gone), push=push)
        self.tcps = {k: v for k, v in self.tcps.items() if k not in gone}
        self._spots = None

    def check(self, name: str, out: float, dry: Callable[[], str]) -> bool:
        key = (name, round(out))
        if key in self.secured:
            return True
        why = dry()
        if why:
            self.say(f"{name.removeprefix('jenga/')}: 지금 탑에서는 안 된다 ({why})")
            self.lose_poses([name])
            return False
        self.secured.add(key)
        return True

    def secure(self, layer: int, index: int, sign: int, pushed: bool = True) -> bool:
        """이 블록을 sign 쪽에서 물어 빼 위에 놓기까지를 움직이지 않고 해 본다 (`dry_run`): 되는 길이 하나는 있어야 참이다. 안 되는
        자세는 이 탑 자리에서 뺀다. pushed가 참이면 도구로 다 민 다음을 보고, 거짓이면 지금 나온 만큼으로 본다 (사람이 짧게 밀어 둔 블록은
        그리퍼가 아래층에 걸린다). 거짓으로 봐서 안 되면 자세는 그대로 둔다: 더 밀면 되는 것이다."""
        before = self.reach, self.tcps
        out = self.out_mm(layer, index, sign)
        if self.secure_at(layer, index, sign, max(OUT_MM, out) if pushed else out):
            return True
        if not pushed:
            self.reach, self.tcps = before
            self._spots = None
        return False

    def secure_at(self, layer: int, index: int, sign: int, out: float) -> bool:
        """out [mm] 나와 있을 때."""
        now = (self.p.tower, tuple(tuple(b.pose.xyz_mm) for b in self.state.top))
        if now != self.secured_for:
            self.secured, self.secured_for = set(), now
        T = self.believed((layer, index))
        if T is None:
            return False
        T = moved(T, self.geom.axis(layer) * (sign * (out - self.out_mm(layer, index, sign)) * MM))
        params = pull_at(self.p, out)
        for eta in (1, -1):
            while (sign, eta) in self.ways(layer, index):
                grab = grab_start(layer, index, sign, eta)
                tcp = self.tcps.get(grab)
                tool_x = None if tcp is None else tcp.to_matrix()[:3, 0]
                name = slot_name(layer, index)
                steps = grab_steps(params, self.geom, layer, sign, eta, T, tool_x, name)
                if not self.check(grab, out, lambda g=grab, s=steps: self.dry_grab(g, s)):
                    break
                held = self.expected_held(layer, index, sign, eta, T)
                spot, e = next(iter(self.place_options(held, eta)))
                start = place_start(spot.layer, spot.index, spot.sign, e)
                tcp = self.tcps.get(start)
                known = None if tcp is None else place_steps(self.p, spot, held, tcp)
                hover, steps = (None, []) if known is None else known
                if self.check(
                    start, out, lambda n=start, h=hover, s=steps: self.dry_place(n, h, s)
                ):
                    return True
        return False

    # ---- 민 뒤, 못 문 뒤 다시 보기 ----

    def glance(self, only: tuple[int, int] | None = None) -> Steps[tuple[float, float] | None]:
        """깊이 장 하나만 찍어, 같은 자리에서 앞에 푼 탑 자리에서 얼마나 옮겨졌는지 본다: (거리 [mm], 각 [°]). 나온 블록도 다시 재어 믿는
        탑에 넣는다. only가 있으면 그 블록이 보일 때까지 자리를 바꾼다. 볼 수 없으면 None이다."""
        margins = TOUR_MARGINS if self.tower_scene else []
        shift: tuple[float, float] | None = None
        known = [v for v in self.views() if v in self.depth_at]
        for view in known:
            before = self.depth_at[view]
            try:
                yield from ask(PathTo(to=Named(name=view), precise=True, margins=margins), Moved)
            except Blocked as error:
                self.report.look_errors.append(f"다시 보기 {view}: {error}")
                continue
            guess = TowerPlace(
                center=(before.x_mm * MM, before.y_mm * MM),
                yaw=math.radians(before.yaw_deg),
                layers=self.geom.layers,
            )
            if only is not None:
                self.outs.pop(only, None)
            now = self.depth_look(view, None, guess)
            if now is None:
                continue
            shift = off_by(before, now)
            if only is None or only in self.outs:
                break
        if shift is not None and self.outs:
            yield from self.put_outs()
        return shift

    def recheck(self) -> Steps[tuple[float, float] | None]:
        shift = yield from self.glance()
        if shift is not None:
            return shift
        return (yield from super().recheck())

    def look_again(self, key: tuple[int, int], sign: int) -> Steps[F | None]:
        """못 문 뒤: 깊이 장으로 나온 끝을 다시 재고, 거기서 안 보이면 인식으로 본다."""
        yield from self.glance(only=key)
        out = self.outs.get(key)
        if out is not None and out.sign == sign:
            self.report.looks_again.append(
                f"{key[0]}층 {key[1]:+d}: 깊이로 나옴 {out.out_mm:.1f}, 옆 {out.side_mm:+.1f} mm"
            )
            return self.believed(key)
        return (yield from super().look_again(key, sign))
