"""한두 곳에서 보고 이어 가기 (갈래 007, 2026-12-22): 실물 판마다 둘러보기와 자세 옮기기에 3 ~ 4분을 쓰던 것을 없앤다.

12-12 ~ 12-22 실물 판 열 개의 기록에서 본 것:
- 아홉 곳을 도는 데 125초가 들었는데, 탑 자리는 거의 둘레/03 한 곳의 블록으로 정해졌다 (그 한 곳으로 푼 자리가 아홉 곳과 2.1 mm·1.7° 안).
- 탑 자리를 옮긴 뒤 표의 자세 100여 개를 하나하나 길까지 보느라 팔이 선 채 46 ~ 83초가 갔다. 판이 쓰는 자세는 그 가운데 열이 안 된다.

그래서:
1. 한 곳에서 볼 때마다 탑 자리를 두 방법으로 푼다: 인식 모델의 블록(`locate_tower`)과 깊이 장(`tower_depth`). 둘이 맞으면 거기서 그만
   본다. 안 맞거나 못 보면 다음 자리로 간다. 끝내 인식이 못 찾으면 깊이로 푼 자리로 간다. 탑은 90°마다 같은 꼴이라, 층의 방향은 자리를
   풀기에 모자란 블록들이라도 그 길이 방향으로 정한다 (`layer_way`).
2. 나온 블록은 깊이로 안다 (`Out`). 판 처음(`hunting`)에는 두 곳에서 본다: 어느 쪽으로 나온 블록이든 둘 가운데 하나에는 보인다.
3. 자세는 쓰기 직전에 그것만 본다 (`secure`): 물어 빼서 위에 놓기까지를 움직이지 않고 해 보고, 안 되는 자세는 빼고 다음 것을 본다.
4. 도구를 돌려준 뒤에는 한 곳의 깊이 장만 본다: 같은 자리에서 앞에 푼 탑 자리와 견주므로, 자리마다 다르게 틀리는 것(2 ~ 5 mm)이 빠진다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import tower_depth as td  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import tower_turn as tt  # pyright: ignore[reportMissingImports]
from dry_run import grab_steps, place_steps  # pyright: ignore[reportMissingImports]
from numpy.typing import NDArray
from tower_place import (  # pyright: ignore[reportMissingImports]
    NEED_MM,
    REAL_THICKNESS_MM,
    ToolGame,
    layer_of,
    level,
    pull_at,
)

from horilab_msgs import Pose, Steps, ask
from horilab_robot import Blocked, ChainStep, Done, Joints, Margin, Moved, Named, PathTo
from jenga_game.game import PLACE_DEG, PLACE_MM
from jenga_msgs import Block, Look, PlaceTower, Seen, TowerPlaced, TowerState
from jenga_skills import TOUR_MARGINS, TOWER, LookFailed, Reach, look
from jenga_skills.names import grab_start, place_start, slot_name
from jenga_skills.scene import game_scene, stale_tower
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
from jenga_tower.locate import UPRIGHT, Located
from jenga_tower.params import JengaParams, TowerPlace
from jenga_tower.state import height_layers
from jenga_tower.top import TopSpot, box_of, depth_inside, footprint, hull

F = NDArray[np.float64]
MM = 1e-3
VIEWS = ("03", "04", "01", "05", "08", "06", "02", "07")
"""보는 차례: 둘레/03은 실물 판 열 개에서 블록이 늘 가장 많이 보인 곳(6 ~ 9개), 둘레/04는 03에서 안 보이는 두 쪽이 보이는 곳이다"""
FACING_VIEWS = ("03", "06", "02", "08", "04", "05", "01", "07")
"""사람과 번갈아 둘 때 보는 차례: 새 층이 두 층 넘게 쌓이면 13층의 가장자리가 가려, 바로 위에서 보는 곳(04, 05)에서는 탑 자리가 안 풀린다 (가짜 깊이
216장: 두 층이 차면 열둘 가운데 06·02는 열둘, 03은 아홉, 08은 셋이 풀리고 01·04·05·07은 하나도 안 풀림)"""
AGREE_MM, AGREE_DEG = 6.0, 4.0
"""두 방법으로 푼 탑 자리가 이 안이면 맞은 것이다 (실물 판 열 개의 둘레/03·04: 4.9 mm·3.1° 안)"""
BUMPED_MM, BUMPED_DEG = 4.0, 1.5
"""같은 곳에서 다시 본 탑이 앞에 본 것보다 이보다 옮겨졌으면 다시 다 둘러본다. 안이면 믿던 자리를 그대로 쓴다 (12-12·13 실물 아홉
판: 네 곳으로 찾은 자리는 0.8 mm·0.5° 안으로 되풀이되고, 게임은 2 mm·0.7° 안의 차를 고치지 않는다)"""
SEEN_MM = 2.0
"""깊이로 잰 나온 길이의 틀림 (12-05 실물 사진: 40 mm를 40 ~ 41로 읽음). 짧은 것은 길을 볼 때(`secure`) 걸러진다"""
OUT_MM = 38.0
"""아직 안 민 블록은 이만큼 밀려 나온 것으로 두고 무는 길을 본다"""
SAME_MM = 15.0
"""탑 위의 두 자리가 이 안이면 같은 블록이다"""
STANDS_MM = 3.0
"""블록을 뺀 뒤 위층들의 무게 중심이 받치는 곳의 가장자리에서 이만큼은 안에 있어야 뺀다: 블록의 자리를 1 ~ 5 mm 틀리게 안다"""
STEADY = 1.0
"""`steadiness`가 이보다 크면 걱정하지 않는다: 갓 쌓은 탑의 가운데 블록들은 1.9 ~ 5.9다"""
SHAKY = 0.2
"""`steadiness`가 이보다 작은 블록은 밀지 않는다: 위 무게를 셋이 나눠 진 블록이면 밀려 나오기 전에 탑이 넘어간다"""
LOST_LOOKS = 3
"""사람 차례 뒤 이만큼 보고도 탑을 못 찾으면 무너진 것으로 보고 그만 둘러본다"""
LUMP_MM = 6.0
"""사람이 두고 난 뒤 탑을 덮는 덩어리는 눕혀 얹은 블록 하나보다 이만큼 더 높다"""
SIDE_ROOM_MM = 20.0
"""옆에서 보러 가는 길은 탑에서 이만큼 떨어져 간다: 팔은 9 mm까지 틀리게 섰고, 사람이 놓은 블록은 몇 mm 틀리게 안다"""


WAY_SURE = 0.5
"""블록들이 말하는 층의 방향 (`layer_way`)이 이보다 뚜렷할 때만 믿던 방향을 뒤집는다: 믿음 0.3짜리 블록 둘쯤이다"""


def layer_way(blocks: Iterable[Block], place: TowerPlace) -> float:
    """본 블록들이 말하는 층의 방향: 홀수 층이 place의 방향으로 길게 누웠으면 +, 90° 돌아 있으면 −. 블록마다 인식이 믿는 만큼 센다."""
    total = 0.0
    for b in blocks:
        T = b.pose.to_matrix()
        if abs(T[2, 2]) < UPRIGHT or (layer := layer_of(T)) < 1:
            continue
        turn = math.atan2(T[1, 0], T[0, 0]) - place.yaw
        total += b.confidence * math.cos(2.0 * turn) * (1.0 if layer % 2 else -1.0)
    return total


def off_by(a: td.Place, b: td.Place) -> tuple[float, float]:
    """두 자리의 차 (거리 [mm], 각 [°])."""
    return math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm), abs(a.yaw_deg - b.yaw_deg)


@dataclass(frozen=True)
class Bearing:
    """한 층이 위를 받치는 것."""

    layer: int
    base: F
    """받치는 곳의 둘레 [m]"""
    over: F
    """그 위 모든 블록의 무게 중심 [m]"""
    count: int
    """그 위 블록 수"""

    @property
    def inside_mm(self) -> float:
        """무게 중심이 받치는 곳의 가장자리에서 안으로 들어온 깊이. 0보다 작으면 넘어간다."""
        return depth_inside(self.base, self.over) / MM

    def inside_along_mm(self, along: F) -> float:
        """along(길이 1) 앞뒤로 가장자리까지의 거리 가운데 짧은 것. 밖이면 음수다."""
        short = math.inf
        for a, b in zip(self.base, np.roll(self.base, -1, axis=0), strict=True):
            edge = b - a
            if (length := float(np.linalg.norm(edge))) < 1e-9:
                continue
            inward = np.array([-edge[1], edge[0]]) / length
            depth, lean = float(inward @ (self.over - a)), abs(float(inward @ along))
            if depth < 0.0:
                return depth / MM
            if lean > 1e-6:
                short = min(short, depth / lean)
        return short / MM


def bearings(
    state: TowerState,
    params: JengaParams,
    without: tuple[int, int] | None = None,
    added: Sequence[F] = (),
) -> list[Bearing]:
    """탑의 층들이 위를 받치는 것, 아래층부터 맨 위층까지. without: 빼 볼 자리, added: 위에 더 놓아 볼 블록의 가운데 [m]."""
    layers: dict[int, list[F]] = {}
    weights: list[tuple[int, F]] = []
    for block in state.slots:
        if block.slot is None or block.slot.key() == without:
            continue
        T = block.pose.to_matrix()
        layers.setdefault(block.slot.layer, []).append(footprint(box_of(T, params)))
        weights.append((block.slot.layer, T[:2, 3]))
    top = max(layers, default=0)
    weights += [(top + 1, b.pose.to_matrix()[:2, 3]) for b in state.top]
    weights += [(top + 1, np.asarray(xy, dtype=np.float64)) for xy in added]
    found = []
    for layer in range(1, top + 1):
        over = [xy for k, xy in weights if k > layer]
        if over:
            feet = layers.get(layer)
            base = hull(np.vstack(feet)) if feet else np.empty((0, 2))
            found.append(Bearing(layer, base, np.mean(over, axis=0), len(over)))
    return found


def stands_without(state: TowerState, params: JengaParams, key: tuple[int, int]) -> float:
    """탑에서 그 자리의 블록을 빼면 얼마나 넉넉히 서 있는가 [mm]: 그 층과 아래층 가운데 가장 아슬아슬한 층의 `inside_mm`. 위층은 그것을 빼도
    그대로라 세지 않는다."""
    found = (b.inside_mm for b in bearings(state, params, key) if b.layer <= key[0])
    return min(found, default=math.inf)


def stands_with(state: TowerState, params: JengaParams, at: F) -> float:
    """at [m]에 블록 하나를 더 얹으면 탑이 얼마나 넉넉히 서 있는가 [mm]."""
    return min((b.inside_mm for b in bearings(state, params, added=[at])), default=math.inf)


def steadiness(state: TowerState, params: JengaParams, key: tuple[int, int]) -> float:
    """그 블록을 밀 때 탑이 넘어가지 않는 넉넉함: 위 무게의 이만큼을 그 블록이 지고 있어도 밀려 나오고 탑은 서 있다 (1이면 다 지고 있어도 된다).
    미는 힘은 진 무게 × 마찰 × 두 면이고, 아래의 층마다 그 힘이 그 층 위로 떨어진 높이만큼 위를 넘어뜨리려 한다."""
    T = next((b.pose.to_matrix() for b in state.slots if b.slot and b.slot.key() == key), None)
    if T is None:
        return 0.0
    along = T[:2, 0] / np.linalg.norm(T[:2, 0])
    piles = bearings(state, params)
    carried_most = next((b.count for b in piles if b.layer == key[0]), 0)
    if carried_most == 0:
        return math.inf
    push = 2.0 * params.sim.friction * carried_most
    return min(
        (
            b.count * b.inside_along_mm(along) / (push * (key[0] - b.layer - 0.5) * td.LAYER_MM)
            for b in piles
            if b.layer < key[0]
        ),
        default=math.inf,
    )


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
    forms: Callable[[str], Iterator[Pose | None]] | None = None
    """그 이름의 자세로 서는 팔 꼴들을 차례로 넣으며 그때의 도구 끝점을 낸다 (돌림판: `tower_table.OnTable`). 없으면 지금 것 하나다"""
    hunting = True
    """참이면 두 곳에서 본다: 사람이 밀어 둔 블록이 있는지 찾는다"""
    facing = False
    """사람과 번갈아 두는 중이다: 위에 쌓인 블록의 윗면으로도 탑 높이를 안다"""
    lost = False
    """마지막으로 둘러보며 탑을 못 찾았다"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.outs: dict[tuple[int, int], td.Out] = {}
        """마지막 보기에서 깊이로 찾은, 나와 있는 블록"""
        self.depth_at: dict[str, td.Place] = {}
        """보기 자세 → 거기서 마지막으로 깊이로 푼 탑 자리"""
        self.stacked: float | None = None
        """마지막 깊이 장에서 센, 탑 위에 놓인 블록 수"""
        self.clouds: list[tuple[F, F, td.Place]] = []
        self.cloud_views: list[str] = []
        """마지막 보기의 깊이 장들: (점들, 카메라 자리, 거기서 푼 탑 자리)"""
        self.theirs = tt.Turned()
        """이번 사람 차례에 바뀐 것 (`their_move`가 볼 때마다 더한다)"""
        self.their_ends: list[tt.End] = []
        self.fell: list[Pose] = []
        """위에 놓았다고 믿었는데 마지막 보기에서 그 자리에 없던 블록 (떨어졌다)"""
        self.secured: set[tuple[str, int]] = set()
        """탑이 지금 그대로일 때 되는 것을 확인한 (자세, 블록이 나온 길이 [mm])"""
        self.secured_for: object = None

    # ---- 보기 ----

    def views(self) -> list[str]:
        """볼 차례의 보기 자세: 둘레(VIEWS나 FACING_VIEWS 차례), 마지막에 맨 위."""
        first = FACING_VIEWS if self.facing else VIEWS

        def order(view: str) -> int:
            n = view.rsplit("/", 1)[-1]
            return first.index(n) if n in first else len(first)

        top = self.reach.top_view_for(height_layers(self.geom, self.p, self.state))
        return sorted(self.reach.tour, key=order) + ([] if top is None else [top])

    def depth_look(self, view: str, camera: Pose | None, guess: TowerPlace) -> td.Place | None:
        """선 자리의 깊이 장으로 탑 자리를 풀고, 나온 블록과 위에 놓인 블록을 적어 둔다."""
        cloud = self.cloud(view, camera)
        if cloud is None:
            return None
        return self.read_depth(view, *cloud, guess)

    def read_depth(self, view: str, points: F, eye: F, guess: TowerPlace) -> td.Place | None:
        place = self.fit(points, eye, guess)
        if place is None:
            self.say(f"{view}: 깊이 장에서 탑을 못 찾았다")
            return None
        self.depth_at[view] = place
        for out in td.sticking_out(points, place, self.geom.layers):
            self.outs[(out.layer, out.index)] = out
        self.stacked = td.on_top(points, place, self.geom.layers)
        self.clouds.append((points, eye, place))
        self.cloud_views.append(view)
        return place

    def way_of(self, blocks: list[Block]) -> TowerPlace:
        """인식이 탑 자리를 못 풀었을 때의 어림: 믿던 자리에, 층의 방향은 본 블록들을 따른다."""
        place = self.p.tower
        if (way := layer_way(blocks, place)) > -WAY_SURE:
            return place
        self.say(f"층이 믿던 것과 90° 돌아 누워 있다 (블록 {len(blocks)}개, {way:+.1f})")
        return replace(place, yaw=place.yaw + math.pi / 2.0)

    def read_again(self, guess: TowerPlace) -> list[td.Place]:
        """층의 방향이 앞의 것과 90° 다르게 나왔다: 앞에 본 깊이 장들의 탑 자리와 나온 블록을 그 방향으로 다시 푼다."""
        kept = list(zip(self.cloud_views, self.clouds, strict=True))
        self.outs, self.clouds, self.cloud_views = {}, [], []
        places = [self.read_depth(view, points, eye, guess) for view, (points, eye, _) in kept]
        return [p for p in places if p is not None]

    def fit(self, points: F, eye: F, guess: TowerPlace) -> td.Place | None:
        near = (guess.center[0] / MM, guess.center[1] / MM, math.degrees(guess.yaw))
        above = self.levels() + 1 if self.facing else 0
        return td.fit_place(points, eye, near, self.geom.layers, above=above)

    def levels(self) -> int:
        """처음 탑 위에 쌓인 층 수."""
        tops = [layer_of(b.pose.to_matrix()) for b in self.state.top]
        return max([self.geom.layers, *tops]) - self.geom.layers

    def look_around(self) -> Steps[TowerState]:
        """한 곳씩 보며, 두 방법으로 푼 탑 자리가 맞거나 앞에 본 그대로면(`still`) 그만 본다 (`_Game.look_around`와 같은 일을 한다: 탑이
        믿는 자리에서 벗어났으면 탑 자리와 응용 자세를 옮긴다)."""
        margins = TOUR_MARGINS if self.tower_scene else None
        self.outs, self.clouds, self.cloud_views = {}, [], []
        blocks: list[Block] = []
        way = self.p.tower.yaw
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
            guess = self.way_of(blocks) if found is None else found.place
            if math.cos(2.0 * (guess.yaw - way)) < 0.0:
                depths = self.read_again(guess)
            way = guess.yaw
            before = self.depth_at.get(view)
            place = self.depth_look(view, seen.camera, guess)
            if place is not None:
                depths.append(place)
            fits = found is not None and place is not None and self.agree(found.place, place)
            still = not fits and self.still(found, place, before)
            self.say(
                f"{view.split('/', 1)[-1]}: 블록 {len(seen.blocks)}개, 인식 {self.told(found)},"
                f" 깊이 {'못 풂' if place is None else f'({place.x_mm:.1f}, {place.y_mm:.1f}) {place.yaw_deg:.2f}°'}"
                f"{' (앞에 여기서 본 그대로다)' if still else ''}"
            )
            sure = fits or still or (found is None and self.settled(depths))
            if sure and looked >= (2 if self.hunting else 1):
                break
            if (self.facing or self.depth_at) and looked >= LOST_LOOKS and not depths:
                break  # 앞에 깊이로 풀리던 탑이다: 더 돌아도 여기보다 못 읽는다
        if not looked and last is not None:
            raise last
        if found is None and depths:
            found = self.from_depth(depths)
        self.lost = found is None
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

    @staticmethod
    def settled(depths: list[td.Place]) -> bool:
        """깊이로 푼 자리가 둘 이상이고 서로 맞는다: 인식이 탑을 못 찾아도 더 돌지 않는다."""
        if len(depths) < 2:
            return False
        x, y, yaw = np.array([[d.x_mm, d.y_mm, d.yaw_deg] for d in depths]).T
        return bool(math.hypot(np.ptp(x), np.ptp(y)) <= AGREE_MM and np.ptp(yaw) <= AGREE_DEG)

    def still(self, found: Located | None, now: td.Place | None, before: td.Place | None) -> bool:
        """탑이 앞에 본 그대로다: 깊이로 푼 자리가 앞에 같은 곳에서 푼 것과 같고, 인식한 자리도 (찾았으면) 믿는 탑과 같다. 팔이 틀리게 서면 두
        방법은 볼 때마다 같은 만큼 서로 다르다: 한 번 다 둘러본 뒤에는 더 봐도 같다."""
        if now is None or before is None:
            return False
        off, turn = off_by(before, now)
        if found is None:
            return off <= BUMPED_MM and turn <= BUMPED_DEG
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
        self.secured.clear()  # 막힌 꼴을 바꿔 넣어 둔 것이 처음 것으로 돌아갔다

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
                td.is_there(points, place, T, self.geom.layers) for points, _, place in self.clouds
            }
            if False in seen and True not in seen:
                self.fell.append(block.pose)
                where = [round(v) for v in block.pose.xyz_mm]
                self.say(f"위에 놓은 블록이 그 자리에 없다: 떨어졌다 ({where} mm)")
            else:
                kept.append(block)
        self.clouds, self.cloud_views = [], []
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

    # ---- 사람이 둔 수 ----

    def human_turn(self) -> Steps[None]:
        """탑을 덮는 덩어리를 사람이 블록 하나를 눕혀 얹은 높이까지만 높인다: 그 위로 남는 만큼 늘 보던 자리(둘레/03)가 막혀 빙 둘러보게
        된다."""
        yield from super().human_turn()
        layers = self.geom.layers + self.levels()
        high = (layers + 1) * REAL_THICKNESS_MM + LUMP_MM - layers * self.p.block.thickness / MM
        scene = replace(self.p.scene, stale_above=high * MM)
        yield from ask(stale_tower(self.geom, replace(self.p, scene=scene), layers), Done)

    def give_turn(self) -> None:
        """사람에게 차례를 넘긴다: 앞 차례에 본 것을 잊는다."""
        self.facing, self.theirs, self.their_ends = True, tt.Turned(), []

    def their_move(self, sides: Iterable[tuple[str, Sequence[float]]]) -> Steps[tt.Turned]:
        """사람이 두고 난 탑을 본다. 위에서 보는 한 곳에서 탑 자리와 나온 블록과 위의 새 블록을, 옆에서 낮게 보는 자리(sides: 이름과 관절
        각)에서 빈자리를 읽는다. 하나를 빼서 위에 놓은 것이 또렷하면 거기서 그치고, 세 쪽을 다 보고도 옆에서 하나도 못 읽었으면 그다음
        자리(같은 쪽의 다른 높이와 거리)도 본다. 위의 새 블록은 바로 믿는 탑과 장면에 넣고, 뺀 자리는 `take_in`이 뺀다. 거듭 부르면 앞에
        본 것에 더한다."""
        there = self.state.slot_keys()
        self.hunting = False  # 나온 블록은 옆에서 볼 때도 보인다
        seen = yield from self.look_around()
        clouds = list(self.clouds)
        if self.lost:
            self.theirs.lost = True
            return self.theirs
        self.theirs.lost = False
        new = self.new_tops(clouds, seen.top)
        # 빈 줄 아는 자리에 인식이 블록을 보았다고 해도 다시 넣지 않는다: 사람은 빈자리에 도로 끼우지 않는다
        slots = [b for b in seen.slots if b.slot is not None and b.slot.key() in there]
        yield from self.accept(seen.model_copy(update={"top": [], "slots": slots}))
        tops = [*self.state.top, *map(self.top_block, new)]
        self.state = self.state.model_copy(update={"top": tops})
        yield from ask(game_scene(self.state, self.p), Done)
        laid = [*self.theirs.laid, *new]
        for cloud in clouds:
            self.their_ends += self.ends_in(*cloud)
        self.theirs = tt.turned(there, self.their_ends, set(self.outs), laid)
        read = 0
        for k, (name, q_deg) in enumerate(sides):
            if self.theirs.clear or (read and k >= len(tt.SIDES_DEG)):
                break
            shot = yield from self.side_look(name, q_deg)
            if shot is None:
                continue
            read += 1
            for out in td.sticking_out(shot[0], shot[2], self.geom.layers):
                self.outs[(out.layer, out.index)] = out
            self.their_ends += self.ends_in(*shot)
            self.theirs = tt.turned(there, self.their_ends, set(self.outs), laid)
            self.say(f"{name}: {self.theirs.told()}")
        if self.outs:
            yield from self.put_outs()
        now = self.theirs
        if not now.gone and len(now.laid) == len(now.unread) == 1:
            now.gone, now.unread = now.unread, []  # 새 블록은 모르는 자리 하나에서 나왔다
        # 인식은 위가 무너져도 남은 아래층으로 탑 자리를 낸다: 깊이로 탑이 어디서도 안 풀렸으면 탑이 그대로 선 것이 아니다. 위에서 풀렸으면
        # 옆에서 한 곳도 못 읽었어도 서 있다
        self.theirs.lost = not (clouds or read)
        return self.theirs

    def take_in(self, gone: Iterable[tuple[int, int]]) -> Steps[None]:
        """사람이 뺀 자리를 믿는 탑과 장면에서 뺀다."""
        out = set(gone)
        slots = [b for b in self.state.slots if b.slot is None or b.slot.key() not in out]
        self.state = self.state.model_copy(update={"slots": slots})
        for key in out:
            self.outs.pop(key, None)
        yield from ask(game_scene(self.state, self.p), Done)

    def ends_in(self, points: F, eye: F, place: td.Place) -> list[tt.End]:
        """그 장에 보인 끝면마다 블록이 있는지."""
        every = set(self.geom.slots())
        gone = (every - self.state.slot_keys()) | set(self.outs)
        return tt.ends(points, eye, place, self.geom.layers, gone)

    def side_look(self, name: str, q_deg: Sequence[float]) -> Steps[tuple[F, F, td.Place] | None]:
        """옆에서 낮게 보는 자리에 서서 깊이 장을 찍고 탑 자리를 푼다. 못 가거나 못 풀면 None이다."""
        camera: Pose | None = None
        try:
            to = Joints(q_deg=[float(q) for q in q_deg])
            room = [Margin(other=TOWER, mm=SIDE_ROOM_MM)]
            yield from ask(PathTo(to=to, precise=True, margins=room), Moved)
            seen = yield from ask(Look(view=name, what="whole"), Seen)
            camera = seen.camera
        except Blocked as error:
            self.report.look_errors.append(f"{name}: {error}")
            self.say(f"{name}: 못 간다 ({error})")
            return None
        except LookFailed as error:  # 책상으로 바로잡지 못한 카메라 자세로 본다
            self.report.look_errors.append(f"{name}: {error}")
        cloud = self.cloud(name, camera)
        if cloud is None:
            return None
        place = self.fit(*cloud, self.p.tower)
        if place is None:
            self.say(f"{name}: 깊이 장에서 탑을 못 찾았다")
            return None
        return *cloud, place

    def tower_frame(self) -> F:
        """탑 좌표에서 셀로 [m]."""
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 3] = self.geom.axis(1), self.geom.across(1), self.geom.center
        return T

    def at_tower(self, pose: Pose) -> tt.Top:
        """탑 위 블록의 자리를 탑에 견준 것으로."""
        T = np.linalg.inv(self.tower_frame()) @ pose.to_matrix()
        thick = self.p.block.thickness
        level = round(float(T[2, 3] + self.geom.center[2]) / thick + 0.5) - self.geom.layers
        yaw = math.degrees(math.atan2(T[1, 0], T[0, 0]))
        return tt.Top(level, float(T[0, 3]) / MM, float(T[1, 3]) / MM, yaw)

    def top_block(self, top: tt.Top) -> Block:
        """그 자리에 누운 블록."""
        T = self.tower_frame()
        a = math.radians(top.yaw_deg)
        turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        T[:3, 3] += T[:3, :2] @ np.array([top.x_mm, top.y_mm]) * MM
        T[:3, :2] = T[:3, :2] @ turn
        flat = level(T, self.geom.layers + top.level)
        return Block(pose=Pose.from_matrix(flat), confidence=1.0)

    def new_tops(self, clouds: Iterable[tuple[F, F, td.Place]], read: list[Block]) -> list[tt.Top]:
        """위에 새로 놓인 블록: 깊이로 찾고, 깊이가 못 봤으면 인식이 본 것(read)으로 안다."""
        known = [self.at_tower(b.pose) for b in self.state.top]
        found: list[tt.Top] = []

        def fresh(top: tt.Top, near: Iterable[tt.Top]) -> bool:
            return not any(
                t.level == top.level and math.hypot(t.x_mm - top.x_mm, t.y_mm - top.y_mm) < SAME_MM
                for t in near
            )

        for points, eye, place in clouds:
            for top in tt.laid(points, eye, place, known):
                if fresh(top, found):
                    found.append(top)
        if not found:
            for block in read:
                top = self.at_tower(block.pose)
                if top.level >= 1 and fresh(top, [*known, *found]):
                    found.append(top)
        return found

    def stands_without(self, key: tuple[int, int]) -> float:
        """그 블록을 빼면 탑이 얼마나 넉넉히 서 있는가 [mm] (`stands_without`)."""
        return stands_without(self.state, self.p, key)

    def steadiness(self, key: tuple[int, int]) -> float:
        """그 블록을 밀 때 탑이 넘어가지 않는 넉넉함 (`steadiness`)."""
        return steadiness(self.state, self.p, key)

    def room(self, spot: TopSpot) -> float:
        """그 자리에 놓았을 때 놓은 블록과 그 아래 탑 가운데 더 아슬아슬한 쪽의 여유 [m]."""
        return min(spot.margin, stands_with(self.state, self.p, spot.T_block[:2, 3]) * MM)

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

    def each_form(self, name: str, dry: Callable[[Pose | None], str]) -> str:
        """그 이름의 자세로 서는 팔 꼴마다 해 본다: 되는 것이 있으면 그것을 넣어 두고 빈 글이다. 꼴이 바뀌면 손의 방향도 바뀔 수 있다."""
        was = self.tcps.get(name)
        why: list[str] = []
        for tcp in iter([was]) if self.forms is None else self.forms(name):
            if tcp is not None:
                self.tcps[name] = tcp
            bad = dry(tcp)
            if not bad:
                self._spots = None
                return ""
            if bad not in why:
                why.append(bad)
        if was is not None:
            self.tcps[name] = was
        return " / ".join(why) or "그 모양으로 설 관절 각이 없다"

    def check(self, name: str, out: float, dry: Callable[[Pose | None], str]) -> bool:
        key = (name, round(out))
        if key in self.secured:
            return True
        why = self.each_form(name, dry)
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
        name = slot_name(layer, index)

        def bite(tcp: Pose | None, eta: int, grab: str) -> str:
            tool_x = None if tcp is None else tcp.to_matrix()[:3, 0]
            held = self.expected_held(layer, index, sign, eta, T)
            if not any(self.place_options(held, eta)):
                return "그 손 방향으로 놓을 자리가 없다"
            return self.dry_grab(
                grab, grab_steps(params, self.geom, layer, sign, eta, T, tool_x, name)
            )

        def lay(tcp: Pose | None, spot: TopSpot, held: F, start: str) -> str:
            known = None if tcp is None else place_steps(self.p, spot, held, tcp)
            hover, steps = (None, []) if known is None else known
            return self.dry_place(start, hover, steps)

        for eta in sorted((1, -1), key=lambda e: not self.sees_tower(layer, index, sign, e)):
            while (sign, eta) in self.ways(layer, index):
                grab = grab_start(layer, index, sign, eta)
                if not self.check(grab, out, partial(bite, eta=eta, grab=grab)):
                    break
                held = self.expected_held(layer, index, sign, eta, T)
                option = next(iter(self.place_options(held, eta)), None)
                if option is None:
                    break
                spot, e = option
                start = place_start(spot.layer, spot.index, spot.sign, e)
                if self.check(start, out, partial(lay, spot=spot, held=held, start=start)):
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
            if only is not None:
                self.outs.pop(only, None)
            now = self.depth_look(view, None, self.place_of(before))
            if now is None:
                continue
            shift = off_by(before, now)
            if only is None or only in self.outs:
                break
        if shift is not None and self.outs:
            yield from self.put_outs()
        return shift

    def standing(self, unseen: bool = True) -> Steps[bool | None]:
        """탑이 아직 서 있나: 앞에 깊이로 풀리던 자리들에서 다시 본다. 위층까지 서 있어야 풀린다 (`td.fit_place`). 어디서도 못 찍었으면 무너졌는지
        모르는 것이라 서 있다고 본다. 무너진 낌새가 있던 뒤에는 (unseen이 거짓) 서 있는 것을 보지 못했으면 없다고 본다."""
        margins = TOUR_MARGINS if self.tower_scene else []
        looked = 0
        for view in [v for v in self.views() if v in self.depth_at][:LOST_LOOKS]:
            try:
                yield from ask(PathTo(to=Named(name=view), precise=True, margins=margins), Moved)
            except Blocked as error:
                self.report.look_errors.append(f"탑이 섰나 보기 {view}: {error}")
                continue
            cloud = self.cloud(view, None)
            if cloud is None:
                continue
            looked += 1
            if self.fit(*cloud, self.place_of(self.depth_at[view])) is not None:
                self.say(f"{view}: 탑은 서 있다")
                return True
        self.lost = looked > 0 or not unseen
        if self.lost:
            self.say(f"앞에 탑이 보이던 {looked}곳에서 봐도 탑이 없다")
        return not self.lost

    def place_of(self, at: td.Place) -> TowerPlace:
        return TowerPlace(
            center=(at.x_mm * MM, at.y_mm * MM),
            yaw=math.radians(at.yaw_deg),
            layers=self.geom.layers,
        )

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
