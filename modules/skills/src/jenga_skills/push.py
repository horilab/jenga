"""밀기 (0003의 3): 손가락 하나로 블록 끝을 민다.

직전에 본 블록 자세로 끝점을 셈한다 → 손가락을 다 벌리고 → 출발 자세(자세 표)로 정밀하게 가서 → 끝면 앞(30 mm)으로 곧게
고쳐 서고 → 끝면까지 다가간다 (여기서 손가락이 끝면에 닿아 한 시도다) → 지킴이 있는 직선으로 정한 깊이까지 민다. 빠르기,
더듬기 길이, 지킴이 기준과 계속·그만은 게임이 2층 정책에 묻는다. 나가는 직선은 늘 끝면 앞으로 거꾸로다 (0002의 3).

미는 손가락이 어느 쪽에 올지(side)는 출발 자세에 선 도구 x로 정한다: 표의 출발 자세가 설계 검토에서 고른 손목이다.

- 출발 자세에 정밀하게 서기가 막히면(움직이기 전에 답이 온다) 그냥 간다: 정밀하게 서기는 곧게 다가가는 몫을 붙여, 낮은
  층은 그 몫에서 손목 몸통이 책상 안전 평면에 걸린다 (2026-12-09 리허설, 4층). 뒤의 곧은 고쳐 서기가 자리를 맞춘다.
- 끝면에 닿은 뒤로는 탑 묶음의 여유를 줄인다 (`[push]`의 tower_margin_mm): 깊이 밀면 그리퍼가 위아래 층에 장면의
  여유보다 가까이 온다. 닿으면 지킴이가 세운다.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose, Steps, ask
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
)
from jenga_skills.names import TOWER, push_start
from jenga_tower import (
    JengaParams,
    T_block_push,
    TowerGeometry,
    default_side,
    push_frame,
    side_toward,
)

MM = 1e-3


@dataclass
class Pusher:
    """블록 하나를 미는 일. `approach`로 끝면에 닿은 뒤 `push`로 민다."""

    params: JengaParams
    geom: TowerGeometry
    layer: int
    index: int
    sign: int
    """미는 쪽: 층의 길이 방향 × sign"""
    name: str
    """장면에서 미는 블록의 이름"""
    frame: NDArray[np.float64] = field(default_factory=lambda: np.eye(4))
    side: int = 1
    at: float = 0.0
    """손가락 끝이 처음 끝면에서 들어간 깊이 [m]"""

    def tcp(self, s: float) -> Pose:
        """손가락 끝이 처음 끝면에서 s [m] 들어간 도구 끝점 자세."""
        return Pose.from_matrix(self.frame @ T_block_push(self.params, s, self.side))

    @property
    def standoff(self) -> Pose:
        return self.tcp(-self.params.push.standoff)

    @property
    def fingers(self) -> list[Contact]:
        return [Contact(part="fingers", other=self.name)]

    @property
    def tower(self) -> list[Margin]:
        """끝면에 닿은 뒤의 탑 묶음 여유."""
        return [Margin(other=TOWER, mm=self.params.push.tower_margin / MM)]

    def approach(
        self, T_block: NDArray[np.float64], speed_mm_s: float, until: float = 0.0
    ) -> Steps[None]:
        """본 블록(T_block)의 끝면까지 다가간다. 끝나면 손가락이 끝면에 닿아 있다. until [m] < 0이면 끝면 그만큼 앞에
        선다 (톡: 본 자세가 틀려도 닿지 않게)."""
        self.frame = push_frame(self.geom, self.layer, self.sign, T_block)
        yield from ask(Grip(action="move", width_mm=self.params.push.open / MM), Gripped)
        start = Named(name=push_start(self.layer, self.index, self.sign))
        try:
            moved = yield from ask(PathTo(to=start, precise=True), Moved)
        except Blocked:
            moved = yield from ask(PathTo(to=start), Moved)
        if moved.tcp is None:
            self.side = default_side(self.index, self.sign)
        else:
            self.side = side_toward(self.frame, moved.tcp.to_matrix()[:3, 0])
        standoff = self.standoff
        yield from ask(Line(to=standoff, allowed=self.fingers, exit_to=standoff), Moved)
        yield from ask(
            Line(
                to=self.tcp(until),
                speed_mm_s=speed_mm_s,
                allowed=self.fingers,
                margins=self.tower,
                exit_to=standoff,
            ),
            Moved,
        )
        self.at = until

    def push(self, depth: float, speed_mm_s: float, guard_percent: float) -> Steps[Guarded]:
        """지킴이 있는 직선으로 손가락 끝을 처음 끝면에서 depth [m]까지 민다."""
        done = yield from ask(
            GuardedLine(
                to=self.tcp(depth),
                speed_mm_s=speed_mm_s,
                load_change_percent=guard_percent,
                allowed=self.fingers,
                margins=self.tower,
                exit_to=self.standoff,
            ),
            Guarded,
        )
        self.at = max(self.at, self._depth(done.tcp))
        return done

    def go(self, depth: float, speed_mm_s: float) -> Steps[None]:
        """지킴이 없는 직선으로 손가락 끝을 처음 끝면에서 depth [m]까지 보낸다. 끝면에 닿지 않을 거리나 이미 가 본
        깊이에만 쓴다 (톡)."""
        moved = yield from ask(
            Line(
                to=self.tcp(depth),
                speed_mm_s=speed_mm_s,
                allowed=self.fingers,
                margins=self.tower,
                exit_to=self.standoff,
            ),
            Moved,
        )
        self.at = max(self.at, depth if moved.tcp is None else self._depth(moved.tcp))

    def _depth(self, tcp: Pose) -> float:
        """도구 끝점 자세 tcp일 때 손가락 끝이 처음 끝면에서 들어간 깊이 [m]."""
        start = self.frame @ T_block_push(self.params, 0.0, self.side)
        return float((tcp.to_matrix()[:3, 3] - start[:3, 3]) @ self.frame[:3, 0])

    def back_off(self) -> Steps[None]:
        """지킴이에 선 뒤 손가락의 힘을 푼다: 조금 물러난다."""
        back = self.tcp(max(0.0, self.at - self.params.push.back_off))
        yield from ask(
            Line(to=back, allowed=self.fingers, margins=self.tower, exit_to=self.standoff), Moved
        )

    def retract(self) -> Steps[None]:
        """끝면 앞으로 곧게 나온다."""
        standoff = self.standoff
        yield from ask(
            Line(to=standoff, allowed=self.fingers, margins=self.tower, exit_to=standoff), Moved
        )

    @property
    def pushed_mm(self) -> float:
        """끝면에 닿은 뒤 민 거리 [mm]."""
        return self.at / MM
