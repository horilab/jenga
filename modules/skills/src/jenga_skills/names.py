"""젠가가 쓰는 이름: 응용 자세(`jenga/…`, horibot 0050의 6)와 장면의 묶음·물체 (0003의 3). 책상은 로봇 포트의
`DESK`다.

자세 표(`params/poses.json`, `jenga_msgs.PoseTable`)는 horibot 세션이 내고, 젠가는 판을 준비할 때 표의 자세를 이
이름으로 넣는다 (0003의 3). 로봇이 할 수 있는 것(밀 수 있는 자리와 쪽, 나온 끝을 무는 법, 탑 위에 놓는 자리)은 표에 있는
이름으로 안다 (`Reach`). 층은 두 자리, 자리는 `-1`·`0`·`+1`, 쪽(sign, eta, 끝면)은 `+`·`-`로 쓴다.

| 이름 | 자세 |
|---|---|
| `jenga/대기` | 대기 자세 |
| `jenga/보기/집는자리` | 집는 자리를 보는 자세 |
| `jenga/보기/위/{층}` | 탑이 그 층 높이일 때 맨 위를 보는 자세 (쌓는 동안과 판 중, 탑 위에 놓는 가장 높은 층까지) |
| `jenga/보기/둘레/{번호}` | 다시 보기: 탑 네 면을 돌며 모든 층의 블록과 탑 둘레 책상을 보는 자세, 도는 차례대로 |
| `jenga/보기/끝면/{층}/{자리}/{면}` | 그 자리 블록의 면(층의 길이 방향 × 면) 쪽 끝면을 보는 자세: 밀기 전과 나온 끝 |
| `jenga/쌓기/{층}/{자리}` | 처음 쌓기에서 그 자리에 놓으러 다가가기 시작하는 곳 |
| `jenga/밀기/{층}/{자리}/{sign}` | 그 자리 블록을 층의 길이 방향 × sign 쪽으로 밀기 시작하는 곳 (끝면 앞 30 mm) |
| `jenga/잡기/{층}/{자리}/{sign}/옆{eta}` | sign 쪽으로 나온 끝을 옆에서 물러 가기 시작하는 곳 (도구 축 eta) |
| `jenga/놓기/{층}/{자리}/{sign}/{eta}` | 옆에서 문 블록을 그 층의 자리에 sign 쪽으로 내밀어 놓기 시작하는 곳 (도구 축 eta) |
| `jenga/톡/{층}/{자리}/{sign}` | 그 자리 블록을 sign 쪽으로 그리퍼 톡 하는 자세: 손가락 바깥 면이 끝면 6 mm 앞, 열림 32 mm (2026-12-10) |
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

WAIT = "jenga/대기"
"""대기 자세 (0001의 사람 차례, 0002의 2)"""
PICK_VIEW = "jenga/보기/집는자리"
"""집는 자리를 보는 자세"""

TOWER = "jenga/탑"
"""장면의 탑 묶음: 보기가 끝나면 통째로 바꾼다"""
PICK_AREA = "jenga/집는자리"
"""장면의 집는 자리 묶음"""

_INDEX = {-1: "-1", 0: "0", 1: "+1"}
_SIGN = {-1: "-", 1: "+"}
_INDEX_OF = {v: k for k, v in _INDEX.items()}
_SIGN_OF = {v: k for k, v in _SIGN.items()}


def top_view(layer: int) -> str:
    """탑이 layer층일 때 맨 위를 보는 자세."""
    return f"jenga/보기/위/{layer:02d}"


def tour_view(n: int) -> str:
    """다시 보기에서 n번째로 도는 보는 자세."""
    return f"jenga/보기/둘레/{n:02d}"


def end_view(layer: int, index: int, face: int) -> str:
    """자리 (layer, index) 블록의 face 쪽 끝면을 보는 자세."""
    return f"jenga/보기/끝면/{layer:02d}/{_INDEX[index]}/{_SIGN[face]}"


def tap_view(layer: int, index: int, sign: int) -> str:
    """그리퍼 톡 자세의 이름이자, 톡의 앞 장과 뒤 장을 잇는 보기 이름. 팔 톡은 끝면에 닿은 자세에서 보므로 이 이름이
    자세 표에 없어도 보기 이름으로 쓴다."""
    return f"jenga/톡/{layer:02d}/{_INDEX[index]}/{_SIGN[sign]}"


def stack_start(layer: int, index: int) -> str:
    """처음 쌓기에서 자리 (layer, index)에 놓으러 가는 출발 자세 (다가가기 시작하는 곳)."""
    return f"jenga/쌓기/{layer:02d}/{_INDEX[index]}"


def push_start(layer: int, index: int, sign: int) -> str:
    """자리 (layer, index)의 블록을 sign 쪽으로 밀기 시작하는 자세."""
    return f"jenga/밀기/{layer:02d}/{_INDEX[index]}/{_SIGN[sign]}"


def grab_start(layer: int, index: int, sign: int, eta: int) -> str:
    """sign 쪽으로 나온 끝을 도구 축 eta로 옆에서 물러 가기 시작하는 자세."""
    return f"jenga/잡기/{layer:02d}/{_INDEX[index]}/{_SIGN[sign]}/옆{_SIGN[eta]}"


def place_start(layer: int, index: int, sign: int, eta: int) -> str:
    """옆에서 문 블록을 탑 위 (layer, index)에 sign 쪽으로 내밀어 놓기 시작하는 자세."""
    return f"jenga/놓기/{layer:02d}/{_INDEX[index]}/{_SIGN[sign]}/{_SIGN[eta]}"


def slot_name(layer: int, index: int) -> str:
    """탑 묶음에서 자리의 블록."""
    return f"{TOWER}/{layer:02d}/{_INDEX[index]}"


def top_name(n: int) -> str:
    """탑 묶음에서 탑 위의 n번째 블록."""
    return f"{TOWER}/위/{n}"


def fallen_name(n: int) -> str:
    """탑 묶음에서 탑에서 떨어진 n번째 블록."""
    return f"{TOWER}/떨어진/{n}"


def pick_name(i: int) -> str:
    """집는 자리 묶음에서 i번째로 본 블록."""
    return f"{PICK_AREA}/{i}"


_L = r"(\d{2})"
_I = r"(-1|0|\+1)"
_S = r"([+-])"
_PATTERNS = {
    "fixed": re.compile(r"jenga/(대기|보기/집는자리)"),
    "top": re.compile(rf"jenga/보기/위/{_L}"),
    "tour": re.compile(r"jenga/보기/둘레/(\d{2})"),
    "end": re.compile(rf"jenga/보기/끝면/{_L}/{_I}/{_S}"),
    "stack": re.compile(rf"jenga/쌓기/{_L}/{_I}"),
    "push": re.compile(rf"jenga/밀기/{_L}/{_I}/{_S}"),
    "grab": re.compile(rf"jenga/잡기/{_L}/{_I}/{_S}/옆{_S}"),
    "place": re.compile(rf"jenga/놓기/{_L}/{_I}/{_S}/{_S}"),
    "tap": re.compile(rf"jenga/톡/{_L}/{_I}/{_S}"),
}


def pose_kind(name: str) -> str | None:
    """자세 이름의 꼴: fixed, top, tour, end, stack, push, grab, place, tap 가운데 하나. 모르는 꼴이면 None이다."""
    return next((k for k, p in _PATTERNS.items() if p.fullmatch(name) is not None), None)


@dataclass(frozen=True)
class Reach:
    """자세 표의 이름에서 읽은, 로봇이 할 수 있는 것 (0003의 3)."""

    push: frozenset[tuple[int, int, int]]
    """(층, 자리, sign)"""
    grab: frozenset[tuple[int, int, int, int]]
    """(층, 자리, sign, eta)"""
    place: frozenset[tuple[int, int, int, int]]
    """(층, 자리, sign, eta)"""
    ends: frozenset[tuple[int, int, int]]
    """끝면 보는 자세 (층, 자리, 면)"""
    tops: frozenset[int]
    """맨 위를 보는 자세의 층"""
    tour: tuple[str, ...]
    """다시 보기의 보는 자세, 도는 차례대로"""
    taps: frozenset[tuple[int, int, int]] = frozenset()
    """그리퍼 톡 자세 (층, 자리, sign). 없는 블록은 팔 톡(밀기 자세)으로 친다"""
    names: frozenset[str] = frozenset()
    """읽은 자세 이름 전부 (탑 자리를 옮긴 뒤 다시 읽을 때 쓴다)"""

    @classmethod
    def from_names(cls, names: Iterable[str]) -> "Reach":
        """자세 이름들에서 읽는다. 꼴을 모르는 `jenga/` 이름이 있으면 ValueError다 (표와 이름 약속이 어긋났다)."""
        names = list(names)
        push: set[tuple[int, int, int]] = set()
        grab: set[tuple[int, int, int, int]] = set()
        place: set[tuple[int, int, int, int]] = set()
        ends: set[tuple[int, int, int]] = set()
        tops: set[int] = set()
        tour: list[tuple[int, str]] = []
        taps: set[tuple[int, int, int]] = set()
        for name in names:
            kind, m = next(
                ((k, m) for k, p in _PATTERNS.items() if (m := p.fullmatch(name)) is not None),
                (None, None),
            )
            if kind is None or m is None:
                raise ValueError(f"자세 이름의 꼴을 모른다: {name!r} (jenga_skills.names)")
            g = m.groups()
            if kind == "top":
                tops.add(int(g[0]))
            elif kind == "tour":
                tour.append((int(g[0]), name))
            elif kind == "end":
                ends.add((int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]]))
            elif kind == "push":
                push.add((int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]]))
            elif kind == "grab":
                grab.add((int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]], _SIGN_OF[g[3]]))
            elif kind == "place":
                place.add((int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]], _SIGN_OF[g[3]]))
            elif kind == "tap":
                taps.add((int(g[0]), _INDEX_OF[g[1]], _SIGN_OF[g[2]]))
        return cls(
            push=frozenset(push),
            grab=frozenset(grab),
            place=frozenset(place),
            ends=frozenset(ends),
            tops=frozenset(tops),
            tour=tuple(name for _, name in sorted(tour)),
            taps=frozenset(taps),
            names=frozenset(names),
        )

    def ways(self, layer: int, index: int) -> list[tuple[int, int]]:
        """자리를 빼는 법 (미는 sign, 무는 eta): 밀기와 옆에서 물기가 다 있는 것."""
        return [
            (sign, eta)
            for sign in (1, -1)
            if (layer, index, sign) in self.push
            for eta in (1, -1)
            if (layer, index, sign, eta) in self.grab
        ]

    def removable(self) -> set[tuple[int, int]]:
        """로봇이 빼는 자세가 있는 자리 (규칙 엔진의 reachable)."""
        return {(layer, index) for layer, index, _ in self.push if self.ways(layer, index)}

    def can_place(self, eta: int) -> Callable[[int, int, int], bool]:
        """도구 축 eta로 문 블록을 (층, 자리, sign)에 놓는 자세가 있는지."""
        return lambda layer, index, sign: (layer, index, sign, eta) in self.place

    def top_view_for(self, layer: int) -> str | None:
        """탑이 layer층 높이일 때 맨 위를 볼 자세: 같은 층이 없으면 가장 가까운 층. 하나도 없으면 None이다."""
        if not self.tops:
            return None
        return top_view(min(self.tops, key=lambda k: (abs(k - layer), -k)))
