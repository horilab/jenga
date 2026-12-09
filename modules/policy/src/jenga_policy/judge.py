"""판단 v0 (0007의 10, 0003의 9의 걸음 2): 목표 자리를 채우려면 지금 무엇을 할지. 계산만 한다.

- 후보: 장면 블록마다 집어 놓기, 보는 자세마다 다시 보기, 사람에게 맡기기.
- 집어 놓기의 앞 조건: 꼴이 홈이 위이거나 기댐, 탑에 쌓인 블록이 아님, 있음 믿음 0.5 넘음, 흐름이 낸 집기 가능 목록에
  있음. 뒤집히거나 선 블록은 세워서 넘기기를 쓸지 사용자가 정할 때까지 후보가 아니다 (0003의 3).
- 실패 기억: 같은 시도가 같은 장면(과녁 둘레 지문, `jenga_scene.same_scene`)에서 실패했으면 막는다. 장면이 바뀌면 다시
  연다. 기억은 받은 것(`JudgeRequest.tried`)에 실려 온다: 정책은 상태가 없어 기록한 결정을 다시 낼 수 있다.
- 성공 어림: (솜씨, 상황 칸)마다 Beta 분포. 처음 값은 2026-12-08 판의 비율에 시도 몇 번어치 무게(가정)이고, 이 판의 같은
  칸 시도로 고친다. 고르는 값은 Thompson 뽑기(덜 해 본 칸을 가끔 해 본다), 위 한계는 뽑기로 낸 95 %다.
- 점수 = 성공 어림 × 얻는 것 − 드는 시간 − 딸린 피해. 다른 블록이 얹히거나 기댄 블록을 집으면 위 블록이 떨어지는 피해를
  얹는다: 기댄 블록부터 집고, 받침밖에 없으면 사람에게 맡긴다.
- 다시 보기: 집기가 장면을 잘 몰라서 실패해 막힌 블록이 있거나 흩어짐이 큰 블록이 있을 때 얻을 것이 있다. 같은 장면을
  그 자세에서 이미 봤으면 얻을 것이 없다. 블록마다의 보기 후보(`near-high:<블록>`, 걸음 3)는 그 블록의 집기가 장면을 몰라서
  막혔을 때만 얻을 것이 있다 (과녁 둘레 지문으로 같은 장면인지 본다).
- 장면을 몰라서 난 실패는 그 뒤 가까운 보기가 그 블록을 쟀으면 막지 않는다: 장면이 더 알게 됐다.
- 그만두기: 막히지 않은 집기 후보가 없거나 가장 나은 것의 위 한계가 p_min 아래이고, 얻을 것 있는 보기도 없으면 "못
  한다"와 블록마다 막힌 까닭 한 줄을 낸다.

값(점수의 시간, p_min, 처음 값의 무게)은 명세 파일(`params/policies/judge-0.toml`)의 가정이다.
"""

import numpy as np

from horilab_policy import PolicySpec, value
from jenga_msgs import NEAR_HIGH, Choice, JudgeAnswer, JudgeRequest, SceneBlock, Tried
from jenga_scene import fingerprint, same_scene

PICKABLE = ("up", "leaning")
"""집기 후보가 되는 꼴"""
UNCERTAIN = {
    "not_found",
    "no_block",
    "groove_weak",
    "groove_edges",
    "outer_edges",
    "outside",
    "fit",
    "outer_few",
    "off_center",
    "far_from_target",
}
"""장면을 잘 몰라서 난 실패 (다른 곳에서 보면 풀릴 수 있다): 가까운 보기가 홈을 찾지 못한 까닭들
(`jenga_perception.near`). 둘레가 다 보이는데 홈이 없으면 장면이 뒤집힘으로 두어 꼴로 막힌다"""
NOT_PICKABLE = {
    "flipped": "뒤집혀 있어(홈이 아래) 집지 않는다",
    "side": "옆으로 서 있어 집지 않는다",
    "end": "끝으로 서 있어 집지 않는다",
    "unknown": "꼴을 몰라 집지 않는다",
}
"""집지 않는 꼴의 까닭 (뒤집히거나 선 블록은 세워서 넘기기를 쓸지 사용자가 정할 때까지)"""


def situation(b: SceneBlock) -> str:
    """상황 칸: 꼴, 붙은 무리, 다른 블록 위."""
    return f"{b.shape}|{'touch' if b.group else 'free'}|{'stacked' if b.on else 'table'}"


class JudgePolicy:
    request = JudgeRequest
    answer = JudgeAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        self.prior_rate = value(spec, "prior_ok") / value(spec, "prior_tries")
        self.prior_weight = value(spec, "prior_weight")
        self.gain_s = value(spec, "gain_place_s")
        self.pick_s = value(spec, "cost_pick_s")
        self.view_s = value(spec, "cost_view_s")
        self.fall_s = value(spec, "damage_fall_s")
        self.hand_s = value(spec, "hand_over_s")
        self.view_p = value(spec, "view_p")
        self.sigma_view = value(spec, "sigma_view_mm")
        self.p_min = value(spec, "p_min")
        self.draws = int(value(spec, "upper_draws"))

    def belief(
        self, tried: list[Tried], kind: str, sit: str, rng: np.random.Generator
    ) -> tuple[float, float]:
        """(뽑은 성공 어림, 95 % 위 한계)."""
        same = [t for t in tried if t.key.startswith(f"{kind}:") and t.situation == sit]
        ok = sum(t.ok for t in same)
        a = self.prior_weight * self.prior_rate + ok
        b = self.prior_weight * (1.0 - self.prior_rate) + (len(same) - ok)
        p = float(rng.beta(a, b))
        upper = float(np.quantile(rng.beta(a, b, self.draws), 0.95))
        return p, upper

    def pick_blocked(self, b: SceneBlock, key: str, fp: str, req: JudgeRequest) -> tuple[str, bool]:
        """(막힌 까닭, 장면을 몰라서 막혔나). 안 막혔으면 빈 글."""
        if b.shape not in PICKABLE:
            return NOT_PICKABLE.get(b.shape, f"꼴({b.shape})이 집는 꼴이 아니다"), False
        if b.id not in req.pickable:
            return "집기 길이가 없다", False
        for t in reversed(req.tried):
            if t.key == key and not t.ok and same_scene(t.fingerprint, fp):
                if t.outcome in UNCERTAIN and b.shape_from == "near" and b.last_seen_ms > t.t_ms:
                    break  # 몰라서 난 실패 뒤에 가까운 보기가 그 블록을 쟀다
                return f"같은 장면에서 이미 실패 ({t.outcome})", t.outcome in UNCERTAIN
        return "", False

    def decide(self, request: JudgeRequest, rng: np.random.Generator) -> JudgeAnswer:
        state = request.scene
        above = {b.id: [o.id for o in state.blocks if b.id in o.on] for b in state.blocks}
        picks: list[Choice] = []
        unsure = False
        unsure_ids: set[int] = set()
        """집기가 장면을 몰라서 막힌 블록"""
        for b in state.blocks:
            if b.slot is not None or b.exist < 0.5:
                continue
            key, fp, sit = f"pick:{b.id}", fingerprint(state, b.id), situation(b)
            why, from_unknown = self.pick_blocked(b, key, fp, request)
            unsure |= from_unknown or b.shape == "unknown"
            if from_unknown:
                unsure_ids.add(b.id)
            p, upper = self.belief(request.tried, "pick", sit, rng)
            falls = len(above[b.id])
            score = p * self.gain_s - self.pick_s - falls * self.fall_s
            note = why or (f"위에 블록 {above[b.id]}이 얹혀 떨어질 수 있다" if falls else "")
            picks.append(
                Choice(
                    kind="pick_place",
                    key=key,
                    block=b.id,
                    slot=request.goal,
                    situation=sit,
                    fingerprint=fp,
                    p=p,
                    p_upper=upper,
                    score=score,
                    blocked=bool(why),
                    why=note,
                )
            )
        wide = fingerprint(state, None)
        fuzzy = any(
            b.sigma_mm > self.sigma_view and b.slot is None and b.exist >= 0.5 for b in state.blocks
        )
        views: list[Choice] = []
        for name in request.views:
            key = f"view:{name}"
            block: int | None = None
            view_fp = wide
            if name.startswith(NEAR_HIGH):
                block = int(name.removeprefix(NEAR_HIGH))
                view_fp = fingerprint(state, block)
            seen_here = any(
                t.key == key and same_scene(t.fingerprint, view_fp) for t in request.tried
            )
            wanted = block in unsure_ids if block is not None else (unsure or fuzzy)
            useful = wanted and not seen_here
            why = (
                "이 자세에서 같은 장면을 이미 봤다"
                if seen_here
                else ("" if useful else "볼 까닭이 없다")
            )
            views.append(
                Choice(
                    kind="view",
                    key=key,
                    block=block,
                    view=name,
                    fingerprint=view_fp,
                    p=1.0,
                    p_upper=1.0,
                    score=(self.view_p * self.gain_s if useful else 0.0) - self.view_s,
                    blocked=not useful,
                    why=why,
                )
            )
        hand = Choice(
            kind="hand_over",
            key="hand_over",
            p=1.0,
            p_upper=1.0,
            score=-self.hand_s,
            why="사람에게 맡긴다",
        )
        open_picks = [c for c in picks if not c.blocked]
        open_views = [c for c in views if not c.blocked]
        best = max(open_picks, key=lambda c: c.score, default=None)
        cannot = (best is None or best.p_upper < self.p_min) and not open_views
        reasons: list[str] = []
        if cannot:
            reasons = [f"블록 {c.block}: {c.why}" for c in picks if c.blocked]
            if best is not None:
                reasons.append(
                    f"블록 {best.block}: 성공 어림 위 한계 {best.p_upper:.2f}가 {self.p_min:.2f} 아래"
                )
            if not picks:
                reasons.append("집을 블록이 장면에 없다")
            ranked = [hand, *open_picks, *[c for c in [*picks, *views] if c.blocked]]
        else:
            ranked = sorted([*open_picks, *open_views, hand], key=lambda c: -c.score)
            ranked += [c for c in [*picks, *views] if c.blocked]
        return JudgeAnswer(ranked=ranked, cannot=cannot, reasons=reasons)


def make(spec: PolicySpec) -> JudgePolicy:
    return JudgePolicy(spec)
