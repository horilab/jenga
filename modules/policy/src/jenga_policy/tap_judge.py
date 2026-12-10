"""톡 판단 v0 (2026-12-11, jenga CLAUDE.md "큰 방향" 2번, 0007의 10의 고르기를 탑 게임으로 넓힘): 톡 과녁 하나를 지금
칠지, 어떻게 다시 볼지, 넘길지. 계산만 한다.

- 끝면 자리를 아나: 과녁에 마지막으로 닿은 뒤 본 장의 트윈 옮김(`TapJudgeRequest.fix`)에서 미는 쪽을 잡아 준 점이
  support_min 넘고(`TwinFix.support`), 남은 rms가 rms_max_mm 안이면 안다. 그 보기의 방식(fix_kind)이 톡 상황 칸이다. 모르면 nofix 칸이다.
  12-10 그리퍼 톡은 모르는 채 쳐서 손가락이 8.5 mm 가도 끝면을 못 만났다.
- 톡 성공 어림: 상황 칸마다 Beta (처음 값은 명세의 가정, 무게 tap_prior_weight). 이 판의 같은 칸 톡(`tap:<번호>`)으로
  고친다. 같은 장면에서 같은 과녁 톡이 이미 실패했으면 막고, 그 장면을 낸 트윈 옮김도 믿지 않는다 (다시 보기를 연다).
- 다시 보기의 얻는 것 = 잘 보일 어림 × 미는 쪽이 잡힐 몫 × (그 방식으로 고친 톡의 성공 어림 − 지금 톡의 성공 어림) ×
  gain_tap. 잘 보일 어림은 (방식, 카메라 거리 칸)마다 Beta이고, 처음 값은 12-09·12-10 장의 맞는 몫이다 (명세). 이 판의
  같은 칸 보기(`view:<이름>`, ok는 잘 보였고 미는 쪽을 잡았나)로 고친다. 미는 쪽이 잡힐 몫은 흐름이 낸 어림(push_held)을
  held_min으로 나눠 1에서 자른다 (어림은 과녁 둘레 면의 몫이다). 같은 장면을 같은 보기로 이미 봤으면 얻을 것이 없다 (막힘).
- 점수: 톡 = 성공 어림의 평균 × gain_tap − cost_tap, 보기 = 얻는 것 − cost_view(방식), 넘기기 = −skip. 잘 보일 어림은
  Thompson 뽑기라 덜 해 본 보기 방식을 가끔 해 본다. 톡은 뽑지 않고 평균으로 견준다: 처음에는 톡도 뽑았는데, 시뮬레이션
  리허설(12-11)에서 끝면 자리를 모르는 톡이 다섯 번에 한 번꼴로 다시 보기를 이겼다. 모르고 친 톡은 12-09·12-10에 두 번
  다 못 닿았다 ("같은 실패가 두 번이면 같은 방식으로 다시 하지 않는다"): 그 톡은 볼 길이 다 막혔을 때 마지막으로 한다.
- 더듬어 치기 (흐름이 probe_mm을 낼 때만): 앞 톡이 손가락을 끝까지 보내도 못 닿았으면 끝면이 셈보다 멀다는 재기다. 톡
  출발을 미는 쪽으로 더 보내 친다. 보는 자세와 톡 자세의 팔 틀어짐이 달라 고친 트윈으로도 못 닿을 때의 다른 길이다
  (12-10 가설: 톡 자세에서 10 mm쯤). 성공 어림은 probe 칸이다.
- 못 한다: 막히지 않은 톡의 위 한계가 p_min 아래이고 얻을 것이 있는 보기도 없으면, 넘기기를 맨 앞에 두고 까닭을 낸다.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

from horilab_policy import PolicySpec, value
from jenga_msgs import Choice, JudgeAnswer, TapJudgeRequest, Tried, ViewOption
from jenga_scene import fingerprint, same_scene


def _table(spec: PolicySpec, key: str) -> dict[str, float]:
    found = spec.values.get(key)
    if not isinstance(found, dict):
        raise ValueError(f"{spec.name}의 values.{key}는 표여야 한다")
    return {str(k): float(v) for k, v in found.items()}  # type: ignore[arg-type]


def _list(spec: PolicySpec, key: str) -> list[float]:
    found = spec.values.get(key)
    if not isinstance(found, list):
        raise ValueError(f"{spec.name}의 values.{key}는 목록이어야 한다")
    return [float(v) for v in found]  # type: ignore[arg-type]


class TapJudgePolicy:
    request = TapJudgeRequest
    answer = JudgeAnswer

    def __init__(self, spec: PolicySpec) -> None:
        self.spec = spec
        self.gain_s = value(spec, "gain_tap_s")
        self.tap_s = value(spec, "cost_tap_s")
        self.view_s = _table(spec, "cost_view_s")
        self.skip_s = value(spec, "skip_s")
        self.p_min = value(spec, "p_min")
        self.draws = int(value(spec, "upper_draws"))
        self.held_min = value(spec, "held_min")
        self.support_min = value(spec, "support_min")
        self.rms_max = value(spec, "rms_max_mm")
        self.tap_prior = _table(spec, "tap_prior")
        self.tap_weight = value(spec, "tap_prior_weight")
        self.bins = _list(spec, "view_bins_mm")
        good, seen = _list(spec, "view_prior_good"), _list(spec, "view_prior_seen")
        if not (len(good) == len(seen) == len(self.bins) + 1):
            raise ValueError("view_prior_good·view_prior_seen은 view_bins_mm보다 하나 많아야 한다")
        # (잘 보인 장 + 1) / (본 장 + 2): 몇 장뿐인 6/6을 "늘 잘 보인다"로 굳히지 않는다
        self.view_rate = [(g + 1.0) / (s + 2.0) for g, s in zip(good, seen, strict=True)]
        self.view_weight = value(spec, "view_prior_weight")

    # ---- 어림 -------------------------------------------------------------------------------------

    def _beta(
        self, rate: float, weight: float, same: list[Tried], rng: np.random.Generator
    ) -> tuple[float, float, float]:
        """(뽑은 어림, 95 % 위 한계, 평균)."""
        ok = sum(t.ok for t in same)
        a = weight * rate + ok + 1e-3
        b = weight * (1.0 - rate) + (len(same) - ok) + 1e-3
        p = float(rng.beta(a, b))
        upper = float(np.quantile(rng.beta(a, b, self.draws), 0.95))
        return p, upper, a / (a + b)

    def tap_belief(
        self, situation: str, tried: list[Tried], rng: np.random.Generator
    ) -> tuple[float, float, float]:
        same = [t for t in tried if t.key.startswith("tap:") and t.situation == situation]
        return self._beta(self.tap_prior.get(situation, 0.5), self.tap_weight, same, rng)

    def view_situation(self, option: ViewOption) -> str:
        return f"{option.kind}|{bisect_right(self.bins, option.distance_mm)}"

    def view_belief(
        self, option: ViewOption, tried: list[Tried], rng: np.random.Generator
    ) -> tuple[float, float, float]:
        sit = self.view_situation(option)
        same = [t for t in tried if t.key.startswith("view:") and t.situation == sit]
        rate = self.view_rate[bisect_right(self.bins, option.distance_mm)]
        return self._beta(rate, self.view_weight, same, rng)

    # ---- 고르기 -----------------------------------------------------------------------------------

    def decide(self, request: TapJudgeRequest, rng: np.random.Generator) -> JudgeAnswer:
        fix = request.fix
        held = 0.0 if fix is None else fix.support(list(request.push))
        known = fix is not None and held >= self.support_min and fix.rms_mm <= self.rms_max
        situation = (request.fix_kind or "tap_view") if known else "nofix"
        fp = fingerprint(request.scene, request.target)
        key = f"tap:{request.target}"
        _, upper, mean_now = self.tap_belief(situation, request.tried, rng)
        why = ""
        for t in reversed(request.tried):
            if t.key == key and not t.ok and same_scene(t.fingerprint, fp):
                why = f"같은 장면에서 이미 실패 ({t.outcome})"
                break
        if not why and not known:
            why_note = f"끝면 자리를 모른다 (미는 쪽을 잡은 점 {held:.0f})"
        else:
            why_note = why or f"끝면 자리를 {situation} 보기로 안다 (미는 쪽을 잡은 점 {held:.0f})"
        tap = Choice(
            kind="tap",
            key=key,
            block=request.target,
            slot=request.slot,
            situation=situation,
            fingerprint=fp,
            p=mean_now,
            p_upper=upper,
            score=mean_now * self.gain_s - self.tap_s,
            blocked=bool(why),
            why=why_note,
        )
        if why:
            # 막힌 톡은 얻을 것이 없고, 그 장면을 낸 트윈 옮김도 믿지 않는다: 다시 보기로 장면이 바뀌어야 연다
            mean_now, known = 0.0, False
        wide = fingerprint(request.scene, None)
        views: list[Choice] = []
        for option in request.views:
            vkey = f"view:{option.name}"
            seen_here = any(
                t.key == vkey and same_scene(t.fingerprint, wide) for t in request.tried
            )
            good, good_up, _ = self.view_belief(option, request.tried, rng)
            _, _, mean_fixed = self.tap_belief(option.kind, request.tried, rng)
            catch = min(1.0, option.push_held / self.held_min)
            gain = 0.0 if known else good * catch * max(0.0, mean_fixed - mean_now) * self.gain_s
            useful = gain > 0.0 and not seen_here
            views.append(
                Choice(
                    kind="view",
                    key=vkey,
                    view=option.name,
                    situation=self.view_situation(option),
                    fingerprint=wide,
                    p=good,
                    p_upper=good_up,
                    score=(gain if useful else 0.0) - self.view_s.get(option.kind, 15.0),
                    blocked=not useful,
                    why=(
                        "이 보기로 같은 장면을 이미 봤다"
                        if seen_here
                        else (
                            "끝면 자리를 이미 안다"
                            if known
                            else (
                                f"잘 보일 어림 {good:.2f}, 미는 쪽 잡힘 어림 {option.push_held:.2f}"
                                if useful
                                else "얻을 것이 없다"
                            )
                        )
                    ),
                )
            )
        taps = [tap]
        if request.probe_mm is not None:
            taps.append(self.probe(request, fp, rng))
        skip = Choice(
            kind="skip",
            key=f"skip:{request.target}",
            block=request.target,
            p=1.0,
            p_upper=1.0,
            score=-self.skip_s,
            why="과녁을 넘긴다",
        )
        open_views = [c for c in views if not c.blocked]
        open_taps = [c for c in taps if not c.blocked and c.p_upper >= self.p_min]
        cannot = not open_taps and not open_views
        reasons: list[str] = []
        if cannot:
            for c in taps:
                reasons.append(f"{c.key}: {c.why}")
                if not c.blocked and c.p_upper < self.p_min:
                    reasons.append(
                        f"{c.key}: 성공 어림 위 한계 {c.p_upper:.2f}가 {self.p_min:.2f} 아래"
                    )
            reasons += [f"{c.view}: {c.why}" for c in views]
            if not views:
                reasons.append("갈 수 있는 다시 보기가 없다")
            ranked = [skip, *taps, *views]
        else:
            opened = [*open_taps, *open_views, skip]
            ranked = sorted(opened, key=lambda c: -c.score)
            ranked += [c for c in [*taps, *views] if c not in opened]
        return JudgeAnswer(ranked=ranked, cannot=cannot, reasons=reasons)

    def probe(self, request: TapJudgeRequest, fp: str, rng: np.random.Generator) -> Choice:
        """더듬어 치기 후보: 톡 출발을 미는 쪽으로 모두 probe_mm 더 보내 친다. 깊이마다 열쇠가 달라, 같은 장면에서 같은
        깊이로 실패했으면 막는다. 성공 어림은 probe 칸이다."""
        assert request.probe_mm is not None
        key = f"tap:{request.target}:더듬기{request.probe_mm:.0f}"
        why = ""
        for t in reversed(request.tried):
            if t.key == key and not t.ok and same_scene(t.fingerprint, fp):
                why = f"같은 장면에서 이미 실패 ({t.outcome})"
                break
        _, upper, mean = self.tap_belief("probe", request.tried, rng)
        return Choice(
            kind="tap",
            key=key,
            block=request.target,
            slot=request.slot,
            situation="probe",
            fingerprint=fp,
            p=mean,
            p_upper=upper,
            score=mean * self.gain_s - self.tap_s,
            blocked=bool(why),
            why=why
            or f"앞 톡이 끝까지 가도 못 닿았다: 출발을 미는 쪽으로 {request.probe_mm:.0f} mm 더 보내 친다",
        )


def make(spec: PolicySpec) -> TapJudgePolicy:
    return TapJudgePolicy(spec)
