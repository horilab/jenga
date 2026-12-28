"""실물 팔의 움직임을 실물 기록에서 배운다 (갈래 008).

로봇 모듈은 판 내내 관절마다의 읽은 각과 목표 각을 100 Hz로 버스에 낸다 (`robot/horibot/state`). 지금까지의 실물 판 기록에 그 흐름이
그대로 남아 있다. 여기서는 그것을 배울 재료로 쓴다. 셈으로 세운 서보 모형(게인, 헐거움, 마찰을 손으로 정한 것)은 쓰지 않는다.

- read: 판 기록(bus.mcap)에서 관절 흐름을 뽑아 판마다 npz로 쓴다. 로봇은 움직이지 않는다.
- fit: "지금까지의 목표와 읽은 각 → 다음 0.01초에 관절이 도는 칸 수"를 배운다 (팔의 응답 모형). 서보는 칸(0.088°) 단위로만 읽히므로
  도는 칸 수의 확률을 낸다: 같은 자리에서도 가만히 있거나 한 칸 뛰거나 떠는 것이 그대로 나온다. 한 판은 빼 두고, 그 판에서 한 줄 앞
  맞히기와 1.5초를 혼자 굴린 것(목표 흐름만 실물 것을 따라간다)을 실물과 견준다.
- learn: 그 모형 안에서, 목표에 덧붙일 작은 고침(칸)을 고르는 정책을 강화학습(PPO)으로 가르친다. 점수는 목표에서 벗어난 양과, 서
  있어야 할 때 움직인 양이다. 모형이 서로 다르게 답하는 곳(기록에 없던 명령)은 점수를 깎는다 (Yu 2020, MOPO).

모형 안에서 배운 정책은 실물에서 해 보기 전에는 된다고 말하지 않는다. 실물에 올리려면 로봇 컨트롤러가 100 Hz로 이 고침을 받아야 한다
(아직 없다: horibot의 일이고, 실물 판에서 로봇이 하는 일이 달라지므로 사용자와 정한 뒤에 한다).

    python arm_motion.py read <판 폴더...> --out <폴더>
    python arm_motion.py fit <read가 쓴 폴더> --out <폴더> [--hold <빼 둘 판 이름의 일부>]
    python arm_motion.py learn <fit이 쓴 폴더> <read가 쓴 폴더> --out <폴더>
    python arm_motion.py said <fit이 쓴 폴더>      # 빼 둔 판에서 맞힌 정도를 한 줄로
"""

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import track
from numpy.typing import NDArray

STEP_DEG = 360.0 / 4096.0
"""서보 한 칸 [°]"""
K = 16
"""모형에 넣는 지난 줄 수 (0.16초)"""
MOST = 6
"""한 줄(0.01초)에 도는 칸 수를 이 안으로 자른다. 기록의 99번째 값은 2칸이다"""
GAP_S = 0.015
"""줄 사이가 이보다 길면 흐름이 끊긴 것으로 본다"""
QUIET_KEEP = 10
"""목표도 관절도 0.16초 동안 그대로였고 다음 줄도 그대로인 줄은 열에 하나만 쓰고 무게를 열 배로 준다"""
POSTURE = (1, 2, 3)
"""자세로 넣는 관절 (어깨, 팔꿈치, 손목 굽힘): 버티는 무게가 이 각들로 정해진다"""
F = NDArray[np.float32]


def read(o: argparse.Namespace) -> None:
    from mcap.reader import make_reader

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for game in o.games:
        game = Path(game)
        file = out / f"{game.name}.npz"
        if file.exists() or not (game / "bus/bus.mcap").exists():
            continue
        began = time.time()
        t, q, goal, load, volt, speed, moving, session = [], [], [], [], [], [], [], []
        with open(game / "bus/bus.mcap", "rb") as f:
            for _, _, m in make_reader(f).iter_messages(topics=["robot/horibot/state"]):
                d = json.loads(m.data)
                c = d["body"].get("controller")
                if not c or not c.get("target_deg") or not c.get("q_deg"):
                    continue
                t.append(d["t"] / 1e3)
                q.append(c["q_deg"])
                goal.append(c["target_deg"])
                load.append(c.get("load_percent") or [np.nan] * 6)
                volt.append(c.get("voltage_v") or [np.nan] * 6)
                speed.append(c.get("speed_percent") or np.nan)
                moving.append(c.get("motion") != "still")
                session.append((c.get("control") or {}).get("session") or 0)
        if len(t) < 100:
            continue
        ts = np.array(t)
        np.savez_compressed(
            file,
            t=ts,
            q=(np.array(q) / STEP_DEG).astype(np.float32),
            goal=(np.array(goal) / STEP_DEG).astype(np.float32),
            load=np.array(load, np.float32),
            volt=np.array(volt, np.float32),
            speed=np.array(speed, np.float32),
            moving=np.array(moving),
            session=np.array(session),
        )
        dt = np.diff(ts)
        print(
            f"{game.name}: {len(ts)}줄, {ts[-1] - ts[0]:.0f} s, 줄 사이 가운데 값 {np.median(dt) * 1e3:.1f} ms"
            f" (가장 긴 틈 {dt.max():.2f} s), 움직인 줄 {np.mean(moving) * 100:.0f} %, {time.time() - began:.0f} s",
            flush=True,
        )


def read_servo(o: argparse.Namespace) -> None:
    """컨트롤러의 서비스 기록(`/joints`, 100 Hz)에서 서보 줄을 뽑는다: 서보에 실제로 쓴 목표(처짐 보정 포함), 읽은 위치, 실행 루프가
    노린 자리(보정을 뺀 목표), 부하, 전류. 모두 서보 칸 그대로다. 로봇은 움직이지 않는다."""
    from mcap.reader import make_reader

    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f for g in o.games for f in ([Path(g)] if Path(g).is_file() else Path(g).rglob("*.mcap"))
    )
    for mcap in files:
        file = out / f"{mcap.parent.name}-{mcap.stem}.npz"
        if file.exists():
            continue
        cols: dict[str, list[Any]] = {k: [] for k in ("t", "mode", *SERVO_COLS)}
        with open(mcap, "rb") as f:
            for _, _, m in make_reader(f).iter_messages(topics=["/joints"]):
                d = json.loads(m.data)
                if len(d["names"]) < 6 or d["mode"] is None or min(d["torque"][:6]) < 1:
                    continue
                cols["t"].append(d["t"])
                cols["mode"].append(d["mode"])
                for k in SERVO_COLS:
                    cols[k].append(d[k][:6])
        if len(cols["t"]) < 100:
            continue
        ts = np.array(cols["t"])
        arrays: dict[str, Any] = {k: np.array(cols[k], np.float32) for k in SERVO_COLS}
        arrays["t"], arrays["mode"] = ts, np.array(cols["mode"], np.int8)
        np.savez_compressed(file, **arrays)
        moving = np.mean(np.array(cols["mode"]) == 1)
        print(
            f"{file.stem}: {len(ts)}줄 ({len(ts) / 6000:.1f}분), 궤적을 따라가는 줄 {moving * 100:.0f} %",
            flush=True,
        )


SERVO_COLS = ("goal", "position", "target", "speed", "load", "current", "voltage")
"""컨트롤러 기록의 서보마다 칸: goal은 서보에서 읽은 목표(지난 박자에 쓴 것, 처짐 보정 포함), target은 그 박자에 노린 자리"""


# ---- 기록 → 배울 줄 ----


Flow = tuple[F, F, F]
"""끊기지 않은 흐름 하나: 읽은 위치, 서보에 보낸 목표, 노린 자리 [칸]"""


def flows(folder: Path) -> dict[str, list[Flow]]:
    """판마다, 끊기지 않은 흐름들. 로봇 모듈의 기록(read)에는 노린 자리만 있어 보낸 목표를 그것으로 둔다. 컨트롤러의 서보
    기록(read-servo)에는 셋이 다 있다. 시뮬레이션 판은 뺀다."""
    out: dict[str, list[Flow]] = {}
    for file in sorted(folder.glob("*.npz")):
        if "_sim-" in file.name:
            continue
        with np.load(file) as z:
            t = z["t"]
            if "position" in z:
                q, sent, plan = z["position"], z["goal"], z["target"]
            else:
                q, sent, plan = z["q"], z["goal"], z["goal"]
        cuts = [0, *(np.flatnonzero(np.diff(t) > GAP_S) + 1).tolist(), len(t)]
        parts = [
            (q[a:b], sent[a:b], plan[a:b]) for a, b in itertools.pairwise(cuts) if b - a > K + 2
        ]
        if parts:
            out[file.stem] = parts
    return out


def servo_level(folder: Path) -> bool:
    """그 폴더가 컨트롤러의 서보 기록에서 뽑은 것인가 (보낸 목표와 노린 자리가 따로 있다)."""
    with np.load(sorted(folder.glob("*.npz"))[0]) as z:
        return "position" in z


def others(x: F) -> F:
    """(줄, 6) → 관절마다, 다른 관절들의 절댓값 가운데 가장 큰 것 (줄, 6)."""
    a = np.abs(x)
    top2 = np.sort(a, axis=1)[:, -2:]
    return np.where(a >= top2[:, 1:], top2[:, :1], top2[:, 1:]).astype(np.float32)


def rows_of(q: F, goal: F) -> dict[str, NDArray[Any]]:
    """흐름 하나 → 줄마다의 넣는 것과 답. 줄 t의 답은 다음 줄까지 관절이 돈 칸 수다."""
    dq = np.diff(q, axis=0, prepend=q[:1])
    dg = np.diff(goal, axis=0, prepend=goal[:1])
    e = goal - q
    view = np.lib.stride_tricks.sliding_window_view
    T = len(q)
    last = np.arange(K, T - 1)  # 줄 t: 지난 K줄(t-K+1 .. t)을 보고 t+1을 맞힌다
    win = lambda a: view(a, K, axis=0)[last - K + 1]  # noqa: E731  (줄, 6, K)
    seen_dq = view(others(dq), 4, axis=0).max(axis=2)[last - 3]
    seen_dg = view(others(dg), 4, axis=0).max(axis=2)[last - 3]
    angle = np.radians(q[last][:, POSTURE] * STEP_DEG)
    pose = np.concatenate([np.sin(angle), np.cos(angle)], axis=1)
    y = np.clip(np.rint(q[last + 1] - q[last]), -MOST, MOST).astype(np.int64)
    return {
        "e": win(e),
        "dg": win(dg),
        "dq": win(dq),
        "pose": np.repeat(pose[:, None, :], 6, axis=1),
        "other": np.stack([seen_dq, seen_dg], axis=2),
        "y": y,
    }


def pack(parts: list[Flow], rng: np.random.Generator | None) -> dict[str, NDArray[Any]]:
    """흐름들 → 관절 줄마다 한 줄. rng를 주면 조용한 줄을 열에 하나로 줄이고 무게를 준다."""
    got: dict[str, list[NDArray[Any]]] = {}
    for q, goal, _ in parts:
        r = rows_of(q, goal)
        n = len(r["y"])
        joint = np.broadcast_to(np.arange(6), (n, 6))
        quiet = (np.abs(r["dq"]).sum(2) == 0) & (np.abs(r["dg"]).sum(2) == 0) & (r["y"] == 0)
        keep = (
            np.ones((n, 6), bool) if rng is None else ~quiet | (rng.random((n, 6)) < 1 / QUIET_KEEP)
        )
        weight = np.where(quiet & (rng is not None), float(QUIET_KEEP), 1.0)
        for name, a in (*r.items(), ("joint", joint), ("w", weight)):
            got.setdefault(name, []).append(a[keep])
    return {k: np.concatenate(v) for k, v in got.items()}


def tensor_in(d: dict[str, Any]) -> Any:
    """넣는 것들 → 망에 넣는 칸 (…, 3K + 14). numpy든 torch든 같은 셈이다."""
    import torch

    e, dg, dq = (torch.as_tensor(d[k], dtype=torch.float32) for k in ("e", "dg", "dq"))
    pose = torch.as_tensor(d["pose"], dtype=torch.float32)
    other = torch.as_tensor(d["other"], dtype=torch.float32)
    joint = torch.nn.functional.one_hot(torch.as_tensor(d["joint"]).long(), 6).float()
    return torch.cat(
        [(e / 4).clamp(-5, 5), dg / 2, dq / 2, pose, (other / 2).clamp(0, 5), joint.to(e.device)],
        dim=-1,
    )


SIZE = 3 * K + 6 + 2 + 6


def net() -> Any:
    import torch

    return torch.nn.Sequential(
        torch.nn.Linear(SIZE, 256),
        torch.nn.SiLU(),
        torch.nn.Linear(256, 256),
        torch.nn.SiLU(),
        torch.nn.Linear(256, 256),
        torch.nn.SiLU(),
        torch.nn.Linear(256, 2 * MOST + 1),
    )


# ---- 혼자 굴리기 ----


class Twin:
    """배운 응답 모형들로 팔을 굴린다 (torch, 한꺼번에 여러 흐름). 목표 흐름을 주면 줄마다 관절이 도는 칸 수를 뽑아 이어 간다."""

    def __init__(self, nets: list[Any], device: str) -> None:
        self.nets, self.device = nets, device

    def start(self, q: Any, goal: Any) -> None:
        """지난 K + 3줄의 (읽은 각, 목표) (흐름, K + 3, 6)에서 시작한다."""
        import torch

        self.q = q[:, -1].clone()
        self.goal = goal[:, -1].clone()
        dq, dg = torch.diff(q, dim=1), torch.diff(goal, dim=1)
        self.dq, self.dg = dq[:, -(K + 2) :].clone(), dg[:, -(K + 2) :].clone()
        self.e = (goal - q)[:, -K:].clone()

    def _other(self, x: Any) -> Any:
        import torch

        a = x[:, -4:].abs()
        top2 = a.sort(dim=2).values[:, :, -2:]
        return torch.where(a >= top2[:, :, 1:], top2[:, :, :1], top2[:, :, 1:]).amax(dim=1)

    def logits(self) -> Any:
        """모형마다의 답 (모형, 흐름, 6, 칸 수 갈래): 지금까지의 흐름에서 다음 줄에 관절이 돌 칸 수."""
        import torch

        angle = torch.deg2rad(self.q[:, list(POSTURE)] * STEP_DEG)
        pose = torch.cat([angle.sin(), angle.cos()], dim=1)[:, None, :].expand(-1, 6, -1)
        x = tensor_in(
            {
                "e": self.e.transpose(1, 2),
                "dg": self.dg[:, -K:].transpose(1, 2),
                "dq": self.dq[:, -K:].transpose(1, 2),
                "pose": pose,
                "other": torch.stack([self._other(self.dq), self._other(self.dg)], dim=2),
                "joint": torch.arange(6, device=self.device).expand(len(self.q), 6),
            }
        )
        return torch.stack([n(x) for n in self.nets])

    def step(
        self, goal: Any, which: Any | None = None, forced: Any | None = None
    ) -> tuple[Any, Any]:
        """한 줄 간다: 지금까지의 흐름으로 관절이 도는 칸 수를 뽑고, 그 줄의 목표는 goal (흐름, 6)이다 (배울 때와 같은 맞춤: 줄 t의
        목표는 줄 t + 1에 도는 양부터 보인다). 돈 칸 수 (흐름, 6)와, 모형들이 서로 다른 정도 (흐름, 6)를 낸다.
        which를 주면 흐름마다 그 번호의 모형으로 뽑는다 (없으면 흐름마다 아무 모형이나). forced를 주면 뽑지 않고 그만큼 돈다."""
        import torch

        p = self.logits().softmax(dim=-1)
        mean = p.mean(dim=0, keepdim=True)
        doubt = (p - mean).abs().sum(dim=-1).mean(
            dim=0
        ) / 2  # 모형들의 답이 평균에서 벗어난 몫 (0 ~ 1)
        n = len(goal)
        if which is None:
            which = torch.randint(len(self.nets), (n,), device=self.device)
        mine = p[which, torch.arange(n, device=self.device)]
        dq = (torch.multinomial(mine.reshape(-1, 2 * MOST + 1), 1).reshape(n, 6) - MOST).float()
        if forced is not None:
            dq = forced  # 기록의 돈 양을 그대로 따라간다 (기록의 컨트롤러가 본 것을 다시 만들 때)
        self.q = self.q + dq
        dg = goal - self.goal
        self.goal = goal
        self.dq = torch.cat([self.dq[:, 1:], dq[:, None]], dim=1)
        self.dg = torch.cat([self.dg[:, 1:], dg[:, None]], dim=1)
        self.e = torch.cat([self.e[:, 1:], (goal - self.q)[:, None]], dim=1)
        return dq, doubt


def starts(parts: list[Flow], ahead: int, most: int, rng: np.random.Generator) -> F:
    """흐름들에서 뽑은 토막 (토막, K + 3 + ahead, 3, 6): 읽은 위치, 보낸 목표, 노린 자리. 앞의 K + 3줄은 지난 것, 뒤는 굴릴 동안의
    실물이다."""
    span = K + 3 + ahead
    spots = [(i, a) for i, p in enumerate(parts) for a in range(0, len(p[0]) - span, 25)]
    pick = rng.permutation(len(spots))[:most]
    return np.stack(
        [
            np.stack([parts[i][k][a : a + span] for k in range(3)], axis=1)
            for i, a in (spots[k] for k in pick)
        ]
    ).astype(np.float32)


def rolled(twin: Twin, chunk: F, device: str) -> F:
    """토막들을 실물의 목표 흐름대로 굴린다. 굴린 읽은 각 (토막, ahead, 6)."""
    import torch

    x = torch.as_tensor(chunk, device=device)
    q, goal = x[:, :, 0], x[:, :, 1]
    twin.start(q[:, : K + 3], goal[:, : K + 3])
    out = []
    with torch.inference_mode():
        for t in range(K + 3, x.shape[1]):
            twin.step(goal[:, t])
            out.append(twin.q.clone())
    return torch.stack(out, dim=1).cpu().numpy()


BAND_HZ = (5.0, 15.0)
"""눈에 보이는 떨림의 빠르기 띠: 실물 기록에서 관절 1·4·5·6의 움직일 때 떨림이 7 ~ 14 Hz에 몰려 있다 (2026-12-24, 13판)"""


def band_rms(x: F, dt: float = 0.01) -> F:
    """(토막, 줄, 6) → (토막, 6): 줄 흐름에서 BAND_HZ 띠만 남긴 것의 RMS."""
    n = x.shape[1]
    spectrum = np.fft.rfft(x - x.mean(axis=1, keepdims=True), axis=1)
    f = np.fft.rfftfreq(n, dt)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    return (np.sqrt(2 * (np.abs(spectrum[:, band]) ** 2).sum(axis=1)) / n).astype(np.float32)


def traits(q: F, goal: F) -> dict[str, list[float]]:
    """굴린(또는 실물의) 토막들 (토막, 줄, 6)에서 관절마다: 목표에서 벗어난 양, 서 있을 때 오간 폭, 움직일 때의 떨림
    (계획에서 벗어난 양에서 5 ~ 15 Hz만 남긴 것의 RMS [칸]: 칸 단위로만 읽혀 생기는 몫이 0.1칸쯤 깔려 있다. 뒤로 돈 줄의 몫)."""
    still = (
        np.abs(np.diff(goal, axis=1)).sum(axis=1) == 0
    )  # (토막, 6): 그 관절의 목표가 내내 그대로다
    ptp = np.ptp(q, axis=1)
    err = np.abs(goal - q)
    out: dict[str, list[float]] = {"still_chunks": still.sum(0).tolist()}
    for name, mask in (("still", still), ("moving", ~still)):
        m = mask[:, None, :].repeat(q.shape[1], axis=1)
        out[f"{name}_err"] = [
            float(err[:, :, j][m[:, :, j]].mean()) if m[:, :, j].any() else float("nan")
            for j in range(6)
        ]
    out["still_ptp_mean"] = [
        float(ptp[still[:, j], j].mean()) if still[:, j].any() else float("nan") for j in range(6)
    ]
    out["still_ptp_over3"] = [
        float((ptp[still[:, j], j] > 3).mean()) if still[:, j].any() else float("nan")
        for j in range(6)
    ]
    out["still_moved"] = [
        float(np.abs(np.diff(q, axis=1))[:, :, j][still[:, j]].mean())
        if still[:, j].any()
        else float("nan")
        for j in range(6)
    ]
    dq = np.diff(q, axis=1)
    shake = band_rms(q - goal)
    whole = np.rint(dq)  # 관절 2·3·5의 읽은 각에는 0.01칸짜리 보정이 섞여 있다: 칸 단위로 센다
    back = (np.sign(whole[:, 1:]) * np.sign(whole[:, :-1]) < 0).mean(axis=1)
    for name, mask in (("moving", ~still), ("still", still)):
        out[f"{name}_shake"] = [
            float(shake[mask[:, j], j].mean()) if mask[:, j].any() else float("nan")
            for j in range(6)
        ]
        out[f"{name}_shake_over1"] = [
            float((shake[mask[:, j], j] > 1).mean()) if mask[:, j].any() else float("nan")
            for j in range(6)
        ]
    out["moving_back"] = [
        float(back[~still[:, j], j].mean()) if (~still[:, j]).any() else float("nan")
        for j in range(6)
    ]
    return {k: [round(v, 4) for v in vs] for k, vs in out.items()}


# ---- 응답 모형 배우기 ----


def fit(o: argparse.Namespace) -> None:
    import torch

    began = time.time()
    torch.manual_seed(o.seed)
    rng = np.random.default_rng(o.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    book = flows(Path(o.data))
    held = [g for g in book if o.hold in g]
    if not held or len(held) == len(book):
        raise SystemExit(f"빼 둘 판을 못 정했다: {o.hold}")
    learn_parts = [p for g, parts in book.items() if g not in held for p in parts]
    held_parts = [p for g in held for p in book[g]]
    train = pack(learn_parts, rng)
    test = pack(held_parts, None)
    digest = hashlib.sha256()
    for file in sorted(Path(o.data).glob("*.npz")):
        digest.update(f"{file.name}:{file.stat().st_size};".encode())
    x = tensor_in(train).to(device)
    y = torch.as_tensor(train["y"] + MOST, device=device)
    w = torch.as_tensor(train["w"], dtype=torch.float32, device=device)
    xt = tensor_in(test).to(device)
    yt = torch.as_tensor(test["y"] + MOST, device=device)
    prior = torch.bincount(y, weights=w, minlength=2 * MOST + 1)
    prior = prior / prior.sum()
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    nets, history = [], []
    steps = o.epochs * (len(y) // o.batch)
    for k in range(o.nets):
        model = net().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=o.lr, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=o.lr, total_steps=steps)
        g = torch.Generator(device=device).manual_seed(o.seed * 100 + k)
        for i in range(steps):
            at = torch.randint(len(y), (o.batch,), device=device, generator=g)
            loss = (
                torch.nn.functional.cross_entropy(model(x[at]), y[at], reduction="none") * w[at]
            ).sum() / w[at].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            if (i + 1) % (steps // 10) == 0:
                with torch.inference_mode():
                    nll = float(torch.nn.functional.cross_entropy(model(xt), yt))
                history += [
                    (f"net{k}_train_nll", float(loss), i + 1),
                    (f"net{k}_held_nll", nll, i + 1),
                ]
                print(
                    f"모형 {k} {i + 1}/{steps}: 배운 쪽 {float(loss):.4f}, 빼 둔 판 {nll:.4f}",
                    flush=True,
                )
        nets.append(model.eval())
    with torch.inference_mode():
        p = torch.stack([n(xt).softmax(-1) for n in nets]).mean(0)
        nll = float(-p[torch.arange(len(yt)), yt].clamp_min(1e-9).log().mean())
        hit = float((p.argmax(-1) == yt).float().mean())
        prior_nll = float(-prior[yt].clamp_min(1e-9).log().mean())
        zero_hit = float((yt == MOST).float().mean())
        last = torch.as_tensor(
            np.clip(np.rint(test["dq"][:, -1]), -MOST, MOST) + MOST, device=device
        ).long()
        same_hit = float((last == yt).float().mean())
        moved = yt != MOST
        moved_hit = float((p.argmax(-1) == yt)[moved].float().mean())
        moved_same = float((last == yt)[moved].float().mean())
    # 혼자 굴리기: 빼 둔 판의 토막들을 실물의 목표 흐름만 따라 1.5초 굴려 실물과 견준다
    chunk = starts(held_parts, o.ahead, o.chunks, rng)
    twin = Twin(nets, device)
    sim = rolled(twin, chunk, device)
    real_q, real_plan = chunk[:, K + 3 :, 0], chunk[:, K + 3 :, 2]
    real_traits, sim_traits = traits(real_q, real_plan), traits(sim, real_plan)
    drift = np.abs(sim - real_q)
    torch.save({"nets": [n.state_dict() for n in nets], "K": K, "MOST": MOST}, out / "model.pt")
    metrics = {
        "held_nll": nll,
        "held_prior_nll": prior_nll,
        "held_hit": hit,
        "held_hit_if_always_still": zero_hit,
        "held_hit_if_repeat_last": same_hit,
        "held_hit_when_moved": moved_hit,
        "held_hit_when_moved_if_repeat_last": moved_same,
        "roll_drift_ticks_at_end": float(drift[:, -1].mean()),
        **{
            f"real_{k}_mean": float(np.nanmean(v))
            for k, v in real_traits.items()
            if k != "still_chunks"
        },
        **{
            f"sim_{k}_mean": float(np.nanmean(v))
            for k, v in sim_traits.items()
            if k != "still_chunks"
        },
    }
    note = {
        "kind": "model",
        "params": {
            "K": K,
            "most": MOST,
            "nets": o.nets,
            "epochs": o.epochs,
            "batch": o.batch,
            "lr": o.lr,
            "hold": ",".join(held),
            "games": len(book),
            "learn_rows": len(train["y"]),
            "held_rows": len(test["y"]),
            "learn_minutes": round(sum(len(p[0]) for p in learn_parts) / 6000, 1),
            "held_minutes": round(sum(len(p[0]) for p in held_parts) / 6000, 1),
            "level": "servo" if servo_level(Path(o.data)) else "state",
            "ahead": o.ahead,
            "chunks": len(chunk),
        },
        "metrics": {k: round(v, 5) for k, v in metrics.items()},
        "real": real_traits,
        "sim": sim_traits,
        "history": history,
        "dataset": f"arm-motion/{Path(o.data).name}",
        "digest": digest.hexdigest(),
        "started": began,
        "ended": time.time(),
    }
    (out / "motion.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in note.items() if k not in ("history",)}, ensure_ascii=False, indent=1
        )
    )
    track.after_training("motion", out, o.name)


def said(o: argparse.Namespace) -> None:
    """가르친 팔 모형이 빼 둔 판(배울 때 보지 않은 판)에서 맞힌 정도를 한 줄로. 배우지 않아도 나오는 두 값과 나란히 낸다."""
    note = json.loads((Path(o.model) / "motion.json").read_text(encoding="utf-8"))
    m, p = note["metrics"], note["params"]
    held = [h for h in str(p["hold"]).split(",") if h]
    print(
        f"{Path(o.model).name}: 배운 판 {int(p['games']) - len(held)}개({p['learn_minutes']}분),"
        f" 빼 둔 판 {', '.join(held)}({p['held_minutes']}분)에서 다음 0.01초에 관절이 도는 칸 수를"
        f" 맞힌 몫 {m['held_hit']:.3f} (늘 안 돈다고 하면 {m['held_hit_if_always_still']:.3f},"
        f" 앞 줄을 되풀이하면 {m['held_hit_if_repeat_last']:.3f}),"
        f" 실제로 돈 줄만 {m['held_hit_when_moved']:.3f}"
        f" (앞 줄을 되풀이하면 {m['held_hit_when_moved_if_repeat_last']:.3f}),"
        f" {int(p['ahead']) / 100:g}초를 혼자 굴린 끝의 차 {m['roll_drift_ticks_at_end']:.2f}칸"
    )


# ---- 모형 안에서 고침을 배우기 ----

STILL_TICKS = 10
"""그 관절의 노린 자리가 이만큼 그대로면 서 있어야 할 때다"""
PREVIEW = (5, 20)
"""정책이 미리 보는 노린 자리: 이만큼 뒤의 줄까지 바뀔 양 (궤적은 미리 정해져 있어 컨트롤러가 안다)"""
OBS = SIZE + 3 + len(PREVIEW)
SHAKE_FAST, SHAKE_SLOW = 0.5, 0.12
"""줄마다의 떨림: 벗어난 양의 빠른 평균과 느린 평균의 차 (2 ~ 11 Hz쯤만 남는다)"""


def load_twin(folder: Path, device: str) -> Twin:
    import torch

    saved = torch.load(folder / "model.pt", map_location=device)
    nets = []
    for state in saved["nets"]:
        model = net().to(device)
        model.load_state_dict(state)
        nets.append(model.eval().requires_grad_(False))
    return Twin(nets, device)


class Practice:
    """배운 응답 모형 안의 연습: 실물 기록의 노린 자리(궤적)를 따라가되, 관절마다 서보에 보낼 목표를 "노린 자리 + 고침(칸)"으로 정한다.

    줄마다 고침을 한 칸 올리거나 내리거나 그대로 둔다. 점수는 노린 자리에서 벗어난 양, 서 있어야 할 때 움직인 양, 떨림, 고침을 바꾼
    횟수, 모형들이 서로 다르게 답한 정도(기록에 없던 명령)다. 서보 기록으로 배운 모형이면 이 고침이 컨트롤러의 손으로 짠 보정(처짐
    보정, 출발 밀어 주기)의 자리에 들어간다: replay면 고르지 않고 기록의 보정을 그대로 다시 보낸다 (견줄 바탕)."""

    def __init__(
        self,
        twin: Twin,
        chunk: F,
        o: argparse.Namespace,
        replay: bool = False,
        force: bool = False,
    ) -> None:
        import torch

        self.twin, self.o, self.replay, self.force = twin, o, replay, force
        """force: 관절이 도는 양도 기록 그대로 따라간다 (기록의 컨트롤러가 줄마다 본 것과 한 것을 다시 만든다)"""
        x = torch.as_tensor(chunk, device=twin.device)
        self.real_q, self.sent, self.plan = x[:, :, 0], x[:, :, 1], x[:, :, 2]
        self.n, self.t = len(x), K + 3
        self.lag, self.reach = int(o.lag), float(o.reach)
        """lag: 서보에서 읽은 목표는 지난 박자에 쓴 것이다 (서보 기록이면 1)"""
        twin.start(self.real_q[:, : K + 3], self.sent[:, : K + 3])
        # 시작할 때의 고침은 기록의 컨트롤러가 그때 쓰던 보정이다 (로봇 모듈의 기록이면 0)
        first = self.sent[:, self.t - 1] - self.plan[:, self.t - 1 - self.lag]
        self.fix = first.clamp(-self.reach, self.reach)
        self.which = torch.randint(len(twin.nets), (self.n,), device=twin.device)
        self.calm = torch.zeros(self.n, 6, device=twin.device)
        """그 관절의 노린 자리가 그대로였던 줄 수"""
        err = self.plan[:, self.t - 1] - twin.q
        self.fast, self.slow = err.clone(), err.clone()

    def seen(self) -> Any:
        """정책이 보는 것 (흐름, 6, OBS): 모형이 보는 흐름(보낸 목표 기준)에, 노린 자리에서 벗어난 양, 지금의 고침, 서 있을 때인지,
        노린 자리가 곧 바뀔 양."""
        import torch

        tw = self.twin
        angle = torch.deg2rad(tw.q[:, list(POSTURE)] * STEP_DEG)
        pose = torch.cat([angle.sin(), angle.cos()], dim=1)[:, None, :].expand(-1, 6, -1)
        x = tensor_in(
            {
                "e": tw.e.transpose(1, 2),
                "dg": tw.dg[:, -K:].transpose(1, 2),
                "dq": tw.dq[:, -K:].transpose(1, 2),
                "pose": pose,
                "other": torch.stack([tw._other(tw.dq), tw._other(tw.dg)], dim=2),
                "joint": torch.arange(6, device=tw.device).expand(self.n, 6),
            }
        )
        now = self.plan[:, self.t - 1]
        last = self.plan.shape[1] - 1
        ahead = [
            ((self.plan[:, min(self.t - 1 + k, last)] - now) / 4).clamp(-5, 5)[..., None]
            for k in PREVIEW
        ]
        off = ((now - tw.q) / 4).clamp(-5, 5)
        still = (self.calm >= STILL_TICKS).float()
        return torch.cat(
            [x, off[..., None], self.fix[..., None] / self.reach, still[..., None], *ahead], dim=-1
        )

    def step(self, move: Any) -> tuple[Any, dict[str, Any]]:
        """move (흐름, 6)은 -1, 0, +1: 고침을 그만큼 바꾼다. 점수 (흐름, 6)와 재는 것들을 낸다."""
        import torch

        o = self.o
        base = self.plan[:, self.t - self.lag]
        if self.replay:
            goal = self.sent[:, self.t]
            self.fix = goal - base
        else:
            self.fix = (self.fix + move).clamp(-self.reach, self.reach)
            goal = base + self.fix
        plan = self.plan[:, self.t]
        same = (plan - self.plan[:, self.t - 1]).abs() < 1e-6
        self.calm = torch.where(same, self.calm + 1, torch.zeros_like(self.calm))
        forced = self.real_q[:, self.t] - self.real_q[:, self.t - 1] if self.force else None
        dq, doubt = self.twin.step(goal, self.which, forced)
        self.t += 1
        err = plan - self.twin.q
        self.fast = self.fast + SHAKE_FAST * (err - self.fast)
        self.slow = self.slow + SHAKE_SLOW * (err - self.slow)
        shake = (self.fast - self.slow).abs()
        off = err.abs()
        still = self.calm >= STILL_TICKS
        score = (
            -o.off * off * torch.where(still, 1.0, o.follow)
            - o.jitter * dq.abs() * still
            - o.shake * shake
            - o.effort * move.abs()
            - o.doubt * doubt
        )
        return score, {"off": off, "moved": dq.abs(), "still": still, "doubt": doubt}

    @property
    def left(self) -> int:
        return self.plan.shape[1] - self.t


def actor_critic() -> tuple[Any, Any]:
    import torch

    def mlp(out: int) -> Any:
        return torch.nn.Sequential(
            torch.nn.Linear(OBS, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, out),
        )

    return mlp(3), mlp(1)


def trial(
    twin: Twin,
    chunk: F,
    o: argparse.Namespace,
    actor: Any | None,
    greedy: bool = False,
) -> dict[str, float]:
    """토막들을 한 번 굴려 잰다. actor가 없으면 기록의 보정을 그대로 다시 보낸다 (지금의 컨트롤러)."""
    import torch

    env = Practice(twin, chunk, o, replay=actor is None)
    total = {k: 0.0 for k in ("off_still", "off_moving", "moved_still", "doubt", "score", "fix")}
    count = {"still": 0.0, "moving": 0.0, "all": 0.0}
    qs = []
    with torch.inference_mode():
        while env.left > 0:
            if actor is None:
                move = torch.zeros(env.n, 6, device=twin.device)
            else:
                logits = actor(env.seen())
                pick = (
                    logits.argmax(-1)
                    if greedy
                    else torch.distributions.Categorical(logits=logits).sample()
                )
                move = pick.float() - 1
            score, m = env.step(move)
            st = m["still"].float()
            total["off_still"] += float((m["off"] * st).sum())
            total["off_moving"] += float((m["off"] * (1 - st)).sum())
            total["moved_still"] += float((m["moved"] * st).sum())
            total["doubt"] += float(m["doubt"].sum())
            total["score"] += float(score.sum())
            total["fix"] += float(env.fix.abs().sum())
            count["still"] += float(st.sum())
            count["moving"] += float((1 - st).sum())
            count["all"] += st.numel()
            qs.append(twin.q.clone())
    q = torch.stack(qs, dim=1).cpu().numpy()
    return {
        "off_still_ticks": total["off_still"] / max(count["still"], 1),
        "off_moving_ticks": total["off_moving"] / max(count["moving"], 1),
        "moved_still_ticks_per_s": 100 * total["moved_still"] / max(count["still"], 1),
        **shakes(q, chunk[:, K + 3 :, 2]),
        "doubt": total["doubt"] / count["all"],
        "score": total["score"] / count["all"],
        "fix_abs_ticks": total["fix"] / count["all"],
    }


def shakes(q: F, plan: F) -> dict[str, float]:
    """토막들 (토막, 줄, 6)의 떨림: 노린 자리가 내내 그대로인 토막과 아닌 토막을 갈라, 오간 폭과 5 ~ 15 Hz로 흔들린 양."""
    flat = np.abs(np.diff(plan, axis=1)).sum(axis=1) == 0
    ptp = np.ptp(q, axis=1)
    shake = band_rms(q - plan)

    def mean(a: Any) -> float:
        return float(a.mean()) if a.size else float("nan")

    return {
        "still_ptp_over3": mean(ptp[flat] > 3),
        "still_ptp_mean": mean(ptp[flat]),
        "still_shake": mean(shake[flat]),
        "still_shake_over1": mean(shake[flat] > 1),
        "moving_shake": mean(shake[~flat]),
        "moving_shake_over1": mean(shake[~flat] > 1),
        "j3_still_shake_over1": mean(shake[:, 2][flat[:, 2]] > 1),
        "j3_moving_shake_over1": mean(shake[:, 2][~flat[:, 2]] > 1),
    }


def clone(o: argparse.Namespace) -> None:
    """기록의 컨트롤러(손으로 짠 보정)가 줄마다 본 것과 한 것(고침을 올림·그대로·내림)을 다시 만들어, 그것을 흉내 내는 정책을 가르친다.

    쓰임은 둘이다: (1) 흉내 낸 정책을 모형 안에서 닫힌 고리로 굴려, 지금의 팔이 내는 벗어남과 떨림이 모형 안에서도 나오는지 본다
    (기록의 목표를 그대로 다시 보내는 것은 열린 고리라, 보정과 서보가 서로 물고 도는 떨림이 빠진다) (2) 강화학습의 출발점."""
    import torch

    began = time.time()
    torch.manual_seed(o.seed)
    rng = np.random.default_rng(o.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    twin = load_twin(Path(o.model), device)
    made = json.loads((Path(o.model) / "motion.json").read_text(encoding="utf-8"))
    held = made["params"]["hold"].split(",")
    servo = made["params"].get("level") == "servo"
    o.lag, o.reach = (1 if servo else 0), o.reach or (16.0 if servo else 3.0)
    o.off = o.jitter = o.shake = o.effort = o.doubt = o.follow = 0.0
    book = flows(Path(o.data))
    learn_parts = [p for g, parts in book.items() if g not in held for p in parts]
    held_parts = [p for g in held for p in book[g]]

    def watched(parts: list[Flow], most: int) -> tuple[Any, Any]:
        env = Practice(twin, starts(parts, o.ahead, most, rng), o, replay=True, force=True)
        xs, ys = [], []
        with torch.inference_mode():
            while env.left > 0:
                x, before = env.seen(), env.fix.clamp(-o.reach, o.reach)
                env.step(torch.zeros(env.n, 6, device=device))
                move = (env.fix.clamp(-o.reach, o.reach) - before).round().clamp(-1, 1)
                xs.append(x.reshape(-1, OBS))
                ys.append((move + 1).long().reshape(-1))
        return torch.cat(xs), torch.cat(ys)

    x, y = watched(learn_parts, o.chunks)
    xt, yt = watched(held_parts, o.test)
    share = torch.bincount(y, minlength=3).float() / len(y)
    actor, critic = actor_critic()
    actor, critic = actor.to(device), critic.to(device)
    opt = torch.optim.AdamW(actor.parameters(), lr=o.lr, weight_decay=1e-4)
    steps = o.epochs * (len(y) // o.batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=o.lr, total_steps=steps)
    history: list[tuple[str, float, int]] = []
    for i in range(steps):
        at = torch.randint(len(y), (o.batch,), device=device)
        loss = torch.nn.functional.cross_entropy(actor(x[at]), y[at])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        plan.step()
        if (i + 1) % max(steps // 10, 1) == 0:
            with torch.inference_mode():
                nll = float(torch.nn.functional.cross_entropy(actor(xt), yt))
            history += [("train_nll", float(loss), i + 1), ("held_nll", nll, i + 1)]
            print(f"{i + 1}/{steps}: 배운 쪽 {float(loss):.4f}, 빼 둔 판 {nll:.4f}", flush=True)
    with torch.inference_mode():
        said = actor(xt).argmax(-1)
        moved = yt != 1
        hit_moved = float((said[moved] == yt[moved]).float().mean())
        hit = float((said == yt).float().mean())
    test = starts(held_parts, o.ahead, o.test, rng)
    real = shakes(test[:, K + 3 :, 0], test[:, K + 3 :, 2])
    open_loop = trial(twin, test, o, None)
    closed = trial(twin, test, o, actor)
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"actor": actor.state_dict(), "critic": critic.state_dict(), "OBS": OBS, "reach": o.reach},
        out / "policy.pt",
    )
    note = {
        "kind": "clone",
        "params": {
            "how": "clone",
            "model": Path(o.model).name,
            "model_run": track.run_of(Path(o.model)),
            "hold": ",".join(held),
            "rows": len(y),
            "held_rows": len(yt),
            "share_down_stay_up": [round(float(v), 5) for v in share],
            **{
                k: getattr(o, k)
                for k in ("chunks", "test", "ahead", "epochs", "batch", "lr", "seed")
            },
            "reach_ticks": o.reach,
            "lag": o.lag,
        },
        "metrics": {
            "held_hit": hit,
            "held_hit_when_moved": hit_moved,
            **{f"real_{k}": round(v, 5) for k, v in real.items()},
            **{f"open_{k}": round(v, 5) for k, v in open_loop.items()},
            **{f"closed_{k}": round(v, 5) for k, v in closed.items()},
        },
        "history": history,
        "dataset": made["dataset"],
        "digest": made["digest"],
        "started": began,
        "ended": time.time(),
        "where": "배운 응답 모형 안 (지금의 컨트롤러를 흉내 낸 것)",
    }
    (out / "motion.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in note.items() if k != "history"}, ensure_ascii=False, indent=1)
    )
    track.after_training("motion", out, o.name)


def learn(o: argparse.Namespace) -> None:
    import torch

    began = time.time()
    torch.manual_seed(o.seed)
    rng = np.random.default_rng(o.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    twin = load_twin(Path(o.model), device)
    made = json.loads((Path(o.model) / "motion.json").read_text(encoding="utf-8"))
    held = made["params"]["hold"].split(",")
    servo = made["params"].get("level") == "servo"
    o.lag = 1 if servo else 0
    o.reach = o.reach or (16.0 if servo else 3.0)
    book = flows(Path(o.data))
    learn_parts = [p for g, parts in book.items() if g not in held for p in parts]
    held_parts = [p for g in held for p in book[g]]
    test = starts(held_parts, o.ahead, o.test, rng)
    actor, critic = actor_critic()
    if o.init:
        # 지금의 컨트롤러를 흉내 낸 정책(clone)에서 출발한다
        actor.load_state_dict(torch.load(Path(o.init) / "policy.pt", map_location="cpu")["actor"])
    else:
        with torch.no_grad():
            actor[-1].bias[1] += o.stay
    actor, critic = actor.to(device), critic.to(device)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=o.lr)
    history: list[tuple[str, float, int]] = []
    before = trial(twin, test, o, None)
    real = shakes(test[:, K + 3 :, 0], test[:, K + 3 :, 2])
    print(
        "빼 둔 판의 실물 기록:",
        json.dumps({k: round(v, 4) for k, v in real.items()}, ensure_ascii=False),
        flush=True,
    )
    print(
        "지금의 컨트롤러 (기록의 보정을 모형 안에서 다시 보냄):",
        json.dumps({k: round(v, 4) for k, v in before.items()}, ensure_ascii=False),
        flush=True,
    )
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for it in range(1, o.iterations + 1):
        env = Practice(twin, starts(learn_parts, o.ahead, o.flows, rng), o)
        obs, moves, logps, scores, values = [], [], [], [], []
        with torch.no_grad():
            while env.left > 0:
                x = env.seen()
                dist = torch.distributions.Categorical(logits=actor(x))
                pick = dist.sample()
                score, _ = env.step(pick.float() - 1)
                obs.append(x)
                moves.append(pick)
                logps.append(dist.log_prob(pick))
                scores.append(score)
                values.append(critic(x).squeeze(-1))
            last = critic(env.seen()).squeeze(-1)
            adv, gain = [], torch.zeros_like(last)
            for t in reversed(range(len(scores))):
                nxt = values[t + 1] if t + 1 < len(values) else last
                delta = scores[t] + o.gamma * nxt - values[t]
                gain = delta + o.gamma * o.lam * gain
                adv.append(gain)
            adv.reverse()
        X = torch.stack(obs).reshape(-1, OBS)
        A = torch.stack(moves).reshape(-1)
        L = torch.stack(logps).reshape(-1)
        ADV = torch.stack(adv).reshape(-1)
        RET = ADV + torch.stack(values).reshape(-1)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(o.epochs):
            order = torch.randperm(len(A), device=device)
            for b in order.split(o.batch):
                dist = torch.distributions.Categorical(logits=actor(X[b]))
                ratio = (dist.log_prob(A[b]) - L[b]).exp()
                gain_ = torch.min(
                    ratio * ADV[b], ratio.clamp(1 - o.clip, 1 + o.clip) * ADV[b]
                ).mean()
                value_loss = (critic(X[b]).squeeze(-1) - RET[b]).pow(2).mean()
                loss = 0.5 * value_loss
                if it > o.warm:  # 처음 몇 번은 값만 맞춘다: 값이 엉터리일 때 정책을 움직이지 않는다
                    loss = loss - gain_ - o.entropy * dist.entropy().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
                opt.step()
        mean_score = float(torch.stack(scores).mean())
        history.append(("train_score", mean_score, it))
        if it % o.every == 0 or it == o.iterations:
            now = trial(twin, test, o, actor)
            history += [(f"held_{k}", float(v), it) for k, v in now.items()]
            print(
                f"{it}/{o.iterations} 배운 쪽 점수 {mean_score:.4f} | 빼 둔 판: "
                + json.dumps({k: round(v, 4) for k, v in now.items()}, ensure_ascii=False),
                flush=True,
            )
    after = trial(twin, test, o, actor)
    sure = trial(twin, test, o, actor, greedy=True)
    torch.save(
        {"actor": actor.state_dict(), "critic": critic.state_dict(), "OBS": OBS, "reach": o.reach},
        out / "policy.pt",
    )
    note = {
        "kind": "policy",
        "params": {
            "how": "ppo",
            "model": Path(o.model).name,
            "model_run": track.run_of(Path(o.model)),
            "hold": ",".join(held),
            **{
                k: getattr(o, k)
                for k in (
                    "iterations",
                    "flows",
                    "ahead",
                    "test",
                    "off",
                    "follow",
                    "jitter",
                    "shake",
                    "effort",
                    "doubt",
                    "gamma",
                    "lam",
                    "lr",
                    "epochs",
                    "batch",
                    "clip",
                    "entropy",
                    "stay",
                    "warm",
                    "seed",
                )
            },
            "reach_ticks": o.reach,
            "lag": o.lag,
            "level": "servo" if servo else "state",
            "init": Path(o.init).name if o.init else "",
        },
        "metrics": {
            **{f"real_{k}": round(v, 5) for k, v in real.items()},
            **{f"before_{k}": round(v, 5) for k, v in before.items()},
            **{f"after_{k}": round(v, 5) for k, v in after.items()},
            **{f"greedy_{k}": round(v, 5) for k, v in sure.items()},
        },
        "history": history,
        "dataset": made["dataset"],
        "digest": made["digest"],
        "started": began,
        "ended": time.time(),
        "where": "배운 응답 모형 안 (실물에서는 해 보지 않았다)",
    }
    (out / "motion.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(note["metrics"], ensure_ascii=False, indent=1))
    track.after_training("motion", out, o.name)


def main() -> None:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("games", nargs="+")
    r.add_argument("--out", required=True)
    r = sub.add_parser("read-servo")
    r.add_argument("games", nargs="+", help="컨트롤러 기록의 mcap 파일이나 그 폴더")
    r.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("data")
    f.add_argument("--out", required=True)
    f.add_argument("--name", default="")
    f.add_argument("--hold", default="2026-12-23_21-13-38", help="빼 둘 판 이름의 일부")
    f.add_argument("--nets", type=int, default=3)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch", type=int, default=4096)
    f.add_argument("--lr", type=float, default=2e-3)
    f.add_argument("--ahead", type=int, default=150)
    f.add_argument("--chunks", type=int, default=3000)
    f.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("learn")
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--flows", type=int, default=1024, help="한 번에 굴리는 흐름 수")
    p.add_argument("--ahead", type=int, default=150, help="굴리는 줄 수 (1.5초)")
    p.add_argument("--test", type=int, default=2000, help="빼 둔 판에서 재는 토막 수")
    p.add_argument("--off", type=float, default=1.0, help="계획에서 벗어난 한 칸의 벌점")
    p.add_argument(
        "--follow",
        type=float,
        default=1.0,
        help="움직이는 동안의 벗어남은 벌점에 이 몫만 넣는다 (따라가는 동안의 뒤처짐보다 떨림과 선 자리를 무겁게 볼 때 줄인다)",
    )
    p.add_argument("--jitter", type=float, default=2.0, help="서 있어야 할 때 움직인 한 칸의 벌점")
    p.add_argument("--shake", type=float, default=1.0, help="떨림(2 ~ 11 Hz로 흔들린 한 칸)의 벌점")
    p.add_argument(
        "--reach",
        type=float,
        default=0.0,
        help="고침의 한계 [칸] (0이면 서보 기록의 모형은 16, 로봇 모듈 기록의 모형은 3)",
    )
    p.add_argument("--effort", type=float, default=0.05, help="고침을 바꾼 한 번의 벌점")
    p.add_argument("--doubt", type=float, default=3.0, help="모형들이 서로 다른 정도(0 ~ 1)의 벌점")
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument(
        "--stay",
        type=float,
        default=4.0,
        help="처음에 '고침을 그대로 둔다' 쪽으로 기울이는 양: 고침 없는 지금의 팔에서 출발해 배운다",
    )
    p.add_argument("--init", default="", help="출발할 정책의 폴더 (clone이 쓴 것)")
    p.add_argument(
        "--warm", type=int, default=0, help="처음 이만큼은 값만 맞추고 정책은 그대로 둔다"
    )
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("clone")
    c.add_argument("model")
    c.add_argument("data")
    c.add_argument("--out", required=True)
    c.add_argument("--name", default="")
    c.add_argument("--chunks", type=int, default=6000, help="배울 토막 수 (1.5초씩)")
    c.add_argument("--test", type=int, default=2000)
    c.add_argument("--ahead", type=int, default=150)
    c.add_argument("--reach", type=float, default=0.0)
    c.add_argument("--epochs", type=int, default=4)
    c.add_argument("--batch", type=int, default=8192)
    c.add_argument("--lr", type=float, default=2e-3)
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("said")
    d.add_argument("model")
    o = a.parse_args()
    {
        "read": read,
        "read-servo": read_servo,
        "fit": fit,
        "clone": clone,
        "learn": learn,
        "said": said,
    }[o.cmd](o)


if __name__ == "__main__":
    sys.exit(main())
