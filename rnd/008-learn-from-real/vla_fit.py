# pyright: reportMissingImports=false
"""SmolVLA를 우리 밀기 그림으로 돌린다: 생각 한 번(infer), 짧은 학습과 뺀 밀기에서 견주기(fit).

데이터의 꼴은 `vla_data.py`에 적었다. lerobot이 든 따로 된 가상환경(build/vla/.venv)에서 돈다.

    python -X utf8 vla_fit.py infer --data <데이터셋> --out <폴더>
    python -X utf8 vla_fit.py fit --data <데이터셋> --out <폴더> --hold run2-10
    python -X utf8 vla_fit.py fit --data <실물 데이터셋> <트윈 데이터셋> --out <폴더> --hold run2-10 --name mix
    python -X utf8 vla_fit.py marks --weights <가르친 가중치 폴더> --data <데이터셋> --out <폴더>   # 가르치지 않고 맞혀만 본다

데이터셋을 여럿 주면 섞어 배운다 (실물 밀기 몇 개 + 트윈에서 그린 밀기 많이). 배치의 실물 몫은 `--real-share`로 정한다: 실물이
훨씬 적어, 고르게 뽑으면 실물 걸음이 거의 안 나온다 (Maddukuri 2025의 섞는 비율).

정한 것과 까닭:
- 배치는 lerobot의 데이터셋 없이 바로 만든다. `SmolVLAPolicy.forward`가 읽는 것은 그림, 상태, 글 토막, 움직임,
  `action_is_pad`뿐이다 (lerobot 0.7.1의 modeling_smolvla.py를 읽고 확인).
- 한꺼번에 내는 걸음은 넷(`CHUNK`)이다. 걸음마다 멈춰 다시 보고 정하므로 쓰는 것은 첫 걸음뿐이고, 뒤의 셋은 그만이
  가까운지를 배우게 하는 몫이다. 가장 짧은 밀기가 11걸음이라 길면 대부분 "그만 뒤"가 된다.
- 고르게 맞추는 평균·표준편차는 배우는 밀기만으로 낸다 (뺀 밀기의 값이 새지 않게).
- 배우는 가중치는 32비트로 올린다. `smolvla_base`는 움직임 내는 부분의 97 %를 16비트(bfloat16)로 읽어 들여, 그대로
  배우면 작은 고침이 반올림으로 사라질 수 있다. `--half`는 올리지 않고 견줘 볼 때 쓴다.
- `--no-state`는 상태 9칸을 모두 못 읽은 것으로 두고 그림과 글만으로 배운다 (그림 쪽 길에서 배울 것이 있는지 잰다).
- 움직임은 난수에서 풀려 나오므로 걸음마다 `DRAWS`번 뽑아 평균과 그만의 몫을 본다. 몫이 절반을 넘으면 그만이다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 네트워크를 쓰지 않는다
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import track
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer
from vla_data import ACTION, SIZE, STATE, Episode, Stats, chunk_of, read_dataset

BASE = "lerobot/smolvla_base"
VIEW = "observation.images.wrist"
CHUNK = 4
DRAWS = 16
DEVICE = "cuda"
WIDE_MM = 2.5
"""더 갈 양이 이보다 크면 넓은 밀기(4 mm), 작으면 좁은 밀기(1 mm)로 옮긴다 (`extract.py`의 `vla|…`가 옮기는 경계와 같다)"""

Batch = dict[str, torch.Tensor]


class Steps(Dataset[Batch]):
    """밀기들의 걸음 하나하나를 `SmolVLAPolicy.forward`가 받는 칸으로 낸다. 그림은 uint8이고 정책이 0 ~ 1로 바꾼다."""

    def __init__(
        self,
        episodes: Sequence[Episode],
        stats: Stats,
        tokens: dict[str, Batch],
        no_state: bool = False,
    ):
        self.episodes = list(episodes)
        self.no_state = no_state
        self.stats = stats
        self.tokens = tokens
        self.at = [(i, t) for i, e in enumerate(self.episodes) for t in range(len(e))]

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, n: int) -> Batch:
        i, t = self.at[n]
        e = self.episodes[i]
        state = np.full_like(e.state[t], np.nan) if self.no_state else e.state[t]
        action, pad = chunk_of(e.action, t, CHUNK, alone=bool(e.meta.get("labels")))
        return {
            VIEW: torch.from_numpy(e.image(t).copy()).permute(2, 0, 1),
            "observation.state": torch.from_numpy(self.stats.state_in(state)),
            "action": torch.from_numpy(self.stats.action_in(action)),
            "action_is_pad": torch.from_numpy(pad),
            **self.tokens[e.task],
        }


def tokens_of(tasks: Sequence[str], cfg: SmolVLAConfig) -> dict[str, Batch]:
    """글 지시를 토막으로. 끝에 줄바꿈을 붙이고 길이를 맞추는 것은 lerobot의 processor_smolvla.py와 같다."""
    tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)
    names = sorted(set(tasks))
    out = tok(
        [t + "\n" for t in names],
        padding="max_length",
        max_length=cfg.tokenizer_max_length,
        padding_side="right",
        return_tensors="pt",
    )
    if out["input_ids"].shape[1] > cfg.tokenizer_max_length:
        raise ValueError(f"글 지시가 {cfg.tokenizer_max_length}토막보다 길다")
    return {
        t: {
            "observation.language.tokens": out["input_ids"][i],
            "observation.language.attention_mask": out["attention_mask"][i].bool(),
        }
        for i, t in enumerate(names)
    }


def policy_of(half: bool = False) -> SmolVLAPolicy:
    """미리 배운 SmolVLA에 우리 칸 수를 넣는다. 칸은 안에서 32칸으로 채워지므로 가중치는 그대로 맞는다.
    half가 아니면 배우는 가중치를 32비트로 올린다."""
    cfg = SmolVLAConfig.from_pretrained(BASE)
    w, h = SIZE
    cfg.input_features = {
        VIEW: PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2 * len(STATE),)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(len(ACTION),))}
    cfg.chunk_size = cfg.n_action_steps = CHUNK
    cfg.freeze_vision_encoder = True
    cfg.train_expert_only = True
    cfg.device = DEVICE
    policy = SmolVLAPolicy.from_pretrained(BASE, config=cfg).to(DEVICE)
    if not half:
        for p in policy.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return policy


def to_gpu(batch: Batch) -> Batch:
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


def bf16() -> torch.autocast:
    return torch.autocast(DEVICE, dtype=torch.bfloat16)


def noise_of(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, CHUNK, 32, generator=g).to(DEVICE)


def gigabytes() -> float:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def middle(seconds: Sequence[float]) -> float:
    return round(float(np.median(seconds)), 4)


@torch.inference_mode()
def loss_of(policy: SmolVLAPolicy, steps: Steps) -> float:
    """같은 난수와 같은 풀기 때로 재는 loss (걸음 사이를 견줄 수 있게). 걸음마다 풀기 때 넷."""
    policy.eval()
    total, count = 0.0, 0
    for i, batch in enumerate(DataLoader(steps, batch_size=32)):
        batch = to_gpu(batch)
        n = len(batch["action"])
        for j, when in enumerate((0.2, 0.4, 0.6, 0.8)):
            with bf16():
                loss, _ = policy.forward(
                    dict(batch), noise_of(n, 100 * i + j), torch.full((n,), when, device=DEVICE)
                )
            total, count = total + float(loss) * n, count + n
    return total / count


@torch.inference_mode()
def guess(policy: SmolVLAPolicy, steps: Steps, n: int, picture: int | None = None) -> np.ndarray:
    """걸음 하나에서 뽑은 움직임 (DRAWS, CHUNK, 2) [mm, 그만]. `picture`를 주면 같은 밀기의 그 걸음 그림으로 바꿔 본다."""
    one = steps[n]
    if picture is not None:
        e = steps.episodes[steps.at[n][0]]
        one[VIEW] = torch.from_numpy(e.image(picture).copy()).permute(2, 0, 1)
    batch = {k: v.expand(DRAWS, *v.shape) for k, v in to_gpu(one).items() if "action" not in k}
    with bf16():
        z = policy.predict_action_chunk(batch, noise=noise_of(DRAWS, n))
    return steps.stats.action_out(z.float().cpu().numpy())


def table_of(policy: SmolVLAPolicy, steps: Steps) -> list[dict[str, Any]]:
    """걸음마다 예측과 실제. swapped는 같은 밀기의 다른 걸음(차례를 뒤집은) 그림을 넣었을 때다: 그림을 보는지 잰다."""
    rows = []
    for n, (i, t) in enumerate(steps.at):
        e = steps.episodes[i]
        g = guess(policy, steps, n)[:, 0]
        s = guess(policy, steps, n, len(e) - 1 - t)[:, 0]
        rows.append(
            {
                "push": e.folder.name,
                "k": t + 1,
                "at_mm": round(float(e.state[t, 0]), 2),
                "real_mm": round(float(e.action[t, 0]), 2),
                "real_stop": int(e.action[t, 1]),
                "guess_mm": round(float(g[:, 0].mean()), 2),
                "guess_mm_std": round(float(g[:, 0].std()), 2),
                "stop_share": round(float((g[:, 1] > 0.5).mean()), 2),
                "swapped_mm": round(float(s[:, 0].mean()), 2),
                "swapped_stop_share": round(float((s[:, 1] > 0.5).mean()), 2),
            }
        )
    return rows


def write_table(file: Path, rows: Sequence[dict[str, Any]]) -> None:
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(rows: Sequence[dict[str, Any]], usual_mm: float) -> dict[str, Any]:
    """표 하나의 요약. usual은 늘 배운 밀기의 평균만큼 가고 그만두지 않는 셈이다 (이보다 못하면 배운 것이 없다)."""
    real = np.array([r["real_mm"] for r in rows])
    mm = np.array([r["guess_mm"] for r in rows])
    go = np.array([r["real_stop"] == 0 for r in rows])
    said_go = np.array([r["stop_share"] <= 0.5 for r in rows])
    pushes = list(dict.fromkeys(r["push"] for r in rows))
    return {
        "steps": len(rows),
        # 답과 같은 쪽을 고른 걸음의 몫: 그만과 밀기만 가른 것, 좁은 밀기·넓은 밀기·그만 셋으로 가른 것
        "same_stop": round(float((go == said_go).mean()), 3),
        "same_move": round(
            float(((go == said_go) & (~go | ((real >= WIDE_MM) == (mm >= WIDE_MM)))).mean()), 3
        ),
        "mae_mm": round(float(np.abs(mm - real)[go].mean()), 3) if go.any() else None,
        "usual_mae_mm": round(float(np.abs(usual_mm - real)[go].mean()), 3) if go.any() else None,
        "swapped_shift_mm": round(
            float(np.mean([abs(r["swapped_mm"] - r["guess_mm"]) for r in rows])), 3
        ),
        "real_stop_at": {p: max(r["k"] for r in rows if r["push"] == p) for p in pushes},
        # 답이 그만인 걸음 (한 대로 적힌 밀기는 마지막 걸음 하나, 교사의 답이 붙은 밀기는 여럿일 수 있다)
        "told_stop_at": {
            p: [r["k"] for r in rows if r["push"] == p and r["real_stop"] == 1] for p in pushes
        },
        "guess_stop_at": {
            p: [r["k"] for r in rows if r["push"] == p and r["stop_share"] > 0.5] for p in pushes
        },
    }


def infer(a: argparse.Namespace) -> None:
    """배우기 전 모델에 실물 그림을 한 장씩 모두 넣는다. 나온 mm는 뜻이 없다 (우리 움직임을 배운 적이 없다)."""
    t = time.perf_counter()
    policy = policy_of(half=True)  # 생각만 할 때는 16비트 그대로가 가볍다
    loaded = time.perf_counter() - t
    episodes = read_dataset(a.data)
    steps = Steps(
        episodes, Stats.of(episodes), tokens_of([e.task for e in episodes], policy.config)
    )
    torch.cuda.reset_peak_memory_stats()
    read, think, rows = [], [], []
    policy.eval()
    for n, (i, k) in enumerate(steps.at):
        t = time.perf_counter()
        batch = {k: v[None] for k, v in to_gpu(steps[n]).items() if "action" not in k}
        torch.cuda.synchronize()
        read.append(time.perf_counter() - t)
        t = time.perf_counter()
        with torch.inference_mode(), bf16():
            z = policy.predict_action_chunk(batch, noise=noise_of(1, n))
        torch.cuda.synchronize()
        think.append(time.perf_counter() - t)
        z = z.float().cpu().numpy()[0]
        mm = steps.stats.action_out(z)
        rows.append(
            {
                "push": steps.episodes[i].folder.name,
                "k": k + 1,
                "raw": z.round(3).tolist(),
                "mm_stop": mm.round(3).tolist(),
            }
        )
    raw = np.array([r["raw"] for r in rows])
    done = {
        "load_s": round(loaded, 1),
        "pictures": len(rows),
        "read_s": middle(read),
        "think_first_s": round(think[0], 3),
        "think_s": middle(think[1:]),
        "think_max_s": round(max(think[1:]), 4),
        "peak_GB": gigabytes(),
        "shape": list(raw.shape),
        "finite": bool(np.isfinite(raw).all()),
        "raw_mean": raw.mean(axis=(0, 1)).round(3).tolist(),
        "raw_std": raw.std(axis=(0, 1)).round(3).tolist(),
    }
    (a.out / "infer.json").write_text(
        json.dumps({**done, "rows": rows}, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(done, ensure_ascii=False))


def games_seen(weights: Path) -> set[str]:
    """그 가중치가 배운 실물 판의 이름. 가르칠 때 적어 둔 것(result.json의 real_games)이 없으면 가르친 데이터셋들(data)에서
    모은다 (그때는 지워진 데이터셋의 판을 알 수 없다)."""
    file = weights / "result.json"
    if not file.exists():
        return set()
    done = json.loads(file.read_text(encoding="utf-8"))
    if "real_games" in done:
        return set(done["real_games"])
    seen: set[str] = set()
    for folder in done.get("data", []):
        for meta in Path(folder).glob("*/meta.json"):
            seen.add(str(json.loads(meta.read_text(encoding="utf-8")).get("game", "")))
    return seen - {""}


def marks(a: argparse.Namespace) -> None:
    """이미 가르친 가중치(`--weights` 폴더: expert.safetensors, spec.json)로 데이터셋의 걸음을 맞혀 본다. 가르치지 않는다.

    판 뒤에 새 실물 판의 걸음에서 SmolVLA가 교사와 같은 답을 내는지 잰다 (`vla_again.sh`): 걸음마다의 예측과 답은 marks.csv에,
    요약은 marks.json에 쓴다. 요약의 fresh는 그 가중치가 배운 적 없는 판(`games_seen`에 없는 판)의 걸음만 센 것이다:
    데이터셋에는 앞 판들도 같이 들어 있어서, 판마다 남기는 숫자는 이것이다. `--fresh`면 그 걸음만 맞혀 본다 (없으면 모델을
    읽지 않고 fresh를 비워 끝낸다)."""
    started = time.perf_counter()
    episodes = read_dataset(a.data)
    if not episodes:
        raise SystemExit(f"{a.data}에 밀기가 없다")
    seen = games_seen(a.weights)
    game_of = {e.folder.name: str(e.meta.get("game", "")) for e in episodes}
    if a.fresh:
        episodes = [e for e in episodes if game_of[e.folder.name] not in seen]
    done: dict[str, Any] = {
        "weights": a.weights.name,
        "data": str(a.data),
        "seen_games": sorted(seen),
        "pushes": len(episodes),
        "labels": sorted({str(e.meta.get("labels", "")) for e in episodes}),
        "steps": 0,
        "fresh": None,
    }
    if episodes:
        spec = json.loads((a.weights / "spec.json").read_text(encoding="utf-8"))
        stats = Stats.from_json(spec["stats"])
        policy = policy_of()
        missing = policy.load_state_dict(
            load_file(a.weights / "expert.safetensors", device=DEVICE), strict=False
        )
        if missing.unexpected_keys:
            raise SystemExit(f"가중치에 모르는 칸이 있다: {missing.unexpected_keys[:3]}")
        steps = Steps(episodes, stats, tokens_of([e.task for e in episodes], policy.config))
        policy.eval()
        rows = table_of(policy, steps)
        write_table(a.out / "marks.csv", rows)
        usual = float(stats.action_mean[0])
        fresh = [r for r in rows if game_of[r["push"]] not in seen]
        done.update(score(rows, usual))
        if fresh:
            done["fresh"] = {
                "games": sorted({game_of[r["push"]] for r in fresh}),
                "pushes": len({r["push"] for r in fresh}),
                **score(fresh, usual),
            }
    done["total_s"] = round(time.perf_counter() - started, 1)
    (a.out / "marks.json").write_text(
        json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(done, ensure_ascii=False, indent=1))


def warm_then_cosine(warm: int, steps: int) -> Callable[[int], float]:
    """배우는 빠르기: 짧게 올리고 코사인으로 1/40까지 내린다 (SmolVLA 기본의 꼴. 기본의 올리기 1,000걸음은 이 학습보다 길다)."""

    def rate(k: int) -> float:
        if k < warm:
            return (k + 1) / warm
        return 0.025 + 0.975 * 0.5 * (1 + float(np.cos(np.pi * (k - warm) / max(1, steps - warm))))

    return rate


def some(steps: Steps, most: int, seed: int = 0) -> Steps:
    """걸음이 많으면 고르게 뽑은 most개만 남긴 것 (loss와 표를 재는 데 쓴다)."""
    if len(steps) <= most:
        return steps
    out = Steps(steps.episodes, steps.stats, steps.tokens, steps.no_state)
    keep = np.sort(np.random.default_rng(seed).choice(len(steps.at), most, replace=False))
    out.at = [steps.at[i] for i in keep]
    return out


def fit(a: argparse.Namespace) -> None:
    kind = ("-half" if a.half else "") + ("-no-state" if a.no_state else "")
    kind += f"-{a.name}" if a.name else ""
    out: Path = a.out / f"hold-{'+'.join(a.hold)}{kind}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    started = time.perf_counter()
    policy = policy_of(a.half)
    episodes = [e for folder in a.data for e in read_dataset(folder)]
    if a.most_sim:
        sim = [e for e in episodes if e.meta.get("source") == "sim"][: a.most_sim]
        episodes = [e for e in episodes if e.meta.get("source") != "sim"] + sim
    names = [e.folder.name for e in episodes]
    if missing := [h for h in a.hold if h not in names]:
        raise SystemExit(f"{missing}이 데이터셋에 없다")
    learn = [e for e in episodes if e.folder.name not in a.hold]
    held = [e for e in episodes if e.folder.name in a.hold]
    stats = Stats.of(learn)
    tokens = tokens_of([e.task for e in episodes], policy.config)
    inside = Steps(learn, stats, tokens, a.no_state)
    outside = Steps(held, stats, tokens, a.no_state)
    usual = float(np.concatenate([e.action[:-1, 0] for e in learn]).mean())
    # 재는 데 쓰는 걸음: 배운 쪽은 실물 모두와 트윈에서 뽑은 것. 트윈이 수천 걸음이라 다 재면 학습보다 오래 걸린다
    real_in = Steps([e for e in learn if e.meta.get("source") != "sim"], stats, tokens, a.no_state)
    sim_in = some(
        Steps([e for e in learn if e.meta.get("source") == "sim"], stats, tokens, a.no_state), 160
    )
    is_real = np.array([inside.episodes[i].meta.get("source") != "sim" for i, _ in inside.at])
    weight = np.ones(len(inside))
    if is_real.any() and (~is_real).any() and a.real_share > 0:
        weight[is_real] = a.real_share / is_real.sum()
        weight[~is_real] = (1 - a.real_share) / (~is_real).sum()

    weights = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    cfg = policy.config
    opt = torch.optim.AdamW(
        weights.values(),
        lr=cfg.optimizer_lr,
        betas=cfg.optimizer_betas,
        eps=cfg.optimizer_eps,
        weight_decay=cfg.optimizer_weight_decay,
        fused=True,
    )
    plan = torch.optim.lr_scheduler.LambdaLR(opt, warm_then_cosine(a.warm, a.steps))
    loader = DataLoader(
        inside,
        batch_size=a.batch,
        sampler=WeightedRandomSampler(
            [float(w) for w in weight], num_samples=a.steps * a.batch, replacement=True
        ),
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )
    log = (out / "loss.jsonl").open("w", encoding="utf-8")

    def note(**row: Any) -> None:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.flush()
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def losses_now() -> dict[str, float]:
        row = {"held_loss": round(loss_of(policy, outside), 4)}
        if len(real_in):
            row["real_loss"] = round(loss_of(policy, real_in), 4)
        if len(sim_in):
            row["sim_loss"] = round(loss_of(policy, sim_in), 4)
        return row

    note(k=0, **losses_now())
    torch.cuda.reset_peak_memory_stats()
    waits, works, losses = [], [], []
    t = time.perf_counter()
    for k, batch in enumerate(loader, 1):
        batch = to_gpu(batch)
        waits.append(time.perf_counter() - t)
        t = time.perf_counter()
        policy.train()
        with bf16():
            loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights.values(), cfg.optimizer_grad_clip_norm)
        opt.step()
        plan.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        torch.cuda.synchronize()
        works.append(time.perf_counter() - t)
        if k % a.every == 0 or k == a.steps:
            note(
                k=k,
                train_loss=round(float(np.mean(losses[-a.every :])), 4),
                **losses_now(),
                step_s=middle(works[-a.every :]),
                wait_s=middle(waits[-a.every :]),
            )
        t = time.perf_counter()
    peak = gigabytes()
    trained = time.perf_counter() - started

    held_rows = table_of(policy, outside)
    learn_rows = table_of(policy, real_in if len(real_in) else some(inside, 120))
    write_table(out / "held.csv", held_rows)
    write_table(out / "learn.csv", learn_rows)
    done = {
        "hold": a.hold,
        "data": [str(d) for d in a.data],
        # 배운 실물 판과, 실물 걸음의 답을 붙인 값 망 (판 뒤의 `marks`가 "배운 적 없는 판"을 가르는 데 쓴다)
        "real_games": sorted(
            {
                str(e.meta["game"])
                for e in learn
                if e.meta.get("source") != "sim" and "game" in e.meta
            }
        ),
        "real_labels": sorted(
            {str(e.meta.get("labels", "")) for e in learn if e.meta.get("source") != "sim"}
        ),
        "half": a.half,
        "no_state": a.no_state,
        "learn_steps": len(inside),
        "learn_real_steps": int(is_real.sum()),
        "learn_sim_steps": int((~is_real).sum()),
        "real_share": a.real_share,
        "trained_M": round(sum(p.numel() for p in weights.values()) / 1e6, 1),
        "steps": a.steps,
        "batch": a.batch,
        "step_s": middle(works),
        "first_step_s": round(works[0], 2),
        "wait_s": middle(waits),
        "peak_GB": peak,
        "load_and_train_s": round(trained, 1),
        "usual_mm": round(usual, 3),
        "held": score(held_rows, usual),
        "learn": score(learn_rows, usual),
    }
    if a.before:
        # 가르치기 전의 가중치가 새 실물 판의 걸음(그 가중치가 배운 적 없는 그림)에서 낸 점수 (`marks`의 fresh): 같은 실행에 남긴다
        done["before"] = json.loads(a.before.read_text(encoding="utf-8"))
    if a.save:
        # 배운 부분만 쓴다 (나머지는 미리 배운 가중치 그대로다). 다시 읽어 같은 답이 나오는지 본다
        file = out / "expert.safetensors"
        save_file({n: p.detach().contiguous() for n, p in weights.items()}, file)
        (out / "spec.json").write_text(
            json.dumps(
                {
                    "base": BASE,
                    "chunk": CHUNK,
                    "state": STATE,
                    "action": ACTION,
                    "stats": stats.to_json(),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        before = guess(policy, outside, len(outside) - 1)
        del policy, opt, plan
        torch.cuda.empty_cache()
        fresh = policy_of(a.half)
        missing = fresh.load_state_dict(load_file(file, device=DEVICE), strict=False)
        after = guess(fresh, outside, len(outside) - 1)
        done["saved_MB"] = round(file.stat().st_size / 2**20)
        done["reload_unexpected"] = len(missing.unexpected_keys)
        done["reload_max_diff"] = float(np.abs(after - before).max())
    done["total_s"] = round(time.perf_counter() - started, 1)
    (out / "result.json").write_text(
        json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(done, ensure_ascii=False, indent=1))
    track.after_training("vla", out, out.name if len(a.data) > 1 else f"real-only-{out.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="SmolVLA를 우리 밀기 그림으로 돌린다")
    sub = ap.add_subparsers(dest="do", required=True)
    for name, run in (("infer", infer), ("fit", fit), ("marks", marks)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--out", type=Path, required=True)
        if name == "infer":
            p.add_argument("--data", type=Path, required=True)
        if name == "marks":
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--weights", type=Path, required=True, help="가르친 가중치의 폴더")
            p.add_argument(
                "--fresh", action="store_true", help="그 가중치가 배운 적 없는 판의 걸음만 본다"
            )
        if name == "fit":
            p.add_argument(
                "--before", type=Path, help="가르치기 전 가중치의 marks.json (결과에 같이 적는다)"
            )
            p.add_argument("--data", type=Path, nargs="+", required=True)
            p.add_argument("--hold", nargs="+", required=True, help="빼 두는 밀기 이름들")
            p.add_argument("--name", default="", help="결과 폴더 이름에 붙일 말")
            p.add_argument("--real-share", type=float, default=0.3, help="배치에서 실물 걸음의 몫")
            p.add_argument("--most-sim", type=int, default=0, help="쓸 트윈 밀기 수 (0이면 모두)")
            p.add_argument("--steps", type=int, default=600)
            p.add_argument("--batch", type=int, default=16)
            p.add_argument("--warm", type=int, default=50)
            p.add_argument(
                "--every", type=int, default=100, help="이 걸음마다 뺀 밀기의 loss를 잰다"
            )
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--half", action="store_true", help="16비트 가중치 그대로 배운다")
            p.add_argument(
                "--no-state", action="store_true", help="상태를 가리고 그림만으로 배운다"
            )
            p.add_argument("--save", action="store_true", help="배운 부분을 쓰고 다시 읽어 견준다")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    a.run(a)
    # 다 쓰고 올린 뒤 바로 끝낸다: 윈도에서 남아 있는 DataLoader 일꾼 때문에 학습이 끝난 뒤에도
    # 프로세스가 한 시간 동안 안 꺼지고 메모리 5.6 GB를 쥐고 있었다 (2026-12-24).
    print("", end="", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
