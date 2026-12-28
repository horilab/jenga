# pyright: reportMissingImports=false
"""SmolVLA를 우리 밀기 그림으로 돌린다: 생각 한 번(infer), 짧은 학습과 뺀 밀기에서 견주기(fit).

데이터의 꼴은 `vla_data.py`에 적었다. lerobot이 든 따로 된 가상환경(build/vla/.venv)에서 돈다.

    python -X utf8 vla_fit.py infer --data <데이터셋> --out <폴더>
    python -X utf8 vla_fit.py fit --data <데이터셋> --out <폴더> --hold run2-10
    python -X utf8 vla_fit.py fit --data <실물 데이터셋> <트윈 데이터셋> --out <폴더> --hold run2-10 --name mix
    python -X utf8 vla_fit.py marks --weights <가르친 가중치 폴더> --data <데이터셋> --out <폴더>   # 가르치지 않고 맞혀만 본다
    python -X utf8 vla_fit.py again --weights <가르친 가중치 폴더> --out <폴더>   # 가르칠 때 빼 둔 걸음의 표를 다시 낸다
    python -X utf8 vla_fit.py fit --data <실물> <트윈…> --out <폴더> --hold run2-10 --hold-sim 5 --name tint \
        --view tint --keep at_mm flex_mm layer index --say block_mm above_mm beside_mm below_mm
                                        # 깊이를 입힌 그림만 보고 (눈이 깊이에서 읽은 숫자는 가린다) 본 것을 말하며 배운다

데이터셋을 여럿 주면 섞어 배운다 (실물 밀기 몇 개 + 트윈에서 그린 밀기 많이). 배치의 실물 몫은 `--real-share`로 정한다: 실물이
훨씬 적어, 고르게 뽑으면 실물 걸음이 거의 안 나온다 (Maddukuri 2025의 섞는 비율).

그림에서 읽게 하는 길 (`Look`): 상태 숫자를 다 주면 모델은 그림을 안 보고 숫자로 답한다 (12-25: 그림을 다른 걸음의 것으로 바꿔도
답이 0.005 mm만 달라졌다). 그래서 눈이 깊이에서 읽은 칸을 가리고(`--keep`), 그 칸의 값을 움직임 뒤에 붙여 같이 말하게
한다(`--say`): 말할 값은 그림에만 있다. 말한 것이 그림에서 나온 것인지는 `vla_marks.py`의 셈으로 잰다 (그림을 안 보고 낼 수 있는
답과 견주기, 그림만 바꿔 보기). 트윈의 탑 다섯에 하나는 빼 두고(`--hold-sim`) 거기서 잰다.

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
- loss는 `SmolVLAPolicy.forward`와 같은 셈을 여기서 한다 (`element_losses`): 그쪽은 모르는 것을 걸음 통째로만 가리는데, 본 것을
  말하는 칸은 칸마다 가려야 한다 (못 읽은 칸, 참값이 없는 실물 걸음). 말하는 칸이 없을 때는 그쪽과 같은 숫자가 나온다.
- 본 것의 답은 트윈에서는 참값이고 실물에서는 눈의 읽기다. 실물의 읽기는 튀는 값이 있어(12-23: 잘 빠진 밀기에서도 위층 읽기가
  -10 ~ 7 mm) 기본으로는 가르치지 않고(`--say-real`을 주면 가르친다), 트윈에서 배운 읽기가 실물 그림에서 맞는지를 잰다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
from vla_data import (
    ACTION,
    SIZE,
    STATE,
    TINT,
    TINT_SIZE,
    TRUTH,
    Episode,
    Said,
    Stats,
    chunk_of,
    keep_only,
    read_dataset,
    seen_truly,
    with_view,
)
from vla_marks import ByDepth, ByState, kept_out, partners, said_score

BASE = "lerobot/smolvla_base"
VIEW = "observation.images.wrist"
"""모델에 넣는 그림의 이름. 카메라는 하나이고, 어느 그림(컬러, 깊이를 입힌 것)을 넣는지는 `Look.view`가 정한다"""
TOKENS, TOKEN_MASK = "observation.language.tokens", "observation.language.attention_mask"
MOVE = slice(0, len(ACTION))
SAY = slice(len(ACTION), None)
CHUNK = 4
DRAWS = 16
DEVICE = "cuda"
ACROSS_CELL = "above_mm"
"""다른 밀기의 그림으로 바꿔 볼 때 짝을 고르는 칸: 이 칸의 참값이 다른 걸음을 짝으로 삼는다 (`across_of`)"""
WIDE_MM = 2.5
"""더 갈 양이 이보다 크면 넓은 밀기(4 mm), 작으면 좁은 밀기(1 mm)로 옮긴다 (`extract.py`의 `vla|…`가 옮기는 경계와 같다)"""

Batch = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Look:
    """모델이 받는 것과 말하는 것.

    view      어느 그림을 보는가: wrist(컬러 그림)나 tint(밀기 시작 뒤로 달라진 깊이를 입힌 그림)
    keep      상태에서 남기는 칸 (None이면 모두). 나머지는 못 읽은 것으로 준다: 눈이 깊이에서 읽은 숫자를 가려 그림에서 읽게 한다
    said      움직임 뒤에 붙여 같이 말하는 "본 것" (None이면 움직임만 낸다)
    say_real  실물 걸음에서도 본 것을 가르치는가. 실물의 답은 눈의 읽기라 튀는 값이 있다: 기본은 참값이 있는 트윈에서만 가르친다
    """

    view: str = "wrist"
    keep: tuple[str, ...] | None = None
    said: Said | None = None
    say_real: bool = False

    @property
    def size(self) -> tuple[int, int]:
        """그림의 크기 (가로, 세로)."""
        return TINT_SIZE if self.view == TINT else SIZE

    @property
    def outputs(self) -> int:
        return len(ACTION) + (len(self.said.cells) if self.said else 0)

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Look:
        """가중치와 같이 적어 둔 것(spec.json)에서. 이 칸들이 없는 옛 가중치는 컬러 그림과 상태를 다 받고 움직임만 낸다."""
        return cls(
            str(d.get("view", "wrist")),
            tuple(d["keep"]) if d.get("keep") else None,
            Said.from_json(d["said"]) if d.get("said") else None,
            bool(d.get("say_real", False)),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "view": self.view,
            "keep": list(self.keep) if self.keep else None,
            "said": self.said.to_json() if self.said else None,
            "say_real": self.say_real,
        }


class Steps(Dataset[Batch]):
    """밀기들의 걸음 하나하나를 `SmolVLAPolicy`가 받는 칸으로 낸다. 그림은 uint8이고 정책이 0 ~ 1로 바꾼다.

    action은 고르게 맞춘 움직임 (CHUNK, 2)이고, 본 것을 말하게 할 때는 그 뒤에 본 것이 줄마다 붙는다 (`Said.joined`).
    action_known은 칸마다 답을 아는가다: 움직임은 `chunk_of`가 모른다고 한 줄이 아니면 알고, 본 것은 그 걸음에서 읽었고 가르치는
    걸음(`Look.say_real`)이면 묶음의 줄 모두에서 안다 (본 것은 지금 걸음의 값이라 다음 움직임을 몰라도 안다). 본 것 연습으로
    그린 밀기(`made`)는 움직임의 답을 모른다: 그린 끌림 앞에서 무엇을 해야 하는지는 물리로 나온 것이 아니라 가르치지 않는다."""

    def __init__(
        self,
        episodes: Sequence[Episode],
        stats: Stats,
        tokens: dict[str, Batch],
        no_state: bool = False,
        look: Look | None = None,
    ):
        self.episodes = list(episodes)
        self.no_state = no_state
        self.stats = stats
        self.tokens = tokens
        self.look = look or Look()
        self.seen = [seen_truly(e) for e in self.episodes]
        self.at = [(i, t) for i, e in enumerate(self.episodes) for t in range(len(e))]

    def __len__(self) -> int:
        return len(self.at)

    def __getitem__(self, n: int) -> Batch:
        i, t = self.at[n]
        e = self.episodes[i]
        look = self.look
        state = e.state[t]
        if self.no_state:
            state = np.full_like(state, np.nan)
        elif look.keep is not None:
            state = keep_only(state, look.keep)
        action, pad = chunk_of(e.action, t, CHUNK, alone=bool(e.meta.get("labels")))
        z = self.stats.action_in(action)
        known = np.repeat(~pad[:, None], z.shape[1], axis=1)
        if made(e):
            known[:] = False
        if look.said is not None:
            seen = self.seen[i][t]
            z = look.said.joined(z, seen)
            taught = look.say_real or e.meta.get("source") == "sim"
            can = np.isfinite(look.said.seen(seen)) & taught
            known = np.concatenate([known, np.repeat(can[None, :], CHUNK, axis=0)], axis=1)
        return {
            VIEW: torch.from_numpy(e.image(t, look.view).copy()).permute(2, 0, 1),
            "observation.state": torch.from_numpy(self.stats.state_in(state)),
            "action": torch.from_numpy(z),
            "action_is_pad": torch.from_numpy(pad),
            "action_known": torch.from_numpy(known),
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
            TOKENS: out["input_ids"][i],
            TOKEN_MASK: out["attention_mask"][i].bool(),
        }
        for i, t in enumerate(names)
    }


def policy_of(half: bool = False, look: Look | None = None) -> SmolVLAPolicy:
    """미리 배운 SmolVLA에 우리 칸 수를 넣는다. 칸은 안에서 32칸으로 채워지므로 가중치는 그대로 맞는다 (본 것을 말하는 칸도
    움직임 칸 뒤의 빈 칸에 든다). half가 아니면 배우는 가중치를 32비트로 올린다."""
    look = look or Look()
    cfg = SmolVLAConfig.from_pretrained(BASE)
    w, h = look.size
    cfg.input_features = {
        VIEW: PolicyFeature(type=FeatureType.VISUAL, shape=(3, h, w)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2 * len(STATE),)),
    }
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(look.outputs,))}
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


def element_losses(
    policy: SmolVLAPolicy,
    batch: Batch,
    noise: torch.Tensor | None = None,
    when: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """걸음·칸마다의 loss (B, CHUNK, 내는 칸 수)와, 답을 아는 칸 (같은 꼴). `SmolVLAPolicy.forward`가 하는 셈 그대로이고
    (lerobot 0.7.1의 modeling_smolvla.py 314 ~ 325줄), 그쪽이 걸음 통째로 가리는 것을 여기서는 부르는 쪽이 칸마다 가린다."""
    images, masks = policy.prepare_images(batch)
    losses = policy.model.forward(
        images,
        masks,
        batch[TOKENS],
        batch[TOKEN_MASK],
        policy.prepare_state(batch),
        policy.prepare_action(batch),
        noise,
        when,
    )
    known = batch["action_known"]
    return losses[:, :, : known.shape[-1]], known


def mean_known(losses: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """답을 아는 칸의 loss 평균 (아는 칸이 없으면 0)."""
    return (losses.float() * known).sum() / known.sum().clamp_min(1)


@torch.inference_mode()
def loss_of(policy: SmolVLAPolicy, steps: Steps) -> dict[str, float]:
    """같은 난수와 같은 풀기 때로 재는 loss (걸음 사이를 견줄 수 있게). 걸음마다 풀기 때 넷.

    all은 답을 아는 칸 모두의 평균이다. 본 것을 말하게 할 때는 움직임 칸(move)과 말하는 칸(say)의 것도 따로 낸다 (아는 칸이
    하나도 없는 쪽은 내지 않는다: 본 것을 가르치지 않는 실물 걸음의 say)."""
    policy.eval()
    parts = {"all": slice(None)}
    if steps.look.said is not None:
        parts |= {"move": MOVE, "say": SAY}
    total, count = dict.fromkeys(parts, 0.0), dict.fromkeys(parts, 0)
    for i, batch in enumerate(DataLoader(steps, batch_size=32)):
        batch = to_gpu(batch)
        n = len(batch["action"])
        for j, when in enumerate((0.2, 0.4, 0.6, 0.8)):
            with bf16():
                losses, known = element_losses(
                    policy, batch, noise_of(n, 100 * i + j), torch.full((n,), when, device=DEVICE)
                )
            for name, cut in parts.items():
                if bool(known[..., cut].any()):
                    total[name] += float(mean_known(losses[..., cut], known[..., cut])) * n
                    count[name] += n
    return {name: total[name] / count[name] for name in parts if count[name]}


@torch.inference_mode()
def guess(
    policy: SmolVLAPolicy,
    steps: Steps,
    n: int,
    picture: int | None = None,
    of: int | None = None,
) -> np.ndarray:
    """걸음 하나에서 뽑은 것 (DRAWS, CHUNK, 2 + 말하는 칸 수): 움직임 [mm, 그만]과, 본 것을 말하게 했으면 그 뒤에 말한 값 [mm].
    `picture`를 주면 그 걸음의 그림으로 바꿔 본다 (상태와 뽑는 난수는 그대로다): 같은 밀기의 걸음이고, `of`를 주면 그 번호
    밀기(`steps.episodes`)의 걸음이다."""
    one = steps[n]
    if picture is not None:
        e = steps.episodes[steps.at[n][0] if of is None else of]
        one[VIEW] = torch.from_numpy(e.image(picture, steps.look.view).copy()).permute(2, 0, 1)
    batch = {k: v.expand(DRAWS, *v.shape) for k, v in to_gpu(one).items() if "action" not in k}
    with bf16():
        z = policy.predict_action_chunk(batch, noise=noise_of(DRAWS, n))
    z = z.float().cpu().numpy()
    move = steps.stats.action_out(z[..., MOVE])
    said = steps.look.said
    return move if said is None else np.concatenate([move, said.spoken(z[..., SAY])], axis=-1)


def across_of(steps: Steps) -> dict[tuple[int, int], tuple[int, int]]:
    """걸음 (밀기 번호, 걸음) → 그림을 바꿔 넣어 볼 다른 밀기의 걸음 (`vla_marks.partners`: 층과 칸이 같고 밀대 깊이가 같으며
    위층이 간 양이 다른 걸음).

    참값이 있는 트윈 밀기끼리만 짝짓는다 (실물의 "본 것"은 튀는 눈의 읽기다). 짝은 재는 걸음(`steps.at`)만이 아니라 그 밀기들의
    걸음 모두에서 찾는다: 뽑은 걸음끼리만 찾으면 깊이가 같은 걸음이 드물다. 위층이 간 양을 말하게 하지 않았으면 비어 있다."""
    said = steps.look.said
    twins = [i for i, e in enumerate(steps.episodes) if e.meta.get("source") == "sim"]
    if said is None or ACROSS_CELL not in said.cells or not twins:
        return {}
    push = np.concatenate([np.full(len(steps.episodes[i]), i) for i in twins])
    step = np.concatenate([np.arange(len(steps.episodes[i])) for i in twins])
    seen = np.concatenate([steps.seen[i] for i in twins]).astype(np.float64)
    col = STATE.index
    kind = np.nan_to_num(seen[:, col("layer")] * 10 + seen[:, col("index")], nan=-1.0).round()
    got = partners(push, kind, seen[:, col("at_mm")], seen[:, col(ACROSS_CELL)])
    return {
        (int(push[n]), int(step[n])): (int(push[m]), int(step[m]))
        for n, m in enumerate(got)
        if m >= 0
    }


def table_of(policy: SmolVLAPolicy, steps: Steps) -> list[dict[str, Any]]:
    """걸음마다 예측과 실제. swapped는 같은 밀기의 다른 걸음(차례를 뒤집은) 그림을 넣었을 때다: 그림을 보는지 잰다.

    본 것을 말하게 했으면 칸마다 그 걸음의 참값(seen: 트윈은 참값, 실물은 눈의 읽기)과 말한 값(say: 뽑은 것과 묶음의 줄 모두의
    평균), 그림을 바꿨을 때의 것(swapped_*: 그 그림의 참값과 그때 말한 값)을 같이 적는다 (`vla_marks.said_score`가 읽는다).
    상태를 가려 줬으면(`Look.keep`) 모델이 받은 상태 칸도 적는다.
    across_*는 다른 밀기의 깊이가 같은 걸음 그림으로 바꿨을 때다 (`across_of`. 짝이 없는 걸음은 빈 칸): 같은 밀기의 걸음끼리
    바꾸면 상태의 깊이와 그림이 어긋나므로, 그림을 따라가는지는 이쪽으로 본다."""
    rows = []
    said = steps.look.said
    across = across_of(steps)
    for n, (i, t) in enumerate(steps.at):
        e = steps.episodes[i]
        other = len(e) - 1 - t
        g = guess(policy, steps, n)
        s = guess(policy, steps, n, other)
        row: dict[str, Any] = {
            "data": e.folder.parent.name,
            "push": e.folder.name,
            "k": t + 1,
            "at_mm": round(float(e.state[t, 0]), 2),
            "real_mm": round(float(e.action[t, 0]), 2),
            "real_stop": int(e.action[t, 1]),
            "guess_mm": round(float(g[:, 0, 0].mean()), 2),
            "guess_mm_std": round(float(g[:, 0, 0].std()), 2),
            "stop_share": round(float((g[:, 0, 1] > 0.5).mean()), 2),
            "swapped_mm": round(float(s[:, 0, 0].mean()), 2),
            "swapped_stop_share": round(float((s[:, 0, 1] > 0.5).mean()), 2),
        }
        # 모델이 받은 상태 숫자 (가린 칸은 빼고): 그림 없이 이 숫자만으로 낼 수 있는 답과 견주는 데 쓴다 (`vla_marks.ByState`)
        for c in steps.look.keep or ():
            row.setdefault(c, round(float(e.state[t, STATE.index(c)]), 3))
        if said is not None:
            seen = said.seen(steps.seen[i])
            row["swapped_k"] = other + 1
            for c, cell in enumerate(said.cells):
                row[f"seen_{cell}"] = round(float(seen[t, c]), 2)
                row[f"say_{cell}"] = round(float(g[:, :, len(ACTION) + c].mean()), 2)
                row[f"swapped_seen_{cell}"] = round(float(seen[other, c]), 2)
                row[f"swapped_say_{cell}"] = round(float(s[:, :, len(ACTION) + c].mean()), 2)
            # 줄마다 칸이 같아야 한다 (`write_table`): 짝이 없으면 빈 칸으로 적는다
            names = ("across_data", "across_push", "across_k", "across_at_mm")
            row |= dict.fromkeys(names, "")
            row |= {f"across_{kind}_{cell}": "" for cell in said.cells for kind in ("seen", "say")}
            if (i, t) in across:
                j, u = across[i, t]
                far = steps.episodes[j]
                x = guess(policy, steps, n, u, of=j)
                far_seen = said.seen(steps.seen[j])
                row["across_data"], row["across_push"] = far.folder.parent.name, far.folder.name
                row["across_k"] = u + 1
                row["across_at_mm"] = round(float(far.state[u, 0]), 2)
                for c, cell in enumerate(said.cells):
                    row[f"across_seen_{cell}"] = round(float(far_seen[u, c]), 2)
                    row[f"across_say_{cell}"] = round(float(x[:, :, len(ACTION) + c].mean()), 2)
        rows.append(row)
    return rows


def write_table(file: Path, rows: Sequence[dict[str, Any]]) -> None:
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(
    rows: Sequence[dict[str, Any]],
    usual_mm: float,
    said: Said | None = None,
    by_depth: Mapping[str, ByDepth] | None = None,
    whole: bool = True,
    by_state: Mapping[str, ByState] | None = None,
    state_cells: Sequence[str] = (),
) -> dict[str, Any]:
    """표 하나의 요약. usual은 늘 배운 밀기의 평균만큼 가고 그만두지 않는 셈이다 (이보다 못하면 배운 것이 없다).

    said를 주면 본 것을 말한 점수를 칸마다 붙인다 (`vla_marks.said_score`: 늘 평균을 말하기·깊이만 알고 말하기(by_depth)·모델이
    받는 상태 숫자만 알고 말하기(by_state, 그 숫자가 적힌 표의 칸 state_cells)와 견준 틀림, 그림을 바꿨을 때 따라간 몫). whole이
    아니면 밀기마다 그만둔 걸음을 적지 않는다 (걸음을 뽑아 잰 표에는 밀기가 통째로 들어 있지 않다)."""
    real = np.array([r["real_mm"] for r in rows])
    mm = np.array([r["guess_mm"] for r in rows])
    go = np.array([r["real_stop"] == 0 for r in rows])
    said_go = np.array([r["stop_share"] <= 0.5 for r in rows])
    pushes = list(dict.fromkeys(r["push"] for r in rows)) if whole else []
    seen: dict[str, Any] = {}
    if said is not None:
        for c, cell in enumerate(said.cells):
            seen[cell] = said_score(
                rows,
                cell,
                float(said.mean[c]),
                (by_depth or {}).get(cell),
                by_state=(by_state or {}).get(cell),
                state_cells=state_cells,
            )
    return {
        **({"said": seen} if said else {}),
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
        look = Look.from_json(spec)
        episodes, done["lacking"] = with_view(episodes, look.view)
        if not episodes:
            raise SystemExit(f"{look.view} 그림이 있는 밀기가 없다: {done['lacking'][:3]}")
        done["pushes"] = len(episodes)
        policy = policy_of(look=look)
        missing = policy.load_state_dict(
            load_file(a.weights / "expert.safetensors", device=DEVICE), strict=False
        )
        if missing.unexpected_keys:
            raise SystemExit(f"가중치에 모르는 칸이 있다: {missing.unexpected_keys[:3]}")
        steps = Steps(
            episodes, stats, tokens_of([e.task for e in episodes], policy.config), look=look
        )
        policy.eval()
        rows = table_of(policy, steps)
        write_table(a.out / "marks.csv", rows)
        usual = float(stats.action_mean[0])
        fresh = [r for r in rows if game_of[r["push"]] not in seen]
        done.update(score(rows, usual, look.said))
        if fresh:
            done["fresh"] = {
                "games": sorted({game_of[r["push"]] for r in fresh}),
                "pushes": len({r["push"] for r in fresh}),
                **score(fresh, usual, look.said),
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


def twin(e: Episode) -> bool:
    return e.meta.get("source") == "sim"


def made(e: Episode) -> bool:
    """본 것 연습으로 그린 밀기인가 (`vla_twin.py write --see`: 위층과 옆 블록을 지어낸 양만큼 옮겨 그렸다)."""
    return bool(e.meta.get("made"))


def parted(
    episodes: Sequence[Episode], hold: Sequence[str], hold_sim: int
) -> tuple[list[Episode], list[Episode], list[Episode], list[Episode]]:
    """밀기를 배우는 것, 빼 둔 것(이름이 hold에 있다), 빼 둔 트윈 것, 빼 둔 본 것 연습으로 가른다. 빼 두는 트윈 밀기는 탑마다
    가른다 (`vla_marks.kept_out`: 탑 hold_sim개에 하나): 가르칠 때 본 적 없는 탑에서 잰다. 그린 밀기(`made`)의 빼 둔 것은 따로
    낸다: 움직임의 답이 없어 본 것만 재고, 빼 둔 트윈 것은 그린 밀기를 넣기 전과 같은 걸음으로 남는다."""

    def kept(e: Episode) -> bool:
        return twin(e) and kept_out(e.folder.name, hold_sim)

    learn = [e for e in episodes if e.folder.name not in hold and not kept(e)]
    held = [e for e in episodes if e.folder.name in hold]
    held_sim = [e for e in episodes if kept(e) and e.folder.name not in hold and not made(e)]
    held_see = [e for e in episodes if kept(e) and e.folder.name not in hold and made(e)]
    return learn, held, held_sim, held_see


def by_depth_of(seen: Sequence[np.ndarray], cells: Sequence[str]) -> dict[str, ByDepth]:
    """그림 없이 낼 수 있는 답(밀대가 간 깊이만 알고 말하기)을 칸마다. seen은 본 것을 가르치는 밀기들의 걸음마다 상태(참값)다."""
    at = np.concatenate([s[:, STATE.index("at_mm")] for s in seen])
    return {c: ByDepth.of(at, np.concatenate([s[:, STATE.index(c)] for s in seen])) for c in cells}


def by_state_of(
    episodes: Sequence[Episode], cells: Sequence[str], keep: Sequence[str]
) -> dict[str, ByState]:
    """그림 없이 낼 수 있는 가장 센 답(모델이 받는 상태 칸 keep만 알고 말하기)을 칸마다. episodes는 본 것을 가르치는 밀기들이다."""
    state = np.concatenate([e.state[:, [STATE.index(c) for c in keep]] for e in episodes])
    seen = np.concatenate([seen_truly(e) for e in episodes])
    return {c: ByState.of(state, seen[:, STATE.index(c)]) for c in cells}


def again(a: argparse.Namespace) -> None:
    """이미 가르친 가중치(`--weights`: `fit --save`가 쓴 폴더)로, 가르칠 때 빼 둔 걸음의 표를 다시 낸다. 가르치지 않는다.

    잣대를 고쳤을 때 앞서 가르친 모델을 같은 걸음에서 다시 잰다 (12-25: 그림을 따라가는지를 다른 밀기의 그림으로 재게 고쳤다).
    가르칠 때와 같은 데이터셋(result.json의 data), 같은 빼 둔 밀기, 같은 뽑기다. `--data`로 다른 데이터셋을 주면 거기서 잰다
    (그림을 다시 그린 데이터셋에서 옛 모델을 재 볼 때: 밀기와 걸음은 같아야 한다). held.csv, held_sim.csv, again.json을 쓴다."""
    started = time.perf_counter()
    done = json.loads((a.weights / "result.json").read_text(encoding="utf-8"))
    spec = json.loads((a.weights / "spec.json").read_text(encoding="utf-8"))
    stats, look = Stats.from_json(spec["stats"]), Look.from_json(spec)
    data = a.data or [Path(d) for d in done["data"]]
    episodes = [e for folder in data for e in read_dataset(folder)]
    if lacking := [e.folder.name for e in episodes if look.view not in e.meta["views"]]:
        raise SystemExit(f"{look.view} 그림이 없는 밀기가 {len(lacking)}개 있다: {lacking[:3]}")
    learn, held, held_sim, _ = parted(episodes, done["hold"], int(done.get("hold_sim", 0)))
    if (n := sum(len(e) for e in learn)) != done["learn_steps"]:
        raise SystemExit(f"배우는 걸음이 가르칠 때({done['learn_steps']})와 다르다: {n}")
    policy = policy_of(bool(done.get("half")), look)
    missing = policy.load_state_dict(
        load_file(a.weights / "expert.safetensors", device=DEVICE), strict=False
    )
    if missing.unexpected_keys:
        raise SystemExit(f"가중치에 모르는 칸이 있다: {missing.unexpected_keys[:3]}")
    policy.eval()
    tokens = tokens_of([e.task for e in episodes], policy.config)

    def steps_of(some_episodes: Sequence[Episode]) -> Steps:
        return Steps(some_episodes, stats, tokens, bool(done.get("no_state")), look)

    usual = float(np.concatenate([e.action[:-1, 0] for e in learn]).mean())
    by_depth: dict[str, ByDepth] = {}
    by_state: dict[str, ByState] = {}
    keep = look.keep or ()
    if look.said is not None:
        taught = [e for e in learn if look.say_real or twin(e)]
        by_depth = by_depth_of([seen_truly(e) for e in taught], look.said.cells)
        by_state = by_state_of(taught, look.said.cells, keep) if keep else {}
    held_rows = table_of(policy, steps_of(held))
    sim_rows = table_of(policy, some(steps_of(held_sim), a.most_held)) if held_sim else []
    write_table(a.out / "held.csv", held_rows)
    if sim_rows:
        write_table(a.out / "held_sim.csv", sim_rows)
    out = {
        "weights": a.weights.name,
        "data": [str(d) for d in data],
        "held": score(held_rows, usual, look.said, by_depth, True, by_state, keep),
        "held_sim": score(sim_rows, usual, look.said, by_depth, False, by_state, keep)
        if sim_rows
        else None,
        "total_s": round(time.perf_counter() - started, 1),
    }
    (a.out / "again.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=1))


def some(steps: Steps, most: int, seed: int = 0) -> Steps:
    """걸음이 많으면 고르게 뽑은 most개만 남긴 것 (loss와 표를 재는 데 쓴다)."""
    if len(steps) <= most:
        return steps
    out = Steps(steps.episodes, steps.stats, steps.tokens, steps.no_state, steps.look)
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
    episodes = [e for folder in a.data for e in read_dataset(folder)]
    if a.most_sim:
        sim = [e for e in episodes if e.meta.get("source") == "sim"][: a.most_sim]
        episodes = [e for e in episodes if e.meta.get("source") != "sim"] + sim
    names = [e.folder.name for e in episodes]
    if missing := [h for h in a.hold if h not in names]:
        raise SystemExit(f"{missing}이 데이터셋에 없다")
    episodes, lacking = with_view(episodes, a.view, a.hold)
    if lacking:
        print(f"{a.view} 그림이 없어 뺀 밀기 {len(lacking)}개: {lacking}", flush=True)

    learn, held, held_sim, held_see = parted(episodes, a.hold, a.hold_sim)
    stats = Stats.of(learn)
    look = Look(a.view, tuple(a.keep) if a.keep else None, None, a.say_real)
    by_depth: dict[str, ByDepth] = {}
    by_state: dict[str, ByState] = {}
    keep = look.keep or ()
    if a.say is not None:
        # 본 것을 말하게 한다: 고르게 맞추는 값과, 그림 없이 낼 수 있는 답(깊이만 알고 말하기, 받는 상태 숫자만 알고 말하기)은 본
        # 것을 가르치는 걸음만으로 낸다
        cells = a.say or list(TRUTH)
        taught = [e for e in learn if a.say_real or twin(e)]
        seen = [seen_truly(e) for e in taught]
        if not seen:
            raise SystemExit("본 것을 가르칠 밀기가 없다 (트윈 밀기가 없으면 --say-real을 준다)")
        look = replace(look, said=Said.of(cells, seen))
        by_depth = by_depth_of(seen, cells)
        by_state = by_state_of(taught, cells, keep) if keep else {}
    policy = policy_of(a.half, look)
    tokens = tokens_of([e.task for e in episodes], policy.config)

    def steps_of(some_episodes: Sequence[Episode]) -> Steps:
        return Steps(some_episodes, stats, tokens, a.no_state, look)

    inside = steps_of(learn)
    outside = steps_of(held)
    outside_sim = some(steps_of(held_sim), a.most_held)
    outside_see = some(steps_of(held_see), a.most_held)
    usual = float(np.concatenate([e.action[:-1, 0] for e in learn if not made(e)]).mean())
    # 재는 데 쓰는 걸음: 배운 쪽은 실물 모두와 트윈에서 뽑은 것. 트윈이 수천 걸음이라 다 재면 학습보다 오래 걸린다
    real_in = steps_of([e for e in learn if not twin(e)])
    sim_in = some(steps_of([e for e in learn if twin(e)]), 160)
    is_real = np.array([not twin(inside.episodes[i]) for i, _ in inside.at])
    weight = np.ones(len(inside))
    if is_real.any() and (~is_real).any() and a.real_share > 0:
        weight[is_real] = a.real_share / is_real.sum()
        weight[~is_real] = (1 - a.real_share) / (~is_real).sum()
    is_made = np.array([made(inside.episodes[i]) for i, _ in inside.at])
    physics = ~is_real & ~is_made
    if is_made.any() and physics.any() and a.see_share > 0:
        # 트윈 쪽 몫 가운데 이만큼을 본 것 연습(그린 밀기)에서 뽑는다: 그린 걸음이 적어도 정한 몫만큼 본다
        side = float(weight[~is_real].sum())
        weight[is_made] = side * a.see_share / is_made.sum()
        weight[physics] = side * (1 - a.see_share) / physics.sum()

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

    sides = {
        "held": outside,
        "held_sim": outside_sim,
        "held_see": outside_see,
        "real": real_in,
        "sim": sim_in,
    }

    def losses_now() -> dict[str, float]:
        # 쪽마다 <쪽>_loss (아는 칸 모두), 본 것을 말하게 할 때는 <쪽>_move_loss와 <쪽>_say_loss도
        row: dict[str, float] = {}
        for side, steps in sides.items():
            if len(steps):
                for part, v in loss_of(policy, steps).items():
                    row[f"{side}_loss" if part == "all" else f"{side}_{part}_loss"] = round(v, 4)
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
            loss = mean_known(*element_losses(policy, batch))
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
    sim_rows = table_of(policy, outside_sim) if len(outside_sim) else []
    see_rows = table_of(policy, outside_see) if len(outside_see) else []
    learn_rows = table_of(policy, real_in if len(real_in) else some(inside, 120))
    write_table(out / "held.csv", held_rows)
    if sim_rows:
        write_table(out / "held_sim.csv", sim_rows)
    if see_rows:
        write_table(out / "held_see.csv", see_rows)
    write_table(out / "learn.csv", learn_rows)
    done = {
        "hold": a.hold,
        # 무엇을 보고 무엇을 말하게 했나 (`Look`), 빼 둔 트윈 탑
        "view": look.view,
        "keep": ",".join(look.keep) if look.keep else "",
        "say": ",".join(look.said.cells) if look.said else "",
        "say_real": look.say_real,
        "hold_sim": a.hold_sim,
        "held_sim_pushes": len(held_sim),
        # 본 것 연습으로 그린 밀기 (`made`): 배운 걸음 수와 빼 둔 밀기 수
        "learn_see_steps": sum(len(e) for e in learn if made(e)),
        "held_see_pushes": len(held_see),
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
        "lacking": lacking,
        "learn_real_steps": int(is_real.sum()),
        "learn_sim_steps": int((~is_real).sum()),
        "real_share": a.real_share,
        "see_share": a.see_share,
        "trained_M": round(sum(p.numel() for p in weights.values()) / 1e6, 1),
        "steps": a.steps,
        "batch": a.batch,
        "step_s": middle(works),
        "first_step_s": round(works[0], 2),
        "wait_s": middle(waits),
        "peak_GB": peak,
        "load_and_train_s": round(trained, 1),
        "usual_mm": round(usual, 3),
        "held": score(held_rows, usual, look.said, by_depth, True, by_state, keep),
        # 빼 둔 트윈 탑의 걸음 (뽑은 것): 참값이 있어, 본 것을 맞게 말하는지와 그림을 따라가는지는 여기서 잰다
        "held_sim": score(sim_rows, usual, look.said, by_depth, False, by_state, keep)
        if sim_rows
        else None,
        "learn": score(learn_rows, usual, look.said, by_depth, True, by_state, keep),
    }
    if see_rows:
        # 빼 둔 본 것 연습의 걸음 (뽑은 것): 끌려온 양이 깊이와 따로 놀아, 그림에서 읽어야만 맞는다. 움직임의 답이 없어 본 것만 남긴다
        seen_only = score(see_rows, usual, look.said, by_depth, False, by_state, keep)
        done["held_see"] = {"steps": seen_only["steps"], "said": seen_only.get("said", {})}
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
                    **look.to_json(),
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        before = guess(policy, outside, len(outside) - 1)
        del policy, opt, plan
        torch.cuda.empty_cache()
        fresh = policy_of(a.half, look)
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
    for name, run in (("infer", infer), ("fit", fit), ("marks", marks), ("again", again)):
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
        if name == "again":
            p.add_argument("--weights", type=Path, required=True, help="가르친 가중치의 폴더")
            p.add_argument(
                "--data", type=Path, nargs="*", help="잴 데이터셋들 (안 주면 가르칠 때의 것)"
            )
            p.add_argument(
                "--most-held", type=int, default=300, help="빼 둔 트윈 걸음 가운데 재는 걸음 수"
            )
        if name == "fit":
            p.add_argument(
                "--before", type=Path, help="가르치기 전 가중치의 marks.json (결과에 같이 적는다)"
            )
            p.add_argument("--data", type=Path, nargs="+", required=True)
            p.add_argument("--hold", nargs="+", required=True, help="빼 두는 밀기 이름들")
            p.add_argument("--name", default="", help="결과 폴더 이름에 붙일 말")
            p.add_argument("--real-share", type=float, default=0.3, help="배치에서 실물 걸음의 몫")
            p.add_argument(
                "--see-share",
                type=float,
                default=0.0,
                help="트윈 걸음 가운데 본 것 연습(그린 밀기)의 몫 (0이면 걸음 수대로)",
            )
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
            p.add_argument(
                "--view",
                default="wrist",
                choices=("wrist", TINT),
                help="보는 그림: wrist(컬러)나 tint(밀기 시작 뒤로 달라진 깊이를 입힌 것)",
            )
            p.add_argument(
                "--keep", nargs="*", default=[], help="상태에서 남길 칸 (안 주면 모두 준다)"
            )
            p.add_argument(
                "--say",
                nargs="*",
                default=None,
                help="움직임 뒤에 같이 말할 본 것의 칸 (칸 없이 주면 block·above·beside·below)",
            )
            p.add_argument(
                "--say-real",
                action="store_true",
                help="실물 걸음에서도 본 것을 가르친다 (답은 눈의 읽기다. 기본은 트윈에서만)",
            )
            p.add_argument(
                "--hold-sim",
                type=int,
                default=0,
                help="트윈의 탑 이 수에 하나를 빼 두고 거기서 잰다 (0이면 빼지 않는다)",
            )
            p.add_argument(
                "--most-held", type=int, default=300, help="빼 둔 트윈 걸음 가운데 재는 걸음 수"
            )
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
