"""트윈 안에서 SmolVLA가 밀기를 직접 고르게 하는 서버 (갈래 008).

빼기 환경의 일꾼(`extract.py run --who "vla|<주소>|<값 망>"`)이 밀기 걸음마다 그때의 블록 자세, 밀대 자리, 읽은 숫자를 보내면,
실물 손목 카메라 자리에서 그림을 그려(`vla_twin.Shot`: 데이터셋을 쓸 때와 같은 코드) SmolVLA에 넣고 (더 갈 양 mm, 그만의 몫)을
돌려준다. 일꾼은 MuJoCo만 있는 가상환경에서, 이 서버는 torch가 있는 가상환경에서 돈다. 둘은 이 PC 안의 이름 붙은 파이프로만
말한다 (망에 문을 열지 않는다).

여러 일꾼의 걸음을 모아 한 번에 넣는다. 걸음마다 난수를 DRAWS번 뽑아 mm는 평균을, 그만은 0.5를 넘은 몫을 낸다.

    python vla_act.py <가중치 폴더: expert.safetensors, spec.json> --name <파이프 이름> --out <기록 폴더>

뜨면 주소를 한 줄로 찍는다. 그 주소를 `extract.py run --who`에 넣는다. 붙었던 일꾼이 모두 떠나면 스스로 끝난다 (아무도 붙지 않으면
`--idle`초 뒤).
"""

import argparse
import json
import queue
import sys
import threading
import time
from multiprocessing.connection import Connection, Listener
from pathlib import Path
from typing import Any

import numpy as np
import torch
import vla_twin as vt
from safetensors.torch import load_file
from vla_data import STATE, Stats, task_of
from vla_fit import CHUNK, DEVICE, VIEW, Look, bf16, policy_of, tokens_of

DRAWS = 4
MOST = 8
"""한 번에 묶어 넣는 걸음 수"""
KEPT = 256
"""기억해 두는 밀기 수 (밀기마다 카메라 자리와 겉모습을 한 번 뽑아 끝까지 쓴다)"""
Ask = tuple[Connection, dict[str, Any]]


def listen(server: Listener, inbox: "queue.Queue[Ask]", live: list[int]) -> None:
    """일꾼이 붙을 때마다 읽는 실을 하나 띄운다. live는 [지금 붙어 있는 일꾼 수, 지금까지 붙은 일꾼 수]다."""

    def read(conn: Connection) -> None:
        try:
            while True:
                inbox.put((conn, conn.recv()))
        except (EOFError, OSError):
            conn.close()
        live[0] -= 1

    while True:
        try:
            conn = server.accept()
        except OSError:
            return
        live[0] += 1
        live[1] += 1
        threading.Thread(target=read, args=(conn,), daemon=True).start()


def serve(o: argparse.Namespace) -> None:
    folder = Path(o.weights)
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    if tuple(spec["state"]) != STATE or spec["chunk"] != CHUNK:
        raise SystemExit(f"{folder}의 가중치는 지금 코드와 칸이 다르다")
    if Look.from_json(spec) != Look():
        # 여기서는 컬러 그림과 상태 9칸을 다 넣는다: 깊이를 입힌 그림을 보거나 상태를 가리고 배운 가중치에 그렇게 넣으면 답이 틀린다
        raise SystemExit(f"{folder}의 가중치는 다른 것을 보고 배웠다 (spec.json의 view·keep·said)")
    stats = Stats.from_json(spec["stats"])
    policy = policy_of()
    missing = policy.load_state_dict(
        load_file(folder / "expert.safetensors", device=DEVICE), strict=False
    )
    if missing.unexpected_keys:
        raise SystemExit(f"가중치에 모르는 이름이 있다: {missing.unexpected_keys[:3]}")
    policy.eval()
    tasks = [task_of(layer, i) for layer in range(1, 14) for i in (-1, 0, 1)]
    tokens = tokens_of(tasks, policy.config)
    shots = vt.Shots(Path(o.views), Path(o.dark))
    kept: dict[int, vt.Shot] = {}
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)

    address = rf"\\.\pipe\{o.name}"
    server = Listener(address, family="AF_PIPE")
    inbox: queue.Queue[Ask] = queue.Queue()
    live = [0, 0]
    threading.Thread(target=listen, args=(server, inbox, live), daemon=True).start()
    print(f"주소: {address}", flush=True)

    asked = batches = stops = 0
    draw_s = think_s = 0.0
    pushes: set[int] = set()
    noise = torch.Generator().manual_seed(o.seed)
    began = quiet = time.time()
    while True:
        try:
            asks = [inbox.get(timeout=1.0)]
        except queue.Empty:
            # 붙었던 일꾼이 모두 떠났으면 끝낸다 (당기는 동안은 묻지 않고 붙어만 있다). 아무도 붙지 않으면 idle초 뒤에 끝낸다
            if live[0] > 0:
                quiet = time.time()
            elif time.time() - quiet > (5.0 if live[1] else o.idle):
                break
            continue
        quiet = time.time()
        while len(asks) < MOST:
            try:
                asks.append(inbox.get(timeout=0.004))
            except queue.Empty:
                break
        tic = time.perf_counter()
        rows = []
        for _, m in asks:
            key = int(m["key"])
            if key not in kept:
                kept[key] = shots.draw(m["layer"], np.random.default_rng(key))
                if len(kept) > KEPT:
                    kept.pop(next(iter(kept)))
            shot = kept[key]
            pushes.add(key)
            state = np.array(
                [np.nan if v is None else v for v in shot.state(m["read"], m["layer"], m["place"])],
                np.float32,
            )
            rows.append(
                {
                    VIEW: torch.from_numpy(shot.picture(m["hand"], m["flex"], m["poses"])).permute(
                        2, 0, 1
                    ),
                    "observation.state": torch.from_numpy(stats.state_in(state)),
                    **tokens[task_of(m["layer"], m["place"])],
                }
            )
        batch = {
            k: torch.stack([r[k] for r in rows]).repeat_interleave(DRAWS, 0).to(DEVICE)
            for k in rows[0]
        }
        toc = time.perf_counter()
        with torch.inference_mode(), bf16():
            z = policy.predict_action_chunk(
                batch, noise=torch.randn(len(rows) * DRAWS, CHUNK, 32, generator=noise).to(DEVICE)
            )
        move = stats.action_out(z.float().cpu().numpy())[:, 0].reshape(len(rows), DRAWS, 2)
        done = time.perf_counter()
        for (conn, _), g in zip(asks, move, strict=True):
            mm, stop = float(g[:, 0].mean()), float((g[:, 1] > 0.5).mean())
            stops += stop > 0.5
            try:
                conn.send((mm, stop))
            except OSError:
                pass
        asked += len(asks)
        batches += 1
        draw_s += toc - tic
        think_s += done - toc
        if batches % 200 == 0:
            print(
                f"걸음 {asked}, 묶음 {batches}, 그리기 {draw_s / asked * 1e3:.0f} ms/걸음, 생각 {think_s / batches * 1e3:.0f} ms/묶음",
                flush=True,
            )
    server.close()
    note = {
        "weights": folder.name,
        "asked_steps": asked,
        "pushes": len(pushes),
        "batches": batches,
        "said_stop": int(stops),
        "draws": DRAWS,
        "draw_ms_per_step": round(draw_s / max(asked, 1) * 1e3, 1),
        "think_ms_per_batch": round(think_s / max(batches, 1) * 1e3, 1),
        "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "workers": live[1],
        "served_s": round(time.time() - began, 1),
    }
    (out / "served.json").write_text(
        json.dumps(note, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(note, ensure_ascii=False))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("weights")
    a.add_argument("--name", default="jenga-vla")
    a.add_argument("--out", required=True)
    a.add_argument("--views", default="D:/Study/horilab/jenga/build/008/wrist_views.json")
    a.add_argument("--dark", default="D:/Study/horilab/jenga/build/008/vla-twin")
    a.add_argument("--idle", type=float, default=600.0)
    a.add_argument("--seed", type=int, default=0)
    serve(a.parse_args())


if __name__ == "__main__":
    sys.exit(main())
