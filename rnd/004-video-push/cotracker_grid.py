# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#   "torch==2.15.0",
#   "numpy==2.5.4",
#   "opencv-python-headless==5.1.0.95",
#   "cotracker @ git+https://github.com/facebookresearch/co-tracker@82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
# ]
# [tool.uv]
# exclude-newer = "2026-12-06T00:00:00Z"
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu132", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cu132"
# url = "https://download.pytorch.org/whl/cu132"
# explicit = true
# ///
"""갈래 004 후보 B (CoTracker3, 온라인 모드) 기록 시험의 재료: 영상을 토막마다 격자 점으로 따라간다.

장을 stride장마다 하나씩 scale배로 줄여 넣는다. 토막(segment초)마다 첫 장에 grid × grid 격자 점을 찍고 토막 끝까지
따라간다 (오래 따라가면 점을 놓치므로 토막마다 새로 찍는다). 민 블록, 위층, 책상 점을 고르는 가르기는 이 결과로 따로 한다.

    uv run --script cotracker_grid.py <영상 또는 영상이 하나 든 폴더> <결과 폴더>
        [--scale 0.5] [--stride 2] [--segment 10] [--grid 40]

결과 폴더: tracks.npz (t: 남긴 장의 초, seg: 장마다 토막 번호, xy: [장, 점, 2] 원래 장의 픽셀, vis: [장, 점] 보임),
first.jpg (첫 장, 줄인 것), result.json (장 수, 토막 수, 처리 빠르기, 장치).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from cotracker.predictor import CoTrackerOnlinePredictor

CHECKPOINT = "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth"


def video_of(path: Path) -> Path:
    if path.is_dir():
        found = sorted(path.glob("*.mp4"))
        if len(found) != 1:
            raise SystemExit(f"영상이 하나 든 폴더여야 한다: {path} ({len(found)}개)")
        return found[0]
    return path


def frames(video: Path, scale: float, stride: int):
    """(장 번호, 줄인 RGB 장)을 stride장마다 낸다."""
    cap = cv2.VideoCapture(str(video))
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        if index % stride == 0:
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield index, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        index += 1


def track_segment(
    model: CoTrackerOnlinePredictor, chunk: list[np.ndarray], grid: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """토막 하나를 온라인 모드로 따라간다 (CoTracker online_demo.py와 같은 걸음). 점 [장, 점, 2], 보임 [장, 점]."""

    def step(window: list[np.ndarray], first: bool):
        video = torch.from_numpy(np.stack(window)).to(device).float().permute(0, 3, 1, 2)[None]
        return model(video, is_first_step=first, grid_size=grid, grid_query_frame=0)

    first = True
    window: list[np.ndarray] = []
    i = 0
    for i, frame in enumerate(chunk):
        if i % model.step == 0 and i != 0:
            step(window[-model.step * 2 :], first)
            first = False
        window.append(frame)
        window = window[-(model.step * 2 + 1) :]
    tracks, vis = step(window[-(i % model.step) - model.step - 1 :], first)
    return tracks[0].cpu().numpy(), vis[0].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--segment", type=float, default=10.0)
    parser.add_argument("--grid", type=int, default=40)
    args = parser.parse_args()
    video = video_of(args.video)
    args.out.mkdir(parents=True, exist_ok=True)

    checkpoint = Path.cwd() / "scaled_online.pth"
    if not checkpoint.exists():
        urllib.request.urlretrieve(CHECKPOINT, checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoTrackerOnlinePredictor(checkpoint=str(checkpoint)).to(device)

    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    per_segment = max(model.step * 2 + 1, round(args.segment * fps / args.stride))
    times: list[np.ndarray] = []
    segs: list[np.ndarray] = []
    xys: list[np.ndarray] = []
    viss: list[np.ndarray] = []
    chunk: list[np.ndarray] = []
    indices: list[int] = []
    start = time.monotonic()
    count = 0

    def flush() -> None:
        if len(chunk) < model.step * 2 + 1:
            return  # 끝에 남은 짧은 토막은 버린다
        xy, vis = track_segment(model, chunk, args.grid, device)
        times.append(np.array(indices) / fps)
        segs.append(np.full(len(chunk), len(xys)))
        xys.append((xy / args.scale).astype(np.float32))
        viss.append(vis.astype(bool))

    for index, frame in frames(video, args.scale, args.stride):
        if count == 0:
            cv2.imwrite(str(args.out / "first.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        chunk.append(frame)
        indices.append(index)
        count += 1
        if len(chunk) == per_segment:
            flush()
            chunk, indices = [], []
    flush()
    seconds = time.monotonic() - start

    np.savez_compressed(
        args.out / "tracks.npz",
        t=np.concatenate(times),
        seg=np.concatenate(segs),
        xy=np.concatenate(xys).astype(np.float16),
        vis=np.concatenate(viss),
        grid=args.grid,
        scale=args.scale,
        stride=args.stride,
    )
    result = {
        "video": video.name,
        "frames": count,
        "segments": len(xys),
        "points": int(xys[0].shape[1]) if xys else 0,
        "seconds": round(seconds, 1),
        "frames_per_s": round(count / seconds, 1),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "torch": torch.__version__,
        "segment_s": args.segment,
        "stride": args.stride,
        "scale": args.scale,
    }
    (args.out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
