# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless"]
# [tool.uv]
# exclude-newer = "2026-12-06T00:00:00Z"
# ///
"""갈래 004 후보 C (위상 상관) 기록 시험의 재료: 영상의 칸마다 lag장 뒤까지의 옮김을 잰다.

장을 scale배로 줄여 회색으로 읽는다. stride장마다 t장과 t+lag장 사이에서 칸(cell 픽셀)마다 옮김(dx, dy, 줄인 장의
픽셀)과 응답(믿음, 0 ~ 1)을 위상 상관으로 잰다. 민 블록, 위층, 책상 칸을 고르는 가르기는 이 결과로 따로 한다.

    uv run --script phase_grid.py <영상 또는 영상이 하나 든 폴더> <결과 폴더> [--scale 0.5] [--cell 48] [--lag 15] [--stride 3]

결과 폴더: grid.npz (t 초, dx·dy·resp [쌍, 칸 줄, 칸 칸], 칸의 왼쪽 위 x·y, scale), first.jpg (첫 장, 줄인 것),
result.json (쌍 수, 처리 빠르기).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def video_of(path: Path) -> Path:
    if path.is_dir():
        found = sorted(path.glob("*.mp4"))
        if len(found) != 1:
            raise SystemExit(f"영상이 하나 든 폴더여야 한다: {path} ({len(found)}개)")
        return found[0]
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--cell", type=int, default=48)
    parser.add_argument("--lag", type=int, default=15)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    video = video_of(args.video)
    args.out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ring: deque[np.ndarray] = deque(maxlen=args.lag + 1)
    window: np.ndarray | None = None
    xs = ys = np.zeros(0, int)
    times: list[float] = []
    dx: list[np.ndarray] = []
    dy: list[np.ndarray] = []
    resp: list[np.ndarray] = []
    start = time.monotonic()
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if window is None:
            cv2.imwrite(str(args.out / "first.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            height, width = gray.shape
            xs = np.arange(0, width - args.cell + 1, args.cell)
            ys = np.arange(0, height - args.cell + 1, args.cell)
            window = cv2.createHanningWindow((args.cell, args.cell), cv2.CV_32F)
        ring.append(gray)
        then = index - args.lag
        if then >= 0 and then % args.stride == 0:
            a, b = ring[0], ring[-1]
            here = np.zeros((3, len(ys), len(xs)), np.float32)
            for i, y in enumerate(ys):
                for j, x in enumerate(xs):
                    (sx, sy), r = cv2.phaseCorrelate(
                        a[y : y + args.cell, x : x + args.cell],
                        b[y : y + args.cell, x : x + args.cell],
                        window,
                    )
                    here[:, i, j] = (sx, sy, r)
            times.append(then / fps)
            dx.append(here[0])
            dy.append(here[1])
            resp.append(here[2])
        index += 1
    seconds = time.monotonic() - start

    np.savez_compressed(
        args.out / "grid.npz",
        t=np.array(times),
        dx=np.stack(dx).astype(np.float16),
        dy=np.stack(dy).astype(np.float16),
        resp=np.stack(resp).astype(np.float16),
        x=xs,
        y=ys,
        cell=args.cell,
        lag_s=args.lag / fps,
        scale=args.scale,
    )
    result = {
        "video": video.name,
        "frames": index,
        "pairs": len(times),
        "cells": int(len(xs) * len(ys)),
        "seconds": round(seconds, 1),
        "pairs_per_s": round(len(times) / seconds, 1),
        "frames_per_s": round(index / seconds, 1),
        "lag_s": round(args.lag / fps, 3),
        "cell": args.cell,
        "scale": args.scale,
        "opencv": cv2.__version__,
    }
    (args.out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
