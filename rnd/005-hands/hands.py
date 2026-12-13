# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mediapipe"]
# [tool.uv]
# exclude-newer = "2026-12-06T00:00:00Z"
# ///
"""갈래 005 기록 시험의 재료: MediaPipe Hand Landmarker(영상 모드)로 장마다 손을 찾는다.

장을 stride장마다 하나씩 scale배로 줄여 넣는다. 손마다 점 21개(원래 장의 픽셀), 왼손·오른손, 점수를 낸다.
탑 둘레에 손이 들고 나는 때를 가르는 것은 이 결과와 장을 보고 적은 정답으로 따로 한다.

    uv run --script hands.py <영상 또는 영상이 하나 든 폴더> <결과 폴더> [--stride 1] [--scale 0.5] [--confidence 0.5]

결과 폴더: hands.npz (t 초, 점 [장, 손 2, 21, xyz], 손 [장, 2] 0 왼손·1 오른손·-1 없음, 점수 [장, 2]),
hands.csv (장마다 손 수와 손을 감싸는 상자), result.json (장 수, 손이 보인 장 수, 처리 빠르기, 모델 지문).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)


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
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--scale", type=float, default=0.5)
    # 손 찾기·있음·따라가기 문턱 (MediaPipe 기본 0.5)
    parser.add_argument("--confidence", type=float, default=0.5)
    args = parser.parse_args()
    video = video_of(args.video)
    args.out.mkdir(parents=True, exist_ok=True)

    model = Path.cwd() / "hand_landmarker.task"
    if not model.exists():
        urllib.request.urlretrieve(MODEL_URL, model)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()

    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=args.confidence,
        min_hand_presence_confidence=args.confidence,
        min_tracking_confidence=args.confidence,
    )
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    times: list[float] = []
    points: list[np.ndarray] = []
    sides: list[list[int]] = []
    scores: list[list[float]] = []
    start = time.monotonic()
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % args.stride == 0:
                small = cv2.resize(
                    frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA
                )
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                )
                found = landmarker.detect_for_video(image, round(index * 1000 / fps))
                here = np.full((2, 21, 3), np.nan, np.float32)
                side, score = [-1, -1], [0.0, 0.0]
                for k, (marks, hand) in enumerate(
                    zip(found.hand_landmarks, found.handedness, strict=True)
                ):
                    if k >= 2:
                        break
                    here[k] = [(m.x * width, m.y * height, m.z) for m in marks]
                    side[k] = 0 if hand[0].category_name == "Left" else 1
                    score[k] = float(hand[0].score)
                times.append(index / fps)
                points.append(here)
                sides.append(side)
                scores.append(score)
            index += 1
    seconds = time.monotonic() - start

    t = np.array(times)
    pts = np.stack(points)
    np.savez_compressed(
        args.out / "hands.npz",
        t=t,
        points=pts,
        side=np.array(sides, np.int8),
        score=np.array(scores, np.float32),
        size=np.array([width, height]),
    )
    with (args.out / "hands.csv").open("w", newline="", encoding="utf-8") as f:
        write = csv.writer(f)
        write.writerow(["t", "hands", "x0", "y0", "x1", "y1", "x0b", "y0b", "x1b", "y1b"])
        for k, when in enumerate(times):
            row: list[object] = [f"{when:.3f}", int(np.sum(np.array(sides[k]) >= 0))]
            for h in range(2):
                if sides[k][h] >= 0:
                    xy = pts[k, h, :, :2]
                    row += [f"{v:.0f}" for v in (*xy.min(0), *xy.max(0))]
                else:
                    row += ["", "", "", ""]
            write.writerow(row)
    seen = int(np.sum(np.array(sides).max(1) >= 0))
    result = {
        "video": video.name,
        "frames": len(times),
        "frames_with_hand": seen,
        "seconds": round(seconds, 1),
        "frames_per_s": round(len(times) / seconds, 1),
        "stride": args.stride,
        "scale": args.scale,
        "confidence": args.confidence,
        "model_sha256": digest,
        "mediapipe": mp.__version__,
    }
    (args.out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
