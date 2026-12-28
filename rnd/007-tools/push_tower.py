"""탑에서 도구 시험 (갈래 007, 2026-12-22): 휘는 손끝으로 탑의 블록을 밀어 내고, 맨 손가락으로 빼서 탑 위에 놓는다.

사용자 2026-12-17: 도구 시험은 탑에서 해야 한다. 책상을 누르는 시험(`flex_check.py`)은 없애고 목표 시험
1(새로 쌓은 13층 탑, 다섯 번 안에 둘 넘게 위에 놓기)을 도구로 민다 (spec.md 통과 기준 2·3을 한 판에서 잰다).

1. 대기 자세로 일어나 (12-17에는 갈 곳 없이 일어나 카메라가 탑에 닿았다) 탑을 둘러본다. 탑이 장면에 들어간 뒤에만 다른 곳으로
   간다.
2. 건네받기: 탑 반대쪽(AT_MM)에서 손가락을 닫고 잠금을 건다. 사람이 도구 머리 홈을 손가락 끝에 끝까지 끼우고 잠금을 푼다 →
   홈 안에서 벌려 잡는다. 거기서 노출을 고르고 표식을 찾는다.
3. 규칙이 허락하고, 도구로 밀 자세(tool_poses.json)와 물어 빼는 길이 있는 블록을 가운데·위층부터 --tries개까지 민다.
   - 믿는 끝면 STAND_FAR_MM 앞에 서서 도구 끝과 탑의 어긋남(옆, 위, 앞뒤)을 그 자리에서 재고, 그만큼 옮긴 자리의 STAND_MM 앞으로
     가서 다시 잰다 (`tower_near`).
   - 휨의 영점과 탑의 앞 장을 잡고, 조금씩 나아가며 걸음마다 휨(표식)과 층마다 간 양(깊이)을 읽는다. 판단은 `tower_feel.Judge`다: 다 밀면 물러나고, 빡빡하거나 위층이 같이 가면 물러나 다음 블록으로 간다.
   - 밀고 난 뒤 본 만큼 탑의 믿는 자리와 장면을 고친다.
4. 돌려주기: 사람이 도구를 받으면 네 곳에서 탑이 그 사이 옮겨졌는지 보고, 맨 손가락으로 물어 빼서 위에 놓는다 (`tower_place`:
   실물 기록에서 잰 틀림에 맞춘 빼기와 놓기).
5. --blocks번 되풀이하고, 끝나면 탑을 둘러봐 위에 놓인 블록을 센 뒤 쉬는 자세로 가 토크를 끈다.

끊긴 판은 처음부터 다시 하지 않는다 (12-22: 도구를 떨어뜨린 뒤 다시 띄운 판이 탑을 다시 다 둘러봤다).
- 판 안에서 팔이 서면(B, 보호 정지, 조종권) 까닭이 없어지기를 기다렸다가 그 자리에서 이어 간다 (`halted`, `Play.go_on`).
- 다시 띄우면 앞 판이 끊긴 데서 잇는다: 탑, 든 것, 다음 일을 판 폴더의 resume.json에서 읽는다 (`resume`).
- 스스로 정하지 못하거나 틀리게 정한 자리에서는 사진을 그려 놓고 곁(Claude)에 묻고, 답이 없으면 정한 대로 간다 (`desk`, --ask-s). 묻는 곳:
  못 물었다고 볼 때, 표식이 안 보일 때, 밀기·물기·놓기마다 처음 가까이서 잰 때와 탑이 너무 벗어나 보이거나 안 읽히거나 반만 읽힐 때, 밀기를
  그칠 때, 빼다 지킴이에 설 때, 두 깊이로 다 못 물 때, 놓을 길이 다 막힐 때, 판을 끝내기 전.

기록: 판 폴더의 tool/ (밀기 걸음 steps.jsonl, 당기기 걸음 pulls.jsonl, 표식 그림, 요약 summary.json, 그때 돈 코드). 물은 장은 카메라 모듈이 남긴다.

    uv run horilab-launch build/wt/007-tools/rnd/007-tools/push-tower.toml   # 실물 (사용자 곁, 시작 말 뒤)

시뮬레이션 로봇과 가짜 탑으로 미리 돌리는 것은 rehearse_many.py다.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import threading
import time
import traceback
import zlib
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import partial
from itertools import count, islice, zip_longest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).parent))

import arm_heat as ah  # pyright: ignore[reportMissingImports] (같은 폴더, sys.path로 찾는다)
import by_hand as bh  # pyright: ignore[reportMissingImports]
import flex_read as fr  # pyright: ignore[reportMissingImports]
import overlay  # pyright: ignore[reportMissingImports]
import resume  # pyright: ignore[reportMissingImports]
import tool_cup as tc  # pyright: ignore[reportMissingImports]
import tool_stand as st  # pyright: ignore[reportMissingImports]
import tower_aim as ta  # pyright: ignore[reportMissingImports]
import tower_depth as td  # pyright: ignore[reportMissingImports]
import tower_feel as tf  # pyright: ignore[reportMissingImports]
import tower_grip as tg  # pyright: ignore[reportMissingImports]
import tower_near as tn  # pyright: ignore[reportMissingImports]
import tower_table as tb  # pyright: ignore[reportMissingImports]
import tower_turn as tt  # pyright: ignore[reportMissingImports]
from arm_error import (  # pyright: ignore[reportMissingImports]
    ArmError,
    Truth,
    laid_by_hand,
    stacked_by_hand,
)
from calm import Calm  # pyright: ignore[reportMissingImports]
from desk import Desk, Skip  # pyright: ignore[reportMissingImports]
from faults import Faults  # pyright: ignore[reportMissingImports]
from horibot_bus import bus
from outside import Outside  # pyright: ignore[reportMissingImports]
from person import Person, higher  # pyright: ignore[reportMissingImports]
from real_hand import RealHand  # pyright: ignore[reportMissingImports]
from table_run import (  # pyright: ignore[reportMissingImports]
    KEPT,
    LAST,
    FirstLook,
    open_drive,
    open_table,
)
from tool_sight import (  # pyright: ignore[reportMissingImports]
    FakeSight,
    RealSight,
    Shots,
    Sight,
    ToolWorld,
    drawn_slips,
)
from tower_look import (  # pyright: ignore[reportMissingImports]
    BUMPED_DEG,
    BUMPED_MM,
    OUT_MM,
    SHAKY,
    SIDE_ROOM_MM,
    STANDS_MM,
    STEADY,
    QuickGame,
    stands_without,
)
from tower_place import (  # pyright: ignore[reportMissingImports]
    NEED_MM,
    REAL_THICKNESS_MM,
    Fallen,
    ToolGame,
    facing,
    grip_at,
    middle_seen,
    pull_at,
    real_params,
    slots_of,
)

from horilab_msgs import Ask, Pose, StepRecord, Steps, ask
from horilab_robot import (
    Attach,
    Blocked,
    Box,
    Chain,
    ChainStep,
    Checked,
    Contact,
    Detach,
    Done,
    Grip,
    Gripped,
    Guarded,
    GuardedLine,
    Joints,
    Line,
    Lock,
    Margin,
    Moved,
    Named,
    PathTo,
    ReadState,
    Refused,
    Rest,
    RobotState,
    SceneSet,
    Stopped,
    TakeControl,
    Unlocked,
    WaitUnlock,
    Wake,
    heat_gate,
    hottest,
)
from horilab_robot.bus import BusRobot, to_bus_pose
from horilab_runtime import Executor, Interrupted, Module, keys, repo_commit
from horilab_vision.depth import median_depth
from jenga_game.game import RobotMove, _Game
from jenga_game.module import (
    GAME_FILE,
    MOVES_FILE,
    PERCEPTION,
    RECORDER,
    SCENE_MARGIN_MM,
    WAIT_S,
    load_rule_sets,
)
from jenga_game.real import FIXED, RealAnswers, ScreenDefaults, place_poses
from jenga_msgs import (
    Block,
    GameInfo,
    GameStart,
    Look,
    PlaceTower,
    PoseTable,
    Seen,
    StartGame,
)
from jenga_skills import WAIT, LookFailed, Reach, go_wait
from jenga_skills.names import TOWER, slot_name
from jenga_skills.scene import game_scene
from jenga_tower import JengaParams, carried, load_params, moved, push_frame
from jenga_tower.params import TowerPlace
from jenga_tower.rules import RuleEngine, Turn

F = NDArray[np.float64]
HERE = Path(__file__).parent

# ---- 도구 (horibot parts/jenga_tools.py, jenga params [grip]) ----
TCP_BELOW_TOP_MM = 4.5
TOOL_LEN_MM = 119.0
TIP_BELOW_TCP_MM = TOOL_LEN_MM - TCP_BELOW_TOP_MM
"""도구 끝점에서 도구 끝까지 (도구 축으로)"""
TOOL_BOX_MM = (73.0, 25.0, TOOL_LEN_MM)
TOOL_G = 33.0
FOOT_MM = 45.0
"""도구 끝에서 넓은 몸(세로 73 × 두께 8 mm)의 앞까지: 이보다 깊이 밀면 몸이 탑 면에 닿는다"""
BODY_HALF_MM = (38.0, 6.0)
"""몸이 옆 블록에 닿는지 볼 때의 반 크기 (도구 x, 도구 y), 2 mm씩 넉넉히"""
FOOT_GAP_MM = 1.0
INSERT_MM, EXPAND_MM = 0.0, 20.0
"""홈에 넣을 때의 폭과, 벌려 잡을 때 향하는 폭. 홈 안에서는 16 ~ 17 mm에서 막힌다 (12-07 실물 블록. 셈은 10). 14 mm를 향하면
그 1 mm 안에 와서 문 것도 "못 잡았다"가 된다 (12-07 블록, 12-22 도구)"""
TOOL = "flex_tool"
HAND_TRIES, HAND_WAIT_S = 3, 1.5
"""물고 난 바로 뒤에는 사람 손이 표식을 가린다 (12-22 실물 영상): 다 보일 때까지 이만큼 다시 본다"""
HOLDER_LIFT_MM = 40.0
"""도구를 통 위에 걸쳐 두는 판에서 사람에게 건네받을 때 더 높이 서는 양: 그 밑에 통(높이 90 mm)이 있을 수 있다"""

# ---- 건네받는 곳 ----
AT_MM = (170.0, -165.0)
"""탑 자리(176, 171)의 반대쪽: 처음 쌓기의 집는 자리 가운데"""
HAND_TIP_MM = 92.0
"""건네받을 때 도구 끝과 책상 사이: 밑에서 끼울 틈"""
HAND_YAW_DEG = 115.0
HAND_NEAR_DEG = [-64.8, 38.4, 80.0, 152.3, 89.3, 0.0]
"""그 자리에서 도구가 아래를 보고 J6가 0°인 팔 꼴 (12-15 리허설)"""

# ---- 밀기 ----
STAND_FAR_MM = 30.0
CLEAR_MM = 4.0
"""위에 놓여 나온 블록 밑에서는 장면의 도구 상자가 그 끝에서 이만큼 떨어지게 더 멀리 선다 (장면의 여유 3 mm보다 크게)"""
START_STUCK = "시작 자세가 막혔다"
"""선 자리가 이미 막혀 있다는 컨트롤러의 말: 거기서는 어느 길도 시작하지 못한다"""
STAND_MM = 10.0
"""믿는 끝면에서 이만큼 앞에 서서 영점과 앞 장을 잡는다"""
STEP_SPEED_MM_S = 3.0
SLIDE_SPEED_MM_S = 8.0
"""걸음의 빠르기: 닿고 떨어지는 동안과, 미끄러지는 것을 본 뒤"""
GUARD_PERCENT = 15.0
"""걸음의 지킴이 (안전 그물): 12-09·12-13 밀기와 같다. 젠가 닿음은 못 느낀다"""
MIN_GOAL_MM = NEED_MM + 2.0
"""도구 몸이 탑이나 옆 블록에 닿아 다 못 밀 때, 이만큼은 나와야 물 수 있다고 본다"""
STROKE_STEP_MM = 10.0
STROKE_TURN_DEG = 25.0
"""서기 전에 끝까지 밀 수 있는지 본다: 이 걸음마다 풀이가 있고, 어느 관절도 이보다 많이 돌지 않아야 한다"""
SPARE_MM = 4.0
"""도구 끝이 블록이 가야 하는 깊이보다 더 가는 양 (휨 3 mm와 끝면 자리의 틀림)"""
GRIP_FROM_END_MM = (9.0, 14.0)
"""나온 끝을 무는 자리 (블록 끝에서 손가락 가운데까지), 차례대로 해 본다. 설계는 14 mm이고, 그때 그리퍼는 탑 면에 5 ~ 7
mm로 다가가 층이 3.8 mm만 끌려와도 막혔다 (12-22 리허설). 9 mm면 5 mm 더 떨어지고, 손가락 끝(반폭 4 mm)은 블록 안이다"""
SHAPE_DEG = 30.0
J6_OK_DEG = 12.0
"""표식 자리 셈(marks_px.json)은 J6 0, ±5, ±10, ±20°에 있다"""
SETTLE_S = 0.3
STILL_DEG = 0.10
STILL_LIMIT_S = 3.0
LOAD_S = 0.35
"""선 팔의 부하는 이만큼의 평균으로 읽는다 (`arm_heat.ease`)"""
CREEP_S = 1.0
"""실물 팔은 관절이 선 뒤에도 1초쯤 2 mm까지 더 올라간다 (12-23 물기 앞 영상): 손을 맞추려고 재는 장은 그만큼 더 기다려 찍는다"""
"""선 자리에서는 관절마다 SETTLE_S 동안 STILL_DEG 안에 머물 때까지 기다린다 (horibot 0053의 3과 같은 창). 12-13 실물 기록에서
"도착" 때 손끝은 명령보다 0.7 ~ 2.9 mm 뒤에 있었고, 1 ~ 2초에 걸쳐 다가갔다"""
TWIST_DEG = (0.0, 4.0, -4.0, 8.0, -8.0)
"""도구를 미는 쪽에서 옆으로 비트는 각, 차례대로 해 본다 (끝은 그대로 블록 방향으로 곧게 간다). 탑이 돌아앉으면 곧게 둔 도구 뒤의
아래팔이 뒤쪽 벽의 안전 거리 5 mm 안으로 들어간다 (12-13 실물 자리 하나, -3.74°에서 가운데 블록: 벽까지 1.7 ~ 2.8 mm)"""
TWIST_MID_MM = 19.0
"""비튼 도구의 축이 끝면 가운데 선과 만나는 곳 (도구 끝에서 뒤로): 다 밀면 목이 38 mm 들어가므로 그 가운데다. 들어간 목이 양쪽
이웃에서 같은 만큼 떨어지고, 먼저 닿는 도구 끝 모서리가 끝면 가운데로 온다"""
OFF_FACE_MM = (8.0, 5.0)
"""도구 끝(8 × 8 mm)이 끝면(25 × 18 mm) 가운데에서 벗어나도 되는 양 (옆, 위아래): 넘으면 이웃 블록을 같이 민다"""
NEAR_OK_MM = (1.5, 1.2, 1.5)
"""선 자리에서 잰 어긋남(옆, 위, 앞뒤)이 이 안이면 옮기지 않는다 (재는 틀림 0.4 ~ 1 mm보다 크게)"""
NEAR_LEFT_MM = (3.5, 2.5, 4.0)
"""NEAR_TRIES번 옮긴 뒤 이만큼 안에 남았으면 민다: 끝면의 여유(옆 8.5, 위아래 5 mm)의 절반 안"""
NEAR_LIMIT_MM = (20.0, 12.0, 14.0)
"""여기까지는 잰 만큼 옮겨 서서 다시 재어, 그대로면 민다. 더 크면 곁에 묻고 답이 없으면 접는다 (`tower_near`가 맞게 읽는 폭의 안쪽이다). 전에는
옆과 앞뒤 12 mm가 넘으면 잘못 잰 것으로 보고 물었는데, 실물에서 그렇게 물은 여섯 번이 다 맞게 잰 것이었다 (12-23 넷, 12-27 둘). 앞뒤는
STAND_FAR_MM 앞에서 처음 재므로 탑이 이만큼 가까워도 닿지 않는다"""
NEAR_UP_MM = 6.0
"""끝면의 홈으로 층을 가리지 못한 높이(`Near.sure_up`이 거짓)는 여기까지만 믿는다: 이웃 층의 줄을 읽었을 수 있다"""
NEAR_SAME_MM = 3.0
"""그보다 커도, 같은 자세로 앞서 민 블록에서 배운 양과 이 안으로 같으면 믿는다: 팔이 늘 그만큼 벗어나 서는 것이다 (12-23 실물: 벽 쪽에서 밀 때마다
위로 3.7 ~ 7.5 mm)"""
NEAR_TRIES = 2
ZERO_FRAMES = 10
LOST_FRAMES = 3
"""영점 장에서 처음 이만큼을 넓게 찾아도 표식이 없으면 남은 장은 보지 않는다 (넓게 찾기는 장마다 1초쯤이다)"""
STEP_FRAMES = 2
STEP_FRAMES_NOISY = 6
NOISY_MM = 0.3
"""선 자리에서 블록 면마다의 깊이가 이보다 흔들리거나 면이 안 읽히면 걸음마다 장을 더 찍는다 (판단은 1 mm 걸음의 차로 한다)"""
NEAR_PX = 14.0
"""탑 앞에서 표식을 다시 맞추는 넓이 (± 화소): 탑의 줄무늬(층 53, 블록 사이 74화소쯤)보다 훨씬 좁게"""
EXPOSURES_US = (5000.0, 10000.0, 20000.0, 45848.0, 80000.0)
LOOK_EXPOSURES_US = (45848.0, 20000.0)
WASHED = 0.2
"""탑이 이보다 더 하얗게 날아간 장은 노출을 낮춰 다시 본다 (12-27·28 실물: 46 ms에서 57 ~ 65 %, 20 ms에서 6 ~ 7 %)"""
VIEWS_KEPT = 4
"""사람이 둔 수를 읽은 것을 그릴 장의 수: 위에서 본 한 곳과 옆에서 본 세 곳"""
"""둘러보기의 노출 (게인 16). 앞엣것이 인식 모델이 배운 사진의 값인데, 실물 판 열 개의 모든 보기에서 탑의 53 ~ 99 %가 하얗게 날아갔다.
판의 첫 보기에서 둘 다 찍어 블록이 더 잘 보이는 쪽을 쓴다"""
SURE = 0.3
"""이보다 믿음이 큰 블록만 센다 (`jenga_tower.locate`와 같다)"""
NEAR_EXPOSURE_US = 10000.0
"""탑 앞에서 노출을 고르기 전에 가까운 장을 남기는 노출"""
HAND_BLOCK = "로봇이 든 블록을 손으로 받쳐 쥔 뒤 잠금을 풀어 주세요. 풀면 손가락을 엽니다"
PUT_ON = "도구 머리 홈을 손가락 끝에 끝까지 끼우고, 잡은 채로 잠금을 풀어 주세요"
CATCH = "도구를 잡고 잠금을 풀어 주세요: 손가락을 모아 놓습니다"
TAKE_OFF = "도구를 손가락에서 빼고 잠금을 풀어 주세요: 그다음에 팔이 움직입니다"
HANDS_OFF = "이어서 움직입니다: 로봇과 탑에서 손을 치우고 잠금을 풀어 주세요"
"""사람에게 하는 말. 도구가 떨어지지 않으려면 이 차례여야 한다: 잡기 → 손가락 모으기 → 빼기 → 팔 움직이기"""
AGAIN, AGAIN_S = 6, 1.0
"""로봇이 받지 않은 일을 다시 묻는 횟수와 사이 [s]"""
PER_TOOL = 2
"""도구를 한 번 건네받아 밀어 낼 블록 수: 건네받을 때마다 사람이 세 번 눌러야 한다"""
PULLS = 2
"""나와 있는 블록 하나를 빼 보는 횟수"""
PULLED_MM = -3.0
"""문 손끝이 블록의 나온 끝에서 안쪽으로 이보다 덜 들어가 있으면 빼던 것이다. 무는 자리는 9 ~ 14 mm 안쪽이고 (GRIP_FROM_END_MM), 팔은
셈과 12 mm까지 다르게 선다"""
LAID_MM = 15.0
"""없어진 블록의 믿는 자리가 놓은 자리에서 이만큼 안이면 그 블록이다 (새 층의 이웃은 31 mm 떨어져 있다)"""
LOOKS, TAKES = 2, 2
"""첫 둘러보기와 도구 받기가 틀어지면 이만큼까지 해 본다"""
PRESSED = 4
"""위에 이만큼의 층이 얹힌 블록부터 민다. 위가 가벼운 층은 미는 블록이 바로 위층의 블록을 끌고 나간다: 12-23 실물에서 12층은 13층 블록을, 11층은 12층
블록을 끌고 나가 뺄 때 위가 무너졌다. 더 아래에서는 위에 얹힌 층이 그 블록을 붙잡는다."""
AT_LEAST, ENOUGH, SPARE = 3, 6, 4
"""도구를 한 번 쥐고 밀어 볼 블록 후보의 수. 후보마다 길을 확인하느라 0.5 ~ 4초 든다: 둘째부터는 사람이 도구를 끼우는 동안 하고, 사람이
벌써 끼웠으면 AT_LEAST개에서 그친다. 톡을 치는 판은 칠 만큼(--tap)을 사람을 부르기 전에 확인하고, 밀 때마다 채울 SPARE개를 끼우는 동안 더 본다"""
CARRIED = ("dragged", "slid")
"""위층이나 탑을 끌고 간 판정: 그 블록은 다시 밀지도 빼지도 않는다. 빡빡해서("tight") 그친 것은 1 ~ 2 mm 민 때라 탑이 거의 그대로다"""
CUT_SHORT = ("blocked", "guard", "blind")
"""블록이 아니라 로봇이나 사진 탓에 도중에 그친 판정: 한 번 더 민다"""
ASKED = {
    "dragged": "위층이나 바로 아래층을 끌고 간다고 본다",
    "slid": "탑이 통째로 밀린다고 본다",
    "missed": "믿는 끝면을 지나도 닿지 않는다",
    "blind": "휨도 깊이도 읽히지 않는다",
    "guard": "지킴이가 거듭 선다",
}
"""밀기를 그치는 판정과 곁에 하는 말: 틀린 판정이면 곁이 더 밀게 한다. 잘 읽히는 까닭(`Judge.sure`)으로 그친 것은 묻지 않는다"""
MORE_MM = 3.0
"""곁이 양을 적지 않고 더 밀라고 하면 이만큼"""
WHITE_SHARE, DARK_LEVEL, LIGHT_LEVEL, RELIGHTS = 0.4, 40.0, 150.0, 2
"""곁에 보일 장에서 건드리는 블록 둘레가 이 몫 넘게 하얗게 날아갔거나, 밝은 쪽 열에 하나가 DARK_LEVEL보다 어두우면 노출을 바꿔 다시 찍는다
(RELIGHTS번까지): 하야면 넷에 하나로, 어두우면 그 밝기가 LIGHT_LEVEL이 되게. 장 전체로 보면, 방이 어두울 때 탑만 하얗게 날아간 것을 모른다"""
BACK_MM, BACKS = 10.0, 8
"""막힌 뒤 갈 길이 없으면 도구 축 뒤로 BACK_MM씩 BACKS번까지 물러나며 다시 찾는다. 한 번에 40 mm를 물러나면 벽의 안전 거리에 걸렸다
(12-23 리허설, 미는 도중에 멈춤)"""
GO_FILE = "go"
"""판 폴더에 이 파일이 생기면 팔을 움직이기 시작한다 (`--gate`): 모듈을 미리 띄워 두고, 사용자가 시작하자고 하면 만든다. 앞 판이 남긴 것이
있으면 (`resume`) 탑을 둘러보지 않고 거기서 이어 간다"""
FRESH_FILE = "fresh"
"""GO_FILE과 같지만 처음부터 본다: 탑을 새로 쌓았거나 옮겼을 때 만든다"""
STOP_FILE = "stop"
"""판 폴더에 이 파일이 생기면 하던 것을 접고 (쥔 도구나 블록은 사람에게 돌려주고) 쉬는 자세로 가 토크를 끄고 끝난다"""
LAST_FILE = "last"
"""이 파일이 있으면 하던 블록까지만 하고 끝낸다"""
PAUSE_FILE = "pause"
"""이 파일이 생기면 다음 움직임 앞에서 서서 곁에 묻는다 (`Desk.before`)"""
SOLO_FILE = "solo"
"""이 파일이 있으면 사람과 번갈아 두지 않고 로봇 혼자 이어 둔다 (`person`)"""
PERSON_STANDS_MM = 8.0
"""리허설의 가짜 사람은 빼고 나서 이만큼 넉넉히 설 블록만 뺀다 (`stands_without`)"""


POLL_S = 0.2
"""사람이 풀거나 말하기를 기다리며 로봇 상태와 파일을 보는 사이 [s]"""
STOP_S = 0.5
"""팔이 선 뒤 그 상태가 올 때까지 [s]"""
RISES = 2
"""판 도중에 팔이 서면(보호 정지, 사람이 멈춤을 누름) 사람이 푼 뒤 이만큼까지 이어 간다"""


def three(values: Sequence[float]) -> F:
    """곁이 적은 옆, 위, 앞 [mm]: 적지 않은 것은 0이다."""
    return np.array([*values, 0.0, 0.0, 0.0][:3])


def half_read(near: tn.Near, names: Sequence[str]) -> str:
    """names 가운데 못 읽은 것이 있으면 무엇인지: 잰 벗어남은 그것을 0으로 둔 것이다."""
    seen = {"옆": near.side_mm, "위아래": near.up_mm, "앞뒤": near.ahead_mm}
    missing = ", ".join(name for name in names if seen[name] is None)
    return f"탑 면이 반만 읽힌다 ({missing}: 못 읽었다)" if missing else ""


def axes_of(d: F) -> F:
    """도구가 가는 쪽 d에서 본 옆(왼쪽), 위, 앞의 축 (행마다 하나, 셀)."""
    up = np.array([0.0, 0.0, 1.0])
    return np.stack([np.cross(up, d), up, d])


def relight(image: NDArray[np.uint8]) -> float:
    """그 장이 잘 보이려면 노출을 몇 배로 할지."""
    gray = fr.gray_of(image)
    if float((gray >= 250.0).mean()) > WHITE_SHARE:
        return 0.25
    light = float(np.percentile(gray, 90))
    return LIGHT_LEVEL / max(light, 1.0) if light < DARK_LEVEL else 1.0


def down_pose(x: float, y: float, z: float, yaw_deg: float) -> F:
    """도구 끝점 자세 [m]: 도구 축이 아래, 도구 x가 셀 xy 평면에서 yaw_deg."""
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, 0], T[:3, 2] = (math.cos(a), math.sin(a), 0.0), (0.0, 0.0, -1.0)
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    T[:3, 3] = np.array([x, y, z]) * 1e-3
    return T


def tool_pose(frame: F, at_mm: float, up: int, block_len_m: float, twist_deg: float = 0.0) -> F:
    """밀기 틀(frame: x가 미는 쪽, 원점이 블록 가운데)에서 도구 끝이 끝면 가운데로 at_mm 들어간 도구 끝점 자세. 도구 x(넓은
    몸)가 세로다: up이 +1이면 위, -1이면 아래. 도구 축은 미는 쪽에서 (위에서 보아 왼쪽으로) twist_deg 돌아 있다."""
    d = frame[:3, 0]
    side = np.cross((0.0, 0.0, 1.0), d)
    a = math.radians(twist_deg)
    T = np.eye(4)
    T[:3, 2] = d * math.cos(a) + side * math.sin(a)
    T[:3, 0] = (0.0, 0.0, float(up))
    T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
    face = frame[:3, 3] - d * block_len_m / 2
    tip = face + (d * at_mm + side * TWIST_MID_MM * math.sin(a)) * 1e-3
    T[:3, 3] = tip - T[:3, 2] * TIP_BELOW_TCP_MM * 1e-3
    return T


def foot_room_mm(frame: F, others: list[F], half_m: F, twist_deg: float = 0.0) -> float:
    """도구 몸이 옆 블록(others)에 닿기까지 도구 끝이 믿는 끝면에서 들어갈 수 있는 깊이 [mm]. 비튼 도구는 앞 모서리와, 뒤로 갈수록
    나가는 옆면까지 본다."""
    d = frame[:3, 0]
    side = np.cross((0.0, 0.0, 1.0), d)
    face = frame[:3, 3] - d * half_m[0]
    # 위에서 본 몸의 테두리: (끝에서 뒤로, 옆으로) → 도구 끝이 끝면에 있을 때의 (민 쪽, 옆)
    a, wide = math.radians(twist_deg), BODY_HALF_MM[1]
    front = [(FOOT_MM, w) for w in np.linspace(-wide, wide, 13)]
    flanks = [(s, w) for s in np.arange(FOOT_MM, TOOL_LEN_MM + 1.0, 2.0) for w in (-wide, wide)]
    back, out = np.array(front + flanks).T
    along = -back * math.cos(a) - out * math.sin(a)
    beside = (TWIST_MID_MM - back) * math.sin(a) + out * math.cos(a)
    room = math.inf
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    for T in others:
        p = (T[:3, 3] + (signs * half_m) @ T[:3, :3].T - face) * 1e3
        up, across = p[:, 2], p @ side
        if up.min() > BODY_HALF_MM[0] or up.max() < -BODY_HALF_MM[0]:
            continue
        met = (beside >= across.min()) & (beside <= across.max())
        if met.any():
            room = min(room, float((p @ d).min() - along[met].max()) - FOOT_GAP_MM)
    return room


@dataclass(frozen=True)
class Stand:
    """끝면 앞에 서서 끝까지 곧게 밀 수 있는 자세."""

    q_deg: list[float]
    up: int
    """도구 x(넓은 몸)가 위(+1)인지 아래(-1)인지"""
    twist: float
    """도구를 미는 쪽에서 비튼 각 [°] (TWIST_DEG)"""
    room_mm: float
    """이 자세로 도구 끝이 믿는 끝면에서 들어갈 수 있는 깊이"""


class Restand(Exception):
    """선 자리에서 잰 만큼 옮기면 끝까지 밀 수 없다: nudge [m]만큼 옮긴 자리로 다시 설 자세를 고른다."""

    def __init__(self, nudge: F, why: str) -> None:
        super().__init__(why)
        self.nudge = nudge


@dataclass
class Attempt:
    """블록 하나 밀기의 결과."""

    layer: int
    index: int
    sign: int
    verdict: str
    """`tower_feel.Verdict`나 no_pose, no_room, off_face, blocked, guard, stopping, gone(위층이 제자리에 없다)"""
    why: str = ""
    twist_deg: float = 0.0
    """도구를 미는 쪽에서 비튼 각"""
    off_mm: tuple[float, float] | None = None
    """선 자리에서 도구 끝이 겨눈 자리에서 벗어난 양 (옆, 위): 잰 관절로 셈한 것"""
    nudge_mm: tuple[float, ...] | None = None
    """가까이서 잰 어긋남만큼 믿는 끝면에서 옮겨 겨눈 양 (옆, 위, 앞)"""
    near: list[dict[str, Any]] = field(default_factory=list)
    """선 자리에서 잰 어긋남들 (`tower_near.Near`)"""
    goal_mm: float | None = None
    room_mm: float | None = None
    """도구 몸이 탑이나 옆 블록에 닿기까지 도구 끝이 들어갈 수 있는 깊이 (겨눈 끝면에서): 명령이 이것을 넘지 않는다"""
    touch_mm: float | None = None
    """닿은 때 끝면의 자리 (겨눈 끝면에서): 맞춘 뒤에도 남은 틀림"""
    block_mm: float = 0.0
    """블록 끝면이 탑에 견주어 간 양"""
    depth_mm: float | None = None
    """그친 때 깊이로 잰, 그 블록이 아래층에 견주어 간 양 (block_mm과 견준다)"""
    max_flex_mm: float | None = None
    above_mm: float | None = None
    """그친 때 위층이 간 양"""
    beside_mm: float | None = None
    base_mm: float | None = None
    steps: int = 0
    zero_std_mm: float | None = None
    """선 채로 읽은 휨의 흔들림 (표준편차)"""
    faces: int = 0
    """앞 장에서 깊이로 읽힌 블록 면 수"""
    face_noise_mm: float | None = None
    """앞 장의 앞 반과 뒤 반이 면마다 다른 양 (가운데 값)"""
    seconds: float = 0.0
    tap: bool = False
    """톡 쳐 본 것이다: 닿은 뒤 두 걸음만 밀고 물러났다 (`Play.tap_some`). 시도로 세지 않는다"""
    value: float | None = None
    """톡이 그친 자리에서 배운 값 망이 "더 밀어 갈 때"에 매긴 값 (판정이 "tapped"일 때만 있다)"""
    stop_value: float | None = None
    """같은 자리에서 "그만둘 때"에 매긴 값"""


class ToolArm:
    """도구를 쥔 팔: 건네받기, 읽기, 밀기, 돌려주기. 로봇 물음은 버스 어댑터에 바로 보낸다 (가짜 세상은 도구를 모른다)."""

    def __init__(
        self,
        bot: BusRobot,
        robot: Any,
        sight: Sight,
        params: JengaParams,
        table: dict[str, list[dict[str, Any]]],
        out: Path,
        stopping: Callable[[], bool],
        world: ToolWorld | None = None,
    ) -> None:
        self.bot = bot
        self.robot = robot
        self.sight = sight
        self.p = params
        self.table = table
        self.out = out
        self.stopping = stopping
        self.world = world
        """시뮬레이션의 가짜 탑 (실물이면 없다)"""
        b = params.block
        self.half = np.array([b.length, b.width, b.thickness]) / 2
        self.holding = False
        """도구를 물어 장면에도 붙였다: 길 찾기가 도구까지 피해 간다"""
        self.on = False
        """도구가 손가락에 물려 있을 수 있다: 벌려 물기 직전부터, 사람이 잡았다고 알린 뒤 손가락을 모을 때까지. 그 사이에 손가락을 모으거나
        쉬러 가면 (컨트롤러가 그리퍼를 닫는다) 도구가 떨어진다 (`careful`)"""
        self.caught = False
        """사람이 도구를 잡았다고 알렸다: 손가락을 모아도 된다"""
        self.found: fr.Reader | None = None
        """건네받은 자리(책상 위)에서 표식을 찾은 읽개"""
        self.reader: fr.Reader | None = None
        """지금 쓰는 읽개 (표식을 못 찾았으면 없다: 깊이로만 본다)"""
        self.seat: tuple[float, float] | None = None
        """건네받은 자리에서 잰, 도구 끝이 팔 셈의 자리에서 벗어난 양 [mm] (도구 x, y): 비스듬히 물렸거나 카메라가 돌아가 있으면 몇 mm다"""
        self.tuned = False
        """이번에 쥔 뒤 탑 앞에서 노출을 골랐다"""
        self.near_us = NEAR_EXPOSURE_US
        """탑 가까이에서 깊이가 가장 많이 읽힌 노출"""
        self.bare_us = ta.EXPOSURES_US[0]
        """맨 손가락으로 탑 앞에 섰을 때 탑이 가장 잘 읽힌 노출 (`tower_aim.measure`)"""
        self.exposed_us: float | None = None
        """지금 카메라의 노출"""
        self.look_us: float | None = None
        """둘러보기에 쓰는 노출 (첫 보기에서 고른다)"""
        self.grabs: Counter[tuple[int, int]] = Counter()
        """블록마다 맨 손가락으로 물러 간 횟수"""
        self.away: set[tuple[int, int]] = set()
        """앞에 서 보니 탑이 믿는 자리에 없어 다시 둘러본 블록"""
        self.unread = False
        """물 블록 앞에서 탑이 안 읽힌 적이 있다: 또 안 읽히면 카메라 탓으로 보고 다시 둘러보지 않는다"""
        self.proven: set[str] = set()
        """처음 잰 자리를 곁이 보고 고치지 않은 일 (밀기, 물기, 놓기): 그 뒤로는 묻지 않고 잰 대로 간다. 고쳐 주면 다음에도 묻는다. 가까이서 재기는
        실물에서 돌아 본 적이 없다"""
        self.holder: st.Stand | None = None
        """책상의 통 위에 걸쳐 둔 도구를 스스로 집고 도로 두는 손 (--stand, `tool_stand.py`). 없으면 사람이 끼워 주고 받는다"""
        self.fixes: dict[str, F] = {}
        """보기 자세 → 인식이 책상 평면으로 바로잡은 카메라 자세가 팔 셈의 자세에서 벗어난 만큼 (4×4). 같은 자세로 다시 서면 같다"""
        self.nudge: F = np.zeros(3)
        """지금 미는 면에서 도구를 믿는 자리보다 옮겨 겨누는 양 [m] (셀): 팔이 셈과 다르게 서는 만큼"""
        self.nudges: dict[tuple[int, int], F] = {}
        """미는 쪽(축) → 앞에서 배운 옮길 양 (옆, 위, 앞) [m]. 같은 자세로 서면 비슷하게 틀리므로 다음 블록은 여기서 시작한다 (`learned`)"""
        self.one_side = False
        """탑이 돌림판에 있다: 어느 면이든 같은 팔 자세로 민다"""
        self.judge: Callable[[tf.PushLimits, int, int], tf.Judge] = lambda limits, layer, index: (
            tf.Judge(limits)
        )
        """밀기 하나의 판단을 만든다 (한계, 층, 자리). 끼우지 않으면 규칙(`tower_feel.Judge`)이고, --learned면 배운 값 망이다
        (`learned_judges`)"""
        self.tap_judge: Callable[[tf.PushLimits, int, int], tf.Judge] | None = None
        """톡 쳐 보기 하나의 판단을 만든다 (--tap, `learned_judges`의 tap): 닿은 뒤 두 걸음에서 그치고 배운 값을 남긴다"""
        self.pushes: dict[tuple[int, int], list[tf.PushStep]] = {}
        """블록마다 이 판에서 마지막으로 민 걸음들: 배운 당기기가 밀 때 본 것을 같이 본다 (`learned_puller`)"""
        self.tower_off: F = np.zeros(3)
        """선 자리에서 본 탑이 믿는 자리에서 벗어난 양 [m] (셀, 팔 셈의 좌표)"""
        self.tool_off: F = np.zeros(3)
        """잰 도구 끝이 팔 셈의 자리에서 벗어난 양 [m] (셀)"""
        self.desk = Desk(out / "ask", lambda text: self.note(text), quit=stopping)
        """막힌 자리에서 곁에 묻는 곳"""
        self.desk.draw, self.desk.through = self.picture, (Stopped, Interrupted)
        self.target: tuple[Mapping[tuple[int, int], F], tuple[int, int] | None] | None = None
        """믿는 블록들과 지금 건드리는 블록 (곁에 보일 그림에 그린다)"""
        self.decided: F | None = None
        """곁이 정한, 도구를 옮겨 겨눌 양 (옆, 위, 앞) [mm]: 다시 서도 재거나 묻지 않고 그대로 민다"""
        self.shift: F = np.zeros(3)
        """곁이 정한, 잰 자리에서 더 옮겨 물 양 (옆, 위, 앞) [mm]"""
        self.views: deque[tuple[str, NDArray[np.uint8], F, F]] = deque(maxlen=VIEWS_KEPT)
        """요즘 탑을 본 장 (보기, 장, K, 카메라 자리): 사람이 둔 수를 읽은 것을 여기에 그린다"""
        self.moved: NDArray[np.uint8] | None = None
        """사람이 둔 수를 묻는 중이다: 지금 장 대신 이 그림(`show_move`)을 보인다"""
        self.moves_shown = 0
        self.saved = 0
        self.notes: list[str] = []
        self.attempts: list[Attempt] = []
        self.summary: dict[str, Any] = {}
        self.t0 = time.monotonic()
        self.steps_file = (out / "steps.jsonl").open("a", encoding="utf-8")
        self.pulls_file = (out / "pulls.jsonl").open("a", encoding="utf-8")

    def note(self, text: str) -> None:
        line = f"[{time.monotonic() - self.t0:6.1f} s] {text}"
        self.notes.append(line)
        print(line, flush=True)

    def pulled(self, row: dict[str, Any]) -> None:
        """당기기의 숫자 기록 한 줄을 바로 쓴다 (`tower_grip.Eyes.pulled`): 문 때, 걸음마다, 손을 낮출 때, 끝에 온다. 글 기록에 없는 낮춘
        양과 문 폭이 여기에 있고, 갈래 008이 이 파일을 학습 기록으로 옮긴다."""
        line = {k: round(float(v), 3) if isinstance(v, float) else v for k, v in row.items()}
        line["t"] = round(time.monotonic() - self.t0, 2)
        self.pulls_file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        self.pulls_file.flush()

    def ask(self, q: Ask) -> Any:
        r = self.bot.answer(q)
        tcp = getattr(r, "tcp", None)
        if self.world is not None and self.on and (tcp is not None or isinstance(r, Gripped)):
            # 물었다는 답에는 끝점이 없다: 도구는 팔이 선 자리에서 손가락에 생긴다
            T = self.robot_tcp() if tcp is None else tcp.to_matrix()
            tip = T.copy()
            tip[:3, 3] += tip[:3, 2] * TIP_BELOW_TCP_MM * 1e-3
            self.world.move(tip, T)
        return r

    # ---- 건네받기와 돌려주기 ----

    def hand_joints(self) -> list[float]:
        """건네받는 자리에서 도구가 아래를 보고 J6가 0°에 가장 가까운 관절 각. 탑이 돌림판에 있어도 이 자리는 셀에 붙어 있다. 통을 쓰는
        판이면 그 밑에 통이 있을 수 있어 HOLDER_LIFT_MM 높이 선다 (그 높이의 풀이가 없으면 그대로)."""
        robot = getattr(self.robot, "raw", self.robot)
        best: tuple[float, list[float]] | None = None
        for lift in (HOLDER_LIFT_MM, 0.0) if self.holder is not None else (0.0,):
            z = TIP_BELOW_TCP_MM + HAND_TIP_MM + lift
            best = None
            for turn in (0, 5, -5, 10, -10, 20, -20, 30, -30, 45, -45):
                pose = Pose.from_matrix(down_pose(*AT_MM, z, HAND_YAW_DEG + turn))
                for q in robot.ik(to_bus_pose(pose), near_deg=HAND_NEAR_DEG, every=True):
                    near = max(abs(a - b) for a, b in zip(q[:5], HAND_NEAR_DEG[:5], strict=True))
                    if near <= 60.0 and (best is None or abs(q[5]) < best[0]):
                        best = (abs(q[5]), list(q))
            if best is not None and best[0] <= J6_OK_DEG:
                return best[1]
        raise RuntimeError(f"건네받는 자세가 없다: {best}")

    def waiting(self) -> bool:
        """사람 확인 잠금이 걸려 있다: 사람이 아직 누르지 않았다."""
        return self.robot.state.controller.lock is not None

    def unlock(self) -> None:
        """남은 잠금을 사람이 풀기를 기다린다: 사람을 기다리다 죽은 판이 남겼거나, 사람이 멈춤을 눌러 걸렸다. 잠긴 채로는 로봇이 아무 움직임도
        받지 않는다."""
        reason = self.robot.state.controller.lock.reason
        self.note(
            f"남은 잠금을 풀기를 기다린다 ({reason}): 물리지 않은 도구가 손가락에 걸려 있으면 먼저 뺀다"
        )
        self.ask(Lock(reason=TAKE_OFF))
        self.ask(WaitUnlock())

    def all_clear(self) -> None:
        """다시 띄운 프로그램이 처음 움직이기 전: 그 사이 사람이 탑이나 손가락에 손을 대고 있을 수 있어, 비켰다고 알린 뒤에 움직인다."""
        self.note("이어서 움직이기 전에 손을 치우기를 기다린다")
        self.ask(Lock(reason=HANDS_OFF))
        self.ask(WaitUnlock())

    def gripped(self) -> str | None:
        """손에 있는 것: 컨트롤러가 벌려 문 것은 도구(TOOL), 오므려 문 것은 블록(TOWER)이다. 약하게 문 블록은 컨트롤러가 쥔 것으로 치지 않는다."""
        gripper = self.robot.state.controller.gripper
        held = None if gripper is None else gripper.held
        if held is None:
            return TOWER if self.nipped() else None
        return TOOL if held.outward else TOWER

    def nipped(self) -> bool:
        """블록을 약하게 물고 있다 (`tower_grip.nip`)."""
        return tg.nipped(self.robot.state.controller.gripper)

    def careful(self, answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """마지막 울타리: 어느 길로 왔든, 도구가 손가락에 있으면 돌려준 뒤에만 손가락을 모으거나 쉬러 간다. 12-22 실물 판은 못 물었다고
        보고 손가락부터 모아 도구를 떨어뜨렸다. 통에서 스스로 집은 도구는 통에 도로 두고, 그러지 못할 때만 사람에게 돌려준다."""

        def respond(q: Any) -> Any:
            closes = isinstance(q, Rest) or (isinstance(q, Grip) and q.action != "expand")
            if closes and self.on and not self.caught:
                if self.holder is None or not self.holder.put():
                    self.hand_over()
            return answer(q)

        return respond

    def take(self, meanwhile: Callable[[], None] = lambda: None) -> None:
        """도구를 받는다. 통 위에 걸쳐 두는 판이면 (`holder`) 먼저 스스로 집어 보고, 못 집었을 때만 사람에게 건네받는다. 사람이 끼우는 동안
        meanwhile을 한다 (움직이지 않는 일만: 먼저 누른 것은 잠금이 기억한다). 끝나면 도구를 쥐고 있고, 틀어졌으면 사람이 도구를 빼 간
        뒤다: 어정쩡하게 걸린 채 다음 일로 넘어가지 않는다."""
        if self.holder is not None:
            meanwhile()  # 도구를 쥐기 전에 한다: 사람을 기다리지 않으므로 그 사이라는 것이 없다
            meanwhile = lambda: None  # noqa: E731
            if self.holder.pick():
                return
            if self.on and not self.holder.put():  # 뽑은 뒤에 틀어졌다: 쥔 채로는 건네받지 못한다
                self.hand_over()
            self.holder.uncover()  # 사람이 통 둘레에서 끼워 준다: 쥔 도구가 통의 상자에 걸리지 않게
        q = self.hand_joints()
        self.ask(Grip(action="move", width_mm=INSERT_MM))
        self.ask(PathTo(to=Joints(q_deg=q)))
        self.lean()
        words = {
            "go": "그대로 민다 (휨은 깊이로만 본다)",
            "again": "사람이 도구를 잡으면 손가락을 모으고 다시 문다",
        }
        while True:
            try:
                self.grip(meanwhile)
                self.attach()
            except Stopped:
                raise  # 팔이 섰다: 손가락도 움직이지 못한다
            except Exception:
                if self.on:
                    self.hand_over()
                raise
            self.find_marks(q[5])
            if self.found is not None:
                return
            if self.desk.ask("도구를 물었는데 표식이 안 보인다", words, "go").word == "go":
                return
            self.loosen("다시 문다: 벌린 채로 사람이 도구를 잡기를 기다린다")
            self.forget()
            meanwhile = lambda: None  # noqa: E731

    def really_held(self, width_mm: float) -> bool:
        """컨트롤러가 못 물었다고 한 도구가 물려 있는지 곁에 묻는다 (12-22 실물에서는 문 도구를 세 번 못 물었다고 보았다). 장에 도구가 보인다고
        스스로 정하지는 않는다: 사람이 손으로 들고 있을 수 있다. 잠금을 걸기 전에 묻는다: 건 잠금은 사람이 눌러야 풀린다."""
        words = {"held": "물려 있다: 이대로 간다", "again": "사람이 도구를 잡으면 다시 받는다"}
        what = f"도구를 못 물었다고 나온다 (폭 {width_mm:.1f} mm)"
        return self.desk.ask(what, words, "again").word == "held"

    def grip(self, meanwhile: Callable[[], None]) -> None:
        """사람이 도구를 끼우기를 기다려 홈 안에서 벌려 문다. 못 물었으면 몇 번이고 다시 받는다."""
        for attempt in count():
            again = "" if attempt == 0 else " (다시)"
            self.note(f"도구를 기다린다{again}")
            self.ask(Lock(reason=f"{PUT_ON}{again}"))
            if attempt == 0:
                meanwhile()
            self.ask(WaitUnlock())
            self.may_quit()
            self.on = True
            g = self.ask(Grip(action="expand", width_mm=EXPAND_MM))
            assert isinstance(g, Gripped)
            # 폭은 적기만 한다: 셈한 폭은 재지 않은 값이라 쥔 것을 놓는 까닭으로 쓰지 않는다 (12-13)
            self.note(f"벌려 잡기: 쥠 {g.holding}, 폭 {g.width_mm:.1f} mm (실물 블록 16.1)")
            if g.holding or self.really_held(g.width_mm):
                return
            # 못 물었다고 보아도 도구가 손가락에 걸려 있을 수 있다. 사람이 잡기 전에 모으면 떨어진다 (12-22)
            self.loosen("못 물었다: 벌린 채로 사람이 도구를 잡기를 기다린다")
            self.may_quit()

    def may_quit(self) -> None:
        """끄기 신호를 받았으면 그만둔다. 닫힌 손가락에 도구가 끼워져 있을 수 있어, 사람이 빼낸 뒤에 움직인다."""
        if self.stopping():
            self.slip_off()
            raise Interrupted("끄기 신호")

    def attach(self) -> None:
        """쥔 도구를 장면에 붙인다: 이 뒤로 길 찾기가 도구까지 피해 간다."""
        T = self.robot_tcp()
        T[:3, 3] += T[:3, 2] * ((TIP_BELOW_TCP_MM - TCP_BELOW_TOP_MM) / 2) * 1e-3
        box = Box(pose=Pose.from_matrix(T), size_mm=list(TOOL_BOX_MM))
        self.ask(Attach(name=TOOL, box=box, mass_g=TOOL_G))
        self.holding = True

    def find_marks(self, j6: float) -> None:
        """건네받은 자리에서 표식과, 도구가 비스듬히 물린 양을 찾는다. 사람 손이 가렸으면 비키기를 기다려 다시 본다. 끝내 못 찾거나 장이 안
        와도 그대로 간다: 도구는 이미 물었고, 휨은 깊이로도 본다."""
        self.found = self.reader = self.seat = None
        self.tuned = False
        for k in range(HAND_TRIES):
            try:
                if self.tune(j6):
                    break
                why = "표식이 다 보이지 않는다"
            except Exception as error:
                self.reader, why = None, f"장을 못 받았다 ({type(error).__name__} {error})"
            if self.world is None and k + 1 < HAND_TRIES:
                self.note(f"{why}: 손이 비키기를 기다려 다시 본다")
                time.sleep(HAND_WAIT_S)
        self.found = self.reader

    def robot_tcp(self) -> F:
        c = self.robot.state.controller
        return Pose(xyz_mm=list(c.tcp.xyz_mm), quat_xyzw=list(c.tcp.quat_xyzw)).to_matrix()

    def tip_at(self, frame: F) -> tuple[float, float, float]:
        """잰 관절로 셈한 도구 끝이 겨눈 끝면 가운데에서 벗어난 양 [mm]: (민 쪽, 옆, 위). 도구가 휘지 않았을 때의 끝이다."""
        tip = self.robot_tip()[:3, 3]
        face = self.aimed(frame)[:3, 3] - frame[:3, 0] * self.half[0]
        ahead, side, up = (frame[:3, :3].T @ (tip - face)) * 1e3
        return float(ahead), float(side), float(up)

    def robot_tip(self) -> F:
        """잰 관절로 셈한 도구 끝의 자세 (z가 도구 축)."""
        T = self.robot_tcp()
        T[:3, 3] += T[:3, 2] * TIP_BELOW_TCP_MM * 1e-3
        return T

    def aimed(self, frame: F) -> F:
        """믿는 블록의 밀기 틀을 가까이서 잰 어긋남만큼 옮긴 것: 로봇에 보내는 자세는 모두 이것으로 셈한다."""
        out = frame.copy()
        out[:3, 3] += self.nudge
        return out

    def view(self, T_cam: F) -> F:
        """팔 셈의 카메라 자리를 믿는 탑의 좌표로 옮긴 것: 탑이 벗어나 보이는 만큼 되돌려 블록마다 제 면을 찍는다."""
        out = np.array(T_cam)
        out[:3, 3] -= self.tower_off
        return out

    def settle(
        self, window_s: float = SETTLE_S, limit_s: float = STILL_LIMIT_S, poll_s: float = 0.02
    ) -> bool:
        """팔이 정말 설 때까지 기다린다: 관절마다 window_s 동안 STILL_DEG 안. limit_s 안에 서지 않으면 거짓이다."""
        start = time.monotonic()
        seen: list[tuple[float, list[float]]] = []
        while (now := time.monotonic()) - start < limit_s:
            seen.append((now, list(self.robot.state.controller.q_deg)))
            while len(seen) > 1 and now - seen[1][0] >= window_s:
                seen.pop(0)
            joints = np.array([q for _, q in seen])
            if now - seen[0][0] >= window_s and float(np.ptp(joints, axis=0).max()) <= STILL_DEG:
                return True
            time.sleep(poll_s)
        return False

    def load(self) -> list[float] | None:
        """선 팔의 관절마다의 부하 [%]. 못 읽으면 None이다."""
        self.settle()
        until, rows = time.monotonic() + LOAD_S, []
        while not rows or time.monotonic() < until:
            now = getattr(self.robot.state.controller, "load_percent", None)
            if now is None or any(v is None for v in now):
                return None
            rows.append(now)
            time.sleep(0.02)
        return [float(v) for v in np.mean(rows, axis=0)]

    def lean(self) -> None:
        """사람을 기다리기 앞에, 덜 힘들게 버티는 쪽으로 다시 선다 (`arm_heat.ease`): 기다리는 시간이 팔을 가장 많이 달군다. 못 움직이거나 못
        읽으면 선 대로 기다린다."""
        controller = self.robot.state.controller
        q = getattr(controller, "target_deg", None) or controller.q_deg
        try:
            told = ah.ease(q, self.load, lambda to: self.ask(PathTo(to=Joints(q_deg=to))))
        except (Blocked, Refused) as error:
            self.note(f"덜 힘든 쪽으로 못 섰다: {error}")
            return
        if told is not None:
            self.note(f"덜 힘든 쪽으로 다시 섰다: {told}")

    def path_to(self, q_deg: list[float]) -> None:
        """길을 찾아 그 관절 각으로 간다. 선 자리가 이미 막혀 있으면 도구 축 뒤로 곧게 물러나 다시 찾는다."""
        for k in range(BACKS + 1):
            try:
                if k:
                    T = self.robot_tcp()
                    T[:3, 3] -= T[:3, 2] * BACK_MM * 1e-3
                    touching = [Contact(part="held", other=TOWER)]
                    margins = [Margin(other=TOWER, mm=self.p.push.tower_margin * 1e3)]
                    to = Pose.from_matrix(T)
                    self.ask(Line(to=to, allowed=touching, margins=margins, exit_to=to))
                self.ask(PathTo(to=Joints(q_deg=q_deg)))
                return
            except Blocked as error:
                if START_STUCK not in str(error) or k == BACKS:
                    raise
                if k == 0:
                    self.note(f"선 자리가 막혔다: 곧게 물러난다 ({error})")

    def give_back(self) -> None:
        """도구를 돌려준다: 통에서 스스로 집은 것이면 통에 도로 두고, 아니면 건네받는 자리로 가서 사람에게 돌려준다."""
        if self.holder is not None:
            if self.holder.put():
                return
            if self.holder.way_in:
                self.note("도구 끝이 아직 통 속이다: 움직이지 않고 여기서 건넨다")
                self.hand_over()
                self.holder.way_in = []
                return
            self.holder.uncover()  # 건네는 자리 밑에 통이 있을 수 있다: 쥔 도구가 그 상자에 걸려 길이 막힌다
        self.path_to(self.hand_joints())
        self.lean()
        self.hand_over()

    def hand_over(self) -> None:
        """선 자리에서 도구를 사람에게 넘긴다: 사람이 잡았다고 알린 뒤에 손가락을 모으고, 빼냈다고 알린 뒤에 끝난다. 통을 쓰는 판이면
        사람은 받은 도구를 통 위에 도로 걸쳐 둔다: 그 뒤로는 통을 피해 다닌다."""
        if self.on:
            self.loosen("도구를 돌려준다")
        self.slip_off()
        self.forget()
        if self.holder is not None:
            try:
                self.holder.handed()
            except (Blocked, Refused) as error:
                self.note(f"거치대: 통을 장면에 못 넣었다 ({error})")

    def forget(self) -> None:
        """도구가 손을 떠났다: 장면에서도 뺀다."""
        self.on = False
        if self.holding:
            self.ask(Detach(name=TOOL, group="flex"))
            self.ask(SceneSet(group="flex"))
            self.holding = False

    def loosen(self, why: str) -> None:
        """사람이 도구를 잡았다고 알린 뒤에 손가락을 모은다. 도구가 물린 손가락을 모으는 곳은 여기뿐이다."""
        self.note(why)
        self.ask(Lock(reason=CATCH))
        self.ask(WaitUnlock())
        self.caught = True
        try:
            self.ask(Grip(action="move", width_mm=INSERT_MM))
        finally:
            self.caught = False
        self.on = False
        if self.world is not None:
            self.world.tip = None

    def slip_off(self) -> None:
        """모은 손가락에서 사람이 도구를 빼내기를 기다린다. 그 전에 팔이 움직이면 떨어진다."""
        self.note("손가락을 모았다: 도구를 빼기를 기다린다")
        self.ask(Lock(reason=TAKE_OFF))
        self.ask(WaitUnlock())

    def expose(self, us: float) -> None:
        """카메라 노출을 us로 둔다. 이미 그 값이면 묻지 않는다 (실물에서 한 번에 0.5 ~ 0.6초 든다)."""
        if us != self.exposed_us:
            self.sight.exposure(us)
            self.exposed_us = us

    def see(self, tag: str) -> None:
        """손목 장 두 장을 탑 가까이의 노출로 남긴다: 빼기와 놓기를 보며 고칠 때 쓸 데이터다. 못 찍어도 판은 이어 간다."""
        self.saved += 1
        name = f"see/{self.saved:03d}-{tag}"
        try:
            self.expose(self.near_us)
            shots = self.sight.shots(2, f"tool/{name}")
        except Exception as error:
            self.note(f"장을 못 남겼다 ({tag}): {type(error).__name__} {error}")
            return
        self.keep(name, shots)

    # ---- 곁에 보일 그림 ----

    def sketch(self, shots: Shots, text: str = "") -> NDArray[np.uint8]:
        """찍은 장에 믿는 블록, 잰 만큼 옮긴 블록, 잰 도구 끝(맨 손가락이면 셈한 무는 점), 밀면 닿을 자리를 겹친다."""
        blocks, key = self.target or ({}, None)
        image, off, tip = shots.images[-1], self.tower_off, self.fingertip()
        if self.on:
            tip[:3, 3] += self.tool_off
        if (d := self.push_way()) is not None:
            beside = TWIST_MID_MM * float(tip[:3, 2] @ np.cross((0.0, 0.0, 1.0), d))
            if abs(beside) > 0.5:  # 비튼 도구는 일부러 가운데에서 비켜 댄다 (`tool_pose`)
                text = f"{text}  twisted tool aims {beside:+.1f} mm side"
        return overlay.draw(
            image,
            shots.K,
            shots.T_cam,
            blocks,
            self.half,
            key,
            off,
            tip,
            text,
            self.will_touch(),
        )

    def fingertip(self) -> F:
        """팔 셈의 도구 끝, 맨 손가락이면 무는 점."""
        return self.robot_tip() if self.on else self.robot_tcp()

    def push_way(self) -> F | None:
        """도구가 나아가는 쪽: 비틀어 섰어도 도구 축이 아니라 미는 블록의 길이 방향이다. 맨 손가락이면 없다."""
        blocks, key = self.target or ({}, None)
        if not self.on or key is None or key not in blocks:
            return None
        d = blocks[key][:3, 0]
        return d * math.copysign(1.0, float(d @ self.robot_tip()[:3, 2]))

    def will_touch(self) -> F | None:
        """도구가 지금 겨눈 대로 나아가면 닿을 자리 [m, 셀]: 도구 끝도 끝면도 잰 만큼 벗어나 있다고 본다. 맨 손가락이면 없다."""
        d, (blocks, key) = self.push_way(), self.target or ({}, None)
        if d is None or key is None:
            return None
        at = self.robot_tip()[:3, 3] + self.tool_off
        face = blocks[key][:3, 3] - d * self.half[0] + self.tower_off
        return at + d * float((face - at) @ d)

    def looked_at(self, shots: Shots) -> NDArray[np.uint8]:
        """찍은 장에서 건드리는 블록 둘레 (없으면 장 전체)."""
        blocks, key = self.target or ({}, None)
        image, K, T_cam = shots.images[-1], shots.K, shots.T_cam
        near = overlay.spot(K, T_cam, blocks, self.half, key, self.tower_off, self.fingertip())
        return image if near is None else overlay.around(image, *near)

    def keep(self, name: str, shots: Shots, text: str = "") -> None:
        """묻지 않는 때에도 그려 둔다: 곁이 보고 이상하면 끼어든다. 못 그려도 판은 이어 간다."""
        try:
            overlay.save(self.out / f"{name}.jpg", self.sketch(shots, text))
        except Exception as error:
            self.note(f"그림을 못 남겼다 ({name}): {type(error).__name__} {error}")

    def picture(self, file: Path, us: float | None = None) -> None:
        """물을 때의 그림. us [µs]를 주지 않으면 지금 노출로 찍고, 건드리는 블록 둘레가 하얗거나 어두우면 RELIGHTS번까지 바꿔 찍는다. 그 뒤의
        읽기가 쓰는 노출은 되돌린다."""
        if self.moved is not None and us is None:
            overlay.save(file, self.moved)
            return
        before = LOOK_EXPOSURES_US[0] if self.exposed_us is None else self.exposed_us
        tag = f"tool/ask/{file.stem}"
        try:
            now = before if us is None else us
            if us is not None:
                self.expose(us)
            shots = self.sight.shots(1, tag)
            for _ in range(RELIGHTS if us is None else 0):
                to = min(now * relight(self.looked_at(shots)), EXPOSURES_US[-1])
                if to == now:
                    break
                self.expose(now := to)
                shots = self.sight.shots(1, tag)
            overlay.save(file, self.sketch(shots, f"{file.stem}: {now:.0f} us"))
        finally:
            if self.exposed_us is not None:
                self.expose(before)

    def cloud(self, view: str, camera: Pose | None) -> tuple[F, F] | None:
        """선 자리에서 깊이 장을 찍어 점들과 카메라 자리 [mm, 셀]를 낸다 (`QuickGame.cloud`)."""
        try:
            shots = self.sight.shots(2, f"tool/look/{view.rsplit('/', 1)[-1]}")
        except Exception as error:
            self.note(f"{view}: 깊이 장을 못 받았다 ({type(error).__name__} {error})")
            return None
        if camera is not None:
            self.fixes[view] = camera.to_matrix() @ np.linalg.inv(shots.T_cam)
        T = self.fixes.get(view, np.eye(4)) @ shots.T_cam
        self.views.append((view.rsplit("/", 1)[-1], shots.images[-1], shots.K, T))
        return td.cell_points(median_depth(shots.depths), shots.K, T), T[:3, 3] * 1e3

    def show_move(self, g: QuickGame, now: tt.Turned) -> NDArray[np.uint8] | None:
        """사람이 둔 수를 읽은 것(now)을 본 장마다 그려 남긴다 (`tool/turn/`)."""
        self.moves_shown += 1
        try:
            new = [g.top_block(top).pose.to_matrix() for top in now.laid]
            tops = [b.pose.to_matrix() for b in g.state.top]
            seen = [
                overlay.turned(image, K, T, slots_of(g), self.half, now.gone, tops, new)
                for _, image, K, T in self.views
            ]
            if not seen:
                return None
            picture = overlay.beside(seen, [name for name, *_ in self.views])
            overlay.save(self.out / "turn" / f"{self.moves_shown:02d}.jpg", picture)
            return picture
        except Exception as error:  # 그림이 없어도 판은 이어 간다
            self.note(f"사람이 둔 수를 못 그렸다: {type(error).__name__} {error}")
            return None

    def best_look(self, look: Callable[[], Seen]) -> Seen:
        """판의 첫 보기: 노출마다 한 번씩 인식해, 블록이 더 잘 보인 노출을 그 뒤로 쓴다."""
        us, seen = self.brightest(look, LOOK_EXPOSURES_US)
        self.look_us = us
        return seen

    def look_well(self, look: Callable[[], Seen]) -> Seen:
        """고른 노출로 보고, 그 자리의 탑이 하얗게 날아갔으면 노출을 낮춰 가며 다시 본다: 자리마다 빛이 다르다."""
        assert self.look_us is not None
        self.expose(self.look_us)
        seen = look()
        if seen.quality is None or seen.quality.washed <= WASHED:
            return seen
        lower = [us for us in reversed(EXPOSURES_US) if us < self.look_us]
        try:
            us, again = self.brightest(look, lower)
        except LookFailed:
            return seen
        assert again.quality is not None
        if again.quality.washed < seen.quality.washed:
            self.look_us = us
            return again
        return seen

    def brightest(
        self, look: Callable[[], Seen], exposures_us: Sequence[float]
    ) -> tuple[float, Seen]:
        """노출마다 한 번씩 인식해, 날아가지 않은 것 가운데 블록이 가장 잘 보인 노출과 그 보기를 낸다. 날아간 장에서 믿음이 더 높게 나와도 그
        노출로는 보지 않는다 (12-28 실물: 57 %가 날아간 46 ms를 믿음 1.7 대 1.5로 골라, 둘러보는 내내 탑을 못 풀었다)."""
        best: tuple[tuple[bool, float], float, Seen] | None = None
        failed: LookFailed | None = None
        for us in exposures_us:
            self.expose(us)
            try:
                seen = look()
            except LookFailed as error:
                failed = error
                continue
            sure = [b.confidence for b in seen.blocks if b.confidence > SURE]
            washed = "" if seen.quality is None else f", 하얗게 날아간 몫 {seen.quality.washed:.0%}"
            self.note(
                f"노출 {us / 1e3:.0f} ms: 블록 {len(sure)}개, 믿음 합 {sum(sure):.1f}{washed}"
            )
            fine = seen.quality is None or seen.quality.washed <= WASHED
            if best is None or (fine, sum(sure)) > best[0]:
                best = ((fine, sum(sure)), us, seen)
        if best is None:
            raise failed or LookFailed("볼 노출이 없다")
        return best[1], best[2]

    # ---- 무는 동안 보기 (`tower_grip.Eyes`) ----

    def frame(self, tag: str, us: float | None = None, rest: bool = False) -> tg.Frame | None:
        """팔이 선 뒤 한 장. 카메라와 끝점은 탑이 벗어나 보인 만큼 되돌려 믿는 탑의 좌표로 낸다. 못 찍으면 None이다: 보지 않고 이어 간다."""
        try:
            self.settle()
            if rest and self.world is None:
                time.sleep(CREEP_S)
            self.expose(self.near_us if us is None else us)
            shots = self.sight.shots(1, f"tool/grip/{tag}")
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            self.note(f"무는 동안 장을 못 받았다 ({tag}): {type(error).__name__} {error}")
            return None
        tcp = self.robot_tcp()
        tcp[:3, 3] -= self.tower_off
        image = shots.images[-1]
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return tg.Frame(np.asarray(gray, np.uint8), shots.K, self.view(shots.T_cam), tcp)

    def show(self, tag: str, picture: NDArray[np.uint8]) -> None:
        """읽은 것을 그린 장을 남긴다. 못 그려도 판은 이어 간다."""
        try:
            overlay.save(self.out / "grip" / f"{tag}.jpg", picture)
        except Exception as error:
            self.note(f"그림을 못 남겼다 ({tag}): {type(error).__name__} {error}")

    def choose(self, what: str, words: dict[str, str], default: str) -> tuple[str, float]:
        answer = self.desk.ask(what, words, default)
        return answer.word, float(answer.values[0]) if answer.values else 0.0

    # ---- 맨 손가락으로 물기 직전과 놓기 직전에 재기 ----

    def grab_from(self, g: ToolGame, name: str) -> Pose | None:
        """물기 출발 자세 name으로 갈 때 탑을 재러 설 끝점. 한 번 재고도 못 문 블록은 다음에는 재지 않고 셈한 자리로 간다(None): 잘못
        쟀을 수 있다."""
        self.tower_off = np.zeros(3)
        if g.pending is None:
            return None
        self.grabs[g.pending[:2]] += 1
        if self.grabs[g.pending[:2]] % 2 == 0 and not self.shift.any():
            return None
        q_deg = next((p.q_deg for p in self.robot.poses() if p.name == name), None)
        if q_deg is None:
            return None
        at = self.robot.fk(list(q_deg))
        tcp = Pose(xyz_mm=list(at.xyz_mm), quat_xyzw=list(at.quat_xyzw)).to_matrix()
        d = facing(g.geom, tcp[:3, 2])
        return Pose.from_matrix(ta.behind(tcp, slots_of(g), self.half, d, g.pending[0]))

    def stand_for(self, g: ToolGame, name: str, tcp: Pose) -> Pose:
        """물기 출발 자세 name(끝점 tcp)에서 탑을 재러 물러설 끝점 (`grab_from`이 갈 곳). 아직 안 나온 블록은 다 민 다음을 본다: 나온 블록이
        카메라에 가장 가까우면 더 멀리 서야 한다."""
        ((layer, index, sign, _),) = Reach.from_names([name]).grab
        blocks, key = slots_of(g), (layer, index)
        if key in blocks:
            more = max(OUT_MM - g.out_mm(layer, index, sign), 0.0)
            blocks[key] = moved(blocks[key], g.geom.axis(layer) * (sign * more * 1e-3))
        T = tcp.to_matrix()
        return Pose.from_matrix(ta.behind(T, blocks, self.half, facing(g.geom, T[:3, 2]), layer))

    def before_grab(self, g: ToolGame, tcp: F) -> F | None:
        """물 블록 앞(끝점 tcp)에 선 채, 탑이 믿는 자리에서 벗어나 보이는 양 [m] (`tower_aim.measure`). 탑이 믿는 자리에 없거나, 안 읽히거나,
        반만 읽히면 곁에 묻는다 (`where_to_grab`)."""
        assert g.pending is not None
        layer, index, _ = g.pending
        key, first = (layer, index), (layer, index) not in self.away
        tag, d = f"물기-{layer:02d}{index:+d}", facing(g.geom, tcp[:3, 2])
        self.target = (slots_of(g), key)
        lost: ta.Elsewhere | None = None
        off: F | None = None
        try:
            found = ta.measure(self, slots_of(g), d, layer, tag)
            off = None if found is None else found.off
            if found is None or off is None:
                lost, first = ta.Elsewhere("탑 면이 안 읽힌다"), first and not self.unread
                self.unread = True
            elif why := half_read(found.near, ("옆", "위아래", "앞뒤")) or self.unproven("물기"):
                lost, first = ta.Elsewhere(why, off, found.near, sure=True), False
        except ta.Elsewhere as error:
            lost = error
        if lost is not None:
            off = self.where_to_grab(key, tag, lost, first)
        close = {k: T for k, T in slots_of(g).items() if abs(k[0] - layer) <= tn.NEAR_LAYERS}
        self.check_near(close, off, tag)
        self.tower_off = np.zeros(3) if off is None else off
        if self.shift.any():
            self.note(f"{tag}: 거기서 {self.shift.tolist()} mm (옆, 위, 앞) 더 옮긴다")
            self.tower_off = off = self.tower_off + axes_of(d).T @ self.shift * 1e-3
        return off

    def where_to_grab(
        self, key: tuple[int, int], tag: str, lost: ta.Elsewhere, first: bool
    ) -> F | None:
        """물 블록 앞에서 탑을 못 믿겠다 (lost): 어디를 물지 곁에 묻는다. 답이 없으면 처음은(first) `Elsewhere`로 그만두어 다시 둘러보고,
        그래도 같으면 팔이 그 자세에서 그만큼 벗어나 서는 것이니 잰 만큼 옮긴다 (얼마나인지 못 믿을 만큼 크면 셈한 자리로 간다)."""
        words = {
            "go": "셈한 자리(노랑)로 문다",
            "nudge": "초록에서 더 옮긴 데를 문다: 옆(왼쪽이 +) 위 앞 [mm]",
            "tour": "물러나 탑을 다시 둘러본다",
        }
        if lost.off is not None:
            words = {"take": "잰 만큼 옮긴 데(초록)를 문다", **words}
        default = "tour" if first else "take" if lost.sure else "go"
        self.tower_off = np.zeros(3) if lost.off is None else lost.off
        answer = self.desk.ask(f"{tag}: {lost}", words, default)
        if answer.word == "tour":
            self.away.add(key)
            self.grabs[key] -= 1
            raise lost
        if answer.word == "take":
            self.proven.add("물기")
        if answer.word == "nudge":
            self.shift = self.shift + three(answer.values)
        return None if answer.word == "go" else lost.off

    def before_place(
        self, g: ToolGame, d: F, under: tn.Carrier, before: ta.Found | None = None
    ) -> ta.Found | None:
        """놓을 탑 앞에 선 채, 탑이 벗어나 보이는 양을 재어 before와 합친다. 너무 벗어나 보이면 양을 비운다: 다른 곳에서 더 본다."""
        tag, seen = self.placing(g), None if before is None else before.near
        try:
            found = ta.measure(self, slots_of(g), d, middle_seen(g.geom), tag, seen, under)
        except ta.Elsewhere as error:
            assert error.near is not None
            found = ta.Found(error.near, None)
        self.check_near(under.blocks, None if found is None else found.off, tag)
        return found

    def placing(self, g: ToolGame) -> str:
        return f"놓기-{len(g.state.top) + 1}"

    def choose_place(
        self, g: ToolGame, d: F, under: tn.Carrier, found: ta.Found | None
    ) -> F | None:
        """놓을 탑을 다 본 뒤: 탑이 믿는 자리에서 얼마나 벗어나 있다고 보고 놓을지 [m]. 물 때 잰 만큼이라고 보면 None이다. 블록을 든 채로는
        다시 둘러볼 수 없어, 잰 것(found)을 못 믿을 까닭이 있으면 곁에 묻는다 (`where_to_place`). 답이 없으면 안 읽혔거나, 얼마나인지 모를
        만큼 크거나, 받칠 층이 아닌 층 하나로만 잰 것은 쓰지 않는다. 위아래는 닿을 때까지 내려가므로 못 읽어도 된다."""
        at = self.robot_tcp()[:3, 3]
        away = {k: float(np.linalg.norm(T[:3, 3] - at)) for k, T in under.blocks.items()}
        self.target = (
            {**slots_of(g), **under.blocks},
            min(away, key=away.__getitem__, default=None),
        )
        off, why, default = self.doubt(tn.Near() if found is None else found.near, d)
        tag = self.placing(g)
        if why:
            off = self.where_to_place(tag, d, why, off, default)
        self.check_near(under.blocks, off, f"{tag} 정한 자리")
        if off is not None:
            self.tower_off = off
        return off

    def doubt(self, near: tn.Near, d: F) -> tuple[F | None, str, str]:
        """놓을 탑을 읽은 것에서: (벗어난 양 [m], 그대로 못 쓸 까닭, 답이 없으면 할 일)."""
        far = ""
        try:
            off = ta.offset_of(near, d)
        except ta.Elsewhere as error:
            off = error.off
            most = max(abs(near.side_mm or 0.0), abs(near.ahead_mm or 0.0))
            far = str(error)
            if most <= ta.SURE_MM and abs(near.up_mm or 0.0) <= ta.up_limit(near):
                far = ""
        if off is None:
            return None, "놓을 탑이 안 읽힌다", "go"
        if far:
            return off, far, "go"
        if near.grade == 0 and near.layers < tn.MIN_LAYERS:
            return off, "블록을 받칠 층이 안 읽힌다", "go"
        return off, half_read(near, ("옆", "앞뒤")) or self.unproven("놓기"), "take"

    def where_to_place(self, tag: str, d: F, why: str, off: F | None, default: str) -> F | None:
        """놓을 탑이 안 읽히거나, 반만 읽히거나, 못 믿을 만큼 벗어나 보인다 (why, 잰 것은 off): 탑이 어디 있다고 보고 놓을지 곁에 묻는다. 물 때
        잰 만큼 벗어나 있다고 보면(go) None이다."""
        axes, gripped = axes_of(d), self.tower_off
        told = ", ".join(f"{v:+.1f}" for v in axes @ gripped * 1e3)
        words = {
            "go": f"물 때 잰 만큼 벗어나 있다고 보고 놓는다 (옆, 위, 앞 {told} mm)",
            "nudge": "탑이 초록에서 더 벗어나 있다: 옆(왼쪽이 +) 위 앞 [mm]",
        }
        if off is not None:
            words = {"take": "지금 잰 자리(초록)로 보고 놓는다", **words}
            self.tower_off = off  # 그림의 초록
        try:
            answer = self.desk.ask(f"{tag}: {why}", words, default)
        finally:
            green, self.tower_off = self.tower_off, gripped
        if answer.word == "go":
            return None
        if answer.word == "take":
            self.proven.add("놓기")
        more = three(answer.values) if answer.word == "nudge" else np.zeros(3)
        return green + axes.T @ more * 1e-3

    def unproven(self, kind: str) -> str:
        """가까이서 재기를 kind(밀기, 물기, 놓기)에 처음 쓴다: 닿기 전에 그림으로 묻는 까닭. 곁이 맞다고 했으면 빈 글이다."""
        return "" if kind in self.proven else "처음 잰 자리다: 그림과 맞나"

    def check_near(self, blocks: Mapping[tuple[int, int], F], off: F | None, tag: str) -> None:
        """리허설: 가까이서 잰 벗어남이, 그 블록들이 참으로 벗어나 보일 양과 얼마나 다른지 적는다."""
        if self.world is None or off is None:
            return
        true = self.world.apart(blocks, self.robot_tcp())
        if true is not None:
            wrong = np.round((off - true) * 1e3, 1).tolist()
            self.note(f"[참] {tag}: 가까이서 잰 것이 참값과 {wrong} mm 다르다")

    # ---- 표식 ----

    def marks(self, found: fr.Reader | None, j6: float) -> fr.Reader:
        """J6 = j6에서 표식을 읽을 읽개: 같은 도구를 앞서 읽은 것(found)이 있으면 그 놓임의 둘레만, 없으면 처음부터 넓게 찾는다."""
        return fr.Reader(fr.load_priors(j6)) if found is None else found.near(NEAR_PX, j6)

    def tune(self, j6: float, tower: tuple[dict[tuple[int, int], F], F] | None = None) -> bool:
        """고정 노출마다 두 장을 찍어 쓸 노출과 읽개를 고른다. 책상 위(tower 없음)에서는 여섯 줄 가운데 가장 흐린 줄이 가장
        어둡게 갈리는 노출(같으면 짧은 것)을 쓰고, 탑 앞(tower = 블록들과 미는 쪽)에서는 표식이 읽히는 노출 가운데 탑의 깊이가
        가장 많이 읽히는 것을 쓴다. 표식은 처음 한 번만 넓게 찾고 (탑 앞이라도 그때까지 못 찾았으면 넓게), 그 뒤로는 찾은 놓임의
        둘레만 본다. 두 벌이 함께 읽혀야 표식을 찾은 것이다: 한 벌은 도구가 없는 장에서도 우연히 읽힌다. 어느 노출에서도 안 읽히면
        읽개를 비운다: 깊이로만 본다. 책상 위에서는 도구가 비스듬히 물린 양(seat)도 잰다. 표식 여섯이 다 읽혔으면 참이다."""
        found = self.found
        rows: list[dict[str, Any]] = []
        best: tuple[float, float, fr.Reader | None] | None = None
        """(점수, 노출, 읽개)"""
        seats: list[tuple[float, float]] = []
        for us in EXPOSURES_US:
            self.expose(us)
            shots = self.sight.shots(2, f"tool/marks-{len(self.attempts):02d}-{us:.0f}")
            points = 0
            if tower is not None:
                blocks, d = tower
                seen = tf.face_offsets(
                    median_depth(shots.depths),
                    shots.K,
                    self.view(shots.T_cam),
                    blocks,
                    self.half,
                    d,
                )
                points = sum(f.points for f in seen.values())
            else:
                off = tn.tool_offset(
                    median_depth(shots.depths), shots.K, shots.T_cam, self.robot_tip()
                )
                seats += [] if off is None else [off]
            reader: fr.Reader | None = self.marks(found, j6)
            r = reader.read(shots.images[-1])
            worst, why = min(min(s.contrast.values()) for s in r.sets.values()), r.why
            name = f"marks-{len(self.attempts):02d}-{us:.0f}.png"
            picture = fr.draw(shots.images[-1], reader, r, f"{us:.0f} us, depth {points}")
            cv2.imwrite(str(self.out / name), picture)
            if reader.sure:
                found = reader
            else:
                reader = None
            rows.append({"us": us, "ok": reader is not None, "worst": round(worst, 2)})
            rows[-1] |= {"points": points, "why": why}
            score = float(points) if tower is not None else worst
            if tower is None and reader is None:
                continue
            # 표식이 읽히는 노출이 먼저이고, 그 안에서 점수가 3 % 넘게 나을 때만 더 긴 노출로 바꾼다
            if (
                best is None
                or (reader is not None and best[2] is None)
                or ((reader is None) == (best[2] is None) and score > best[0] * 1.03)
            ):
                best = (score, us, reader)
        self.summary.setdefault("exposures", []).append(rows)
        us, self.reader = (best[1], best[2]) if best is not None else (LOOK_EXPOSURES_US[0], None)
        self.expose(us)
        if tower is not None:
            self.near_us = us
        else:
            middle = np.median(np.array(seats), axis=0) if seats else None
            self.seat = None if middle is None else (float(middle[0]), float(middle[1]))
            where = "못 읽음" if middle is None else f"{np.round(middle, 1).tolist()} mm"
            self.note(f"물린 도구가 셈한 자리에서 벗어난 양 (도구 x, y): {where}, {len(seats)}장")
        row = next((r for r in rows if r["us"] == us), {})
        self.note(
            f"노출 {us:.0f} µs: 표식 {'읽힘' if self.reader is not None else '안 읽힘 (깊이로만 본다)'},"
            f" 어두움 {row.get('worst')}, 탑 깊이 점 {row.get('points')},"
            f" 놓임 {self.reader.placing if self.reader is not None else None}"
        )
        return self.reader is not None and not row.get("why")

    # ---- 밀기 ----

    def stands(
        self,
        frame: F,
        layer: int,
        index: int,
        sign: int,
        goal_mm: float,
        room_of: Callable[[float], float],
        why: list[str] | None = None,
        far: float = STAND_FAR_MM,
    ) -> Iterator[Stand]:
        """믿는 끝면 far(STAND_FAR_MM이나 `far_mm`) 앞에 서는 자세를 하나씩 낸다: 표(설계 탑 자리에서 셈한 J6 0° 자세, 짐이 가벼운 차례)의 팔 꼴에
        가장 가까운 풀이 가운데, goal_mm 나오게 끝까지 곧게 밀 수 있는 것. 도구를 블록 방향으로 곧게 둔 것이 먼저이고, 팔이 벽이나
        제 몸에 걸리면 조금씩 비튼다 (TWIST_DEG). room_of(비튼 각)는 도구 몸이 닿기까지의 깊이다. 막힌 까닭은 why에 적는다."""
        name = f"{layer:02d}/{index:+d}/{'+' if sign > 0 else '-'}".replace("+0", "0")
        shapes: list[tuple[list[float], int]] = []
        for row in self.table.get(name, []):
            near = list(row["q_deg"])
            fk = self.robot.fk(near)
            x = Pose(xyz_mm=list(fk.xyz_mm), quat_xyzw=list(fk.quat_xyzw)).to_matrix()[:3, 0]
            shapes.append((near, 1 if x[2] > 0 else -1))
        for twist in TWIST_DEG:
            room = room_of(twist)
            to_mm = min(goal_mm + SPARE_MM, room)
            for near, up in shapes:
                at = tool_pose(self.aimed(frame), -far, up, self.p.block.length, twist)
                for q in self.robot.ik(
                    to_bus_pose(Pose.from_matrix(at)), near_deg=near, every=True
                ):
                    turned = max(abs(a - b) for a, b in zip(q, near, strict=True))
                    if turned > SHAPE_DEG or abs(q[5]) > J6_OK_DEG:
                        continue
                    if not self.stroke(list(q), frame, up, to_mm, twist, far):
                        continue
                    stand = Stand(list(q), up, twist, room)
                    stuck = self.stuck(stand, frame, to_mm)
                    if stuck is None:
                        yield stand
                    elif why is not None:
                        why.append(f"{twist:+.0f}°: {stuck}")
                    break

    def push_line(self, frame: F, at_mm: float, s: Stand, speed: float | None = None) -> Line:
        """선 자세 그대로 도구 끝을 믿는 끝면에서 at_mm 들어간 곳으로 곧게 옮기는 물음."""
        to = tool_pose(self.aimed(frame), at_mm, s.up, self.p.block.length, s.twist)
        return Line(
            to=Pose.from_matrix(to),
            speed_mm_s=speed,
            allowed=[Contact(part="held", other=TOWER)],
            margins=[Margin(other=TOWER, mm=self.p.push.tower_margin * 1e3)],
        )

    def stuck(self, s: Stand, frame: F, to_mm: float, here: bool = False) -> str | None:
        """선 자세(here면 지금 자세)에서 끝면 안 to_mm까지 밀어 가는 길을 움직이지 않고 로봇에 묻는다 (벽, 제 몸, 관절 한계,
        탑): 막히면 그 까닭. 가다가 알면 반쯤 나온 블록을 남긴다."""
        checked = self.ask(
            Chain(
                start=None if here else Joints(q_deg=s.q_deg),
                steps=[self.push_line(frame, at, s) for at in (-STAND_MM, to_mm)],
            )
        )
        assert isinstance(checked, Checked)
        return None if checked.passed else (checked.steps[-1].why or "까닭 없음")

    def stroke(
        self,
        q: list[float],
        frame: F,
        up: int,
        to_mm: float,
        twist: float = 0.0,
        far: float = STAND_FAR_MM,
    ) -> bool:
        """선 자세에서 끝면 안 to_mm까지 곧게 밀어 가는 동안 관절 한계 안의 풀이가 끊기지 않고 이어진다."""
        last, at = q, -far
        while at < to_mm:
            at = min(at + STROKE_STEP_MM, to_mm)
            to = tool_pose(self.aimed(frame), at, up, self.p.block.length, twist)
            pose = Pose.from_matrix(to)
            found = self.robot.ik(to_bus_pose(pose), near_deg=last)
            if not found:
                return False
            if max(abs(a - b) for a, b in zip(found[0], last, strict=True)) > STROKE_TURN_DEG:
                return False
            last = list(found[0])
        return True

    def far_mm(self, frame: F, others: list[F]) -> float:
        """끝면에서 이만큼 앞에 서고, 민 뒤 이만큼 물러난다: 장면의 도구 상자(높이 73 mm)가 위에 놓여 탑 밖으로 나온 블록(others)에서
        CLEAR_MM 떨어지게. 진짜 도구는 앞쪽이 가늘어 닿지 않지만, 로봇은 상자로 길을 찾는다 (12-23 리허설 p2: 30 mm만 물러나 상자가 겹친
        채 서자, 도구를 쥔 채 판이 끝났다)."""
        d = frame[:3, 0]
        side = np.cross((0.0, 0.0, 1.0), d)
        face = self.aimed(frame)[:3, 3] - d * self.half[0]
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
        high = TOOL_BOX_MM[0] / 2 + CLEAR_MM
        # 비튼 도구는 뒤로 갈수록 옆으로 나간다
        wide = TOOL_BOX_MM[1] / 2 + CLEAR_MM + TOOL_LEN_MM * math.sin(math.radians(max(TWIST_DEG)))
        far = STAND_FAR_MM
        for T in others:
            p = (T[:3, 3] + (signs * self.half) @ T[:3, :3].T - face) * 1e3
            up, across = p[:, 2], p @ side
            if up.min() > high or up.max() < -high:
                continue
            if across.min() > wide or across.max() < -wide:
                continue
            far = max(far, CLEAR_MM - float((p @ d).min()))
        return far

    def reach_of(self, layer: int, index: int, sign: int) -> bool:
        name = f"{layer:02d}/{index:+d}/{'+' if sign > 0 else '-'}".replace("+0", "0")
        return bool(self.table.get(name))

    def flex_of(self, shots: Shots, zero: fr.Zero | None, tag: str) -> tuple[float | None, str]:
        """장들의 휨 가운데 값 [mm]과 못 읽은 까닭."""
        if self.reader is None or zero is None:
            return None, "표식 없음"
        readings = [self.reader.read(im) for im in shots.images]
        cv2.imwrite(
            str(self.out / f"{tag}.png"), fr.draw(shots.images[-1], self.reader, readings[-1], tag)
        )
        means = [m for r in readings if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
        why = "; ".join(sorted({r.why for r in readings if r.why}))
        return (float(np.median(means)) if means else None), why

    def push(self, g: _Game, layer: int, index: int, sign: int, *, tap: bool = False) -> Attempt:
        """블록 하나를 민다. 끝나면 끝면에서 `far_mm` 앞으로 물러나 있고, 본 만큼 믿는 탑과 장면을 고쳤다. tap이면 톡만 쳐 본다: 서는
        자리와 맞추기는 밀 때와 같고, 닿은 뒤 두 걸음에서 그친다 (`tap_judge`)."""
        t0 = time.monotonic()
        a = Attempt(layer, index, sign, "no_pose", tap=tap)
        self.attempts.append(a)
        key = (layer, index)
        T = g.believed(key)
        assert T is not None
        frame = push_frame(g.geom, layer, sign, T)
        d = frame[:3, 0]
        ahead = float((T[:3, 3] - g.geom.slot_center(layer, index)) @ d) * 1e3
        goal = self.p.push.depth * 1e3 - ahead
        blocks = {b.slot.key(): b.pose.to_matrix() for b in g.state.slots if b.slot is not None}
        others = [B for k, B in blocks.items() if k != key]
        others += [b.pose.to_matrix() for b in g.state.top]

        def room_of(twist: float) -> float:
            return foot_room_mm(frame, others, self.half, twist)

        a.room_mm = round(room_of(0.0), 1)
        where = f"{layer}층 {index:+d}"
        if min(goal, a.room_mm) < MIN_GOAL_MM - ahead:
            a.verdict, a.why = (
                "no_room",
                f"옆 블록이 나와 있어 {a.room_mm:.0f} mm까지만 들어간다",
            )
            self.note(f"{where}: {a.why}")
            return a
        known = self.learned(d)
        self.nudge = np.zeros(3) if known is None else known
        self.tower_off, self.decided = self.nudge, None
        moved: tf.Advances | None = None
        for _ in range(NEAR_TRIES + 1):
            stand: Stand | None = None
            stuck: list[str] = []
            far = self.far_mm(frame, others)
            for s in self.stands(frame, layer, index, sign, goal, room_of, stuck, far=far):
                if min(goal, s.room_mm) < MIN_GOAL_MM - ahead:
                    continue
                try:
                    self.path_to(s.q_deg)
                    stand = s
                    break
                except Blocked as error:
                    stuck.append(f"{s.twist:+.0f}°: {error}")
                    self.note(f"{where}: 서는 길이 막힘: {error}")
            if stand is None:
                a.verdict = "blocked" if stuck else "no_pose"
                a.why = "; ".join(stuck) or "표에 이 탑 자리에서 끝까지 밀 수 있는 자세가 없다"
                self.note(f"{where}: 서지 못했다 ({a.why})")
                return a
            a.twist_deg = stand.twist
            a.room_mm = round(stand.room_mm, 1)
            a.goal_mm = min(goal, stand.room_mm)
            if stand.twist:
                self.note(
                    f"{where}: 도구를 {stand.twist:+.0f}° 비틀어 선다 (곧게 두면 {stuck[:1]})"
                )
            again: F | None = None
            try:
                moved = self.advance(g, a, frame, stand, blocks)
            except Restand as error:
                a.verdict, a.why, again = "blocked", str(error), error.nudge
                self.note(f"{where}: 잰 만큼 옮기면 끝까지 못 민다 ({error}): 다시 선다")
            except Blocked as error:
                a.verdict, a.why = "blocked", str(error)
                self.note(f"{where}: 끝면 앞으로 가는 길이 막힘: {error}")
            finally:
                self.back_out(frame, stand, self.far_mm(frame, others))
            if again is None:
                break
            self.nudge = again
        if a.steps:
            self.learn(d, self.nudge)
        self.believe(g, key, sign, d, a, moved)
        self.target = None
        a.seconds = round(time.monotonic() - t0, 1)
        row = {k: round(v, 3) if isinstance(v, float) else v for k, v in asdict(a).items()}
        self.note(f"{where}: {json.dumps(row, ensure_ascii=False)}")
        return a

    def _pose_key(self, d: F) -> tuple[int, int]:
        """d 쪽으로 미는 팔 자세: 책상에서는 면마다 다르고, 돌림판에서는 하나다."""
        return (0, 0) if self.one_side else (round(float(d[0])), round(float(d[1])))

    def learn(self, d: F, nudge: F) -> None:
        """d 쪽으로 밀 때 도구를 nudge(탑 좌표 [m])만큼 옮겨 겨누면 맞았다."""
        self.nudges[self._pose_key(d)] = axes_of(d) @ nudge

    def learned(self, d: F) -> F | None:
        """d 쪽으로 미는 팔 자세에서 앞서 배운 옮길 양 (탑 좌표 [m])."""
        known = self.nudges.get(self._pose_key(d))
        return None if known is None else axes_of(d).T @ known

    def line(self, frame: F, at_mm: float, s: Stand, speed: float = 20.0) -> None:
        assert isinstance(self.ask(self.push_line(frame, at_mm, s, speed)), Moved)

    def back_out(self, frame: F, s: Stand, far: float) -> None:
        """끝면 far 앞으로 곧게 물러난다. 거기까지 못 가면 (가까이서 잰 만큼 옆으로 옮겨 선 탓에 팔이 벽에 걸린다) 덜 물러난다: STAND_MM 앞은
        들어온 길이라 늘 된다. 물러나지 않으면 도구가 탑 속에 있어 어느 길도 시작하지 못한다 (12-23 리허설 r5)."""
        steps = [*np.arange(far, STAND_MM, -5.0), STAND_MM]
        for k, at in enumerate(steps, 1):
            try:
                self.line(frame, -float(at), s)
                return
            except Blocked as error:
                if k == len(steps):
                    raise
                self.note(f"{at:.0f} mm 물러나는 길이 막힘: 덜 물러난다 ({error})")

    def advance(
        self,
        game: _Game,
        a: Attempt,
        frame: F,
        s: Stand,
        blocks: dict[tuple[int, int], F],
    ) -> tf.Advances | None:
        """STAND_FAR_MM 앞에서 도구 끝을 끝면에 맞추고(centre), 영점과 앞 장을 잡아 판단이 그칠 때까지 조금씩(`Judge.next_mm`) 민다. 마지막
        걸음의 층마다 간 양을 낸다. 읽히던 위층이 사라졌으면(gone) 아무것도 내지 않는다: 그 뒤에 읽은 것으로 믿는 탑을 고치지 않는다."""
        tag = f"{len(self.attempts):02d}-{a.layer:02d}{a.index:+d}"
        d = frame[:3, 0]
        self.target = (blocks, (a.layer, a.index))
        still = self.settle()
        _, side, height = self.tip_at(frame)
        if abs(side) > OFF_FACE_MM[0] or abs(height) > OFF_FACE_MM[1]:
            a.verdict, a.why = "off_face", f"도구 끝이 끝면에서 옆 {side:.1f}, 위 {height:.1f} mm"
            return None
        found = self.centre(a, frame, s, blocks, tag)
        if found is None:
            return None
        rest, zero = found
        _, side, height = self.tip_at(frame)
        a.off_mm = (round(side, 2), round(height, 2))
        eye = self.view(rest.T_cam)
        faces = tf.face_offsets(median_depth(rest.depths), rest.K, eye, blocks, self.half, d)
        a.faces = len(faces)
        halves = [
            tf.face_offsets(median_depth(part), rest.K, eye, blocks, self.half, d)
            for part in (rest.depths[: len(rest.depths) // 2], rest.depths[len(rest.depths) // 2 :])
        ]
        both = [abs(halves[0][k].mm - halves[1][k].mm) for k in halves[0] if k in halves[1]]
        a.face_noise_mm = round(float(np.median(both)), 3) if both else None
        self.keep(f"{tag}-stand", rest, f"{a.layer}/{a.index:+d} stand")
        self.note(
            f"{a.layer}층 {a.index:+d} 앞에 섰다: 휨 흔들림 {a.zero_std_mm}, 깊이로 읽힌 면 {a.faces}개"
            f" (흔들림 {a.face_noise_mm} mm), 도구 끝 옆 {side:+.1f} 위 {height:+.1f} mm"
            f"{'' if still else ' (팔이 다 서지 않았다)'} {self.out / f'{tag}-stand.jpg'}"
        )
        assert a.goal_mm is not None and a.room_mm is not None
        clear = a.face_noise_mm is not None and a.face_noise_mm <= NOISY_MM
        count = STEP_FRAMES if clear else STEP_FRAMES_NOISY
        make = self.judge
        if a.tap:
            assert self.tap_judge is not None, "톡의 판단이 없다 (--tap은 --learned와 같이 쓴다)"
            make = self.tap_judge
        judge = make(tf.PushLimits(goal_mm=a.goal_mm), a.layer, a.index)
        touched = False
        adv: tf.Advances | None = None
        at = -STAND_MM
        until = -math.inf
        """곁이 더 밀라고 한 데까지: 그 앞에서는 그치라는 판정을 따르지 않는다"""
        false_trips = 0
        above = [sum(k > a.layer for k, _ in faces)]
        """선 자리와 걸음마다 읽힌 위층 면의 수"""
        shots: Shots | None = None
        verdict: str = "go"
        while verdict == "go":
            if self.stopping():
                verdict = "stopping"
                break
            step = judge.next_mm(at)
            if at + tf.STEP_MM <= a.room_mm < at + step:
                step = a.room_mm - at  # 들어갈 수 있는 끝까지는 간다
            if at + step > a.room_mm:
                # 도구 몸이 탑이나 옆 블록에 닿는다: 여기까지 나온 것으로 물 수 있는지 본다
                where = judge.block_at(judge.steps[-1]) if judge.steps else None
                full = self.p.push.depth * 1e3
                enough = where is not None and where >= a.goal_mm - (full - MIN_GOAL_MM)
                verdict = "out" if enough else "no_room"
                a.why = f"도구 몸이 닿는 깊이 {a.room_mm} mm"
                break
            at += step
            a.steps += 1
            try:
                next_step = self.push_line(frame, at, s)
                g = self.ask(
                    GuardedLine(
                        to=next_step.to,
                        speed_mm_s=SLIDE_SPEED_MM_S if step > tf.STEP_MM else STEP_SPEED_MM_S,
                        load_change_percent=GUARD_PERCENT,
                        allowed=next_step.allowed,
                        margins=next_step.margins,
                    )
                )
            except Blocked as error:
                verdict, a.why = "blocked", str(error)
                break
            assert isinstance(g, Guarded)
            if self.world is None:
                time.sleep(SETTLE_S)
            shots = self.sight.shots(count, f"tool/{tag}/{a.steps:02d}")
            flex, why = self.flex_of(shots, zero, f"{tag}-{a.steps:02d}")
            now = tf.face_offsets(
                median_depth(shots.depths), shots.K, self.view(shots.T_cam), blocks, self.half, d
            )
            adv = tf.advances(faces, now, a.layer, a.index)
            # 도구가 들어간 깊이는 명령이 아니라 잰 관절에서 읽는다
            st = tf.step_of(self.tip_at(frame)[0], flex, a.layer, a.index, adv)
            verdict = judge.add(st)
            above.append(sum(k > a.layer for k, _ in now))
            if tf.gone(above):
                verdict = "gone"
                a.why = (
                    f"읽히던 위층 면 {max(above)}개가 {above[-1]}개만 남았다: 무너졌는지 다시 본다"
                )
            if judge.touch_mm is not None and not touched:
                touched = True
                self.touch(game, a)
            picks = getattr(judge, "picks", None)
            self.record(a, st, verdict, why, g, adv, at, picks[-1] if picks else None)
            if flex is not None:
                a.max_flex_mm = round(max(a.max_flex_mm or 0.0, flex), 3)
            if g.tripped and verdict == "go":
                false_trips += 1
                if false_trips > 3:
                    verdict, a.why = "guard", f"지킴이 (부하 변화 {g.load_change_percent})"
            if verdict in ASKED and not judge.sure:
                if at >= until:
                    until = at + self.further(a, st, verdict)
                if at < until:
                    verdict, a.why, false_trips = "go", "", 0
        gone = verdict == "gone"
        if touched and not gone:
            # 걸음마다의 두 장으로는 위층의 무늬 없는 옆면이 빠지거나 1 mm 넘게 흔들린다: 믿는 탑은 선 자리에서 여러 장으로 다시 읽어 고친다
            shots = self.sight.shots(STEP_FRAMES_NOISY, f"tool/{tag}/{a.steps:02d}-end")
            eye = self.view(shots.T_cam)
            now = tf.face_offsets(median_depth(shots.depths), shots.K, eye, blocks, self.half, d)
            adv = tf.filled(tf.advances(faces, now, a.layer, a.index), adv)
        if shots is not None:
            self.keep(f"{tag}-end", shots, f"{a.layer}/{a.index:+d} end: {verdict}")
        a.verdict = verdict
        if a.tap:
            a.value, a.stop_value = (
                getattr(judge, "value", None),
                getattr(judge, "stop_value", None),
            )
        a.touch_mm = None if judge.touch_mm is None else round(judge.touch_mm, 2)
        if judge.steps and not a.tap:
            self.pushes[a.layer, a.index] = list(judge.steps)
        if judge.steps and not gone:
            last = judge.steps[-1]
            where = judge.block_at(last)
            if where is not None and a.near[-1]["ahead_mm"] is None and judge.touch_mm is not None:
                where -= judge.touch_mm  # 앞뒤를 못 쟀으면 닿은 자리가 블록이 있던 곳이다
            a.block_mm = round(max(where, 0.0), 2) if where is not None else 0.0
            a.above_mm, a.beside_mm, a.base_mm = last.above_mm, last.beside_mm, last.base_mm
            a.depth_mm = last.block_mm
        return None if gone else adv

    def further(self, a: Attempt, st: tf.PushStep, verdict: str) -> float:
        """밀기를 그친다는 판정을 곁에 보인다: 더 밀 길이 [mm]를 낸다 (그치면 0)."""

        def mm(v: float | None) -> str:
            return "못 읽음" if v is None else f"{v:.1f}"

        what = (
            f"{a.layer}층 {a.index:+d} 밀기 {a.steps}걸음: {ASKED[verdict]} (도구 끝 {st.at_mm:.1f}, 휨"
            f" {mm(st.flex_mm)}, 블록 {mm(st.block_mm)}, 위층 {mm(st.above_mm)}, 바로 아래층"
            f" {mm(st.below_mm)}, 아래층들 {mm(st.base_mm)} mm)"
        )
        words = {"more": f"더 민다 [mm] (적지 않으면 {MORE_MM:.0f})", "stop": "여기서 그친다"}
        answer = self.desk.ask(what, words, "stop")
        if answer.word != "more":
            return 0.0
        return answer.values[0] if answer.values else MORE_MM

    def centre(
        self, a: Attempt, frame: F, s: Stand, blocks: dict[tuple[int, int], F], tag: str
    ) -> tuple[Shots, fr.Zero | None] | None:
        """STAND_FAR_MM 앞에 선 채 찍은 장으로 도구 끝과 탑의 어긋남(옆, 위, 앞뒤)을 재고, 그만큼 옮긴 자리의 STAND_MM 앞으로 가서
        다시 잰다: 탑이 믿는 자리보다 가까우면 곧장 STAND_MM 앞으로 가다가 건드린다. 마지막 자리의 앞 장들과 휨 영점을 낸다.
        어긋남이 믿을 수 없게 크거나, 옮겨도 남거나, 옆이나 위아래를 끝내 못 읽으면 곁에 묻고 (`where_to`), 옮긴 자리에서 끝까지 밀 수 없으면
        Restand다. 못 읽은 것은 앞에서 배운 만큼을 그대로 둔다."""
        d = frame[:3, 0]
        axes = axes_of(d)
        where = f"{a.layer}층 {a.index:+d}"
        assert a.goal_mm is not None and a.room_mm is not None
        if self.decided is not None:
            return self.stand_here(a, frame, s, blocks, tag)
        for k in count():
            rest, zero = self.zero(a, tag + (f"-{k}" if k else ""), s.q_deg[5], (blocks, d))
            near = tn.look(
                median_depth(rest.depths),
                rest.images[-1],
                rest.K,
                rest.T_cam,
                blocks,
                self.half,
                d,
                a.layer,
                self.robot_tip(),
                self.seat,
            )
            now = axes @ self.nudge * 1e3
            want = near.nudge(now)
            self.tower_off = axes.T @ near.tower(now) * 1e-3
            self.tool_off = (
                axes.T @ three((near.tool_side_mm or 0.0, near.tool_up_mm or 0.0)) * 1e-3
            )
            a.nudge_mm = tuple(round(float(v), 2) for v in now)
            row = {i: round(v, 2) if isinstance(v, float) else v for i, v in asdict(near).items()}
            a.near.append({"at": a.nudge_mm, **row})
            self.note(f"{where} 가까이서 잰 어긋남 {json.dumps(a.near[-1], ensure_ascii=False)}")
            left = np.abs(want - now)
            fine, last = bool((left <= NEAR_OK_MM).all()), k == NEAR_TRIES
            known = self.learned(d)
            side_ok, up_ok, ahead_ok = NEAR_LIMIT_MM
            far = np.abs(want) > (side_ok, up_ok if near.sure_up else NEAR_UP_MM, ahead_ok)
            if known is not None:
                far &= np.abs(want - axes @ known * 1e3) > NEAR_SAME_MM
            if far.any():
                why = f"어긋남이 너무 크다 (옆, 위, 앞): {np.round(want, 1).tolist()} mm"
                return self.where_to(a, frame, s, blocks, tag, want, why)
            if k and (fine or (last and (left <= NEAR_LEFT_MM).all())):
                seen = {"옆": near.side_mm, "위아래": near.up_mm, "앞뒤": near.ahead_mm}
                missing = [name for name, v in seen.items() if v is None]
                if {"옆", "위아래"} & set(missing):
                    why = f"탑 면이 안 읽힌다 ({', '.join(missing)})"
                    return self.where_to(a, frame, s, blocks, tag, want, why, "go")
                if why := self.unproven("밀기"):
                    stood = self.where_to(a, frame, s, blocks, tag, want, why, "go")
                    if self.decided is None:
                        self.proven.add("밀기")
                    return stood
                return rest, zero
            if not fine and not last:
                self.move_over(a, frame, s, want)
            self.line(frame, -STAND_MM, s)
            self.settle()
            if last:
                why = f"옮겨도 남았다 (옆, 위, 앞): {np.round(left, 1).tolist()} mm"
                return self.where_to(a, frame, s, blocks, tag, want, why)

    def move_over(self, a: Attempt, frame: F, s: Stand, to_mm: F) -> None:
        """도구를 믿는 자리에서 to_mm(옆, 위, 앞) 옮겨 겨눈다 (아직 움직이지 않는다). 거기서 끝까지 밀 수 없으면 Restand다."""
        assert a.goal_mm is not None and a.room_mm is not None
        before, self.nudge = self.nudge, axes_of(frame[:3, 0]).T @ to_mm * 1e-3
        stuck = self.stuck(s, frame, min(a.goal_mm + SPARE_MM, a.room_mm), here=True)
        if stuck is not None:
            new, self.nudge = self.nudge, before
            raise Restand(new, stuck)

    def stand_here(
        self, a: Attempt, frame: F, s: Stand, blocks: dict[tuple[int, int], F], tag: str
    ) -> tuple[Shots, fr.Zero | None]:
        """더 재지 않고 지금 겨눈 끝면의 STAND_MM 앞에서 앞 장들과 휨 영점을 잡는다."""
        a.nudge_mm = tuple(round(float(v), 2) for v in axes_of(frame[:3, 0]) @ self.nudge * 1e3)
        self.line(frame, -STAND_MM, s)
        self.settle()
        return self.zero(a, f"{tag}-said", s.q_deg[5], (blocks, frame[:3, 0]))

    def where_to(
        self,
        a: Attempt,
        frame: F,
        s: Stand,
        blocks: dict[tuple[int, int], F],
        tag: str,
        want: F,
        why: str,
        default: str = "skip",
    ) -> tuple[Shots, fr.Zero | None] | None:
        """잰 어긋남(옮길 양 want)을 믿지 못하거나 못 읽었다: 어디로 밀지 곁에 묻는다. 옮기면 거기서 새 그림으로 다시 묻는다. 접으면
        None이다 (verdict off_face)."""
        axes = axes_of(frame[:3, 0])
        tool = axes @ self.tool_off * 1e3
        words = {
            "go": "지금 겨눈 자리로 민다",
            "take": f"잰 만큼 옮긴다 (옆, 위, 앞 {np.round(want, 1).tolist()} mm)",
            "nudge": "지금 자리에서 더 옮긴다: 옆(왼쪽이 +) 위 앞 [mm]",
            "skip": "이 블록은 접는다",
        }
        if np.allclose(want, axes @ self.nudge * 1e3):
            del words["take"]  # 읽은 것이 없다
        where = f"{a.layer}층 {a.index:+d}"
        what = f"{where}: {why}"
        self.note(what)
        while (answer := self.desk.ask(what, words, default)).word != "go":
            if answer.word == "skip":
                a.verdict, a.why = "off_face", why
                return None
            now = axes @ self.nudge * 1e3
            self.decided = want if answer.word == "take" else now + three(answer.values)
            self.tower_off = axes.T @ (self.decided + tool) * 1e-3
            self.move_over(a, frame, s, self.decided)
            self.line(frame, -STAND_MM, s)
            self.settle()
            what, default = f"{where}: {np.round(self.decided, 1).tolist()} mm로 옮겨 섰다", "go"
        return self.stand_here(a, frame, s, blocks, tag)

    def touch(self, game: _Game, a: Attempt) -> None:
        """규칙 엔진에 건드린 블록을 알린다 (끝면에 닿은 때, 0003의 2)."""
        key = (a.layer, a.index)
        if key not in game.turn.touched:
            game.engine.touch(game.turn, key, game.state)
            game.move.touched.append(key)

    def zero(
        self, a: Attempt, tag: str, j6: float, tower: tuple[dict[tuple[int, int], F], F]
    ) -> tuple[Shots, fr.Zero | None]:
        """선 자리의 앞 장들과 휨 영점. 쥔 뒤 처음 선 자리에서는 노출부터 고르고, 표식이 안 읽히면 한 번 다시 고른다."""
        for again in (False, True):
            if again or not self.tuned:
                self.tune(j6, tower)
                self.tuned = True
            else:
                self.reader = self.marks(self.found, j6)
            rest = self.sight.shots(ZERO_FRAMES, f"tool/{tag}/zero{'-again' if again else ''}")
            if self.reader is None:
                return rest, None
            readings: list[fr.FrameReading] = []
            for image in rest.images:
                readings.append(self.reader.read(image))
                if len(readings) == LOST_FRAMES and self.reader.placing is None:
                    break
            good = [r for r in readings if r.ok]
            cv2.imwrite(
                str(self.out / f"{tag}-zero.png"),
                fr.draw(rest.images[-1], self.reader, readings[-1], f"{tag} zero"),
            )
            if len(good) * 2 >= len(readings) and self.reader.sure:
                self.found = self.reader
                zero = fr.zero_of(self.reader, good)
                means = [m for r in good if (m := fr.mean_mm(fr.deflection(r, zero))) is not None]
                a.zero_std_mm = round(float(np.std(means)), 4) if means else None
                return rest, zero
            if again:
                break
        self.reader = None
        return rest, None

    def record(
        self,
        a: Attempt,
        st: tf.PushStep,
        verdict: str,
        why: str,
        g: Guarded,
        adv: tf.Advances,
        sent_mm: float,
        pick: int | None = None,
    ) -> None:
        row = {
            "layer": a.layer,
            "index": a.index,
            "sign": a.sign,
            "k": a.steps,
            "sent_mm": sent_mm,
            **st.numbers(),
            "verdict": verdict,
            **({} if pick is None else {"pick": pick}),
            "why": why,
            "tripped": g.tripped,
            "load": g.load_change_percent,
            "faces": {f"{k}/{i:+d}": round(v, 2) for (k, i), v in sorted(adv.mm.items())},
            "t": round(time.monotonic() - self.t0, 2),
        }
        self.steps_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.steps_file.flush()

    def believe(
        self,
        g: _Game,
        key: tuple[int, int],
        sign: int,
        d: F,
        a: Attempt,
        adv: tf.Advances | None,
    ) -> None:
        """본 만큼 믿는 탑과 장면을 고친다: 민 블록은 끝면이 간 만큼, 미는 층과 위층, 바로 아래층은 깊이로 끌려갔다고 볼 수 있는
        만큼 (`tf.rode_mm`). 위에 놓은 블록은 맨 위층에 얹혀 같이 간다."""
        slots: list[Block] = []
        for b in g.state.slots:
            assert b.slot is not None
            k = b.slot.key()
            mm = a.block_mm if k == key else tf.rode_mm(adv, key[0], *k)
            if mm:
                T = b.pose.to_matrix()
                T[:3, 3] += d * mm * 1e-3
                along = float(g.geom.axis(k[0]) @ d)
                out = b.protrusion_mm if b.protrusion_mm is not None else 0.0
                b = b.model_copy(
                    update={"pose": Pose.from_matrix(T), "protrusion_mm": out + along * mm}
                )
            slots.append(b)
        ride = tf.rode_mm(adv, key[0], g.geom.layers)
        top = list(g.state.top)
        if ride:
            for i, b in enumerate(top):
                T = b.pose.to_matrix()
                T[:3, 3] += d * ride * 1e-3
                top[i] = b.model_copy(update={"pose": Pose.from_matrix(T)})
        g.state = g.state.model_copy(update={"slots": slots, "top": top})
        self.ask(game_scene(g.state, g.p))

    def close(self) -> None:
        self.summary["notes"] = self.notes
        self.summary["attempts"] = [asdict(a) for a in self.attempts]
        self.summary["asked"] = self.desk.asked
        (self.out / "summary.json").write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        self.steps_file.close()
        self.pulls_file.close()


@dataclass
class Result:
    tries: int = 0
    """밀어 본 블록 수 (목표 시험 1의 시도)"""
    taps: int = 0
    """톡 쳐 본 블록 수: 시도로 세지 않는다 (`Play.tap_some`)"""
    pushed: list[str] = field(default_factory=list)
    extracted: list[str] = field(default_factory=list)
    placed: list[str] = field(default_factory=list)
    given: list[str] = field(default_factory=list)
    """사람이 밀어 둔 블록 (로봇이 밀지 않았다)"""
    fell: list[str] = field(default_factory=list)
    """위에 놓았지만 다음 보기에서 그 자리에 없던 블록: placed에서 뺀다"""
    trouble: list[str] = field(default_factory=list)
    """막혀서 접은 일과 까닭"""
    theirs: list[str] = field(default_factory=list)
    """사람이 제 차례에 뺀 블록"""


class Play:
    """판 하나: 둘러보기 → 나와 있는 블록을 맨 손가락으로 빼고 놓기 → 도구로 밀기 → 다시 보기 → 빼고 놓기.

    차례는 가장 어려운 일부터다 (2026-12-22): 실물 판 열하나가 앞 단계에서 끝나 "탑에서 빼서 위에 놓기"는 한 번도 해 보지 못했다. 사람이
    반쯤 밀어 둔 블록이 있으면 도구 없이 그것부터 빼서 놓는다. 한 블록에서 막힌 것은 그 블록만 접고 이어 간다 (`one`)."""

    def __init__(
        self,
        g: QuickGame,
        tool: ToolArm,
        run: Callable[[Steps[Any]], Any],
        poses: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        self.g = g
        self.tool = tool
        self.run = run
        """게임의 단계 생성기를 끝까지 돌린다 (물음마다 moves.jsonl에 남는다)"""
        self.poses = poses or {}
        """로봇 모듈에 넣을 응용 자세 (자세 표)"""
        self.result = Result()
        self.stuck: set[tuple[int, int]] = set()
        """밀어 보았지만 다 나오지 않았거나, 밀어 냈지만 못 뺀 블록: 도구로 다시 밀지 않는다"""
        self.carried: set[tuple[int, int]] = set()
        """밀 때 위층이나 탑을 끌고 간 블록: 다시 건드리지 않는다"""
        self.left: list[tuple[int, int, int]] = []
        """다 밀어 냈지만 못 뺀 블록: 다시 둘러본 자리로 도구 없이 한 번 더 빼 본다"""
        self.fails: Counter[tuple[int, int]] = Counter()
        """블록마다 빼다 못 뺀 횟수"""
        self.seen_drift: F = np.zeros(3)
        """마지막으로 둘러봤을 때 맨 위층이 끌려가 있던 양 [m]"""
        self.dropped = 0
        """도구를 받지 못하고 접은 횟수"""
        self.known: dict[tuple[int, int], tuple[int, int, int]] = {}
        """나와 있는 것을 본 적이 있는 블록: 다음 장에서 안 보여도 뺄 때까지 잊지 않는다"""
        self.laid: dict[str, Pose] = {}
        """위에 놓은 블록과 놓은 자리"""
        self.mine: set[tuple[int, int]] = set()
        """도구를 대 본 블록: 나와 있으면 로봇이 민 것이다"""
        self.pushing: tuple[int, int] | None = None
        """도구가 지금 미는 블록"""
        self.looked = False
        """탑을 한 번은 봤다 (앞 판이 본 것을 이어받았어도)"""
        self.unseen = 0
        """둘러봐도 탑이 안 보인 횟수"""
        self.clean = False
        """마지막으로 본 뒤 탑을 건드리지 않았다: 다시 둘러보지 않는다"""
        self.woke = False
        """이 프로그램이 팔을 일으켰다: 손에 든 것을 안다"""
        self.leaving = False
        """판을 마치고 치우는 중이다: 끄기 신호가 와 있어도 마저 한다"""
        self.last: Callable[[], bool] = lambda: False
        """하던 블록까지만 하고 끝낸다"""
        self.person = Person(self)
        """사람과 번갈아 두기"""
        self.unsafe: list[tuple[int, int]] = []
        """빼면 탑이 넘어갈 수 있어 건드리지 않는 블록"""
        self.first: FirstLook | None = None
        """탑이 돌림판에 있으면: 처음 보기 앞에서 판의 축을 잰다"""
        self.per_tool = PER_TOOL
        """도구를 한 번 건네받을 때 밀어 낼 블록의 수 (--per-tool)"""
        self.taps = 0
        """밀 때마다 그 앞에 두는, 톡 쳐 보고 아직 밀지 않은 후보의 수 (--tap, 0이면 치지 않는다)"""
        self.tapped: dict[tuple[int, int], float | None] = {}
        """톡 쳐 본 블록과, 배운 값 망이 그 자리에서 "더 밀어 갈 때"에 매긴 값 (값을 못 얻었으면 None): 다시 치지 않는다"""
        self.leave: dict[tuple[int, int], float] = {}
        """같은 자리에서 "그만둘 때"에 매긴 값: 밀 값이 이보다 높지 않은 블록은 값 망 스스로도 밀지 않을 블록이다"""
        self.doubted = False
        """밀다가 읽히던 위층이 사라졌다: 탑이 서 있는지 볼 때까지 밀지도 빼지도 않는다"""
        self.by_hand: Callable[[], None] | None = None
        """곁이 한 동작씩 직접 모는 판이다 (--hands, `by_hand.Hands.loop`): 스스로 두지 않고 곁이 보내는 칸만 돌린다"""
        self.drills = 0
        """판 앞에서 통 위의 도구를 집고 도로 두기만 해 보는 횟수 (--stand-drill)"""
        self.drilled = 0

    def cut_off(self) -> None:
        """도구가 밀던 채로 끊겼으면 (팔이 섰거나 앞 판이 죽었다) 로봇이 민 것으로 센다. 얼마나 나왔는지는 모르므로 두 곳에서 찾는다."""
        if self.pushing is not None:
            self.mine.add(self.pushing)
            self.result.tries += 1
            self.pushing, self.clean, self.g.hunting = None, False, True

    def again(self) -> None:
        """다 둔 판에 이어 새 판을 둔다: 탑은 그대로 알고, 세는 것만 새로 한다."""
        self.result = Result()
        self.fails.clear()
        self.stuck.clear()
        self.person.facing, self.person.step = False, ""

    def candidates(self) -> list[tuple[int, int, int]]:
        """규칙이 허락하고, 도구로 밀 자세와 물어 빼서 놓는 길이 있는 블록: 가운데 블록부터, 밀 때 탑이 넘어갈 걱정이 없는 것부터, 빼면 낮은
        층(짓고 있는 층)에 놓이는 것부터, 위에 PRESSED층은 얹힌 것부터 (그 안에서는 위층부터)."""
        g = self.g
        reachable = {k for k in g.reach.removable() if g.ways(*k)} - self.carried
        legal = self.safe(g.engine.candidates(g.turn, g.state, reachable))
        out = []
        worry = {k: max(0.0, STEADY - g.steadiness(k)) for k in legal}
        top = max((b.slot.key()[0] for b in g.state.slots if b.slot), default=0)
        light = {k: max(0, PRESSED - (top - k[0])) for k in legal}
        order = sorted(legal, key=lambda k: (k[1] != 0, worry[k], self.lands(*k), light[k], -k[0]))
        for layer, index in order:
            signs = {s for s, _ in g.ways(layer, index)}
            sign = next(
                (s for s in (1, -1) if s in signs and self.tool.reach_of(layer, index, s)), 0
            )
            if sign:
                out.append((layer, index, sign))
        return out

    def safe(self, keys: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """빼도 탑이 서 있고, 밀 때 넘어가지 않을 블록만. 한 층에 옆 블록 하나만 남으면 위층이 넘어간다."""
        g = self.g
        unsafe = [k for k in keys if g.stands_without(k) < STANDS_MM or g.steadiness(k) < SHAKY]
        if unsafe != self.unsafe:
            self.unsafe = unsafe
            self.tool.note(f"빼면 탑이 넘어갈 수 있어 건드리지 않는 블록 {unsafe}")
        return [k for k in keys if k not in unsafe]

    def lands(self, layer: int, index: int) -> int:
        """그 블록을 빼면 놓을 수 있는 가장 낮은 층 (놓을 곳이 없으면 아주 큰 수)."""
        g = self.g
        T = g.believed((layer, index))
        if T is None:
            return 99
        found = [
            next((spot.layer for spot, _ in g.place_options(held, eta)), 99)
            for sign, eta in g.ways(layer, index)
            for held in (g.expected_held(layer, index, sign, eta, T),)
        ]
        return min(found, default=99)

    def look(self) -> None:
        g = self.g
        if self.first is not None and not self.looked and not self.first.done:
            self.first.find()

        def steps() -> Steps[None]:
            seen = yield from g.look_around()
            if g.depth_at and not g.clouds:  # 인식은 위가 무너져도 남은 아래층으로 탑 자리를 낸다
                g.lost = True
            yield from g.accept(seen)

        self.run(steps())
        self.clean = True
        self.seen_drift = g.top_drift()
        self.count_fallen(getattr(g, "fell", []))
        stacked = getattr(g, "stacked", None)
        self.tool.note(
            f"탑: 자리 {np.round(np.array(g.p.tower.center) * 1e3, 1).tolist()} mm,"
            f" {math.degrees(g.p.tower.yaw):.2f}°, 자리 블록 {len(g.state.slots)}개, 위 {len(g.state.top)}개"
            f"{'' if stacked is None else f' (깊이로 센 것 {stacked:.1f}개)'},"
            f" 떨어진 {len(g.state.off_tower)}개"
        )

    def count_fallen(self, fell: list[Pose]) -> None:
        """보기에서 제자리에 없던 블록을 놓은 수에서 뺀다."""

        def apart(name: str, pose: Pose) -> float:
            return math.dist(self.laid[name].xyz_mm, pose.xyz_mm)

        for pose in fell:
            name = min(self.laid, key=lambda n: apart(n, pose), default=None)
            if name is None or apart(name, pose) > LAID_MM:
                continue
            del self.laid[name]
            if name in self.result.placed:
                self.result.placed.remove(name)
            self.result.fell.append(name)
            self.tool.note(f"{name}: 위에 놓았지만 떨어졌다")

    def look_after_push(self, keys: list[tuple[int, int]]) -> None:
        """도구를 돌려준 뒤: 탑이 그 사이 옮겨졌는지만 본다. 밀며 위층을 끌고 간 만큼은 이미 재어 넣었으니 그만큼 더 달라 보여도 된다.
        옮겨지지 않았으면 밀며 잰 자리를 그대로 쓰고, 옮겨졌으면 (사람 손이 건드렸다) 다 둘러본 뒤 민 블록들(keys)은 잰 자리를 탑과 같이
        옮긴다: 사진 한 장의 틀린 읽기로 바꾸지 않는다."""
        g = self.g
        shift = self.run(g.recheck())
        ours = float(np.linalg.norm(g.top_drift() - self.seen_drift)) * 1e3
        if shift is not None and shift[0] <= BUMPED_MM + ours and shift[1] <= BUMPED_DEG:
            self.clean, self.seen_drift = True, g.top_drift()
            dragged = f", 밀며 위층이 {ours:.1f} mm 끌려감" if ours > tf.MOVED_MM else ""
            self.tool.note(
                f"탑은 그대로다 (다시 본 차 {shift[0]:.1f} mm, {shift[1]:.1f}°{dragged}): 밀며 잰 자리로 뺀다"
            )
        else:
            self.tool.note(f"탑이 옮겨졌거나 안 보인다 ({shift}): 다 둘러본다")
            before = g.p.tower
            at = {k: T for k in keys if (T := g.believed(k)) is not None}
            self.look()
            turn = carried(before, g.p.tower)
            slots = [
                b.model_copy(update={"pose": Pose.from_matrix(turn @ at[b.slot.key()])})
                if b.slot is not None and b.slot.key() in at
                else b
                for b in g.state.slots
            ]
            g.state = g.state.model_copy(update={"slots": slots})
            self.tool.ask(game_scene(g.state, g.p))

    def rise(self) -> None:
        """팔이 어떤 채로 남아 있든 대기 자세까지 간다: 처음 일어날 때, 끊긴 판을 이을 때, 판 도중에 팔이 선 뒤가 다 여기다. 사람이 풀 것(보호
        정지, 잠금)을 기다리고, 탑을 알면 장면에 먼저 넣고, 손에 남은 것은 사람에게 건넨다."""
        g, tool = self.g, self.tool
        bot, robot = tool.bot, tool.robot
        settled(robot, tool.note, lambda: tool.stopping() and not self.leaving)
        bot.answer(TakeControl())
        if not self.woke:
            for name, q_deg in self.poses.items():
                robot.pose_set(name, list(q_deg))
        if self.looked and not g.tower_scene:
            self.run(g.take_up())
        elif self.first is not None and not self.looked and not self.first.done:
            self.first.cover()
        if tool.holder is not None and not (tool.on or tool.holding) and tool.gripped() != TOOL:
            tool.holder.cover()  # 통과 그 위의 도구를 피해 다닌다
        heard = tool.waiting()
        if heard:
            tool.unlock()
        if robot.state.controller.phase == "off":  # 토크가 꺼진 손에는 아무것도 없다
            tool.forget()
            self.sort_hand()
            g.pending = None
            wake_up(bot, robot, tool.note)
            self.woke = True
            return
        held, first = tool.gripped(), not self.woke and not heard
        if tool.on or held == TOOL:
            self.take_back(held == TOOL, first)
        elif held is not None and not self.woke and not self.only_gripped():
            # 앞 판이 빼던 블록이다. 장면에 없으므로 움직이기 전에 사람이 받는다
            if g.pending is not None:
                self.gone(g.pending[:2])
            self.run(self.hand_block(here=True))
        elif first:
            tool.all_clear()
        self.back_off()
        self.woke = True

    def only_gripped(self) -> bool:
        """앞 판이 문 블록이 아직 제자리에 있다: 손끝이 그 블록의 나온 끝 안쪽에 있다. 그러면 사람이 받지 않고 그 자리에 풀어 놓는다."""
        g = self.g
        T = None if g.hand is not None or g.pending is None else g.believed(g.pending[:2])
        if T is None or g.pending is None:
            return False
        layer, _, sign = g.pending
        d = g.geom.axis(layer) * sign
        ends = T[:3, 3] + d * g.p.block.length / 2
        return float((ends - self.tool.robot_tcp()[:3, 3]) @ d) * 1e3 > PULLED_MM

    def gone(self, key: tuple[int, int]) -> None:
        """탑에서 빠져나간 블록을 잊는다."""
        g = self.g
        slots = [b for b in g.state.slots if b.slot is None or b.slot.key() != key]
        g.state = g.state.model_copy(update={"slots": slots})

    def take_back(self, sure: bool, first: bool = False) -> None:
        """손가락에 남은 도구를 사람에게 돌려준다. sure: 컨트롤러도 쥐고 있다고 안다. 아니면 물려 있는지 모르므로 움직이지 않고 그 자리에서
        건넨다 (손가락을 모으다 선 때도 그렇다). 탑을 몰라 장면에 없을 때도 같다. first: 이 프로그램의 첫 움직임이다."""
        tool = self.tool
        tool.on = True
        if sure and self.looked and not tool.holding:
            try:
                tool.attach()
            except (Blocked, Refused) as error:
                tool.note(f"도구를 장면에 못 붙였다: 여기서 돌려준다 ({error})")
        if sure and tool.holding:
            if first:
                tool.all_clear()
            self.return_tool()
        else:
            tool.hand_over()

    def go_on(self, tries: int, blocks: int) -> None:
        """일어나 판을 끝까지 둔다. 도중에 팔이 서면 (보호 정지, 사람이 멈춤을 누름) 끝내지 않고, 사람이 푼 뒤 그 자리에서 이어 간다. 전에는
        프로그램이 끝나 팔이 토크를 켠 채 섰고, 다시 띄우면 탑부터 다시 봤다. 거듭 서거나 코드가 틀어지면 끝내기 전에 곁에 묻는다."""
        for k in count(1):
            try:
                self.rise()
                self.play(tries, blocks)
                return
            except Interrupted:
                raise
            except Exception as error:
                stopped = isinstance(error, Stopped)
                why = f"팔이 섰다: {error}" if stopped else f"{type(error).__name__} {error}"
                self.tool.note(why)
                self.result.trouble.append(why)
                if not stopped:
                    traceback.print_exc()
                if isinstance(error, Stopped) and error.cause == "takeover":
                    raise
                if (not stopped or k > RISES) and not self.goes_on(why):
                    raise
                self.cut_off()
                self.clean = False  # 탑이 밀렸을 수 있다
                time.sleep(STOP_S)

    def drill(self) -> None:
        """판을 시작한 바로 뒤, 통 위의 도구를 집고 도로 두기만 `drills`번 해 본다 (--stand-drill). 걸친 도구를 본 장, 문 자리, 물 때
        끌린 양, 둔 뒤의 자리가 기록에 남고 (`tool/stand.jsonl`, `tool/stand/`), 판에서 쓸 무는 자리가 여기서 맞춰진다 (`Stand.shift`).
        사람을 부르지 않는다: 못 집으면 그친다 (판에서 도구가 필요할 때 다시 해 보고, 그때도 안 되면 사람 손으로 받는다). 뽑은 도구를 못
        두었을 때만 사람에게 돌려준다. 끊겼다 이어 가도 한 번 한 것은 다시 하지 않는다. 판 시작 앞에서는 하지 않는다: 물러나기와 일
        접기(`one`)가 판의 길로 움직인다 (12-28 리허설 둘: 판 시작 누름까지 잠긴 가짜 로봇에 움직이라고 해 깨졌다)."""
        if self.drilled >= self.drills:
            return  # 연습을 시키지 않은 판은 통의 손이 있는지도 보지 않는다
        tool = self.tool
        holder = tool.holder
        if holder is None:
            return
        holder.reads = False
        while self.drilled < self.drills:
            self.drilled += 1
            if tool.stopping():
                raise Interrupted("끄기 신호")
            self.cool()
            tool.note(f"통에서 집고 두기 연습 {self.drilled}/{self.drills}")
            picked = self.one("통에서 집기", holder.pick)
            self.return_tool()
            if picked is not True or tool.on or tool.holding or holder.seen is None:
                tool.note("통에서 집고 두기 연습을 그친다: 스스로 집고 두지 못했다")
                self.drilled = self.drills
        holder.reads = True
        self.back_off()
        tool.note(f"통에서 집고 두기 연습 끝: {holder.told()}")

    def cool(self) -> None:
        """일 사이에 (손이 비었을 때) 팔이 뜨거우면 쉬는 자세에서 토크를 끄고 식힌 뒤 대기 자세로 돌아온다 (0002의 3): 다음 일을 하다 과열 보호
        정지에 닿으면 판이 거기서 끝난다 (12-27 밤)."""
        tool = self.tool

        def steps() -> Steps[None]:
            state = yield from ask(ReadState(), RobotState)
            if state.holding or not any(c is not None for c in state.temp_c):
                return
            if self.g.gate.ok(state):
                return
            tool.note(f"팔이 뜨겁다 ({hottest(state):.0f}°C): 쉬는 자세에서 식힌다")
            yield from heat_gate(self.g.gate, Named(name=WAIT))
            tool.note("식었다: 이어 간다")

        self.one("식히기", lambda: self.run(steps()))

    def nothing_left(self) -> str:
        """더 둘 것이 없는 까닭."""
        room = any(next(iter(self.g.place_options(None, eta)), None) for eta in (1, -1))
        return "더 밀 수 있는 블록이 없다" if room else "탑 위에 놓을 자리가 없다"

    @property
    def lost(self) -> bool:
        """둘러보거나 놓으려고 볼 때 탑이 없었다."""
        return getattr(self.g, "lost", False)

    def over(self) -> bool:
        """탑이 안 보인다: 무너졌는지 곁에 묻는다. 한 번도 못 본 탑이면 먼저 다시 본다. 무너졌으면 참이다."""
        words = {
            "over": "무너졌다: 판을 마친다",
            "again": "다시 둘러본다",
            "go": "서 있다: 믿던 대로 이어 간다",
        }
        self.unseen += 1
        default = "again" if not self.looked and self.unseen < LOOKS else "over"
        word = self.tool.desk.ask("탑이 안 보인다: 무너졌나", words, default).word
        self.g.lost, self.clean = False, word == "go"
        self.looked |= word == "go"
        if word == "over":
            self.tool.note("탑이 무너졌다: 판을 마친다")
        return word == "over"

    def goes_on(self, why: str) -> bool:
        """판이 여기서 끝난다: 그래도 이어 갈지 곁에 묻는다."""
        words = {"again": "이어 간다 (고칠 것은 먼저 고친다)", "end": "마치고 쉬러 간다"}
        return self.tool.desk.ask(why, words, "end").word == "again"

    def start_over(self) -> None:
        """접어 둔 것을 잊고 남은 블록을 처음부터 다시 해 본다. 탑도 다시 본다. 위층을 끌고 간 블록과 곁에서 접은 블록은 그대로 접어 둔다."""
        g, tool = self.g, self.tool
        self.stuck.clear()
        self.fails.clear()
        self.tapped.clear()
        self.leave.clear()
        self.dropped, self.clean = 0, False
        tool.away.clear()
        tool.grabs.clear()
        tool.nudges.clear()
        tool.unread = False
        g.grab_blocked.clear()
        if self.looked:  # 길이 막혀 뺀 응용 자세도 되돌린다
            self.one("자세 되돌리기", lambda: self.run(g.fit_poses(g.p.tower)))

    def play(self, tries: int, blocks: int) -> None:
        """나와 있는 블록을 다 빼서 놓은 뒤, 도구로 민 블록을 blocks개 위에 놓거나 tries번 밀어 볼 때까지. 탑은 처음과, 건드린 뒤에만 본다. 그
        전에 할 것이 없어지면 끝내기 전에 곁에 묻는다."""
        g = self.g

        def start() -> Steps[None]:
            game = yield from ask(StartGame(rules=["normal@1"]), GameStart)
            g.engine = RuleEngine(g.rulesets[game.rules])
            yield from ask(WaitUnlock(), Unlocked)

        self.run(start())
        if self.by_hand is not None:
            self.by_hand()
            return
        self.drill()
        if self.drills and tries <= 0 and blocks <= 0:
            return  # 통에서 집고 두기만 해 보는 판이다
        blind = 0
        while True:
            if self.lost and self.over():
                return
            if self.last():
                self.tool.note("하던 블록까지만 하고 끝낸다")
                return
            self.cool()
            if self.person.due():
                if not self.person.turn():
                    return
                continue
            known = self.looked and self.clean
            if not known and self.one("둘러보기", self.look) is None and not self.looked:
                blind += 1
                if blind % LOOKS == 0 and not self.goes_on("탑을 한 번도 못 봤다"):
                    return
                continue
            if self.lost:
                continue
            self.looked = True
            self.new_turn()
            ready = self.ready()
            if ready:
                name = f"{ready[0][0]}층 {ready[0][1]:+d}"
                # 두 곳에서 찾는 것은 처음과, 알던 것을 다 뺀 뒤(가려 있던 것이 드러난다)뿐이다
                self.g.hunting = len(ready) == 1
                self.one(name, lambda block=ready[0]: self.pull_left(block), ready[0][:2])
                continue
            self.g.hunting = False
            own = [n for n in self.result.placed if n not in self.result.given]
            need = min(1 if self.person.alternating() else self.per_tool, blocks - len(own))
            if self.result.tries >= tries or need <= 0:
                return
            if self.tool_turn(tries, need) or self.result.tries >= tries:
                continue
            if not self.goes_on(self.nothing_left()):
                return
            self.start_over()

    def one[T](
        self, name: str, do: Callable[[], T], key: tuple[int, int] | None = None
    ) -> T | bool | None:
        """일 하나. 막히거나 틀어지면 그 일만 접고 대기 자세로 물러나 이어 간다: 판을 끝내는 것은 위험(보호 정지)과 끄기뿐이다. 접었으면
        None이고, 마쳤으면 그 답이나 참이다. key: 그 일의 블록. 곁에서 접으라고 하면 (`Skip`) 다시 건드리지 않는다."""
        desk = self.tool.desk
        desk.jobs += 1
        try:
            done = do()
            return True if done is None else done
        except (Stopped, Interrupted):
            raise
        except Exception as error:
            why = f"{name}: 접는다 ({type(error).__name__} {error})"
            self.tool.note(why)
            if isinstance(error, Skip) and key is not None:
                self.carried.add(key)
            if not isinstance(error, Blocked | Refused | ta.Elsewhere | Skip | Fallen):
                traceback.print_exc()  # 코드의 실수는 어디서 났는지 남긴다
            self.result.trouble.append(why)
        finally:
            desk.jobs -= 1
        self.back_off()  # 여기서는 접을 것이 없다: 끼어들어도 이어 가기만 한다
        return None

    def sort_hand(self) -> None:
        """손에 든 것을 로봇에 물어 맞춘다. 사람에게 건네는 것은 빼내서 든 블록뿐이다: 물었지만 아직 탑에 있는 블록은 그 자리에 풀어 놓고, 벌써
        놓은 블록은 달라고 하지 않는다."""
        g, tool = self.g, self.tool
        if tool.on or tool.holding:
            return  # 도구다: 따로 돌려준다 (`return_tool`)
        held = tool.bot.held

        def forget(name: str) -> Steps[None]:
            yield from ask(Detach(name=name, group=TOWER), Done)

        if not self.run(g.still_holding()):
            g.hand = g.held = None
            if held is not None:
                self.run(forget(held))
        elif g.hand is None:
            name = held or (slot_name(*g.pending[:2]) if g.pending else TOWER)
            tool.note(f"문 블록을 그 자리에 풀어 놓는다 ({name})")
            try:
                self.run(g.let_go(name, attached=held is not None))
            except Blocked as error:
                tool.note(f"풀어 놓고 물러나는 길이 막힘: {error}")

    def back_off(self) -> None:
        """대기 자세로 물러난다. 길이 없으면 도구 축 뒤로 조금씩 물러나 다시 찾는다. 든 블록이 있으면 사람에게 건넨다."""
        g = self.g
        self.sort_hand()
        for k in range(BACKS + 1):
            try:
                if k:
                    self.run(g.step_back(BACK_MM, held=self.tool.bot.held is not None))
                elif g.hand is not None:
                    self.run(g.lift_off())
                self.run(go_wait())
                break
            except Blocked as error:
                self.tool.note(f"물러나는 길이 막힘 ({k}번째): {error}")
                if k == BACKS:
                    raise
        if g.hand is not None:
            self.run(self.hand_block())
        g.pending = g.held = None

    def ready(self) -> list[tuple[int, int, int]]:
        """나와 있어 도구 없이 뺄 블록: 깊이로 본 것과, 밀어 냈지만 못 뺀 것 (안 보였어도). PULLS번 못 뺀 것과 밀 때 위층을 끌고 간
        것(빼면 위층이 같이 온다)은 뺀다."""
        seen = self.g.ready_blocks()
        keys = {b[:2] for b in seen}
        self.known.update({b[:2]: b for b in seen})
        for layer, index, _ in seen:
            name = f"{layer}층 {index:+d}"
            if (layer, index) not in self.mine and name not in self.result.given:
                self.result.given.append(name)
        before = {b[:2]: b for b in [*self.known.values(), *self.left]}
        more = [b for k, b in before.items() if k not in keys and self.g.believed(k) is not None]
        return [b for b in seen + more if self.fails[b[:2]] < PULLS and b[:2] not in self.carried]

    def untried(self) -> list[tuple[int, int, int]]:
        """도구로 아직 밀어 보지 않은 후보. 톡 쳐 본 것이 있으면 값이 높은 것부터다 (`rank`)."""
        left = [b for b in self.candidates() if b[:2] not in self.stuck]
        return sorted(left, key=self.rank) if self.taps else left

    def rank(self, block: tuple[int, int, int]) -> tuple[int, float]:
        """톡 쳐 본 뒤의 차례: 값이 높은 것부터, 쳐 보지 않은 것은 그 뒤에 있던 차례대로, 값을 못 얻은 것(닿지 않았다, 서지 못했다)은 맨
        뒤."""
        key = block[:2]
        value = self.tapped.get(key)
        return (2 if key in self.tapped else 1, 0.0) if value is None else (0, -value)

    def worth(self, block: tuple[int, int, int]) -> bool:
        """톡 쳐 보니 더 밀어 갈 값이 그만둘 값보다 높았다."""
        value = self.tapped.get(block[:2])
        return value is not None and value > self.leave.get(block[:2], -math.inf)

    def tool_turn(self, tries: int, need: int = 1) -> bool:
        """도구를 건네받아 need개까지 밀어 내고, 돌려준 뒤 첫 블록을 빼서 놓는다. 나머지는 나와 있는 채로 두어 다음 보기 뒤에 뺀다 (`ready`):
        건네받을 때마다 사람이 세 번 눌러야 해서, 블록마다 받지 않는다. 더 해 볼 것이 없으면 거짓이다. 하나도 안 나왔어도 시도가 남았으면
        참이다: 위층이 끌려갔을 수 있어, 남은 블록이 있는지는 다시 보고 정한다."""
        g = self.g
        # 물 자세와 놓을 자세는 도구를 쥐기 전에 확인한다: 쥔 뒤에는 도구가 탑에 걸려 다 못 가는 자세로 나온다. 톡 쳐 볼 블록은 사람을 부르기
        # 전에 다 확인하고(하나에 0.5 ~ 4초), 밀 때마다 채울 것은 사람이 끼우는 동안 확인한다: 도구를 들고 기다리게 하지 않는다
        picks = (b for b in self.untried() if g.secure(*b))
        todo = list(islice(picks, max(1, self.taps)))
        enough = self.taps + SPARE if self.taps else ENOUGH

        def more() -> None:
            try:
                while len(todo) < (enough if self.tool.waiting() else AT_LEAST):
                    block = next(picks, None)
                    if block is None:
                        break
                    todo.append(block)
            except (Stopped, Interrupted):
                raise
            except Exception as error:  # 여기서 접으면 사람이 끼운 도구를 두고 물러난다
                self.tool.note(f"다음 블록들을 다 확인하지 못했다: {type(error).__name__} {error}")
            self.tool.note(f"밀 수 있는 블록 {[(k, i) for k, i, _ in todo]}")

        if not todo:
            self.tool.note(self.nothing_left())
            return False
        if self.one("도구 받기", lambda: self.tool.take(more)) is None:
            self.return_tool()
            self.dropped += 1
            return self.dropped < TAKES
        pushed = self.push_some(todo, tries, need)
        self.return_tool()
        if self.doubted:
            self.still_there()
            return True
        if not pushed:
            self.tool.note(f"나온 블록이 없다 (시도 {self.result.tries}번)")
            return self.result.tries < tries
        first = pushed[0]
        key, name = (first.layer, first.index), f"{first.layer}층 {first.index:+d}"
        keys = [(a.layer, a.index) for a in pushed]
        self.one("다시 보기", lambda: self.look_after_push(keys))
        if g.believed(key) is None:
            return True
        g.pending = (*key, first.sign)
        if self.one(name, lambda: self.take_out(name), key) is not True:
            self.fails[key] += 1
        return True

    def still_there(self) -> None:
        """밀다가 읽히던 위층이 사라진 뒤, 도구를 돌려주고 나서: 앞에 탑이 보이던 자리에서 위층까지 서 있는지 본다 (12-27 실물 판은 무너진
        뒤에도 허공을 밀고 다음 블록으로 갔다). 서 있는 것을 못 봤으면 `play`가 무너졌는지 묻고, 서 있으면 다 둘러본 뒤 이어 간다."""
        self.doubted = self.clean = False
        if self.one("탑이 섰나 보기", lambda: self.run(self.g.standing(unseen=False))) is not True:
            self.g.lost = True

    def tap(self, layer: int, index: int, sign: int) -> Attempt:
        return self.tool.push(self.g, layer, index, sign, tap=True)

    def tap_some(self, todo: list[tuple[int, int, int]]) -> None:
        """사용자가 두는 법 (톡 쳐 보고 고른다): 밀 때마다 그 앞에서, 쳐 보고 아직 밀지 않은 블록이 `taps`개가 될 때까지 todo의 차례대로 닿은
        뒤 두 걸음만 밀어 보고 물러난다 (`ToolArm.push`의 tap). 시뮬레이션에서 성공률을 잰 차례다. 12-27 실물 판은 도구를 받을 때 한 번만
        쳐 보고 그 안에서 차례로 밀어, 값 망이 "그만두는 쪽이 낫다"고 매긴 블록에 시도 둘을 썼다. 그만큼 쳤어도 밀 만한 것(`worth`)이 하나도
        없으면 더 쳐 본다. 값을 못 얻은 블록은 세지 않는다. 톡에 위층이나 탑이 끌려온 블록은 접는다. 톡은 시도로 세지 않고, 한 번 쳐 본
        블록은 다시 치지 않는다. 도구는 쥔 채다. 톡에 위층이 사라졌으면 그친다 (`doubted`)."""
        g = self.g

        def filled() -> bool:
            known = [
                b
                for b in todo
                if self.tapped.get(b[:2]) is not None and b[:2] not in self.stuck | self.carried
            ]
            return len(known) >= self.taps and any(self.worth(b) for b in known)

        for layer, index, sign in todo:
            key, name = (layer, index), f"{layer}층 {index:+d}"
            if self.doubted or filled():
                return
            if key in self.tapped or key in self.stuck | self.carried:
                continue
            if self.tool.stopping():
                raise Interrupted("끄기 신호")
            if g.engine.attempts_left(g.turn) <= 1:
                # 톡도 블록을 건드린다: 시험이라 꼭 빼야 하는 마지막 시도를 두지 않는다
                g.turn = Turn("robot")
            self.clean = False
            self.mine.add(key)
            a = self.one(f"{name} 톡", lambda k=layer, i=index, s=sign: self.tap(k, i, s), key)
            verdict = a.verdict if isinstance(a, Attempt) else "blocked"
            if verdict == "stopping":
                raise Interrupted("끄기 신호")
            value = a.value if isinstance(a, Attempt) and verdict == "tapped" else None
            self.tapped[key] = value
            self.result.taps += 1
            if verdict in CARRIED:
                self.carried.add(key)
            if verdict == "gone":
                self.carried.add(key)
                self.doubted = True
            said = "값을 못 얻었다" if value is None else f"더 밀어 갈 값 {value:+.3f}"
            if isinstance(a, Attempt) and a.stop_value is not None:
                self.leave[key] = a.stop_value
                said += f" (그만둘 값 {a.stop_value:+.3f})"
            self.tool.note(f"{name} 톡: {verdict}, {said}")

    def return_tool(self) -> None:
        """쥔 도구를 돌려준다. 길이 막히면 대기 자세로 물러난 뒤 한 번 더 하고, 그래도 막히면 선 자리에서 돌려준다: 쥔 채로는 아무것도 이어 갈
        수 없다."""
        tool = self.tool
        if not (tool.on or tool.holding):
            return
        try:
            if self.one("도구 돌려주기", tool.give_back) is None and (tool.on or tool.holding):
                tool.give_back()
        except (Blocked, Refused) as error:
            tool.note(f"돌려줄 자리로 가지 못한다: 여기서 돌려준다 ({error})")
            tool.hand_over()

    def pull_left(self, block: tuple[int, int, int]) -> bool:
        """나와 있는 블록을 본 자리로 도구 없이 빼서 놓는다."""
        g = self.g
        layer, index, sign = block
        name = f"{layer}층 {index:+d}"
        self.fails[(layer, index)] += 1
        legal = (layer, index) in g.engine.candidates(g.turn, g.state)
        if not legal or not g.secure(*block, pushed=False):
            self.tool.note(f"{name}: 이만큼 나온 채로는 빼서 놓을 길이 없다")
            self.fails[(layer, index)] = PULLS
            return False
        g.engine.touch(g.turn, (layer, index), g.state)
        g.move.touched.append((layer, index))
        g.pending = block
        self.tool.note(f"{name}: 나와 있는 블록을 도구 없이 뺀다 ({'+' if sign > 0 else '-'}쪽)")
        try:
            return self.take_out(name)
        except ta.Elsewhere:
            self.fails[(layer, index)] -= 1  # 건드리지 않았다
            raise

    def new_turn(self) -> None:
        g = self.g
        g.turn = Turn("robot")
        g.move = RobotMove()
        g.report.robot_turns.append(g.move)
        g.must = g.pending = g.hand = None
        g.held = None
        g.retries = 0

    def push_some(
        self, todo: list[tuple[int, int, int]], tries: int, need: int = 1
    ) -> list[Attempt]:
        """차례대로 밀어, 맨 손가락으로 물 수 있을 만큼 나온 블록을 need개까지 낸다 (다 밀지 못하고 그쳤어도). 도중에 그친 것은 한 번 더
        민다: 미끄러지던 것은 바로, 꿈쩍 안 한 것은 다른 블록을 다 해 본 뒤에. 도구는 쥔 채다. 나온 블록은 그때그때 적어 둔다: 판이 거기서
        꺼져도 로봇이 민 것이고, 다음에 뺄 것이다. 톡을 치는 판이면 밀 때마다 칠 것을 채우고(`tap_some`) 값이 가장 높은 것을 민다. 나온 것이
        있는데 남은 것이 다 밀 만하지 않으면 그치고 나온 것부터 뺀다."""
        g = self.g
        queue, again = deque(todo), set[tuple[int, int]]()
        done: list[Attempt] = []
        sliding = False

        def order(block: tuple[int, int, int]) -> tuple[bool, bool, tuple[int, float]]:
            beside = any(abs(block[0] - a.layer) == 1 for a in done)
            return block[:2] in self.stuck, beside, self.rank(block)

        while queue and self.result.tries < tries and len(done) < need:
            if self.tool.stopping():
                raise Interrupted("끄기 신호")
            if self.taps and not sliding:
                before_taps = self.result.taps
                self.tap_some(list(queue))
                if self.doubted:
                    break
                queue = deque(sorted((b for b in queue if b[:2] not in self.carried), key=order))
                if self.result.taps > before_taps:
                    self.tool.note(f"톡 쳐 본 뒤 미는 차례 {[(k, i) for k, i, _ in queue]}")
                if not queue:
                    break
                if done and not self.worth(queue[0]):
                    self.tool.note("나온 블록이 있고 남은 것은 밀 만하지 않다: 나온 것부터 뺀다")
                    break
            sliding = False
            layer, index, sign = block = queue.popleft()
            key, name = (layer, index), f"{layer}층 {index:+d}"
            if g.engine.attempts_left(g.turn) <= 1:
                g.turn = Turn("robot")  # 시험이라 꼭 빼야 하는 마지막 시도를 두지 않는다
            before = len(self.tool.attempts)
            self.clean, self.pushing = False, key
            self.mine.add(key)
            a = self.one(f"{name} 밀기", lambda b=block: self.tool.push(g, *b), key)
            self.pushing = None
            tried = any(t.steps for t in self.tool.attempts[before:])
            self.result.tries += tried
            verdict = a.verdict if isinstance(a, Attempt) else "blocked"
            out = g.out_mm(layer, index, sign)
            if verdict == "stopping":
                raise Interrupted("끄기 신호")
            if verdict == "gone":
                self.carried.add(key)
                self.doubted = True
                break
            if verdict in CARRIED:
                self.carried.add(key)
            elif isinstance(a, Attempt) and tried and (verdict == "out" or out >= NEED_MM):
                if verdict != "out":
                    self.tool.note(f"{name}: 다 밀지는 못했지만 {out:.0f} mm 나왔다: 뺀다")
                done.append(a)
                self.result.pushed.append(slot_name(layer, index))
                self.stuck.add(key)
                self.left.append(block)
                # 바로 위아래층을 밀면 나와 있는 블록 둘레가 움직여 물기 어렵다: 다른 층부터 민다
                queue = deque(sorted(queue, key=lambda b, k=layer: abs(b[0] - k) == 1))
                continue
            self.stuck.add(key)
            if tried and verdict in CUT_SHORT and key not in again | self.carried:
                again.add(key)
                if out >= tf.SLIDING_MM:
                    self.tool.note(f"{name}: {out:.0f} mm 나온 채 그쳤다: 이어서 민다")
                    queue.appendleft(block)
                    sliding = True
                else:
                    queue.append(block)
        return done

    def take_out(self, name: str) -> bool:
        """다 민 블록을 맨 손가락으로 빼서 위에 놓는다. 못 물었거나 못 놓았으면 접기 전에 곁에 묻는다. 놓을 자리는 실제로 문 자리로 셈하므로,
        놓기를 마칠 때까지 그 값을 둔다."""
        g, tool = self.g, self.tool
        assert g.pending is not None
        self.clean = False
        pending, blocked = g.pending, set(g.grab_blocked)
        self.touched(pending[:2])
        g.left_in -= {pending[:2]}
        tool.shift = np.zeros(3)
        out = self.bite(name, pending, blocked)
        while (
            not out
            and pending[:2] not in g.left_in
            and (shift := self.once_more(name, pending)) is not None
        ):
            tool.shift = shift
            out = self.bite(name, pending, blocked)
        tool.shift, tool.target = np.zeros(3), None
        if pending[:2] in g.left_in:
            tool.note(f"{name}: 위층이 끌려와 그 자리에 두었다: 다시 빼지 않는다")
            self.carried.add(pending[:2])
        if not out:
            g.p = grip_at(g.p, GRIP_FROM_END_MM[0])
            self.run(go_wait())
            return False
        self.result.extracted.append(name)
        tool.note(f"{name}: 뺐다")
        try:
            self.run(g.place())
            while g.hand is not None and self.place_again(name):
                g.report.result = None
                self.run(g.place())
        finally:  # 놓은 뒤 물러나다 막히거나 꺼져도 놓은 것이다
            g.p = grip_at(g.p, GRIP_FROM_END_MM[0])
            if g.move.placed is not None:
                self.result.placed.append(name)
                self.person.robot_laid()
                if g.state.top:
                    self.laid[name] = g.state.top[-1].pose
                tool.note(f"{name}: 탑 위 {g.move.placed}에 놓았다")
        if g.hand is not None:
            tool.note(f"{name}: 못 놓았다 ({g.report.result}, {g.report.blocked[-2:]})")
            self.run(self.hand_block())
            return False
        return True

    def touched(self, key: tuple[int, int]) -> None:
        """뺄 블록을 이번 차례에 마지막으로 건드린 것으로 적는다. 여럿을 밀다 차례를 새로 적으면(`push_some`) 앞에서 건드린 것이 지워지는데,
        그대로 빼면 다 뺀 뒤에 규칙이 어긋나 든 블록을 공중에서 놓는다. 여기서 어긋나면 물기 전이라 접기만 한다."""
        g = self.g
        if g.turn.extracted is None and g.turn.touched[-1:] == [key]:
            return
        if key not in g.engine.candidates(g.turn, g.state):
            g.turn = Turn("robot")
        g.engine.touch(g.turn, key, g.state)

    def once_more(self, name: str, pending: tuple[int, int, int]) -> F | None:
        """두 깊이로 다 못 물었다: 한 번 더 물지 곁에 묻는다. 물 때 잰 자리에서 더 옮길 양 (옆, 위, 앞) [mm]을 낸다. 접으면 None이다."""
        g, tool = self.g, self.tool
        words = {
            "again": "다시 재고 문다",
            "nudge": "잰 자리에서 더 옮겨 문다: 옆(왼쪽이 +) 위 앞 [mm]",
            "leave": "이 블록은 접는다",
        }
        tool.target = (slots_of(g), pending[:2])
        what = f"{name}: 못 물었다 ({g.report.blocked[-2:]})"
        answer = tool.desk.ask(what, words, "leave")
        if answer.word == "leave":
            return None
        tool.grabs[pending[:2]] = 0
        return tool.shift + three(answer.values if answer.word == "nudge" else ())

    def place_again(self, name: str) -> bool:
        """놓을 길이 다 막혔다: 다시 놓아 볼지 곁에 묻는다."""
        words = {"again": "다시 놓는다 (고칠 것은 먼저 고친다)", "hand": "사람에게 건넨다"}
        what = f"{name}: 놓을 길이 다 막혔다 ({self.g.report.blocked[-2:]})"
        return self.tool.desk.ask(what, words, "hand").word == "again"

    def bite(
        self, name: str, pending: tuple[int, int, int], blocked: set[tuple[int, int, int, int]]
    ) -> bool:
        """끝 가까이를 물어 빼고, 안 되면 더 안쪽을 문다. 문 뒤에 길이 막혔으면 제자리에 풀어 놓고 물러난 뒤에 다음을 해 본다. 뺐으면 참이고,
        블록은 손에 있다."""
        g, tool = self.g, self.tool
        for mm in GRIP_FROM_END_MM:
            g.p = pull_at(grip_at(g.p, mm), g.out_mm(*pending))
            g.pending, g.grab_blocked = pending, set(blocked)
            try:
                self.run(g.extract())
            except Stopped:
                raise
            except (Blocked, Refused, LookFailed, RuntimeError) as error:
                tool.note(f"{name} 빼기 막힘: {error}")
                where = {"layer": pending[0], "index": pending[1]}
                tool.pulled({"what": "end", **where, "end": "blocked", "why": str(error)})
                try:
                    held = tool.bot.held is not None
                    self.run(g.let_go(slot_name(*pending[:2]), attached=held))
                except Blocked as stuck:
                    tool.note(f"{name}: 풀어 놓고 물러나는 길이 막힘: {stuck}")
            if g.hand is not None:
                return True
            tool.note(f"{name}: 끝에서 {mm:.0f} mm를 물어 못 뺐다 ({g.report.blocked[-2:]})")
            g.report.result = None
            g.pending = g.held = None
            if pending[:2] in g.left_in:
                break  # 더 안쪽을 물어도 위층은 똑같이 끌려온다
        return False

    def hand_block(self, here: bool = False) -> Steps[None]:
        """든 블록을 대기 자세에서 사람에게 건넨다. here면 선 자리에서 건넨다: 장면에 없는 블록을 든 채로는 움직이지 않는다."""
        g = self.g
        if not here:
            yield from go_wait()
        self.tool.note("든 블록을 건넨다: 손으로 받쳐 쥐기를 기다린다")
        yield from g.lock(HAND_BLOCK)
        yield from ask(WaitUnlock(), Unlocked)
        yield from ask(Grip(action="release", width_mm=g.p.extract.open * 1e3), Gripped)
        if (name := self.tool.bot.held) is not None:
            yield from ask(Detach(name=name, group=TOWER), Done)
        g.hand = g.held = None
        # 뗀 블록은 장면에서 손가락 둘레에 남는다: 그대로 두면 거기서는 어느 길도 시작하지 못한다
        yield from ask(game_scene(g.state, g.p), Done)


def pulling(
    answer: Callable[[Ask], Any], g: Any, tool: Any, own: Callable[[], bool] = lambda: False
) -> Callable[[Ask], Any]:
    """문 블록을 당기다 지킴이에 서면 (전에는 바로 놓았다) 쥔 채로 곁에 묻고, 이어서 당기라고 하면 같은 길을 마저 간다. 답이 없으면 전처럼
    놓는다. own이 참인 동안은 묻지 않는다: 당기는 쪽이 지킴이에 선 것을 스스로 받는다 (빼기 전의 연습, `Practising.on`)."""

    def respond(q: Ask) -> Any:
        r = answer(q)
        words = {"go": "쥔 채 이어서 당긴다", "stop": "그 자리에 놓는다"}
        while (
            isinstance(q, GuardedLine)
            and r.tripped
            and g.pending is not None
            and g.hand is None
            and not own()
            and tool.desk.ask("당기다 지킴이에 섰다", words, "stop").word == "go"
        ):
            r = answer(q)
        return r

    return respond


def watched(
    answer: Callable[[Ask], object], tool: ToolArm, seeing: bool = False
) -> Callable[[Ask], object]:
    """블록을 물고 놓는 물음 앞뒤로 손목 장을 남긴다. 인식 모델이 보는 장(둘러보기)은 그 모델이 배운 노출로 찍는다. seeing: 보며 문다
    (`ToolGame.eyes`)."""

    def respond(q: Ask) -> object:
        if isinstance(q, Look):
            if tool.look_us is None:
                return tool.best_look(lambda: answer(q))  # type: ignore[arg-type, return-value]
            return tool.look_well(lambda: answer(q))  # type: ignore[arg-type, return-value]
        if not isinstance(q, Grip) or q.action not in ("close", "release"):
            return answer(q)
        if q.action == "close" and seeing:  # 무는 동안의 장은 `ToolArm.frame`이 남긴다
            return answer(q)
        name = "물기" if q.action == "close" else "놓기"
        tool.see(f"{name}-앞")
        r = answer(q)
        tool.see(f"{name}-뒤")
        return r

    return respond


class QuickAnswers(RealAnswers):
    """탑 자리를 옮길 때 자세마다 관절 각만 풀어 넣고(길은 보지 않는다), 길은 그 자세를 쓰기 직전에 본다 (`dry_grab`, `dry_place`). 실물
    판은 자세 100여 개를 하나하나 길까지 보느라 팔이 선 채 46 ~ 83초를 썼다."""

    place: TowerPlace | None = None

    def answer(self, q: Ask) -> object:
        if not isinstance(q, PlaceTower):
            return super().answer(q)
        self.place = TowerPlace(
            center=(q.center_mm[0] * 1e-3, q.center_mm[1] * 1e-3),
            yaw=math.radians(q.yaw_deg),
            layers=self.params.tower.layers,
        )
        robot: Any = NoPath(self.robot)
        return place_poses(self.params, self.table, self.place, robot)

    def dry_grab(self, name: str, steps: list[ChainStep]) -> str:
        """물기 출발 자세로 지금 자리에서 갈 수 있고 (첫 해가 막히면 다른 해로 바꿔 넣는다), 거기서 물어 빼는 걸음을 다 지나는지."""
        if self.place is not None:
            asked: Any = PathWhy(self.robot)
            table = self.table.model_copy(update={"poses_deg": {name: self.table.poses_deg[name]}})
            if place_poses(self.params, table, self.place, asked).dropped:
                return " / ".join(asked.why) or "그 모양으로 설 관절 각이 없다"
        return self.dry(Named(name=name), self.params.extract.open * 1e3, steps)

    def dry_place(self, name: str, hover: Pose | None, steps: list[ChainStep]) -> str:
        """든 채로 놓기 출발 자세 위(안 되면 그 자세)로 갈 수 있고, 거기서 내려놓고 물러나는 걸음을 다 지나는지 (`put_down`의 차례)."""
        if hover is None:
            return "그 자세의 손가락 쪽으로는 놓을 수 없다"
        wide = self.params.block.thickness * 1e3
        why = ""
        robot: Any = self.robot
        near = next((p.q_deg for p in robot.poses() if p.name == name), None)
        if near is not None:
            above = self.robot.ik(to_bus_pose(hover), near_deg=list(near))
            for q_deg in [*above[:1], list(near)]:
                found, why = self.robot.path(bus.JointsGoal(q_deg=list(q_deg)), fingers_mm=wide)
                if found.found:
                    return self.dry(Joints(q_deg=list(q_deg)), wide, steps)
        return f"서는 길이 없다: {why}"

    def arms(self, side_deg: float) -> Iterable[Callable[..., list[list[float]]]]:
        """탑의 side_deg 쪽을 볼 때 쓸 IK (돌림판이면 판의 각마다 하나씩이다: `tower_table.OnTable`)."""
        robot: Any = self.robot
        return (robot.ik,)

    def side_views(self, place: TowerPlace) -> Iterator[tuple[str, list[float]]]:
        """탑을 옆에서 낮게 보는 자리들 (이름과 관절 각), 볼 차례대로: 쪽마다 하나씩, 그다음은 같은 쪽의 다른 높이와 거리. 움직이지 않고 길까지
        보고, 하나씩 찾는 대로 낸다."""
        x, y = (v * 1e3 for v in place.center)
        yaw = math.degrees(place.yaw)
        margins = [bus.MarginOverride(object=TOWER, margin_mm=SIDE_ROOM_MM)]
        wide = self.params.extract.open * 1e3
        robot: Any = self.robot

        def ik(solve: Any, tcp: F, near: list[float] | None) -> list[list[float]]:
            return solve(to_bus_pose(Pose.from_matrix(tcp)), near_deg=near, every=near is None)

        def clear(q_deg: list[float]) -> bool:
            goal = bus.JointsGoal(q_deg=q_deg)
            return robot.path(goal, margins=margins, fingers_mm=wide)[0].found

        def at(side: float) -> Iterator[tuple[str, list[float]]]:
            for spot in tt.SIDE_SPOTS:
                ways = (
                    [*q_deg[:5], j6]
                    for solve in self.arms(side + yaw)
                    for q_deg in tt.stands(
                        partial(ik, solve),
                        lambda roll, spot=spot: tt.side_camera(x, y, yaw, side, spot, roll),
                        np.linalg.inv(ta.hand_eye()),
                    )
                    for j6 in tt.SIDE_J6_DEG
                )
                if (q_deg := next(filter(clear, ways), None)) is not None:
                    yield f"옆/{side:.0f}", q_deg

        for found in zip_longest(*map(at, tt.SIDES_DEG)):
            yield from filter(None, found)

    def dry(self, start: Joints | Named, fingers_mm: float, steps: list[ChainStep]) -> str:
        """start에서 걸음들을 움직이지 않고 해 본다: 다 지나면 빈 글, 아니면 막힌 걸음과 까닭."""
        try:
            done = self.bot.answer(Chain(start=start, fingers_mm=fingers_mm, steps=steps))
        except (Blocked, Refused) as error:
            return str(error)
        assert isinstance(done, Checked)
        if not done.passed:
            return f"{len(done.steps)}번째 걸음: {done.steps[-1].why}"
        for k, step in enumerate(done.steps, 1):
            if step.end_deg is not None and (why := at_limit(step.end_deg)):
                return f"{k}번째 걸음: {why}"
        return ""


class TurnedAnswers(tb.OnTable, QuickAnswers):
    """돌림판 위의 탑에서 답한다: 자세마다 판의 각이 딸려 있고, 막히면 같은 일을 하는 다른 자세로 해 본다."""

    def __init__(self, *args: Any, station: tb.Station, say: Callable[[str], None]) -> None:
        super().__init__(*args)
        self.station, self.say = station, say

    def look_raw(self, q: Look) -> Seen:
        """인식을 셀 좌표 그대로."""
        return RealAnswers.look(self, q)


RANGES_DEG = ((-160.0, 160.0),) * 3 + ((20.0, 340.0),) + ((-160.0, 160.0),) * 2
"""관절마다의 소프트 한계 (horibot params/arm.toml)"""
CORRECTION_DEG = (0.0, 4.4, 0.7, 1.0, 4.3, 0.0)
"""관절 각 보정의 가장 큰 양 (horibot data/calibration.toml). 컨트롤러의 계획은 실제 관절 각으로 한계를 보고, 움직이기 직전에는 이만큼 뺀
서보 각으로 본다: 그 사이에 걸리는 자세는 계획을 지나고도 거절된다"""


def at_limit(q_deg: Sequence[float]) -> str:
    """서보가 못 갈 수 있는 관절 (없으면 빈 글)."""
    for k, (q, (low, high), add) in enumerate(
        zip(q_deg, RANGES_DEG, CORRECTION_DEG, strict=True), 1
    ):
        if not low + add <= q <= high - add:
            return f"j{k} {q:.1f}°는 서보 한계에 걸릴 수 있다"
    return ""


def not_the_end(answer: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """컨트롤러가 움직이기 전에 거절한 길(서보의 소프트 한계)은 멈춤이 아니라 막힘이다: 판은 다른 길로 이어 간다."""

    def respond(q: Any) -> Any:
        try:
            return answer(q)
        except Stopped as error:
            if error.cause == "stop" and "소프트 한계 밖" in (error.detail or ""):
                raise Blocked(q, str(error.detail)) from error
            raise

    return respond


class PathWhy:
    """길이 없으면 그 까닭을 적어 두는 로봇 (`place_poses`에 준다)."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot
        self.why: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.robot, name)

    def path(self, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
        found, why = self.robot.path(*args, **kwargs)
        if not found.found:
            self.why.append(str(why))
        return found, why


class NoPath(PathWhy):
    """길을 묻지 않는 로봇: 늘 갈 수 있다고 답한다 (`place_poses`에 준다)."""

    def path(self, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
        return argparse.Namespace(found=True), None


def persist[T](do: Callable[[], T], say: Callable[[str], None]) -> T:
    """거절된 일을 AGAIN번까지 다시 묻는다: 서보 답 하나가 깨져도 다음 읽기는 멀쩡하다 (12-22 실물: 온도 바이트의 한 비트)."""
    for k in count(1):
        try:
            return do()
        except Refused as error:
            if k >= AGAIN:
                raise
            say(f"거절됐다, 다시 묻는다 ({k}번째): {error}")
            time.sleep(AGAIN_S)
    raise AssertionError


def asked_again(answer: Callable[[Any], Any], say: Callable[[str], None]) -> Callable[[Any], Any]:
    """어느 물음이든 받지 않으면 다시 묻는 로봇: 받지 않은 것은 움직이지 않은 것이라 다시 물어도 된다. 일어나기와 쉬기는 부르는 쪽이 센다."""

    def respond(q: Any) -> Any:
        return answer(q) if isinstance(q, Wake | Rest) else persist(lambda: answer(q), say)

    return respond


def halted(answer: Callable[[Any], Any], robot: Any) -> Callable[[Any], Any]:
    """팔이 서 있어서 거절된 움직임은 멈춤이다. 움직임과 움직임 사이에 사람이 멈춤을 누르거나 보호 정지가 나면 다음 물음이 거절로 돌아오는데,
    그것을 여섯 번 다시 묻고 판이 틀어지지 않고, 사람이 풀기를 기다려 이어 간다 (`Play.go_on`)."""

    def respond(q: Any) -> Any:
        try:
            return answer(q)
        except Refused as error:
            if isinstance(q, TakeControl | Chain) or not (why := held_back(robot.state)):
                raise
            other = control_of_another(robot.state)
            raise Stopped("takeover" if other else "stop", q, why) from error

    return respond


def held_back(state: Any) -> str:
    """응용의 움직임이 거절되는 까닭 가운데 사람이 풀거나 조종권을 다시 받으면 되는 것 (없으면 빈 글)."""
    if why := unready(state):
        return why
    if state.controller.lock is not None:
        return f"잠겼다: {state.controller.lock.reason}"
    return "조종권을 잃었다" if state.lease is None else ""


def control_of_another(state: Any) -> bool:
    """사람이나 다른 프로그램이 조종한다."""
    control = None if state is None or state.controller is None else state.controller.control
    return control is not None and control.kind != bus.ClientKind.robot_module


def stop_when(file: Path, stopping: threading.Event, every_s: float = 0.2) -> None:
    """file이 생기면 끄기 신호를 준다 (따로 도는 가닥)."""
    while not stopping.wait(every_s):
        if file.exists():
            print(f"[멈춤] {file.name} 파일을 봤다: 하던 것을 접고 쉬는 자세로 간다", flush=True)
            stopping.set()


def unready(state: Any) -> str:
    """팔을 움직일 수 없는 까닭 (없으면 빈 글)."""
    if state is None or state.controller is None or not state.connected:
        return "로봇 상태가 오지 않는다"
    c = state.controller
    if c.safety != "normal":
        why = "" if c.reason is None else f" ({c.reason.detail})"
        return f"보호 정지다{why}. 게임패드 A를 1초 눌러 푼다"
    if c.mode != "auto":
        return "수동 모드다. 자동으로 되돌리기를 기다린다"
    if c.phase not in ("off", "ready"):
        return f"일어나거나 쉬러 가는 중이다 ({c.phase})"
    return ""


def settled(robot: Any, say: Callable[[str], None], quit: Callable[[], bool]) -> None:
    """팔이 움직일 수 있을 때까지 기다리며 까닭을 말한다. 보호 정지는 사람이 풀고, 그때 수동이 된 모드도 되돌려야 한다 (horibot arm.rs의
    trip): 그 전에 움직이라고 하면 거절된다."""
    told = ""
    while why := unready(robot.state):
        if why != told:
            say(f"팔을 움직일 수 없다: {why}")
            told = why
        if quit():
            raise Interrupted("끄기 신호")
        time.sleep(POLL_S)


def wait_word(run_dir: Path, stopping: threading.Event, every_s: float = POLL_S) -> str:
    """판 폴더에 생기는 말(파일)을 기다린다: 시작(GO_FILE), 처음부터 시작(FRESH_FILE), 그만두기(STOP_FILE나 끄기 신호)."""
    while True:
        for word in (STOP_FILE, FRESH_FILE, GO_FILE):
            if (run_dir / word).exists():
                return word
        if stopping.wait(every_s):
            return STOP_FILE


def wake_up(bot: BusRobot, robot: Any, say: Callable[[str], None]) -> None:
    """대기 자세로 일어난다. 갈 곳을 꼭 준다: 주지 않으면 준비 자세로 가고, 거기서는 손목 카메라가 탑 자리 위에 온다 (12-17에
    닿았다). 이미 일어나 있으면 길을 찾아 간다."""

    def do() -> object:
        up = robot.state.controller.phase == "ready"
        return bot.answer(PathTo(to=Named(name=WAIT)) if up else Wake(to=Named(name=WAIT)))

    persist(do, say)


def parse_slots(text: str) -> dict[tuple[int, int], float]:
    """ "12/0:4,11/0:1" → 자리마다의 값."""
    out: dict[tuple[int, int], float] = {}
    for part in filter(None, text.split(",")):
        slot, _, value = part.partition(":")
        layer, index = slot.split("/")
        out[(int(layer), int(index))] = float(value or 1.0)
    return out


def net_eyes(policy: Path) -> str:
    """그 값 망이 위층이 간 양을 무엇으로 읽게 배웠는가 (값 망 파일의 `ends`, 갈래 008 `senses.QPolicy`)."""
    with np.load(policy) as z:
        return "끝면이 보이는 층만" if "ends" in z and bool(z["ends"]) else "위층 모두"


def learned_judges(
    code: Path, policy: Path, tap: bool = False
) -> Callable[[tf.PushLimits, int, int], tf.Judge]:
    """밀기의 이어 밀지·그만둘지·물지와 걸음 폭을 배운 값 망이 고르게 하는 판단을 만드는 것 (갈래 008의 `real_judge.py`: code는 그
    폴더, policy는 값 망 파일). 탑이 통째로 밀림·닿지 않음·안 보임·끝까지 밀림은 규칙 그대로다. tap이면 톡 쳐 보기의 판단이다: 닿은 뒤
    두 걸음에서 그치고, 그 자리에서 값 망이 매긴 값을 남긴다 (`real_judge.tap_judge`)."""
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import real_judge  # pyright: ignore[reportMissingImports]
    import senses  # pyright: ignore[reportMissingImports]

    net = senses.QPolicy(str(policy))
    # 값 망이 배운 눈을 이 판 프로그램이 낼 수 있는가 (끝면 층만 읽는 눈은 걸음의 블록별 읽기를 쓴다): 못 내면 판을 띄우지 않는다
    real_judge.eyes_fit(tf, net)
    make = real_judge.tap_judge if tap else real_judge.learned_judge
    return lambda limits, layer, index: make(tf, net, limits, layer, index)


def wrong_grip(policy: Path, light: bool) -> str | None:
    """배운 당기기(값 망 파일)를 배울 때와 다른 힘으로 문 블록에 쓰려는 것이면 그 말 (light: 약하게 문다). 맞으면 None."""
    with np.load(policy) as z:
        bite = str(z["bite"]) if "bite" in z else ""
    if ("~" in bite) == light:
        return None
    said = (
        "약하게 문 블록으로 배웠다: --light를 붙인다"
        if "~" in bite
        else "꽉 문 블록으로 배웠다: --light를 뺀다"
    )
    return f"{policy}는 {said}"


def learned_puller(
    code: Path,
    policy: Path,
    pushes: Mapping[tuple[int, int], Sequence[tf.PushStep]],
    ends: bool,
) -> Callable[[tuple[int, int], float, float], tg.Puller]:
    """문 블록을 어떻게 당길지 배운 값 망이 고르게 하는 것 (갈래 008의 `real_pull.py`: code는 그 폴더, policy는 당기기의 값 망). 물 때마다 그 블록을
    민 걸음들(pushes)을 같이 준다. ends는 밀기의 값 망이 위층을 끝면이 보이는 층만으로 읽는가다."""
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import real_pull  # pyright: ignore[reportMissingImports]

    make = real_pull.puller(policy, ends)
    return lambda key, side, out_mm: make(key[0], side, out_mm, pushes.get(key, ()))


class Practising:
    """빼기 전의 연습을 물 때마다 만들고 (`tower_grip.pull_out`의 puller 자리), 지금 연습이 손을 부리는 중인지를 안다."""

    def __init__(self, make: Callable[[int, int, float], Any]) -> None:
        self.make = make
        self.now: Any = None
        """가장 나중에 만든 연습 (`pull_practice.Practice`)"""

    def __call__(self, key: tuple[int, int], side: float, out_mm: float) -> tg.Puller:
        self.now = self.make(key[0], key[1], out_mm)
        return self.now

    @property
    def on(self) -> bool:
        """연습이 손을 부리고 있다: 지킴이에 서면 연습이 스스로 되돌리고 그만두므로 곁에 묻지 않는다 (`pulling`)."""
        return self.now is not None and bool(self.now.part)


def practiced(code: Path, trials: int, seed: int, ok: Callable[[], bool]) -> Practising:
    """블록을 문 뒤 빼기 전에, 조금 당겼다 도로 넣기를 손을 바꿔 가며 해 보게 하는 것 (갈래 008의 `pull_practice.py`: code는 그 폴더). trials는
    블록마다 해 볼 횟수, seed는 해 볼 차례를 섞는 씨앗, ok는 더 해도 되는가다 (`cool_enough`). 연습을 마치면 규칙의 당기기
    (`tower_grip.pull_out`)가 그 손에서 이어받는다. 실물에서만 얻는 당기기 데이터를 얻으려는 것이다 (사용자 12-28)."""
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import pull_practice  # pyright: ignore[reportMissingImports]

    return Practising(pull_practice.practice(trials, seed, ok))


def cool_enough(robot: Any) -> Callable[[], bool]:
    """빼기 전의 연습을 더 해도 되는가를 답하는 것: 가장 뜨거운 관절이 첫 알림 단계(`arm_heat.TELL_C`) 밑이고 보호 정지가 아닐 때만 참이다.
    온도를 못 읽어도 더 하지 않는다. 연습은 블록을 문 채 탑 앞에 오래 서는 일이라, 빼서 놓을 열을 남겨 두고 그친다 (12-27 밤 판은 J3
    50 °C 보호 정지로 끝났다)."""

    def ok() -> bool:
        state = robot.state
        if state is None or state.controller is None:
            return False
        (_, hot), stopped = warmth(robot)
        return not stopped and 0.0 < hot < ah.TELL_C[0]

    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=Path("params"))
    ap.add_argument("--poses", type=Path, default=Path("params") / "poses.json")
    ap.add_argument(
        "--tries",
        type=int,
        default=8,
        help="밀어 볼 블록 수 (목표 시험 1은 다섯 번째까지로 셈하고, 그 뒤는 데이터로 남긴다)",
    )
    ap.add_argument("--blocks", type=int, default=2, help="빼서 위에 놓을 블록 수")
    ap.add_argument(
        "--gate",
        action="store_true",
        help=f"모듈을 띄워 둔 채 판 폴더에 {GO_FILE}나 {FRESH_FILE} 파일이 생길 때까지 팔을 움직이지 않는다",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="앞 판이 남긴 것이 있으면 이어서 한다 (--gate면 늘 그렇다)",
    )
    ap.add_argument(
        "--ask-s",
        type=float,
        default=0.0,
        help="막힌 자리에서 곁의 답을 기다리는 시간 [s] (desk.py). 0이면 물은 것만 남기고 로봇이 정한 대로 간다",
    )
    ap.add_argument(
        "--tuck",
        action="store_true",
        help="놓은 블록의 나온 끝을 오므린 손가락으로 밀어 넣는다 (tower_tuck.py)",
    )
    ap.add_argument(
        "--with-person",
        action="store_true",
        help="도구로 민 블록 둘을 놓은 뒤부터 사람과 번갈아 둔다 (person.py)",
    )
    ap.add_argument(
        "--person",
        default="",
        help="리허설: 가짜 사람이 차례마다 할 일 'move,mistake,shift,topple' (비면 move)",
    )
    ap.add_argument(
        "--answers",
        default="",
        help='리허설: 물음마다의 답을 차례로 "held,-,nudge_3_0_0" (빈칸은 _, 답하지 않는 것은 -)',
    )
    ap.add_argument(
        "--table",
        action="store_true",
        help="탑이 돌림판 위에 있다: 판을 돌려 가며 한쪽에서만 한다 (tower_table.py). 리허설은 --errors와 같이 쓴다",
    )
    ap.add_argument(
        "--axis",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="돌림판의 축이 여기쯤 있다고 보고 재기 시작한다 [mm] (없으면 마지막으로 잰 자리)",
    )
    ap.add_argument(
        "--learned",
        type=Path,
        nargs=2,
        metavar=("CODE", "POLICY"),
        default=None,
        help="밀기의 판단을 배운 값 망이 한다: 갈래 008의 폴더와 값 망 파일 (없으면 규칙 tower_feel.Judge)",
    )
    ap.add_argument(
        "--learned-pull",
        type=Path,
        metavar="POLICY",
        default=None,
        help="문 블록을 어떻게 당길지도 배운 값 망이 고른다: 당기기의 값 망 파일. --learned와 같이 쓴다 (없으면 규칙 tower_grip.pull_out)",
    )
    ap.add_argument(
        "--practice",
        type=int,
        default=0,
        metavar="N",
        help="블록을 문 뒤 빼기 전에, 조금 당겼다 도로 넣기를 손(높이, 각, 오르내림, 흔들기)을 바꿔 가며 N번까지 해 보고 가장 덜 끌려온 손으로"
        " 뺀다 (갈래 008 pull_practice.py). --learned와 같이 쓴다 (그 폴더에서 읽는다). 0이면 하지 않는다",
    )
    ap.add_argument(
        "--stand",
        type=float,
        nargs="*",
        default=None,
        metavar="MM",
        help="도구를 책상의 통(연필꽂이) 위에 걸쳐 둔다: 로봇이 스스로 찾아 집고, 쓰고 나서 도로 둔다 (tool_stand.py). 못 집거나 못 두면 그때만"
        " 사람 손으로 받는다. 뒤에 x y [mm]를 주면 통이 있을 만한 자리이고, 없으면 건네받던 자리다",
    )
    ap.add_argument(
        "--deep",
        action="store_true",
        help="통이 깊어 도구가 통째로 들어가 있다 (tool_cup.py): 사진의 윤곽과 깊이로 통과 도구를 읽고, 통 가운데로 세워 뽑는다. --stand와 같이 쓴다",
    )
    ap.add_argument(
        "--stand-drill",
        type=int,
        default=0,
        metavar="N",
        help="판 앞에서 통 위의 도구를 집고 도로 두기만 N번 해 본다 (--stand와 같이 쓴다). 사람을 부르지 않고, 못 집으면 그친다."
        " --tries 0 --blocks 0과 같이 주면 그것만 하고 끝낸다",
    )
    ap.add_argument(
        "--hands",
        action="store_true",
        help="곁이 한 동작씩 직접 모는 판: 일어난 뒤 스스로 두지 않고, 판 폴더 tool/hand/에 온 파이썬 칸을 차례로 돌린다 (by_hand.py)",
    )
    ap.add_argument(
        "--stand-hang",
        type=float,
        nargs="+",
        default=None,
        metavar="V",
        help="리허설만: 가짜 통에 도구가 걸친 꼴을 정해 준다. 비킨 쪽 [°], 비킨 양 [mm], 머리가 통 안쪽으로 기운 각 [°], (통의 바깥 반지름"
        " [mm]). 없으면 씨앗으로 뽑는다",
    )
    ap.add_argument(
        "--light",
        action="store_true",
        help="탑 속에서는 블록을 약하게 문다 (tower_grip.nip). 다 나온 뒤와, 놓쳐서 다시 물 때는 꽉 문다",
    )
    ap.add_argument(
        "--tap",
        type=int,
        default=0,
        metavar="N",
        help="사용자가 두는 법 (톡 쳐 보고 고른다): 밀 때마다 그 앞에서 후보를 N개까지 닿은 뒤 두 걸음만 밀어 보고, 배운 값이 가장 높은"
        " 블록을 민다. --learned와 같이 쓴다 (0이면 치지 않는다)",
    )
    ap.add_argument(
        "--per-tool",
        type=int,
        default=PER_TOOL,
        metavar="N",
        help="도구를 한 번 건네받을 때 밀어 낼 블록의 수. 1이면 하나가 나오는 대로 도구를 돌려주고 뺀다 (블록마다 도구를 한 번 끼운다)",
    )
    ap.add_argument("--rehearse", type=float, nargs=3, metavar=("X", "Y", "YAW"), default=None)
    ap.add_argument(
        "--slips",
        default="",
        help='리허설: 자리마다 미끄러지는 휨 [mm] "12/0:4" (--errors면 적지 않은 자리는 실물처럼 뽑는다: `drawn_slips`)',
    )
    ap.add_argument(
        "--ready", default="", help='리허설: 사람이 미리 밀어 둔 블록 "11/0:38,9/0:-40" [mm]'
    )
    ap.add_argument("--faults", default="", help="리허설: 일부러 넣는 고장 (faults.py)")
    ap.add_argument(
        "--outside",
        type=Path,
        default=None,
        help="리허설: 프로그램이 죽어도 남는 탑과, 단추를 누르는 사람의 자리를 적은 파일 (outside.py)",
    )
    ap.add_argument("--drags", default="", help='리허설: 밀면 위층이 다 같이 가는 자리 "11/0"')
    ap.add_argument("--no-marks", action="store_true", help="리허설: 표식이 안 보이는 도구")
    ap.add_argument("--misses", type=int, default=0, help="리허설: 처음 이만큼 물기를 놓친다")
    ap.add_argument(
        "--arm-off",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help="리허설: 도구를 쥔 팔이 셈한 자리에서 벗어나 서는 양 [mm] (셀)",
    )
    ap.add_argument(
        "--errors",
        type=int,
        default=None,
        metavar="SEED",
        help="리허설: 실물처럼 자세마다 다르게 벗어나는 팔과 흔들리는 인식 (arm_error.py, 씨앗)",
    )
    ap.add_argument(
        "--far",
        action="store_true",
        help="물기 직전과 놓기 직전에 가까이서 재지 않고 셈한 자리로 간다 (견주려고)",
    )
    ap.add_argument(
        "--seat",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("X", "Y"),
        help="리허설: 도구가 어긋나게 물려 끝이 벗어난 양 [mm] (도구 x 세로, y 옆)",
    )
    ap.add_argument(
        "--layer-mm",
        type=float,
        default=REAL_THICKNESS_MM,
        help="리허설: 가짜 탑의 한 층 높이 (믿는 값과 다르게 두면 물고 놓는 높이가 틀린 판을 돈다)",
    )
    ap.add_argument(
        "--calibration",
        type=Path,
        default=Path.home() / "horilab-calibration" / "wrist" / "993a5d51.json",
        help="리허설: 손목 카메라 값 파일",
    )
    args = ap.parse_args()
    if args.table and args.rehearse is not None and args.errors is None:
        ap.error("돌림판 리허설은 --errors와 같이 쓴다: 축을 틀리게 아는 것까지 넣는다")
    if args.tap and args.learned is None:
        ap.error("--tap은 --learned와 같이 쓴다: 톡의 값은 배운 값 망이 매긴다")
    if args.learned_pull is not None and args.learned is None:
        ap.error("--learned-pull은 --learned와 같이 쓴다: 갈래 008의 폴더를 거기서 받는다")
    if args.learned_pull is not None and (wrong := wrong_grip(args.learned_pull, args.light)):
        ap.error(wrong)
    if args.stand is not None and len(args.stand) not in (0, 2):
        ap.error("--stand 뒤에는 아무것도 주지 않거나 x y 둘을 준다")
    if args.practice and args.learned is None:
        ap.error("--practice는 --learned와 같이 쓴다: 갈래 008의 폴더를 거기서 받는다")
    if args.practice and args.learned_pull is not None:
        ap.error(
            "--practice는 --learned-pull과 같이 쓰지 않는다: 연습을 마치면 규칙의 당기기가 이어받는다"
        )
    params: JengaParams = grip_at(
        real_params(load_params(args.params / "jenga.toml")), GRIP_FROM_END_MM[0]
    )
    from horibot_bus.calibration import Calibration
    from horibot_bus.camera import Camera
    from horibot_bus.robot import Robot

    def say(text: str) -> None:
        print(text, flush=True)

    with Module.from_env() as m:
        run_dir = m.run_dir
        if run_dir is None:
            m.health("error", "판 폴더가 없다: 띄우개로 띄운다")
            return 2
        needs = [(RECORDER, "기록기")]
        if args.rehearse is None:
            needs.append((PERCEPTION, "보기 모듈"))
        for needed, why in needs:
            if not m.wait_alive(needed, WAIT_S):
                m.health("error", f"{why}가 없다")
                return 2
        rule_sets = load_rule_sets(args.params / "rules")
        table = PoseTable.model_validate_json(args.poses.read_text(encoding="utf-8"))
        fixed = {n: q for n, q in table.poses_deg.items() if n.startswith(FIXED)}
        table = higher(table) if args.with_person else table
        tool_table = json.loads((HERE / "tool_poses.json").read_text(encoding="utf-8"))["poses"]
        # 돌림판과는 시작 말 앞에서 줄을 열어 둔다: 말이 안 되면 사람이 오기 전에 안다
        drive = open_drive(args.rehearse, args.errors or 0) if args.table else None
        if drive is not None and args.rehearse is not None:
            args.rehearse = [*args.rehearse[:2], 0.0]  # 돌아 있는 만큼은 가짜 판이 안다
        info = GameInfo(
            app=m.app,
            name=run_dir.name,
            kind=m.run_kind or "real",
            started=datetime.now().astimezone().isoformat(timespec="seconds"),
            commits={"jenga": repo_commit(Path.cwd()), "rnd": repo_commit(HERE)},
        )
        (run_dir / GAME_FILE).write_text(info.model_dump_json(indent=2) + "\n", encoding="utf-8")
        shutil.copytree(args.params, run_dir / "settings" / args.params.name)
        out = run_dir / "tool"
        (out / "code").mkdir(parents=True)
        for path in [*HERE.glob("*.py"), *HERE.glob("*.json"), *HERE.glob("*.toml")]:
            shutil.copy2(path, out / "code" / path.name)
        m.publish(keys.run(m.app), info)
        ended = "error"
        m.ready("탑에서 도구 시험")
        threading.Thread(
            target=stop_when, args=(run_dir / STOP_FILE, m.stopping), daemon=True
        ).start()
        found = resume.latest(run_dir, time.time()) if args.gate or args.resume else None
        if found is not None and args.table and not (found[0] / KEPT).is_file():
            found = None  # 돌림판 없이 둔 판은 돌림판에서 이어 가지 못한다
        saved = None if found is None else found[1]
        fresh = False
        if args.gate:
            print(f"{GO_FILE}: {'처음부터 한다' if saved is None else saved.told()}", flush=True)
            print(
                f"준비됐다: 시작 말을 기다린다 ({run_dir / GO_FILE}, 탑을 새로 쌓았으면 {FRESH_FILE},"
                f" 그만두기는 {STOP_FILE})",
                flush=True,
            )
            word = wait_word(run_dir, m.stopping)
            if word == STOP_FILE:
                return 0
            fresh = word == FRESH_FILE
        over = threading.Event()
        with Robot(m.session, sender=m.name, robot="horibot") as raw_robot:
            robot: Any = raw_robot
            station: tb.Station | None = None
            last = LAST if args.rehearse is None else None
            if drive is not None:
                before_run = None if found is None or fresh else found[0]
                turning = open_table(drive, run_dir, before_run, say, last, args.axis)
                robot = tb.TurnedRobot(raw_robot, turning)
                data = json.loads((HERE / "table_poses.json").read_text(encoding="utf-8"))
                station = tb.Station(data, robot, fixed)
                table, tool_table = station.table(), station.tool
                x, y = (v * 1e-3 for v in robot.table.axis_mm)
                there = TowerPlace(center=(x, y), yaw=0.0, layers=params.tower.layers)
                params = replace(params, tower=there)
            robot = Calm(robot)
            bot = BusRobot(robot, app=m.app, margin_mm=SCENE_MARGIN_MM)
            faults = Faults(args.faults, say)
            hand: RealHand | None = None
            if args.rehearse is not None:
                hand = RealHand(
                    bot.answer, say, lambda: faults.due("miss"), lambda: faults.due("drop")
                )
                bot.answer = hand  # type: ignore[method-assign]
            bot.answer = not_the_end(bot.answer)  # type: ignore[method-assign]
            if args.rehearse is not None:
                bot.answer = faults.robot(bot.answer)  # type: ignore[method-assign]
            if station is not None:
                bot.answer = tb.Turner(robot, bot.answer, say).answer  # type: ignore[method-assign]
            bot.answer = asked_again(halted(bot.answer, robot), say)  # type: ignore[method-assign]
            reach = Reach.from_names(table.poses_deg)
            screen = ScreenDefaults(rules="normal@1", first="robot", now_ms=m.clock.now_ms)
            asked = (m.session, m.app, bot, robot, table, params, screen)
            real = (
                QuickAnswers(*asked)
                if station is None
                else TurnedAnswers(*asked, station=station, say=say)
            )
            respond: Callable[[Ask], object] = real.answer
            world: ToolWorld | None = None
            calibration: Calibration | None = None
            sight: Sight
            fakes: Any = None
            outside = None if args.outside is None else Outside(args.outside)
            if args.rehearse is None:
                calibration = Calibration(m.session, sender=m.name, cameras=("wrist",))
                sight = RealSight(Camera(m.session, "wrist", sender=m.name), calibration)
                sight = sight if station is None else tb.TurnedSight(sight, robot.table)
            else:
                assert hand is not None
                before = (lambda f: outside.back(f, hand)) if outside and args.resume else None
                respond, world, fakes = rehearsal(
                    args, params, rule_sets, real, before, drive, lambda: faults.due("slip")
                )
                hand.block = lambda: fakes.world.held is not None

                def links() -> object:
                    return robot.state.controller.links  # type: ignore[union-attr]

                def j6() -> float:
                    return float(robot.state.controller.q_deg[5])  # type: ignore[union-attr,index,arg-type]

                def tcp() -> F:
                    c: Any = robot.state.controller.tcp  # type: ignore[union-attr]
                    return Pose(xyz_mm=list(c.xyz_mm), quat_xyzw=list(c.quat_xyzw)).to_matrix()

                sight = FakeSight(
                    world,
                    args.calibration,
                    links,
                    j6,
                    marks=not args.no_marks,
                    tcp=tcp,
                    tower=args.errors or 0,
                )
                if args.stand is not None:
                    truly, seed = world.there, args.errors or 0
                    racks = tc.DeepRack if args.deep else st.Rack
                    world.rack = racks.drawn(seed, stand_at(args.stand))
                    if args.stand_hang is not None:
                        side, off, lean, *more = args.stand_hang
                        world.rack.radius_mm = more[0] if more else world.rack.radius_mm
                        world.rack.hang(side, off, lean)
                    if isinstance(drive, tb.FakeDrive):  # 통은 책상에 있다: 판을 따라 돌지 않는다
                        wheel = drive
                        world.desk = lambda T: tb.true_turn(wheel).matrix() @ T
                    on_desk = world.desk
                    hand.put_rack(world.rack, tcp, lambda T: on_desk(truly(T, T)), seed)
                    say(
                        f"[참] 통은 {np.round(world.rack.center_mm, 1).tolist()} mm에 있고 도구가 걸쳐 있다"
                    )
                respond = faults.look(respond)
                sight.shots = faults.shots(sight.shots)  # type: ignore[method-assign]
            g = QuickGame(params, rule_sets, reach)
            tool = ToolArm(
                bot, robot, sight, params, tool_table, out, m.stopping.is_set, world=world
            )
            tool.one_side = drive is not None
            if args.stand is not None:
                turning_table = None if station is None else robot.table
                stands = tc.Cup if args.deep else st.Stand
                tool.holder = stands(tool, stand_at(args.stand), out, turning_table)
                tool.note(
                    f"도구는 책상의 통 위에서 스스로 집고 도로 둔다 ({tool.holder.near_mm} 둘레부터 찾는다)"
                )
            respond = tg.lightly(respond, lambda: tool.nipped())
            if args.learned is not None:
                code, policy = args.learned
                tool.judge = learned_judges(code, policy)
                for path in (
                    code / "real_judge.py",
                    code / "senses.py",
                    code / "eye_layers.py",
                    policy,
                ):
                    shutil.copy2(path, out / "code" / path.name)
                tool.note(f"밀기의 판단: 배운 값 망 {policy} (위층 읽기: {net_eyes(policy)})")
                if args.tap:
                    tool.tap_judge = learned_judges(code, policy, tap=True)
                    tool.note(f"밀기 전에 후보 {args.tap}개까지 톡 쳐 보고 값이 높은 블록부터 민다")
            desk = tool.desk
            desk.wait_s, desk.pause = args.ask_s, run_dir / PAUSE_FILE
            desk.script.extend(args.answers.replace("_", " ").split(",") if args.answers else [])
            bot.answer = tool.careful(bot.answer)  # type: ignore[method-assign]
            if hand is not None:
                pretend(tool, faults, hand, fakes, outside, run_dir)
            if outside is not None:
                threading.Thread(target=outside.person, args=(robot, over), daemon=True).start()
            with (run_dir / MOVES_FILE).open("a", encoding="utf-8") as moves:

                def record(step: StepRecord) -> None:
                    moves.write(step.model_dump_json(exclude_none=True) + "\n")
                    moves.flush()
                    m.publish(keys.steps(m.app, m.name), step)

                g.see, g.say, g.cloud = tool.see, tool.note, tool.cloud
                if args.rehearse is None or args.errors is not None:
                    g.eyes = tool  # 틀림 없는 리허설의 장에는 손이 그려지지 않는다
                if args.learned is not None and args.learned_pull is not None:
                    code, policy = args.learned
                    with np.load(policy) as z:
                        ends = "ends" in z and bool(z["ends"])
                    g.puller = learned_puller(code, args.learned_pull, tool.pushes, ends)
                    for path in (code / "real_pull.py", code / "pull_cells.py"):
                        shutil.copy2(path, out / "code" / path.name)
                    shutil.copy2(args.learned_pull, out / "code" / "pull-q.npz")
                    tool.note(f"당기기의 판단: 배운 값 망 {args.learned_pull}")
                practice: Practising | None = None
                if args.learned is not None and args.practice:
                    code = args.learned[0]
                    seed = zlib.crc32(run_dir.name.encode()) % 100_000  # 판마다 다른 차례
                    g.puller = practice = practiced(code, args.practice, seed, cool_enough(robot))
                    for path in (code / "pull_practice.py", code / "pull_cells.py"):
                        shutil.copy2(path, out / "code" / path.name)
                    tool.note(
                        f"빼기 전의 연습: 블록마다 {args.practice}번까지 조금 당겼다 도로 넣어 본다 (차례의 씨앗 {seed})"
                    )
                g.dry_grab, g.dry_place = real.dry_grab, real.dry_place
                g.forms = getattr(real, "forms", None)
                g.nearly = not args.far
                if isinstance(real, TurnedAnswers) and not args.far:
                    real.stand = partial(tool.stand_for, g)
                g.tucks = args.tuck
                g.light = args.light
                aim = ta.Aim(
                    pulling(respond, g, tool, lambda: practice is not None and practice.on),
                    lambda: game_scene(g.state, g.p),
                    lambda name: None if args.far else tool.grab_from(g, name),
                    lambda tcp: tool.before_grab(g, tcp),
                    lambda d, under, before: tool.before_place(g, d, under, before),
                    lambda d, under, found: tool.choose_place(g, d, under, found),
                    tool.note,
                )
                g.aim, g.aimed = aim.look, aim.settle
                executor = Executor(
                    watched(aim, tool, g.eyes is not None),
                    record=record,
                    clock=m.clock,
                    stopping=m.stopping,
                )
                play = Play(g, tool, executor.run, table.poses_deg)
                play.taps = args.tap
                play.per_tool = args.per_tool
                play.drills = args.stand_drill if args.stand is not None else 0
                if args.hands:
                    play.by_hand = bh.Hands(
                        tool,
                        out / "hand",
                        lambda: desk.names(),
                        lambda: wake_up(bot, robot, tool.note),
                        m.stopping.is_set,
                    ).loop
                play.last = (run_dir / LAST_FILE).exists
                play.person.on = args.with_person
                play.person.solo = (run_dir / SOLO_FILE).exists
                play.person.side_views = real.side_views
                if station is not None:
                    assert isinstance(real, TurnedAnswers)
                    look = real.look_raw if args.rehearse is None else None
                    margin = SCENE_MARGIN_MM
                    play.first = FirstLook(play, station, margin, LOOK_EXPOSURES_US, look, last)
                keeper = resume.Keeper(run_dir, g, play, tool)
                bot.answer = desk.before(keeper.before(bot.answer))  # type: ignore[method-assign]
                here = {"play": play, "tool": tool, "g": g, "bot": bot, "robot": robot, "np": np}
                here |= {"station": station}
                desk.names = lambda: {**here, "pt": sys.modules[__name__]}
                try:
                    now = robot.wait_state(lambda s: s.controller is not None, WAIT_S).controller
                    up = now is not None and now.phase != "off"
                    if saved is not None and (up or not fresh):
                        resume.carry_on(saved, g, play, tool)
                        say(f"이어서 한다: {saved.told()}")
                    elif not fresh and (args.gate or args.resume):
                        play.mine = resume.mine_before(run_dir)
                    keeper.save()
                    if fresh and up:
                        # 새로 쌓은 탑이지만 팔이 서 있다: 앞 판이 본 탑을 피해 치우기만 한다
                        say("팔이 서 있어 먼저 치운다: 다시 띄우면 처음부터 한다")
                        ended = resume.CLEARED
                    else:
                        with ah.Watch(partial(warmth, robot), tool.note):
                            play.go_on(args.tries, args.blocks)
                        ended = "played"
                    m.stop_reason = (
                        f"끝: 시도 {play.result.tries}번, 밀어 냄 {play.result.pushed},"
                        f" 뺌 {play.result.extracted}, 위에 놓음 {play.result.placed}"
                    )
                except Interrupted:
                    ended = "shutdown"
                except Exception as error:
                    tool.note(f"멈춤: {type(error).__name__} {error}")
                    raise
                finally:
                    tool.summary["result"] = asdict(play.result)
                    tool.summary["top"] = len(g.state.top)
                    executor.stopping = None  # 끄는 중에도 치우기는 끝까지 한다
                    try:
                        put_away(tool, bot, play)
                    finally:
                        keeper.save(ended)
                        over.set()
                        if tool.holder is not None:
                            tool.summary["stand"] = tool.holder.told()
                            tool.note(f"거치대: {tool.holder.told()}")
                        if hand is not None:
                            tool.note(f"[참] 도구를 떨어뜨린 것 {len(hand.drops)}번 {hand.drops}")
                            if hand.rack is not None:
                                tool.note(f"[참] 사람이 도구를 통 위에 걸쳐 둔 것 {hand.hung}번")
                        if outside is not None:
                            outside.keep(fakes, hand)
                        tool.note(f"결과: {asdict(play.result)}, 탑 위 {len(g.state.top)}개")
                        tool.close()
                        info = info.model_copy(update={"ended": ended})
                        (run_dir / GAME_FILE).write_text(
                            info.model_dump_json(indent=2) + "\n", encoding="utf-8"
                        )
                        if calibration is not None:
                            calibration.close()
                        if drive is not None:
                            drive.close()
    return 0


def stand_at(given: list[float]) -> tuple[float, float]:
    """--stand의 값에서, 통이 있을 만한 자리 [mm]."""
    return (given[0], given[1]) if given else AT_MM


def warmth(robot: Any) -> tuple[tuple[int, float], str]:
    """가장 뜨거운 관절의 번호(그리퍼는 7)와 온도, 보호 정지의 까닭 (`arm_heat.Watch`가 본다)."""
    c = robot.state.controller
    temps = [*c.temp_c, None if c.gripper is None else c.gripper.temp_c]
    hot, joint = max(
        ((float(t), k + 1) for k, t in enumerate(temps) if t is not None), default=(0.0, 0)
    )
    if c.safety == bus.Safety.normal:
        return (joint, hot), ""
    return (joint, hot), c.safety.value if c.reason is None else c.reason.detail


def put_away(tool: ToolArm, bot: BusRobot, play: Play) -> None:
    """판을 마치거나 막혀 멈춘 뒤: 도구를 쥐었으면 돌려주고, 든 블록은 사람에게 건넨 뒤 쉬는 자세로 가 토크를 끈다. 실물 컨트롤러는 무엇을 쥔
    채로는 쉬러 가지 않는다. 하나가 틀어져도 나머지는 한다. 팔이 섰으면(보호 정지) 사람이 풀기를 기다려 다시 한다: 여기서 끝나면 팔이 토크를
    켠 채 서 있다."""
    state = tool.robot.state
    if state is None or state.controller is None or state.controller.phase == "off":
        return  # 일어난 적이 없다
    play.leaving = True

    def rest() -> None:
        persist(lambda: bot.answer(Rest()), tool.note)

    rested, stopped = False, True
    for _ in range(1 + RISES):
        if not stopped:
            break
        stopped = False
        for do in (play.rise, rest):
            try:
                do()
                rested = do is rest
            except Exception as error:
                tool.note(f"치우기 막힘: {type(error).__name__} {error}")
                if stopped := isinstance(error, Stopped):
                    time.sleep(STOP_S)
                    break
    tool.note("쉬는 자세" if rested else "치우기 막힘: 팔이 선 채다 (토크가 켜져 있다)")


def pretend(
    tool: ToolArm,
    faults: Faults,
    hand: RealHand,
    fakes: Any,
    outside: Outside | None,
    run_dir: Path,
) -> None:
    """리허설의 도구 손: 시뮬레이션 그리퍼는 무엇도 물지 못해, 컨트롤러가 쥐고 있다고 아는 것을 가짜 세상에서 읽는다. 판이 하는 말과 움직임
    앞에서 일부러 넣는 고장이 난다."""

    def gripped() -> str | None:
        return TOOL if hand.sure else TOWER if fakes.world.held is not None else None

    def nipped() -> bool:
        return fakes.world.held is not None and not fakes.robot.holding

    note, waiting = tool.note, tool.waiting
    slow, until = max(faults.at.get("hands", {0})), [0.0]

    def heard(text: str) -> None:
        note(text)
        faults.said(text)
        if "도구를 기다린다" in text:
            until[0] = time.monotonic() + slow

    tool.gripped, tool.nipped, tool.note = gripped, nipped, heard  # type: ignore[method-assign]
    tool.waiting = lambda: time.monotonic() < until[0] or waiting()  # type: ignore[method-assign]
    faults.do |= {name: (run_dir / name).touch for name in (STOP_FILE, PAUSE_FILE, LAST_FILE)}
    faults.do["fall"] = lambda: fakes.world.topple()
    if outside is not None:
        faults.do |= {
            "die": lambda: outside.die(fakes, hand),
            "press": lambda: outside.press("stop"),
            "trip": outside.trip,
        }


def rehearsal(
    args: argparse.Namespace,
    params: JengaParams,
    rule_sets: dict[str, Any],
    real: Any,
    before: Callable[[Any], bool] | None = None,
    drive: Any = None,
    slips_now: Callable[[], bool] = lambda: False,
) -> tuple[Callable[[Ask], object], ToolWorld, Any]:
    """시뮬레이션 리허설: 로봇 물음은 시뮬레이션 로봇 모듈이, 블록이 어떻게 되는지는 가짜 세상이 답한다. before는 앞 판이 남긴 탑으로
    되돌린다 (남긴 것이 없으면 거짓). slips_now는 약하게 문 블록이 이번 걸음에서 빠지는지다. 답하는 함수와 가짜 탑, 가짜 세상을 낸다."""
    from jenga_game import TAKE_BLOCK
    from jenga_game.fake import GameFakes
    from jenga_game.game import HUMAN_TURN
    from jenga_game.rehearse import Rehearsal, move_tower
    from jenga_tower import slot_fit
    from jenga_tower.params import TowerPlace

    rules = next(r for label, r in rule_sets.items() if label == "normal@1")
    # 가짜 탑은 잰 두께로 쌓인 높이에 있다 (층 두께 18 mm로 셈한 것보다 13층에서 2.1 mm 높다). 시작할 때 가짜 사람이 탑을
    # 반듯이 하므로, 블록의 높이가 아니라 가짜 세상의 블록 두께를 바꾼다
    thick = replace(params, block=replace(params.block, thickness=args.layer_mm * 1e-3))
    fakes = GameFakes(thick, rules=rules, first="robot", built=True)
    x, y, yaw = args.rehearse
    move_tower(
        fakes,
        TowerPlace(center=(x * 1e-3, y * 1e-3), yaw=math.radians(yaw), layers=params.tower.layers),
    )

    fakes.world.slips = args.misses
    begun = before is not None and before(fakes)
    if begun:
        fakes.robot.locked = None  # 갓 만든 가짜 로봇은 판을 시작하는 잠금이 걸려 있다

    def slot_of(i: int) -> tuple[int, int] | None:
        T = fakes.world.blocks[i]
        fit = slot_fit(fakes.world.geom, fakes.world.params, Block(pose=Pose.from_matrix(T)))
        return None if fit is None else fit[:2]

    b = thick.block
    world = ToolWorld(
        fakes.world.blocks,
        np.array([b.length, b.width, b.thickness]) / 2,
        slot_of,
        slips=parse_slots(args.slips),
        drags=set(parse_slots(args.drags)),
        arm_off_m=np.array(args.arm_off) * 1e-3,
        seat_m=np.array([*args.seat, 0.0]) * 1e-3,
    )
    truth: Truth | None = None
    if args.errors is not None:
        slips, drags = drawn_slips(params.tower.layers, args.errors)
        world.slips = slips | world.slips
        world.drags |= drags - set(parse_slots(args.slips))
        arm = ArmError.draw(args.errors, np.array([x, y, 150.0]) * 1e-3)
        # 어긋난 팔은 카메라와 도구만이 아니라 무는 손가락도 어긋난다
        arm, world.arm_off_m = replace(arm, always=world.arm_off_m), np.zeros(3)
        error = arm if drive is None else tb.TableError(arm, real.robot.table, drive)
        truth = Truth(
            fakes.world,
            error,
            lambda: fakes.robot.width_mm,
            lambda text: print(text, flush=True),
            args.errors,
        )
        world.error, world.hand, world.bend = error, truth.hand, truth.bend
        truth.slips_now = slips_now
    both = Rehearsal(real, fakes)
    ask_both: Callable[[Ask], Any] = both.answer
    if truth is not None:
        ask_both = truth.feeling(both.answer, lambda: fakes.robot.tcp)
    rng = np.random.default_rng(args.errors or 0)
    if args.person:
        fakes.human.plan = args.person.split(",")
    choose = fakes.human.choose

    def steady(keys: list[tuple[int, int]]) -> tuple[int, int]:
        """가짜 사람도 빼면 넘어갈 블록은 빼지 않는다."""
        state = fakes.human.truth()
        return choose([k for k in keys if stands_without(state, thick, k) > PERSON_STANDS_MM])

    fakes.human.choose = steady  # type: ignore[method-assign]

    def push_by_hand() -> None:
        if args.errors is not None:
            stacked_by_hand(fakes.world.blocks, slot_of, args.errors)
        for i, T in fakes.world.blocks.items():
            out = parse_slots(getattr(args, "ready", "")).get(slot_of(i) or (0, 0))
            if out is not None:
                T[:3, 3] += T[:3, 0] * out * 1e-3

    def answer(q: Ask) -> object:
        nonlocal begun
        if isinstance(q, StartGame):
            if begun:  # 끊긴 판을 잇는다: 사람은 탑을 건드리지 않는다
                fakes.human.rules, fakes.robot.locked = rules, None
                return GameStart(rules=rules.label, first="robot", t_ms=fakes.robot.now_ms())
            reply = both.answer(q)  # 가짜 사람은 여기서 탑을 반듯이 한다
            push_by_hand()
            begun = True
            return reply
        # 사슬 물음(움직이지 않는다)은 시뮬레이션 로봇 모듈만 답한다: 가짜 세상은 로봇의 길을 모른다
        if isinstance(q, Chain):
            return real.bot.answer(q)
        if isinstance(q, WaitUnlock) and fakes.robot.locked == HUMAN_TURN:
            was = {i: (slot_of(i), T.copy()) for i, T in fakes.world.blocks.items()}
            reply = both.answer(q)  # 가짜 사람은 잠금이 풀리기 앞에서 둔다
            told = laid_by_hand(fakes.world, was, rng)
            print(f"[참] 사람이 둔 수: {told}", flush=True)
            return reply
        if isinstance(q, Lock) and q.reason == HAND_BLOCK:
            q = Lock(reason=TAKE_BLOCK)  # 가짜 사람은 게임의 말을 들어야 블록을 받는다
        reply = ask_both(q)
        if isinstance(q, ReadState):
            # 끝점은 시뮬레이션 로봇의 것이다: 가짜 로봇은 도구로 민 움직임과 보기 자세의 끝점을 모른다
            assert isinstance(reply, RobotState)
            return reply.model_copy(update={"tcp": real.bot.answer(q).tcp})
        if truth is None:
            return reply
        if isinstance(q, Look):
            assert isinstance(reply, Seen)
            now = real.bot.answer(ReadState()).tcp
            return truth.seen(reply, now.to_matrix())
        tcp = reply.tcp if isinstance(reply, Moved | Guarded) else None
        truth.went(q, None if tcp is None else tcp.to_matrix())
        return reply

    return answer, world, fakes


if __name__ == "__main__":
    sys.exit(main())
