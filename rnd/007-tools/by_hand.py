"""곁(Claude)이 한 동작씩 직접 모는 판 (갈래 007, 2026-12-28 밤, 사용자가 낸 방법).

미리 짠 프로그램이 혼자 돌면 못 본 일이 생길 때마다 멈춰 사람을 불렀다. 여기서는 곁이 파이썬 칸을 하나씩 보내고, 판 안에서 그대로 돌린 결과와
그 자리의 장을 보고 다음 칸을 정한다. 같은 도구로 견준 시험에서 미리 쓴 프로그램은 50번 가운데 12번, 부를 때마다 보고 정하면 28번 되었다
(arXiv 2609.39018, 시뮬레이션). 판 프로그램이 하던 일(찾기, 집기, 밀기, 놓기)은 그대로 부를 수 있는 도구로 남는다.

- 칸 하나: 판 폴더 tool/hand/의 `NNN.py`를 차례로 돌린다. 끝나면 `NNN.out`(나온 글)과 `NNN.json`(앞뒤의 팔 상태, 보낸 물음과 답, 걸린 시간,
  틀어진 까닭)을 남긴다. 이름은 칸 사이에 남는다. 팔이 움직인 칸 뒤에는 장을 한 장 찍어 `NNN.jpg`로 남긴다 (깊이는 `NNN.npz`).
- 이 기록이 가르칠 데이터다: 본 것(앞 칸의 장, 상태) → 한 것(물음) → 된 것(답, 다음 장).
- 안전은 그대로다: 물음은 모두 로봇 모듈의 장면 검사와 지킴이를 지나간다. 사람을 부르는 잠금은 걸지 않는다 (`no_person`): 막히면 틀어진 까닭을
  곁에 돌려주고 그 자리에 선다.
- 오래 말이 없으면 (`IDLE_S`) 손이 비었을 때만 쉬러 간다. 다음에 움직일 때 스스로 일어난다.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from horilab_msgs import Pose
from horilab_robot import (
    Blocked,
    Grip,
    GuardedLine,
    Line,
    Margin,
    PathTo,
    Refused,
    Rest,
    Wake,
)
from horilab_runtime import Interrupted

F = NDArray[np.float64]
MM = 1e-3
POLL_S = 0.05
IDLE_S = 150.0
"""이만큼 칸이 없으면 쉬러 간다 [s]: 서 있는 시간이 팔을 가장 많이 달군다"""
GRID_PX = 100
MOVES = (PathTo, Line, GuardedLine, Grip, Wake, Rest)


@dataclass
class View:
    """장 하나: 색, 깊이 [m], 카메라의 K와 자리(책상 좌표 [m])."""

    image: NDArray[np.uint8]
    depth: NDArray[np.float32]
    K: F
    T: F
    file: str = ""

    def at(self, u: float, v: float, r: int = 4) -> F | None:
        """그림의 점 (u, v)이 책상 좌표로 어디인가 [mm]. 둘레 r px의 가운데 깊이로 셈한다. 깊이가 없으면 None이다."""
        x, y = round(u), round(v)
        patch = self.depth[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1]
        good = patch[np.isfinite(patch) & (patch > 0)]
        if good.size == 0:
            return None
        z = float(np.median(good))
        p = np.array(
            [(u - self.K[0, 2]) * z / self.K[0, 0], (v - self.K[1, 2]) * z / self.K[1, 1], z, 1.0]
        )
        return np.round((self.T @ p)[:3] / MM, 1)

    def px(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """책상 좌표 [mm]의 점이 그림의 어디인가."""
        p = np.linalg.inv(self.T) @ np.array([x * MM, y * MM, z * MM, 1.0])
        if p[2] <= 0:
            return None
        return (
            float(self.K[0, 0] * p[0] / p[2] + self.K[0, 2]),
            float(self.K[1, 1] * p[1] / p[2] + self.K[1, 2]),
        )

    def top(self, x: float, y: float, r_mm: float = 60.0) -> tuple[float, float, float] | None:
        """그 자리 둘레 r_mm 안에서 가장 높은 것의 (x, y, z) [mm]: 위 1 %의 가운데."""
        p = self.cloud()
        near = p[np.hypot(p[:, 0] - x, p[:, 1] - y) < r_mm]
        if len(near) < 50:
            return None
        high = near[near[:, 2] >= np.quantile(near[:, 2], 0.99)]
        a, b, c = np.median(high, axis=0)
        return round(float(a), 1), round(float(b), 1), round(float(c), 1)

    def cloud(self, every: int = 2) -> F:
        """깊이 점들 [mm, 책상 좌표]."""
        d = self.depth[::every, ::every]
        v, u = np.nonzero(np.isfinite(d) & (d > 0))
        z = d[v, u].astype(float)
        x = (u * every - self.K[0, 2]) * z / self.K[0, 0]
        y = (v * every - self.K[1, 2]) * z / self.K[1, 1]
        return (self.T[:3, :3] @ np.stack([x, y, z]) + self.T[:3, 3:4]).T / MM

    def save(self, file: Path, zoom: tuple[float, float, float] | None = None) -> str:
        """그림에 눈금(px)을 그려 남긴다. zoom=(u, v, 한 변 px)이면 그 둘레만 크게."""
        picture = np.array(self.image)
        h, w = picture.shape[:2]
        for u in range(GRID_PX, w, GRID_PX):
            cv2.line(picture, (u, 0), (u, h), (90, 90, 90), 1)
            cv2.putText(picture, str(u), (u + 2, 12), 0, 0.42, (0, 255, 255), 1)
        for v in range(GRID_PX, h, GRID_PX):
            cv2.line(picture, (0, v), (w, v), (90, 90, 90), 1)
            cv2.putText(picture, str(v), (2, v - 3), 0, 0.42, (0, 255, 255), 1)
        if zoom is not None:
            u, v, side = zoom
            x0, y0 = max(int(u - side / 2), 0), max(int(v - side / 2), 0)
            part = picture[y0 : y0 + int(side), x0 : x0 + int(side)]
            scale = 800 / max(part.shape[:2])
            picture = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            file.write_bytes(data.tobytes())
        self.file = str(file)
        return self.file


class Tee(io.TextIOBase):
    """나온 글을 판의 기록과 칸의 글에 같이 쓴다."""

    def __init__(self, out: Any) -> None:
        self.out, self.kept = out, io.StringIO()

    def write(self, text: str) -> int:
        self.out.write(text)
        self.kept.write(text)
        return len(text)

    def flush(self) -> None:
        self.out.flush()


class Hands:
    """칸을 돌리는 고리와, 칸에서 부르는 짧은 말들. tool은 `push_tower.ToolArm`, stand는 통의 손(`tool_stand.Stand`)이다."""

    def __init__(
        self,
        tool: Any,
        folder: Path,
        names: Callable[[], dict[str, Any]],
        wake: Callable[[], object],
        quit: Callable[[], bool],
    ) -> None:
        self.tool = tool
        self.folder = folder
        self.names = names
        self.wake = wake
        self.quit = quit
        self.n = 0
        self.asked: list[dict[str, Any]] = []
        """이 칸에서 로봇에 보낸 물음과 답"""
        self.moved = False
        self.done = False
        self.view: View | None = None
        self.env: dict[str, Any] = {}

    # ---- 고리 ----

    def loop(self) -> None:
        """칸이 오는 대로 돌린다. `end()`를 부르거나 끄기 신호가 오면 끝난다."""
        tool = self.tool
        self.folder.mkdir(parents=True, exist_ok=True)
        self.env = {**self.names(), **self.words()}
        tool.note("손: 준비됐다, 칸을 기다린다")
        last = time.monotonic()
        with self.no_person(), self.heard():
            while not self.done:
                if self.quit():
                    raise Interrupted("끄기 신호")
                file = self.folder / f"{self.n + 1:03d}.py"
                if file.exists():
                    self.n += 1
                    self.cell(file)
                    last = time.monotonic()
                elif time.monotonic() - last > IDLE_S and self.can_rest():
                    tool.note("손: 오래 칸이 없다: 쉬러 간다")
                    self.quietly(self.rest)
                    last = math.inf
                else:
                    time.sleep(POLL_S)
        tool.note("손: 끝낸다")

    def cell(self, file: Path) -> None:
        """칸 하나를 돌리고 기록을 남긴다. 틀어져도 고리는 이어 간다."""
        n, t0 = f"{self.n:03d}", time.monotonic()
        self.asked, self.moved = [], False
        row: dict[str, Any] = {"n": self.n, "t": round(time.time(), 2), "before": self.state()}
        tee, error = Tee(sys.stdout), None
        with contextlib.redirect_stdout(tee):
            try:
                exec(compile(file.read_text(encoding="utf-8-sig"), str(file), "exec"), self.env)
            except Interrupted:
                raise
            except Exception as e:
                error = f"{type(e).__name__} {e}"
                where = traceback.extract_tb(e.__traceback__)
                lines = [f"{f.name}:{f.lineno}" for f in where[1:]]
                print(f"!! 틀어졌다: {error}\n   ({' > '.join(lines[-6:])})")
            if self.moved:
                self.quietly(lambda: self.look(show=False))
            print(self.told())
        row |= {
            "after": self.state(),
            "asked": self.asked,
            "error": error,
            "took_s": round(time.monotonic() - t0, 2),
            "view": None if self.view is None else Path(self.view.file).name,
        }
        (self.folder / f"{n}.out").write_text(tee.kept.getvalue(), encoding="utf-8")
        done = self.folder / f"{n}.tmp"
        done.write_text(json.dumps(row, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        done.replace(self.folder / f"{n}.json")  # 이것이 생기면 칸이 끝난 것이다

    def quietly(self, do: Callable[[], object]) -> None:
        try:
            do()
        except Interrupted:
            raise
        except Exception as error:
            print(f"!! {type(error).__name__} {error}")

    @contextlib.contextmanager
    def no_person(self) -> Iterator[None]:
        """사람을 부르는 길을 막는다: 도구를 건네거나 사람을 기다리는 대신 틀어진 까닭을 곁에 돌려준다. 물음도 기다리지 않는다."""
        tool, kept = self.tool, self.tool.desk.wait_s

        def refuse(*_: object, **__: object) -> None:
            raise Refused(
                Rest(), "by_hand", "사람을 부르지 않는다: 도구는 손에 있다, 다음 칸에서 정한다"
            )

        tool.hand_over = tool.unlock = tool.all_clear = refuse
        tool.desk.wait_s = 0.0
        try:
            yield
        finally:
            for name in ("hand_over", "unlock", "all_clear"):
                tool.__dict__.pop(name, None)
            tool.desk.wait_s = kept

    @contextlib.contextmanager
    def heard(self) -> Iterator[None]:
        """로봇에 보낸 물음과 답을 적는다. 움직이는 물음이면 먼저 일어난다."""
        bot, answer = self.tool.bot, self.tool.bot.answer
        waking = False

        def respond(q: Any) -> Any:
            nonlocal waking
            if isinstance(q, PathTo | Line | GuardedLine) and self.phase() == "off" and not waking:
                waking = True
                try:
                    self.wake()
                finally:
                    waking = False
            if not isinstance(q, MOVES):
                return answer(q)
            self.moved = True
            row: dict[str, Any] = {"t": round(time.time(), 2), "ask": type(q).__name__}
            row |= q.model_dump(mode="json", exclude_defaults=True)
            self.asked.append(row)
            try:
                r = answer(q)
            except Exception as error:
                row["why"] = f"{type(error).__name__} {error}"
                raise
            finally:
                row["took_s"] = round(time.time() - row["t"], 2)
            row["answer"] = r.model_dump(mode="json") if hasattr(r, "model_dump") else str(r)
            return r

        bot.answer = respond
        try:
            yield
        finally:
            bot.answer = answer

    # ---- 팔의 상태 ----

    def phase(self) -> str:
        state = self.tool.robot.state
        return "off" if state is None or state.controller is None else str(state.controller.phase)

    def tcp(self) -> F:
        """지금 끝점 자세 (책상 좌표 [m])."""
        holder = self.tool.holder
        return self.tool.robot_tcp() if holder is None else holder.tcp()

    def said(self, T: F) -> Any:
        holder = self.tool.holder
        return Pose.from_matrix(T) if holder is None else holder.said(T)

    def state(self) -> dict[str, Any]:
        c = self.tool.robot.state.controller
        T, g = self.tcp(), c.gripper
        down = math.degrees(math.acos(float(np.clip(-T[2, 2], -1, 1))))
        return {
            "phase": str(c.phase),
            "q": [round(float(v), 2) for v in c.q_deg],
            "xyz": np.round(T[:3, 3] / MM, 1).tolist(),
            "axis": np.round(T[:3, 2], 3).tolist(),
            "wide": np.round(T[:3, 0], 3).tolist(),
            "tilt": round(down, 1),
            "width": None if g is None else round(float(g.width_mm), 1),
            "held": None if g is None or g.held is None else str(g.held)[:120],
            "temp": [None if t is None else round(float(t)) for t in c.temp_c]
            + [None if g is None or g.temp_c is None else round(float(g.temp_c))],
            "load": [None if v is None else round(float(v), 1) for v in c.load_percent or []],
            "tool": {"on": self.tool.on, "holding": self.tool.holding},
        }

    def told(self) -> str:
        s = self.state()
        return (
            f"[손] 끝점 {s['xyz']} 기움 {s['tilt']}° 축 {s['axis']} 폭 {s['width']} 쥠 {s['held'] is not None}"
            f" | J {s['q']} | {s['temp']} °C | 도구 {s['tool']}"
            + ("" if self.view is None else f"\n[장] {self.view.file}")
        )

    def can_rest(self) -> bool:
        s = self.state()
        return self.phase() != "off" and s["held"] is None and not s["tool"]["on"]

    # ---- 칸에서 부르는 말 ----

    def words(self) -> dict[str, Any]:
        """칸의 이름들. 자리는 모두 책상 좌표 [mm], 각은 [°]다."""
        return {
            "hands": self,
            "h": self.tool.holder,
            "look": self.look,
            "now": lambda: print(self.told()),
            "by": self.by,
            "along": self.along,
            "to": self.to,
            "joints": self.joints,
            "spin": self.spin,
            "feel": self.feel,
            "grip": self.grip,
            "spread": self.spread,
            "rest": self.rest,
            "end": self.end,
            "math": math,
            "cv2": cv2,
            "time": time,
            "Path": Path,
        }

    def look(
        self,
        us: float | None = None,
        zoom: tuple[float, float, float] | None = None,
        name: str = "",
        show: bool = True,
    ) -> View:
        """선 자리에서 한 장 찍는다. 그림에는 100 px 눈금이 있다. us는 노출 [µs]."""
        tool, holder = self.tool, self.tool.holder
        tool.settle()
        if us is not None:
            tool.expose(us)
        tag = f"{self.n:03d}{'-' + name if name else ''}"
        k = 1
        while (self.folder / f"{tag}{'' if k == 1 else f'-{k}'}.jpg").exists():
            k += 1
        tag += "" if k == 1 else f"-{k}"
        shots = tool.sight.shots(3, f"tool/hand/{tag}")
        stack = np.stack([np.asarray(d, np.float32) for d in shots.depths])
        stack[stack <= 0] = np.nan
        with warnings.catch_warnings():  # 석 장 다 못 읽은 화소는 빈칸으로 둔다
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nanmedian(stack, axis=0).astype(np.float32)
        T = np.array(shots.T_cam) if holder is None else holder.desk(np.array(shots.T_cam))
        self.view = View(np.array(shots.images[-1]), depth, np.array(shots.K), T)
        self.view.save(self.folder / f"{tag}.jpg", zoom)
        np.savez_compressed(
            self.folder / f"{tag}.npz",
            depth_mm=np.nan_to_num(depth * 1e3).astype(np.uint16),
            K=self.view.K,
            T=T,
            q=np.array(self.state()["q"]),
        )
        if show:
            print(f"[장] {self.view.file}")
        return self.view

    def line(self, T: F, v: float, margins: Sequence[Margin] = (), back: bool = True) -> None:
        here = self.said(self.tcp())
        self.tool.ask(
            Line(
                to=self.said(T),
                speed_mm_s=v,
                margins=list(margins),
                exit_to=here if back else None,
            )
        )

    def by(self, dx: float = 0, dy: float = 0, dz: float = 0, v: float = 60, **more: Any) -> None:
        """지금 자세 그대로 책상 좌표로 그만큼 곧게."""
        T = self.tcp()
        T[:3, 3] += np.array([dx, dy, dz]) * MM
        self.line(T, v, **more)

    def along(self, mm: float, v: float = 40, **more: Any) -> None:
        """손이 보는 쪽(도구 축)으로 mm만큼. 음수면 물러난다."""
        T = self.tcp()
        T[:3, 3] += T[:3, 2] * mm * MM
        self.line(T, v, **more)

    def feel(
        self,
        mm: float = 0,
        dx: float = 0,
        dy: float = 0,
        dz: float = 0,
        load: float = 6.0,
        v: float = 10,
    ) -> Any:
        """닿으면 서는 직선: 축으로 mm이나 책상 좌표로 (dx, dy, dz). 부하가 load % 바뀌면 선다. 선 자리까지 남은 거리를 말한다."""
        T, here = self.tcp(), self.said(self.tcp())
        T[:3, 3] += T[:3, 2] * mm * MM + np.array([dx, dy, dz]) * MM
        g = self.tool.ask(
            GuardedLine(to=self.said(T), speed_mm_s=v, load_change_percent=load, exit_to=here)
        )
        short = float(np.linalg.norm(T[:3, 3] - self.tcp()[:3, 3])) / MM
        print(
            f"[닿기] {'섰다' if g.tripped else '끝까지 갔다'}: {short:.1f} mm 남음, 부하 {g.load_change_percent}"
        )
        return g

    def joints(self, *q: Any) -> None:
        """그 관절 각으로 길을 찾아 간다."""
        self.tool.path_to([float(v) for v in (q[0] if len(q) == 1 else q)])

    def spin(self, j6: float) -> None:
        """손목(J6)만 그 각으로."""
        q = [float(v) for v in self.tool.robot.state.controller.q_deg]
        self.tool.path_to([*q[:5], float(j6)])

    def to(
        self,
        x: float,
        y: float,
        z: float,
        axis: Sequence[float] | None = None,
        wide: Sequence[float] | None = None,
        turn: float = 0.0,
        go: bool = True,
    ) -> list[float] | None:
        """끝점을 책상 좌표 (x, y, z)로, 길을 찾아 간다. axis는 손이 보는 쪽, wide는 손가락이 벌어지는 쪽이다 (없으면 지금 것). turn은 축
        둘레로 더 돌리는 각. go가 거짓이면 관절 각만 낸다."""
        T = self.tcp()
        a = T[:3, 2] if axis is None else np.asarray(axis, float)
        a = a / np.linalg.norm(a)
        b = T[:3, 0] if wide is None else np.asarray(wide, float)
        b = b - a * float(a @ b)
        b = b / np.linalg.norm(b)
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        side = np.cross(a, b)
        b = b * c + side * s
        T[:3, 0], T[:3, 1], T[:3, 2] = b, np.cross(a, b), a
        T[:3, 3] = np.array([x, y, z]) * MM
        near = [float(v) for v in self.tool.robot.state.controller.q_deg]
        q = self.tool.holder.joints_for(T, near)
        if q is None:
            raise ValueError(f"그 자세의 풀이가 없다: ({x}, {y}, {z}) 축 {np.round(a, 2)}")
        print(f"[풀이] {[round(v, 1) for v in q]}")
        if go:
            self.tool.path_to(q)
        return q

    def grip(self, width: float) -> Any:
        """손가락을 그 폭으로 [mm]. 도구를 물고 있으면 놓게 된다: 통 속이거나 책상에 닿았을 때만 한다."""
        tool = self.tool
        tool.caught = True
        try:
            r = tool.ask(Grip(action="move", width_mm=float(width)))
        finally:
            tool.caught = False
        if tool.on or tool.holding:
            tool.forget()
        return r

    def spread(self, width: float = 30.0) -> Any:
        """홈 속의 손가락을 벌려 문다."""
        self.tool.on = True
        r = self.tool.ask(Grip(action="expand", width_mm=float(width)))
        print(f"[벌림] 쥠 {r.holding}, 폭 {r.width_mm:.1f} mm")
        if not r.holding:
            self.tool.on = False
        return r

    def rest(self) -> None:
        """쉬는 자세로 가 토크를 끈다. 손이 비었을 때만 된다."""
        if not self.can_rest():
            raise Blocked(Rest(), "손에 무엇이 있거나 이미 쉬고 있다")
        self.tool.ask(Rest())

    def end(self) -> None:
        """고리를 끝낸다: 판이 쉬는 자세로 가 끝난다."""
        self.done = True
