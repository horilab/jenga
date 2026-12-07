"""그래픽카드 차례의 "사람" (jenga 0010의 3): CVAT를 쓰는 중이면 학습을 비키게 하고 클릭 AI를 올린다.

- 쓰는 중: CVAT 서버 기록(docker logs)에 브라우저(User-Agent가 Mozilla/)가 낸 요청 가운데 사진 받기
  (/api/jobs/<번호>/data), 정답 읽기·저장(/api/jobs/<번호>/annotations), 클릭 AI(/api/lambda/), 사용 기록(/api/events)이
  idle_s(10분) 안에 있다. 파이프라인(cvat_sdk)과 권한 검사(OPA)의 요청은 세지 않는다. CVAT 화면은 열어만 두면 요청을
  내지 않는다: 자동 저장은 기본으로 꺼져 있고, 사용 기록은 사람이 움직였을 때만 보낸다 (CVAT v2.84.0 화면 코드).
- 클릭 AI를 올리고 내리는 것은 함수 컨테이너를 켜고 끄는 것이다 (docker start, stop). CVAT는 꺼진 동안에도 함수를
  목록에 보이고, 부르면 실패한다: 켜진 뒤(30초 안팎) 다시 누르면 된다.
- Docker가 꺼져 있으면 쓰는 중이 아니고, 켜고 끄기도 하지 않는다.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from horilab_archive.settings import Settings

SERVER = "cvat_server"
SAM = "nuclio-nuclio-pth-facebookresearch-sam-vit-h"
IDLE_S = 600.0
# docker logs --timestamps 줄: <시각> <nginx 접근 기록>. 브라우저가 낸, 사람이 쓰는 중임을 뜻하는 요청만
ACTIVITY = re.compile(
    r'^(\S+) .*"(?:GET|POST|PUT|PATCH) /api/(?:jobs/\d+/(?:data|annotations)|lambda/|events)[^"]*"'
    r' \d+ .*"Mozilla/'
)
# 창 없이 뜬 일꾼(윈도 pythonw)이 부르는 docker가 창을 띄우지 않게 한다
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

Run = Callable[..., subprocess.CompletedProcess[str]]


def stamp(text: str) -> float:
    """docker 기록의 시각(RFC 3339, 나노초까지)을 유닉스 초로."""
    head, _, rest = text.rstrip("Z").partition(".")
    return datetime.fromisoformat(f"{head}.{(rest + '000000')[:6]}+00:00").timestamp()


def last_activity(log: str) -> float | None:
    """서버 기록에서 사람이 쓰는 중임을 뜻하는 마지막 요청의 시각 (없으면 None)."""
    found = [stamp(m.group(1)) for line in log.splitlines() if (m := ACTIVITY.match(line))]
    return max(found) if found else None


class CvatUser:
    name = "cvat"

    def __init__(
        self,
        *,
        server: str = SERVER,
        sam: str = SAM,
        idle_s: float = IDLE_S,
        run: Run = subprocess.run,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.server, self.sam, self.idle_s = server, sam, idle_s
        self._run, self._clock = run, clock
        self.seen: float | None = None  # 사람이 쓴 마지막 시각 (유닉스 초)
        self._checked: float | None = None  # 서버 기록을 어디까지 읽었나

    def _docker(self, *args: str) -> str | None:
        try:
            done = self._run(
                ["docker", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
                creationflags=NO_WINDOW,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return (done.stdout or "") + (done.stderr or "") if done.returncode == 0 else None

    def wants(self) -> str | None:
        now = self._clock()
        since = self._checked if self._checked is not None else now - self.idle_s
        log = self._docker("logs", "--since", str(int(since) - 1), "--timestamps", self.server)
        if log is not None:
            self._checked = now
            found = last_activity(log)
            if found is not None and (self.seen is None or found > self.seen):
                self.seen = found
        if self.seen is not None and now - self.seen < self.idle_s:
            # 까닭은 쓰는 동안 같은 글이다: 일꾼은 까닭이 바뀔 때만 기록한다
            return "사람이 CVAT에서 고치는 중"
        return None

    def _running(self) -> bool | None:
        state = self._docker("inspect", "-f", "{{.State.Running}}", self.sam)
        return None if state is None else state.strip() == "true"

    def release(self) -> None:
        if self._running() is True:
            self._docker("stop", self.sam)

    def resume(self) -> None:
        if self._running() is False:
            self._docker("start", self.sam)


def make_user(settings: Settings) -> Any:
    """CVAT가 있는 PC(설정 파일에 CVAT_URL)만 "사람" 차례를 둔다."""
    if not settings.cvat.get("url"):
        return None
    return CvatUser(idle_s=float(settings.cvat.get("idle_s") or IDLE_S))
