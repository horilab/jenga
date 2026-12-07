"""그래픽카드 차례의 "사람": CVAT 서버 기록에서 브라우저 요청만 세고, 10분 조용하면 비키며, 클릭 AI를 켜고 끈다."""

import subprocess
from typing import Any

from horilab_annotate.gpu import SAM, CvatUser, last_activity, stamp

BROWSER = '"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/150.0"'
LOG = "\n".join(
    [
        f'2026-12-07T04:00:00.100000000Z 172.18.0.5 - horilab [07/Dec/2026:04:00:00 +0000] "GET /api/jobs/12/data?type=chunk&number=0 HTTP/1.1" 200 51 "-" {BROWSER}',
        f'2026-12-07T04:01:00.000000000Z 172.18.0.5 - horilab [07/Dec/2026:04:01:00 +0000] "GET /api/projects HTTP/1.1" 200 51 "-" {BROWSER}',
        '2026-12-07T04:02:00.000000000Z 172.18.0.5 - horilab [07/Dec/2026:04:02:00 +0000] "GET /api/jobs/12/annotations HTTP/1.1" 200 51 "-" "cvat_sdk/2.84.0"',
        '2026-12-07T04:03:00.000000000Z 172.18.0.7 - - [07/Dec/2026:04:03:00 +0000] "GET /api/auth/rules HTTP/1.1" 200 8203 "-" "Open Policy Agent/1.12.2 (linux, amd64)"',
        '2026-12-07T04:04:00.000000000Z [2026-12-07 04:04:00,388] INFO:     172.18.0.1:0 - "POST /api/events HTTP/1.0" 201 Created',
        f'2026-12-07T04:00:30.500000000Z 172.18.0.5 - horilab [07/Dec/2026:04:00:30 +0000] "POST /api/events HTTP/1.1" 201 2 "-" {BROWSER}',
    ]
)


def test_only_browser_requests_that_mean_annotating_count() -> None:
    assert last_activity(LOG) == stamp("2026-12-07T04:00:30.500000000Z")
    assert last_activity("\n".join(LOG.splitlines()[1:4])) is None


class FakeDocker:
    def __init__(self, log: str, running: bool) -> None:
        self.log, self.running = log, running
        self.calls: list[list[str]] = []

    def __call__(self, args: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(args[1:])
        if args[1] == "logs":
            return subprocess.CompletedProcess(args, 0, self.log, "")
        if args[1] == "inspect":
            return subprocess.CompletedProcess(args, 0, "true\n" if self.running else "false\n", "")
        self.running = args[1] == "start"
        return subprocess.CompletedProcess(args, 0, "", "")


def test_a_person_using_cvat_holds_the_card_for_ten_minutes() -> None:
    docker = FakeDocker(LOG, running=True)
    now = [stamp("2026-12-07T04:05:00Z")]
    user = CvatUser(run=docker, clock=lambda: now[0])
    assert user.wants() == "사람이 CVAT에서 고치는 중"
    # 다음에는 읽은 뒤의 기록만 읽는다. 쓰는 동안 까닭은 같은 글이라 일꾼 기록에 한 번만 남는다
    docker.log = ""
    now[0] += 300
    assert user.wants() == "사람이 CVAT에서 고치는 중"
    now[0] += 300
    assert user.wants() is None
    assert docker.calls[0][:2] == ["logs", "--since"]
    assert int(docker.calls[1][2]) == int(stamp("2026-12-07T04:05:00Z")) - 1


def test_the_click_ai_container_is_started_and_stopped_only_when_needed() -> None:
    docker = FakeDocker("", running=True)
    user = CvatUser(run=docker)
    user.resume()
    user.release()
    user.release()
    assert [c for c in docker.calls if c[0] in ("start", "stop")] == [["stop", SAM]]
    user.resume()
    assert docker.calls[-1] == ["start", SAM] and docker.running


def test_no_docker_means_nobody_is_using_cvat() -> None:
    def missing(*_: Any, **__: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("docker")

    user = CvatUser(run=missing)
    assert user.wants() is None
    user.release()
    user.resume()
