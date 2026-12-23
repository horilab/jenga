"""돌림판 서보의 이득 고르기 (갈래 006, 2026-12-23 실물에서 쓴 그대로). 떨리던 구간(40 ~ 130도)을 P와 D를 바꿔 가며 오가고,
가장 덜 떨리는 값으로 한 바퀴와 90도 넷을 돈다. 고른 값은 first_turn.py의 GAINS다. hori3의 ~/turntable에서 돌린다.
사용자가 곁에서 "시작"이라고 한 뒤에만 돌린다.
"""

# ruff: noqa
import signal, statistics as st, sys

sys.path.insert(0, "/home/hori3/turntable")
import first_turn as f

ZERO = 2527
D_GAIN, P_GAIN = (80, 2), (84, 2)


def quit_(*_):
    raise f.Stopped("신호를 받음")


for s in (signal.SIGTERM, signal.SIGHUP):
    signal.signal(s, quit_)
b = f.Dynamixel()
t = f.Turntable(b)
rows = []


def go(name, to, acc, vel, cap=2.0):
    """to까지 간다. (끝난 때, 자리 흔들림, 전류 흔들림, 최대 전류, 선 뒤 어긋남)"""
    b.write(f.ACCEL, acc)
    b.write(f.VELOCITY, vel)
    goal = ZERO + round(to * f.TICKS / 360)
    b.write(f.GOAL, goal)
    t0 = b.now()
    n0 = len(rows)
    high = done = None
    last = (0.0, None)
    while True:
        c, p, w, now = (
            b.read(f.CURRENT),
            t.deg(b.read(f.POSITION)),
            t.deg(b.read(f.TRAJECTORY)),
            b.now() - t0,
        )
        rows.append((name, now, p, w, c))
        high = (now if high is None else high) if abs(c) > 150 else None
        if last[1] is None or abs(p - last[1]) > 0.25:
            last = (now, p)
        if high is not None and now - high > 0.2:
            raise f.Stopped(f"{name}: {p:.1f}도에서 전류 {c} mA가 이어짐")
        if abs(p - w) > 8:
            raise f.Stopped(f"{name}: {p:.1f}도에서 처짐 {p - w:+.1f}도, 전류 {c}")
        if done is None and abs(w - t.deg(goal)) < 0.25:
            done = now
        if done is not None and now - done > 0.5:
            break
        if done is None and now - last[0] > 1.2 and abs(p - w) > 1.0:
            raise f.Stopped(f"{name}: {p:.1f}도에서 더 안 움직임, 전류 {c}")
        if now > 30:
            raise f.Stopped(f"{name}: 30초 넘음")
        b.wait(0.002)
    r = rows[n0:]
    run = [x for x in r if 0.6 < x[1] < done - 0.4] or r
    e = [x[2] - x[3] for x in run]
    k = 9
    e = [v - st.fmean(e[max(0, i - k) : i + k + 1]) for i, v in enumerate(e)]
    c = [x[4] for x in run]
    c2 = [v - st.fmean(c[max(0, i - k) : i + k + 1]) for i, v in enumerate(c)]
    return done, st.pstdev(e), st.pstdev(c2), max(abs(v) for v in c), t.deg(b.read(f.POSITION)) - to


end = "끝까지 갔다"
try:
    t.start()
    t.home = ZERO
    now = t.deg(b.read(f.POSITION))
    base = 360 * round((now - 130) / 360)
    print("처음", round(now, 1))
    b.write(P_GAIN, 600)
    b.write(D_GAIN, 300)
    print("가운데로", *[round(v, 3) for v in go("가운데로", base + 130, 2, 15)])
    best = None
    for P, D in ((600, 300), (600, 900), (1000, 600), (1000, 1800)):
        b.write(P_GAIN, P)
        b.write(D_GAIN, D)
        a = go(f"P{P} D{D} 뒤로", base + 40, 2, 15)
        c = go(f"P{P} D{D} 앞으로", base + 130, 2, 15)
        s = max(a[1], c[1])
        print(
            f"P{P} D{D}: 자리 흔들림 {a[1]:.3f} {c[1]:.3f} 도, 전류 흔들림 {a[2]:.1f} {c[2]:.1f} mA, 최대 {a[3]} {c[3]} mA, 선 뒤 {a[4]:+.2f} {c[4]:+.2f} 도",
            flush=True,
        )
        if best is None or s < best[0]:
            best = (s, P, D)
    _, P, D = best
    b.write(P_GAIN, P)
    b.write(D_GAIN, D)
    print("고른 값", P, D)
    r = go("한 바퀴", base + 490, 2, 15)
    print("한 바퀴", *[round(v, 3) for v in r], flush=True)
    for k in range(4):
        print(
            "90도",
            k + 1,
            *[round(v, 3) for v in go(f"90도 {k + 1}", base + 490 - 90 * (k + 1), 4, 66)],
            flush=True,
        )
except f.Stopped as why:
    end = f"멈춤: {why}"
finally:
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    t.stop()
print(
    end,
    "· 힘",
    b.read(f.TORQUE),
    "· 자리",
    round(t.deg(b.read(f.POSITION)), 1),
    "· 온도",
    b.read(f.TEMPERATURE),
)
t.rows = rows
print("기록:", f.save(t))
