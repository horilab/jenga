// 젠가 화면 (docs/decisions/0005-game-screen.md): 맨 위 띠, 할 일 카드, 3D 자리, 맨 아래 정지 줄. 넓으면 세 칸이다.
// 1초 넘게 상태를 받지 못하면 흐리게 하고 단추를 막는다. 정지는 막지 않는다 (닿지 않을 수 있다는 것은 띠가 알린다).

import { type LockRef, StopButton, SURE_STOP } from "@horilab/web";
import { useEffect } from "react";

import type { Actions } from "./actions";
import { Band } from "./Band";
import { useScreenKind } from "./layout";
import { RobotCard } from "./RobotCard";
import { robotOf, useScreen } from "./store";

/** 넘기지 못한 까닭을 보이는 시간 [ms] */
const NOTICE_MS = 4000;

export function App({ actions }: { actions: Actions }) {
  const link = useScreen((s) => s.link);
  const parts = useScreen((s) => s.parts);
  const notice = useScreen((s) => s.notice);
  const setNotice = useScreen((s) => s.setNotice);
  const screen = useScreenKind();
  const robot = robotOf(parts);
  const dim = link !== "live";

  useEffect(() => {
    if (notice === undefined) return;
    const timer = setTimeout(() => setNotice(undefined), NOTICE_MS);
    return () => clearTimeout(timer);
  }, [notice, setNotice]);

  const report = (reply: { forwarded: boolean; why: string }) => {
    setNotice(reply.forwarded ? undefined : reply.why);
  };
  const unlock = (lock: LockRef) => void actions.unlock(screen, lock).then(report);
  const stop = () => void actions.stop(screen).then(report);

  const card = (
    <div className="grid gap-2 p-3.5">
      <RobotCard robot={robot} disabled={dim} onUnlock={unlock} />
      {notice ? (
        <p role="status" className="m-0 text-[12px] text-warn">
          {notice}
        </p>
      ) : null}
    </div>
  );
  const twin = (
    <div className="flex min-h-[150px] flex-1 items-center justify-center border-t border-line bg-sunken text-[12px] text-mute">
      3D 자리 (0005의 7의 차례 3)
    </div>
  );

  return (
    <div className="flex min-h-dvh flex-col" data-screen={screen}>
      <Band link={link} robot={robot} />
      <main
        aria-busy={dim}
        className={`flex flex-1 flex-col transition-opacity ${dim ? "pointer-events-none opacity-45" : ""}`}
      >
        {screen === "pc" ? (
          <div className="grid flex-1 grid-cols-[300px_1fr_280px]">
            <aside className="border-r border-line bg-surface">{card}</aside>
            <div className="flex flex-col">{twin}</div>
            <aside className="border-l border-line bg-surface p-3.5 text-[12.5px]">
              <h4 className="m-0 mb-2 text-[12px] font-semibold text-mute">로봇</h4>
              <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
                <dt className="text-mute">이름</dt>
                <dd className="m-0">{robot?.name ?? "-"}</dd>
                <dt className="text-mute">모드</dt>
                <dd className="m-0">{robot?.mode ?? "-"}</dd>
                <dt className="text-mute">조종권</dt>
                <dd className="m-0">{robot?.control ?? "비어 있음"}</dd>
              </dl>
            </aside>
          </div>
        ) : (
          <div className="flex flex-1 flex-col bg-surface">
            {card}
            {twin}
          </div>
        )}
      </main>
      <footer className="grid gap-1 border-t border-line bg-surface px-3 pt-2.5 pb-2">
        <StopButton onStop={stop} />
        <p className="m-0 text-center text-[10.5px] text-mute">{SURE_STOP}</p>
      </footer>
    </div>
  );
}
