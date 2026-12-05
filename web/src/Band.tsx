// 맨 위 띠 (0005의 2): 연결, 팔 잠김, 정지 길. 띠의 "팔 잠김"은 게임의 생각이 아니라 컨트롤러 상태다
// (horibot 0046의 8). 정지 길(화면 → 백엔드 → 로봇 쪽)이 끊기면 아래에 빨간 띠를 띄운다 (0005의 6).

import { Chip, type LinkState, type RobotView } from "@horilab/web";

import { stopPathAlive } from "./store";

const LINK: Record<LinkState, { tone: "ok" | "off" | "bad"; text: string }> = {
  live: { tone: "ok", text: "연결" },
  connecting: { tone: "off", text: "붙는 중" },
  stale: { tone: "bad", text: "연결 늦음" },
  closed: { tone: "bad", text: "연결 끊김" },
};

export function Band({ link, robot }: { link: LinkState; robot: RobotView | undefined }) {
  const alive = stopPathAlive(link, robot);
  return (
    <>
      <header className="flex flex-wrap items-center gap-1.5 border-b border-line bg-surface px-3 py-2.5">
        <b className="mr-auto text-[15px]">젠가</b>
        {robot?.kind === "demo" ? <Chip tone="off">흉내 로봇</Chip> : null}
        <Chip tone={LINK[link].tone}>{LINK[link].text}</Chip>
        {robot?.stopped ? <Chip tone="bad">로봇 섬</Chip> : null}
        <Chip tone={robot?.lock ? "lock" : "off"}>{robot?.lock ? "팔 잠김" : "팔 풀림"}</Chip>
        <Chip tone={alive ? "ok" : "bad"}>{alive ? "정지 길" : "정지 길 끊김"}</Chip>
      </header>
      {alive ? null : (
        <p
          role="alert"
          className="m-0 bg-danger px-3 py-2 text-[13px] font-semibold text-on-danger"
        >
          화면의 정지가 로봇에 닿지 않을 수 있어요: 펜던트의 정지로 세워 주세요
        </p>
      )}
    </>
  );
}
