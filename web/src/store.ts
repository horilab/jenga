// 화면의 상태 (0005의 4): 백엔드가 민 몫과 연결 상태. 몫은 붙자마자 전부(full), 그 뒤 바뀐 것(part)으로 고친다.

import type { LinkState, RobotView, ServerMessage } from "@horilab/web";
import { create } from "zustand";

export interface ScreenState {
  link: LinkState;
  /** 몫 이름 → 값 (robot은 RobotView) */
  parts: Record<string, unknown>;
  /** 마지막 누름이 넘어가지 않은 까닭. 없으면 없다 */
  notice: string | undefined;
  apply(message: ServerMessage): void;
  setLink(link: LinkState): void;
  setNotice(notice: string | undefined): void;
}

export const useScreen = create<ScreenState>()((set) => ({
  link: "connecting",
  parts: {},
  notice: undefined,
  apply(message) {
    if (message.kind === "full") set({ parts: { ...message.parts } });
    else if (message.kind === "part")
      set((s) => ({ parts: { ...s.parts, [message.name]: message.value } }));
  },
  setLink(link) {
    set({ link });
  },
  setNotice(notice) {
    set({ notice });
  },
}));

/** 로봇 쪽 몫. 아직 받지 않았으면 없다. */
export function robotOf(parts: Record<string, unknown>): RobotView | undefined {
  return parts.robot as RobotView | undefined;
}

/** 화면의 정지가 로봇에 닿는 길(화면 → 백엔드 → 로봇 쪽)이 살아 있다 (0005의 6). */
export function stopPathAlive(link: LinkState, robot: RobotView | undefined): boolean {
  return link === "live" && robot !== undefined && robot.alive;
}
