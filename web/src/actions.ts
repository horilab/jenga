// 화면의 누름 (0005의 3): 누름 하나가 백엔드 요청 하나다. 시험은 가짜를 준다.

import { press, type LockRef, type PressReply, type ScreenKind } from "@horilab/web";

export interface Actions {
  stop(screen: ScreenKind): Promise<PressReply>;
  /** 화면이 본 잠금을 싣는다: 백엔드는 지금 잠금과 같을 때만 넘긴다 */
  unlock(screen: ScreenKind, lock: LockRef): Promise<PressReply>;
}

export const backend: Actions = {
  stop: (screen) => press("/api/press/stop", { screen }),
  unlock: (screen, lock) => press("/api/press/unlock", { screen, lock }),
};
