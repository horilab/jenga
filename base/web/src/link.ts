// 백엔드와의 연결 (jenga 0005의 4): 웹소켓 하나로 몫을 받는다. 붙으면 지금 상태 전부(full), 그 뒤 바뀐 몫(part),
// 보낼 것이 없으면 0.5초마다 살아 있다는 표시(tick)가 온다.
// - 1초 넘게 아무것도 오지 않으면 stale이다: 화면은 흐리게 하고 단추를 막는다.
// - stale이 3초 더 가면 연결을 끊고 다시 붙는다 (폰이 잠든 뒤처럼 닫힘을 모르는 연결).
// - 끊기면 3초 뒤 다시 붙고, 다시 붙으면 전부 다시 받는다.

import type { Full, Part, Tick } from "./api";

export type ServerMessage = Full | Part | Tick;
export type LinkState = "connecting" | "live" | "stale" | "closed";

/** 이보다 오래 아무것도 받지 못하면 stale이다 [ms] */
export const STALE_MS = 1000;
/** 끊긴 뒤 다시 붙기까지, 또 stale이 이만큼 더 가면 끊는다 [ms] */
export const RETRY_MS = 3000;
/** stale을 보는 간격 [ms] */
const CHECK_MS = 250;

export interface LinkHandlers {
  message(message: ServerMessage): void;
  state(state: LinkState): void;
}

export interface LinkOptions {
  staleMs?: number;
  retryMs?: number;
  /** 시험에서 가짜 소켓을 준다 */
  socket?: (url: string) => WebSocket;
  now?: () => number;
}

export interface Link {
  close(): void;
}

/** 이 화면을 낸 백엔드의 웹소켓 주소 (HTTPS면 WSS). */
export function wsUrl(path: string, location: Pick<Location, "protocol" | "host">): string {
  return `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}${path}`;
}

export function openLink(url: string, on: LinkHandlers, options: LinkOptions = {}): Link {
  const staleMs = options.staleMs ?? STALE_MS;
  const retryMs = options.retryMs ?? RETRY_MS;
  const socket = options.socket ?? ((u: string) => new WebSocket(u));
  const now = options.now ?? (() => performance.now());
  let ws: WebSocket | undefined;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let state: LinkState | undefined;
  let last = 0;
  let ended = false;

  const set = (next: LinkState) => {
    if (next === state) return;
    state = next;
    on.state(next);
  };

  const open = () => {
    set("connecting");
    const next = socket(url);
    ws = next;
    next.onmessage = (event: MessageEvent<unknown>) => {
      if (typeof event.data !== "string") return;
      let message: ServerMessage;
      try {
        message = JSON.parse(event.data) as ServerMessage;
      } catch {
        return;
      }
      last = now();
      set("live");
      on.message(message);
    };
    next.onclose = () => {
      if (ended || ws !== next) return;
      set("closed");
      retry = setTimeout(open, retryMs);
    };
  };

  const checker = setInterval(() => {
    const quiet = now() - last;
    if (state === "live" && quiet > staleMs) set("stale");
    else if (state === "stale" && quiet > staleMs + retryMs) ws?.close();
  }, CHECK_MS);
  open();

  return {
    close() {
      ended = true;
      clearTimeout(retry);
      clearInterval(checker);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
    },
  };
}
