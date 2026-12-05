// 백엔드와의 연결 (0005의 4): 받으면 live, 1초 조용하면 stale, stale이 더 가면 끊고 다시 붙는다.

import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { openLink, RETRY_MS, STALE_MS, wsUrl, type LinkState, type ServerMessage } from "../src";

class FakeSocket {
  onmessage: ((event: MessageEvent<unknown>) => void) | null = null;
  onclose: (() => void) | null = null;
  closed = false;
  constructor(readonly url: string) {}
  close() {
    this.closed = true;
    this.onclose?.();
  }
  send(text: string) {
    this.onmessage?.({ data: text } as MessageEvent<unknown>);
  }
}

let sockets: FakeSocket[];
let states: LinkState[];
let messages: ServerMessage[];

beforeEach(() => {
  vi.useFakeTimers();
  sockets = [];
  states = [];
  messages = [];
});

afterEach(() => {
  vi.useRealTimers();
});

function open() {
  return openLink(
    "ws://screen/api/ws",
    { message: (m) => messages.push(m), state: (s) => states.push(s) },
    {
      socket: (url) => {
        const s = new FakeSocket(url);
        sockets.push(s);
        return s as unknown as WebSocket;
      },
      now: () => Date.now(),
    },
  );
}

test("messages make the link live and silence makes it stale", () => {
  const link = open();
  expect(states).toEqual(["connecting"]);
  sockets[0]!.send(JSON.stringify({ kind: "full", parts: { robot: null }, t: 5 }));
  expect(states).toEqual(["connecting", "live"]);
  expect(messages).toEqual([{ kind: "full", parts: { robot: null }, t: 5 }]);

  vi.advanceTimersByTime(STALE_MS + 300);
  expect(states.at(-1)).toBe("stale");
  sockets[0]!.send(JSON.stringify({ kind: "tick", t: 6 }));
  expect(states.at(-1)).toBe("live");
  link.close();
});

test("a long stale link is dropped and opened again", () => {
  const link = open();
  sockets[0]!.send(JSON.stringify({ kind: "tick", t: 1 }));
  vi.advanceTimersByTime(STALE_MS + RETRY_MS + 300);
  expect(sockets[0]!.closed).toBe(true);
  expect(states).toEqual(["connecting", "live", "stale", "closed"]);
  vi.advanceTimersByTime(RETRY_MS);
  expect(sockets).toHaveLength(2);
  expect(states.at(-1)).toBe("connecting");
  link.close();
});

test("closing stops reconnecting", () => {
  const link = open();
  link.close();
  vi.advanceTimersByTime(RETRY_MS * 3);
  expect(sockets).toHaveLength(1);
});

test("the websocket address follows the page", () => {
  expect(wsUrl("/api/ws", { protocol: "https:", host: "pc.home.example:8700" })).toBe(
    "wss://pc.home.example:8700/api/ws",
  );
  expect(wsUrl("/api/ws", { protocol: "http:", host: "127.0.0.1:8700" })).toBe(
    "ws://127.0.0.1:8700/api/ws",
  );
});
