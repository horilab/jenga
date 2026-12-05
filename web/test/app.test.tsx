// 젠가 화면의 틀 (0005의 2, 3, 6): 맨 위 띠, 잠금 카드와 잠금 풀기, 넘기지 못한 까닭, 상태가 늦으면 흐리게,
// 정지는 늘 누른다, 넓으면 세 칸.

import type { LockRef, PressReply, RobotView, ScreenKind } from "@horilab/web";
import { act, cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import type { Actions } from "../src/actions";
import { App } from "../src/App";
import { useScreen } from "../src/store";

const LOCKED: RobotView = {
  name: "demo",
  kind: "demo",
  alive: true,
  connected: true,
  lock: { reason: "블록 채우기", by: "흉내 게임", since_ms: 1200 },
  mode: "auto",
  control: "흉내 게임",
  stopped: null,
};

class FakeActions implements Actions {
  unlocks: [ScreenKind, LockRef][] = [];
  stops: ScreenKind[] = [];
  reply: PressReply = { forwarded: true, why: "" };
  unlock(screen: ScreenKind, lock: LockRef) {
    this.unlocks.push([screen, lock]);
    return Promise.resolve(this.reply);
  }
  stop(screen: ScreenKind) {
    this.stops.push(screen);
    return Promise.resolve(this.reply);
  }
}

function wide(matches: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
}

function show(robot: RobotView | undefined, link: "live" | "stale" = "live") {
  act(() => {
    useScreen.setState({ link, parts: robot ? { robot } : {}, notice: undefined });
  });
}

beforeEach(() => wide(false));
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("the band shows the link, the lock and the stop path", () => {
  render(<App actions={new FakeActions()} />);
  show(LOCKED);
  for (const text of ["연결", "팔 잠김", "정지 길", "흉내 로봇"]) {
    expect(screen.getByText(text)).toBeTruthy();
  }
  expect(screen.queryByRole("alert")).toBeNull();
});

test("unlock sends the lock the screen saw, and a refused press says why", async () => {
  const actions = new FakeActions();
  render(<App actions={actions} />);
  show(LOCKED);
  expect(screen.getByText("블록 채우기")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "잠금 풀기" }));
  expect(actions.unlocks).toEqual([["phone", { reason: "블록 채우기", since_ms: 1200 }]]);

  actions.reply = { forwarded: false, why: "그사이 잠금이 바뀌었어요" };
  await userEvent.click(screen.getByRole("button", { name: "잠금 풀기" }));
  expect((await screen.findByRole("status")).textContent).toBe("그사이 잠금이 바뀌었어요");
});

test("a stale screen is dimmed and its buttons are blocked, but stop still works", async () => {
  const actions = new FakeActions();
  render(<App actions={actions} />);
  show(LOCKED, "stale");
  expect(screen.getByRole("main").getAttribute("aria-busy")).toBe("true");
  expect(screen.getByRole("button", { name: "잠금 풀기" }).hasAttribute("disabled")).toBe(true);
  expect(screen.getByRole("alert").textContent).toContain("펜던트의 정지");
  await userEvent.click(screen.getByRole("button", { name: "정지" }));
  expect(actions.stops).toEqual(["phone"]);
});

test("a robot that is not reachable cuts the stop path", () => {
  render(<App actions={new FakeActions()} />);
  show({ ...LOCKED, alive: false });
  expect(screen.getByText("정지 길 끊김")).toBeTruthy();
  expect(screen.getByRole("alert")).toBeTruthy();
});

test("a stopped robot is shown on the card and the band", () => {
  render(<App actions={new FakeActions()} />);
  show({ ...LOCKED, lock: null, stopped: "정지 (젠가 화면 (PC))", control: null });
  expect(screen.getByText("로봇 섬")).toBeTruthy();
  expect(screen.getByText("로봇이 섰어요")).toBeTruthy();
  expect(screen.getByText("팔 풀림")).toBeTruthy();
});

test("a wide window gets the PC layout and presses say pc", async () => {
  wide(true);
  const actions = new FakeActions();
  const { container } = render(<App actions={actions} />);
  show(LOCKED);
  expect(container.querySelector("[data-screen]")?.getAttribute("data-screen")).toBe("pc");
  expect(screen.getByText("조종권")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "정지" }));
  expect(actions.stops).toEqual(["pc"]);
});
