// 누름 (0005의 3): 백엔드의 답을 그대로 돌려주고, 닿지 않거나 받지 않으면 넘기지 않은 답을 만든다.

import { expect, test } from "vitest";

import { press, type Fetcher } from "../src";

function reply(status: number, body: unknown): Fetcher {
  return () => Promise.resolve(new Response(JSON.stringify(body), { status }));
}

test("the backend reply comes back as it is", async () => {
  const sent: { input: string; body: unknown }[] = [];
  const fetcher: Fetcher = (input, init) => {
    sent.push({ input, body: JSON.parse(String(init.body)) });
    return reply(409, { forwarded: false, why: "그사이 잠금이 바뀌었어요" })(input, init);
  };
  const r = await press("/api/press/unlock", { screen: "phone" }, fetcher);
  expect(r).toEqual({ forwarded: false, why: "그사이 잠금이 바뀌었어요" });
  expect(sent).toEqual([{ input: "/api/press/unlock", body: { screen: "phone" } }]);
});

test("a refused or lost press is not forwarded", async () => {
  expect(await press("/api/press/stop", {}, reply(403, { detail: "x" }))).toEqual({
    forwarded: false,
    why: "백엔드가 받지 않았어요 (403)",
  });
  const lost: Fetcher = () => Promise.reject(new TypeError("network"));
  expect(await press("/api/press/stop", {}, lost)).toEqual({
    forwarded: false,
    why: "백엔드에 닿지 않았어요",
  });
});
