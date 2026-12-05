// 누름 (jenga 0005의 3): 누름 하나가 REST 요청 하나다. 백엔드가 넘기지 않으면(같은 잠금이 아님 등) 까닭이 온다.

import type { PressBody, PressReply } from "./api";

/** 누른 화면: phone 좁은 배치, pc 넓은 배치 */
export type ScreenKind = PressBody["screen"];

export type Fetcher = (input: string, init: RequestInit) => Promise<Response>;

/** path에 body를 보내고 백엔드의 답을 받는다. 닿지 않았거나 받지 않았으면 넘기지 않은 답을 만든다. */
export async function press(path: string, body: unknown, fetcher?: Fetcher): Promise<PressReply> {
  const send: Fetcher = fetcher ?? ((input, init) => fetch(input, init));
  let response: Response;
  try {
    response = await send(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    return { forwarded: false, why: "백엔드에 닿지 않았어요" };
  }
  if (response.status === 200 || response.status === 409) {
    return (await response.json()) as PressReply;
  }
  return { forwarded: false, why: `백엔드가 받지 않았어요 (${response.status})` };
}
