// 뽑은 파일이다. 고치지 않는다: 원본은 horilab_gateway의 모델이고, `uv run tools/schemas.py`로 다시 만든다.

/**
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "JsonValue".
 */
export type JsonValue = unknown;

export interface HorilabScreen {}
/**
 * 붙자마자 보내는 지금 상태 전부.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "Full".
 */
export interface Full {
  kind: "full";
  /**
   * 몫 이름 → 값 (`robot`은 `RobotView`). 응용이 제 몫을 더한다
   */
  parts: {
    [k: string]: JsonValue;
  };
  /**
   * 버스 시각 [ms]
   */
  t: number;
}
/**
 * 화면이 보고 누른 잠금: 같은 잠금인지는 까닭과 건 시각으로 가른다 (0005의 근거).
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "LockRef".
 */
export interface LockRef {
  reason: string;
  since_ms: number;
}
/**
 * 사람 확인 잠금 (horibot 0050의 7): 걸려 있을 때만 있다. 사람 쪽 신호로만 풀린다.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "LockView".
 */
export interface LockView {
  /**
   * 건 까닭 (사람이 읽는 글: 사람 차례, 블록 채우기)
   */
  reason: string;
  /**
   * 건 쪽 (사람이 읽는 이름)
   */
  by: string;
  /**
   * 건 때 [ms]: 버스 시각
   */
  since_ms: number;
}
/**
 * 바뀐 몫 하나: 가장 새 값이다 (느린 화면은 사이 값을 건너뛴다).
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "Part".
 */
export interface Part {
  kind: "part";
  name: string;
  value: JsonValue;
}
/**
 * 누름 기록 (`<응용>/screen/press`): 백엔드가 받은 누름마다 버스에 내고, 기록기가 판 기록에 남긴다 (0005의 3).
 * 누른 때는 봉투의 버스 시각이다.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "Press".
 */
export interface Press {
  /**
   * 누른 것 (stop, unlock …)
   */
  what: string;
  screen: "phone" | "pc";
  forwarded: boolean;
  /**
   * 넘기지 않은 까닭
   */
  why: string;
}
/**
 * 누름 하나의 몸.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "PressBody".
 */
export interface PressBody {
  screen: "phone" | "pc";
}
/**
 * 누름의 답.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "PressReply".
 */
export interface PressReply {
  /**
   * 로봇 쪽이나 게임에 넘겼다
   */
  forwarded: boolean;
  /**
   * 넘기지 않은 까닭 (사람이 읽는 글)
   */
  why: string;
}
/**
 * 화면이 보는 로봇 쪽 (0005의 2의 맨 위 띠). 컨트롤러 상태이지 게임의 생각이 아니다 (horibot 0046의 8).
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "RobotView".
 */
export interface RobotView {
  /**
   * 로봇 이름
   */
  name: string;
  kind: "demo" | "fake" | "robot";
  /**
   * 정지 길: 백엔드가 로봇 쪽과 이어져 있다. 거짓이면 화면의 정지가 로봇에 닿지 않는다
   */
  alive: boolean;
  /**
   * 로봇 쪽이 컨트롤러에 붙어 있다
   */
  connected: boolean;
  /**
   * 사람 확인 잠금. 풀려 있으면 없다
   */
  lock: LockView | null;
  /**
   * 컨트롤러 모드 (auto, manual …). 모르면 없다
   */
  mode: string | null;
  /**
   * 조종권을 쥔 쪽. 아무도 쥐지 않았으면 없다
   */
  control: string | null;
  /**
   * 섰으면 그 까닭 (사람이 읽는 글). 서 있지 않으면 없다
   */
  stopped: string | null;
}
/**
 * 살아 있다는 표시: 보낼 몫이 없을 때 0.5초마다. 화면은 1초 넘게 아무것도 받지 못하면 흐리게 하고 단추를 막는다.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "Tick".
 */
export interface Tick {
  kind: "tick";
  /**
   * 버스 시각 [ms]
   */
  t: number;
}
/**
 * 잠금 풀기: 화면이 본 잠금을 싣는다. 백엔드는 지금 잠금과 같을 때만 사람 확인 키를 보낸다.
 *
 * This interface was referenced by `HorilabScreen`'s JSON-Schema
 * via the `definition` "UnlockBody".
 */
export interface UnlockBody {
  screen: "phone" | "pc";
  lock: LockRef;
}
