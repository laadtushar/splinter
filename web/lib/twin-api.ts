import { readConfig } from "./config";

export type Notice = { version: string; language: string; text: string };

export type AskOutcome =
  | { kind: "reply"; conversationId: string; reply: string; disclosureShown: boolean; blocked: boolean; turnId: string | null }
  | { kind: "notice"; conversationId: string; notice: Notice; disclosureShown: boolean }
  | { kind: "error"; error: ApiError };

export type ApiError =
  | { code: "unauthenticated" } // 401: the token is missing, invalid or expired
  | { code: "grant_inactive" } // 403: access ended
  | { code: "friend_chat_closed" } // 403: chat not open yet
  | { code: "forbidden" } // any other 403
  | { code: "not_found" } // 404: unknown conversation
  | { code: "invalid" } // 422
  | { code: "rate_limited"; retryAfterSeconds: number } // 429
  | { code: "unavailable" } // 502, 503 and anything else on the server side
  | { code: "network" }; // the request never got an answer

export type Thumb = "up" | "down";
export type ThumbReason = "not_like_owner" | "wrong_fact" | "off";
export type FeedbackOutcome = { kind: "recorded" } | { kind: "error"; error: ApiError };

export type WithdrawOutcome = { kind: "withdrawn" } | { kind: "error"; error: ApiError };

const DEFAULT_RETRY_SECONDS = 30;

function retryAfter(res: Response): number {
  const n = Number.parseInt(res.headers.get("Retry-After") ?? "", 10);
  return Number.isFinite(n) && n > 0 ? Math.min(n, 3600) : DEFAULT_RETRY_SECONDS;
}

async function errorFor(res: Response): Promise<ApiError> {
  if (res.status === 401) return { code: "unauthenticated" };
  if (res.status === 429) return { code: "rate_limited", retryAfterSeconds: retryAfter(res) };
  if (res.status === 404) return { code: "not_found" };
  if (res.status === 422) return { code: "invalid" };
  if (res.status === 403) {
    const body = await res.json().catch(() => null);
    const code = body && typeof body === "object" ? (body as { error?: unknown }).error : null;
    if (code === "grant_inactive" || code === "friend_chat_closed") return { code };
    return { code: "forbidden" };
  }
  return { code: "unavailable" };
}

// A rating answer is a short database write; the rest is for a service starting from idle (not yet measured on Cloud Run).
const RATING_TIMEOUT_MS = 45_000;

async function post(path: string, token: string, body?: unknown, timeoutMs?: number): Promise<Response | null> {
  const config = readConfig();
  if (!config) return null;
  try {
    return await fetch(`${config.twinApiUrl}${path}`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}`, ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: timeoutMs === undefined ? undefined : AbortSignal.timeout(timeoutMs),
    });
  } catch {
    return null;
  }
}

let woken = false;

/**
 * The service sleeps when idle and takes a while to start, so the sign-in page asks it to start while the caller signs in
 * (spec S1, section 12, item 4). Once per page load. No token; the answer and any failure are ignored.
 */
export async function wake(): Promise<void> {
  const config = readConfig();
  if (woken || !config) return;
  woken = true;
  try {
    await fetch(`${config.twinApiUrl}/healthz`, { mode: "no-cors", cache: "no-store" });
  } catch {
    // nothing to tell the visitor: the first real request says what is wrong
  }
}

export async function ask(
  token: string,
  args: { conversationId: string | null; message: string; agree?: boolean },
): Promise<AskOutcome> {
  const res = await post("/v1/ask", token, {
    conversation_id: args.conversationId,
    message: args.message,
    ...(args.agree ? { agree: true } : {}),
  });
  if (!res) return { kind: "error", error: { code: "network" } };
  if (!res.ok) return { kind: "error", error: await errorFor(res) };
  const data = await res.json().catch(() => null);
  if (!data || typeof data.conversation_id !== "string") return { kind: "error", error: { code: "unavailable" } };
  const disclosureShown = data.disclosure_shown === true;
  if (data.notice && typeof data.notice.text === "string") {
    return {
      kind: "notice",
      conversationId: data.conversation_id,
      notice: { version: String(data.notice.version), language: String(data.notice.language), text: data.notice.text },
      disclosureShown,
    };
  }
  if (typeof data.reply !== "string") return { kind: "error", error: { code: "unavailable" } };
  const turnId = typeof data.turn_id === "string" ? data.turn_id : null; // null: the pause line, which cannot be rated
  return { kind: "reply", conversationId: data.conversation_id, reply: data.reply, disclosureShown, blocked: data.blocked === true, turnId };
}

/** One thumb on one reply. A second call for the same turn replaces the first on the server. */
export async function sendFeedback(
  token: string,
  args: { turnId: string; thumb: Thumb; reason?: ThumbReason },
): Promise<FeedbackOutcome> {
  const res = await post("/v1/feedback", token, {
    turn_id: args.turnId,
    thumb: args.thumb,
    ...(args.reason ? { reason: args.reason } : {}),
  });
  if (!res) return { kind: "error", error: { code: "network" } };
  if (!res.ok) return { kind: "error", error: await errorFor(res) };
  return { kind: "recorded" };
}

export async function withdraw(token: string): Promise<WithdrawOutcome> {
  const res = await post("/v1/withdraw", token);
  if (!res) return { kind: "error", error: { code: "network" } };
  if (!res.ok) return { kind: "error", error: await errorFor(res) };
  return { kind: "withdrawn" };
}

// --- The Owner's review queue (S7). Every route is Owner-only: a Grantee's token is a 403 `forbidden`. ---

export type ReviewTurn = {
  turn_id: string; created_at: string; caller: "owner" | "grantee"; user_message: string; reply: string;
  guard_outcome: string; pair: null | "pending" | "generating" | "ready" | "unavailable"; done: boolean;
  rewrite_tag: string | null; picked: number | null;
};
export type LeakEntry = { turn_id: string; index: number; kind: string; record_ids: string[]; outcome: string; created_at: string };
export type PairCandidate = { id: string; position: number; text: string };
export type ReviewPair = { turn_id: string; status: string; sampling_probability: number; picked: number | null; candidates: PairCandidate[] };
export type ReviewQueue = { turns: ReviewTurn[]; leak_flags: LeakEntry[]; pairs: ReviewPair[] };
export type Vignette = { id: string; scenario: string; options: { a: string; b: string } };
export type RewriteTag = "style" | "fact" | "judgement";

export type ReviewError = ApiError | { code: "review_closed" } | { code: "conflict"; reason: string } | { code: "vignettes_unavailable" };
export type Reviewed<T> = { kind: "ok"; data: T } | { kind: "error"; error: ReviewError };

async function review<T>(path: string, token: string, body: unknown): Promise<Reviewed<T>> {
  const res = await post(`/v1/review/${path}`, token, body);
  if (!res) return { kind: "error", error: { code: "network" } };
  if (res.ok) {
    const data = await res.json().catch(() => null);
    return data ? { kind: "ok", data: data as T } : { kind: "error", error: { code: "unavailable" } };
  }
  const code = ((await res.clone().json().catch(() => null)) as { error?: string } | null)?.error ?? "";
  if (res.status === 403 && code === "review_closed") return { kind: "error", error: { code: "review_closed" } };
  if (res.status === 404 && code === "vignettes_unavailable") return { kind: "error", error: { code: "vignettes_unavailable" } };
  if (res.status === 409) return { kind: "error", error: { code: "conflict", reason: code } };
  return { kind: "error", error: await errorFor(res) };
}

export const loadQueue = (token: string) => review<ReviewQueue>("queue", token, {});
export const makePair = (token: string, turnId: string) => review<ReviewPair>("pair", token, { turn_id: turnId });
export const pickCandidate = (token: string, turnId: string, position: 0 | 1) => review<{ recorded: boolean }>("pick", token, { turn_id: turnId, position });
export const rewriteReply = (token: string, turnId: string, text: string, tag: RewriteTag) =>
  review<{ edit_distance: number; edit_class: string; record_id: string | null }>("rewrite", token, { turn_id: turnId, text, tag });
export const nextVignette = (token: string) => review<{ vignette: Vignette | null; remaining: number }>("vignette", token, {});
export const answerVignette = (token: string, vignetteId: string, choice: "a" | "b", reason?: string) =>
  review<{ answered_at: string }>("decision", token, { vignette_id: vignetteId, choice, ...(reason ? { reason } : {}) });

// --- The Owner's Grant page (S4). Owner-only: a Grantee's token is a 403 `forbidden`. Creating a Grant is not here:
// it needs keys the server never holds, so the Owner does it from the laptop CLI. No response holds an email or a Pseudonym.

export type GrantStatus = "invited" | "active" | "revoked";
export type OwnerGrant = {
  grant_id: string; display_name: string; status: GrantStatus; created_at: string; revoked_at: string | null; facet_ids: string[];
};
export type GrantList = { grants: OwnerGrant[]; available_facets: string[] };
export type GrantError = ApiError | { code: "conflict"; reason: string } | { code: "rejected"; reason: string };
export type GrantResult<T> = { kind: "ok"; data: T } | { kind: "error"; error: GrantError };

async function grants<T>(path: string, token: string, body: unknown): Promise<GrantResult<T>> {
  const res = await post(`/v1/grants/${path}`, token, body);
  if (!res) return { kind: "error", error: { code: "network" } };
  if (res.ok) {
    const data = await res.json().catch(() => null);
    return data ? { kind: "ok", data: data as T } : { kind: "error", error: { code: "unavailable" } };
  }
  const code = ((await res.clone().json().catch(() => null)) as { error?: string } | null)?.error ?? "";
  if (res.status === 409) return { kind: "error", error: { code: "conflict", reason: code } };
  if (res.status === 422 && code !== "invalid_request") return { kind: "error", error: { code: "rejected", reason: code } };
  return { kind: "error", error: await errorFor(res) };
}

export const loadGrants = (token: string) => grants<GrantList>("list", token, {});
export const revokeGrant = (token: string, grantId: string) => grants<{ revoked: boolean; grant_id: string }>("revoke", token, { grant_id: grantId });
export const setGrantFacets = (token: string, grantId: string, facetIds: string[]) =>
  grants<{ grant_id: string; facet_ids: string[] }>("facets", token, { grant_id: grantId, facet_ids: facetIds });

// --- The rating page (laadtushar/splinter#146). Grantee-only: the Owner's token is a 403 `forbidden`. A response holds
// the next unrated item and counts: no arm, no real side, no score.

export type RatingItem = { id: string; session: number; prompt: string } & (
  | { kind: "trial"; question: "real" | "style" | "writing"; left: string; right: string }
  | { kind: "pool"; options: { option_id: string; text: string }[] }
);
export type RatingState =
  | { state: "notice"; notice: Notice }
  | { state: "not_assigned" }
  | { state: "covariates" }
  | { state: "closed" } // the ratings are released and this rater had not finished
  | { state: "done"; done: number; total: number }
  | { state: "seen"; done: number; total: number; item: { id: string; session: number; prompt: string; left: string; right: string } }
  | { state: "closing"; done: number; total: number }
  | { state: "item"; done: number; total: number; session_started: boolean; sessions: number; item: RatingItem };
export type RatingAnswer = { id: string; choice: "left" | "right"; confidence: number } | { id: string; ranking: string[] };
export type RatingError = ApiError | { code: "conflict"; reason: string };
export type RatingResult = { kind: "ok"; data: RatingState } | { kind: "error"; error: RatingError };

async function rating(path: string, token: string, body: unknown): Promise<RatingResult> {
  const res = await post(`/v1/rating/${path}`, token, body, RATING_TIMEOUT_MS);
  if (!res) return { kind: "error", error: { code: "network" } };
  if (res.ok) {
    const data = await res.json().catch(() => null);
    return data && typeof data.state === "string" ? { kind: "ok", data: data as RatingState } : { kind: "error", error: { code: "unavailable" } };
  }
  if (res.status === 409) {
    const code = ((await res.json().catch(() => null)) as { error?: string } | null)?.error ?? "";
    return { kind: "error", error: { code: "conflict", reason: code } };
  }
  return { kind: "error", error: await errorFor(res) };
}

export const loadRating = (token: string) => rating("next", token, {});
export const agreeRating = (token: string, version: string) => rating("agree", token, { version });
export const saveCovariates = (token: string, textingFrequency: number, aiFamiliarity: number) =>
  rating("covariates", token, { texting_frequency: textingFrequency, ai_familiarity: aiFamiliarity });
export type Seen = "yes" | "no" | "unsure";
export const saveSeen = (token: string, id: string, seen: Seen) => rating("seen", token, { id, seen });
export type Remembered = "never" | "few" | "half" | "most"; // asked of a Grantee only
export const saveClosing = (token: string, lookedUp: boolean, remembered?: Remembered) =>
  rating("closing", token, { looked_up: lookedUp, remembered });
export const saveRating = (token: string, answer: RatingAnswer) => rating("answer", token, answer);
