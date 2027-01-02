import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  answerVignette, ask, loadGrants, loadQueue, loadRating, makePair, nextVignette, pickCandidate, revokeGrant, rewriteReply,
  saveRating, sendFeedback, setGrantFacets, withdraw,
  type GrantList, type Notice, type RatingItem, type RatingState, type ReviewPair, type ReviewQueue,
} from "../lib/twin-api";
import replies from "./service-replies.json";
import { body, served, type ReplyName } from "./helpers";

/** A JSON import types `"ready"` as `string`: the same shape as `T`, with every literal widened to match. */
type Loose<T> = T extends string ? string : T extends number ? number : T extends boolean ? boolean
  : T extends (infer U)[] ? Loose<U>[] : T extends object ? { [K in keyof T]: Loose<T[K]> } : T;
type Data<F extends (...args: never[]) => unknown> = Extract<Awaited<ReturnType<F>>, { data: unknown }>["data"];
type State<S extends RatingState["state"]> = Extract<RatingState, { state: S }>;
type ItemState<K extends RatingItem["kind"]> = Omit<State<"item">, "item"> & { item: Extract<RatingItem, { kind: K }> };

/** Compiles only if the example has every field of `T`, with its type (`tsc --noEmit` is the check). */
const declares = <T>(example: Loose<T>) => example;

declares<Notice>(replies.ask_notice.body.notice);
declares<ReviewQueue>(replies.review_queue.body);
declares<ReviewPair>(replies.review_pair.body);
declares<Data<typeof pickCandidate>>(replies.review_pick.body);
declares<Data<typeof rewriteReply>>(replies.review_rewrite.body);
declares<Data<typeof rewriteReply>>(replies.review_rewrite_fact.body);
declares<Data<typeof nextVignette>>(replies.review_vignette.body);
declares<Data<typeof nextVignette>>(replies.review_vignette_empty.body);
declares<Data<typeof answerVignette>>(replies.review_decision.body);
declares<GrantList>(replies.grants_list.body);
declares<Data<typeof revokeGrant>>(replies.grants_revoke.body);
declares<Data<typeof setGrantFacets>>(replies.grants_facets.body);
declares<State<"notice">>(replies.rating_notice.body);
declares<State<"not_assigned">>(replies.rating_not_assigned.body);
declares<State<"covariates">>(replies.rating_covariates.body);
declares<ItemState<"trial">>(replies.rating_item_trial.body);
declares<ItemState<"pool">>(replies.rating_item_pool.body);
declares<State<"seen">>(replies.rating_seen.body);
declares<State<"closing">>(replies.rating_closing.body);
declares<State<"done">>(replies.rating_done.body);
declares<State<"closed">>(replies.rating_closed.body);

const asked = () => ask("tok", { conversationId: null, message: "hi there" });
const rated = () => saveRating("tok", { id: "g0-t001", choice: "left", confidence: 3 });
const ok = (name: ReplyName) => ({ kind: "ok", data: body(name) });
const fails = (code: string, extra: object = {}) => ({ kind: "error", error: { code, ...extra } });
const replied = (name: "ask_reply" | "ask_pause") => {
  const b = body(name);
  return { kind: "reply", conversationId: b.conversation_id, reply: b.reply, disclosureShown: true, blocked: false, turnId: b.turn_id };
};

type Case = [ReplyName, () => Promise<unknown>, () => object];
const CASES: Case[] = [
  ["ask_reply", asked, () => replied("ask_reply")],
  ["ask_pause", asked, () => replied("ask_pause")],
  ["ask_notice", asked, () => {
    const b = body("ask_notice");
    return { kind: "notice", conversationId: b.conversation_id, notice: b.notice, disclosureShown: true };
  }],
  ["feedback_recorded", () => sendFeedback("tok", { turnId: "t", thumb: "up" }), () => ({ kind: "recorded" })],
  ["withdrawn", () => withdraw("tok"), () => ({ kind: "withdrawn" })],
  ["review_queue", () => loadQueue("tok"), () => ok("review_queue")],
  ["review_pair", () => makePair("tok", "t"), () => ok("review_pair")],
  ["review_pick", () => pickCandidate("tok", "t", 1), () => ok("review_pick")],
  ["review_rewrite", () => rewriteReply("tok", "t", "text", "style"), () => ok("review_rewrite")],
  ["review_rewrite_fact", () => rewriteReply("tok", "t", "text", "fact"), () => ok("review_rewrite_fact")],
  ["review_vignette", () => nextVignette("tok"), () => ok("review_vignette")],
  ["review_vignette_empty", () => nextVignette("tok"), () => ok("review_vignette_empty")],
  ["review_decision", () => answerVignette("tok", "v", "b"), () => ok("review_decision")],
  ["grants_list", () => loadGrants("tok"), () => ok("grants_list")],
  ["grants_revoke", () => revokeGrant("tok", "g"), () => ok("grants_revoke")],
  ["grants_facets", () => setGrantFacets("tok", "g", ["general"]), () => ok("grants_facets")],
  ["rating_notice", () => loadRating("tok"), () => ok("rating_notice")],
  ["rating_not_assigned", () => loadRating("tok"), () => ok("rating_not_assigned")],
  ["rating_covariates", () => loadRating("tok"), () => ok("rating_covariates")],
  ["rating_item_trial", () => loadRating("tok"), () => ok("rating_item_trial")],
  ["rating_item_pool", () => loadRating("tok"), () => ok("rating_item_pool")],
  ["rating_seen", rated, () => ok("rating_seen")],
  ["rating_closing", rated, () => ok("rating_closing")],
  ["rating_done", rated, () => ok("rating_done")],
  ["rating_closed", () => loadRating("tok"), () => ok("rating_closed")],
  ["error_unauthenticated", asked, () => fails("unauthenticated")],
  ["error_forbidden", () => loadQueue("tok"), () => fails("forbidden")],
  ["error_grant_inactive", asked, () => fails("grant_inactive")],
  ["error_friend_chat_closed", asked, () => fails("friend_chat_closed")],
  ["error_turn_not_found", () => sendFeedback("tok", { turnId: "t", thumb: "up" }), () => fails("not_found")],
  ["error_invalid_request", asked, () => fails("invalid")],
  ["error_invalid_request", () => setGrantFacets("tok", "g", []), () => fails("invalid")], // not the Grant page's "rejected"
  ["error_rate_limited", asked, () => fails("rate_limited", { retryAfterSeconds: 7 })],
  ["error_upstream_unavailable", asked, () => fails("unavailable")],
  ["error_auth_unavailable", asked, () => fails("unavailable")],
  ["error_review_closed", () => loadQueue("tok"), () => fails("review_closed")],
  ["error_vignettes_unavailable", () => nextVignette("tok"), () => fails("vignettes_unavailable")],
  ["error_budget_paused", () => makePair("tok", "t"), () => fails("conflict", { reason: "budget_paused" })],
  ["error_already_revoked", () => revokeGrant("tok", "g"), () => fails("conflict", { reason: "already_revoked" })],
  ["error_vault_facet", () => setGrantFacets("tok", "g", ["vault"]), () => fails("rejected", { reason: "vault_facet" })],
  ["error_already_rated", rated, () => fails("conflict", { reason: "already_rated" })],
  ["error_rating_closed", rated, () => fails("conflict", { reason: "rating_closed" })],
  ["error_conversation_not_found", asked, () => fails("not_found")],
  ["error_payload_too_large", asked, () => fails("unavailable")],
  ["error_turn_not_ratable", () => sendFeedback("tok", { turnId: "t", thumb: "up" }), () => fails("invalid")],
  ["error_pair_pending", () => makePair("tok", "t"), () => fails("conflict", { reason: "pair_pending" })],
  ["error_pair_unavailable", () => makePair("tok", "t"), () => fails("conflict", { reason: "pair_unavailable" })],
  ["error_pair_not_ready", () => pickCandidate("tok", "t", 0), () => fails("conflict", { reason: "pair_not_ready" })],
  ["error_already_reviewed", () => rewriteReply("tok", "t", "text", "style"), () => fails("conflict", { reason: "already_reviewed" })],
  ["error_not_sampled", () => makePair("tok", "t"), () => fails("invalid")],
  ["error_no_change", () => rewriteReply("tok", "t", "text", "style"), () => fails("invalid")],
  ["error_contains_name", () => rewriteReply("tok", "t", "text", "fact"), () => fails("invalid")],
  ["error_unknown_vignette", () => answerVignette("tok", "v", "a"), () => fails("invalid")],
  ["error_grant_not_found", () => revokeGrant("tok", "g"), () => fails("not_found")],
  ["error_grant_revoked", () => setGrantFacets("tok", "g", ["general"]), () => fails("conflict", { reason: "grant_revoked" })],
  ["error_empty_facets", () => setGrantFacets("tok", "g", ["general"]), () => fails("rejected", { reason: "empty_facets" })],
  ["error_unknown_facet", () => setGrantFacets("tok", "g", ["general"]), () => fails("rejected", { reason: "unknown_facet" })],
  ["error_rating_only", () => setGrantFacets("tok", "g", ["general"]), () => fails("rejected", { reason: "rating_only" })],
  ["error_notice_first", rated, () => fails("conflict", { reason: "notice_first" })],
  ["error_covariates_first", rated, () => fails("conflict", { reason: "covariates_first" })],
  ["error_already_answered", rated, () => fails("conflict", { reason: "already_answered" })],
  ["error_out_of_order", rated, () => fails("conflict", { reason: "out_of_order" })],
  ["error_seen_first", rated, () => fails("conflict", { reason: "seen_first" })],
  ["error_not_assigned", rated, () => fails("not_found")],
  ["error_not_found", rated, () => fails("not_found")],
  ["error_invalid", rated, () => fails("invalid")],
];

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
});

describe("the service's example replies", () => {
  it("are all covered here", () => {
    expect([...new Set(CASES.map(([name]) => name))].sort()).toEqual(Object.keys(replies).sort());
  });

  it.each(CASES)("%s comes out of twin-api.ts as the page expects", async (name, call, expected) => {
    // The service sends Retry-After beside the 429; the file holds status and body only.
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(served(name, {}, name === "error_rate_limited" ? { "Retry-After": "7" } : {})));
    expect(await call()).toEqual(expected());
  });
});
