"use client";

import { useCallback, useEffect, useState, type FormEvent } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabase } from "../lib/supabase";
import {
  answerVignette, loadQueue, makePair, nextVignette, pickCandidate, rewriteReply,
  type ReviewError, type ReviewPair, type ReviewQueue, type RewriteTag, type Vignette,
} from "../lib/twin-api";

async function freshToken(fallback: string): Promise<string> {
  const { data } = await getSupabase().auth.getSession();
  return data.session?.access_token ?? fallback;
}

function say(e: ReviewError): string {
  switch (e.code) {
    case "forbidden": return "This page is for the Owner only.";
    case "review_closed": return "The review queue opens once the test set is frozen.";
    case "unauthenticated": return "Your session has ended. Please sign in again.";
    case "vignettes_unavailable": return "No decision vignettes are set up.";
    case "not_found": return "That reply is no longer available for review.";
    case "invalid": return "That could not be saved. Check it and try again.";
    case "conflict":
      return ({ budget_paused: "The monthly budget is used up, so no second reply is made.", pair_pending: "A second reply is being made. Try again in a moment.",
        pair_unavailable: "No usable second reply for this one.", already_reviewed: "You have already reviewed this.", pair_not_ready: "There is no pair to pick from yet." } as Record<string, string>)[e.reason] ?? "That is not possible right now.";
    default: return "Something went wrong. Please try again.";
  }
}

/** True for a session that belongs to a Grantee (its token names a Grant). The server enforces the rule either way. */
export function isGrantee(session: Session): boolean {
  const meta = (session.user?.app_metadata ?? {}) as { grant_id?: string };
  return Boolean(meta.grant_id);
}

export function Review({ session }: { session: Session }) {
  const [queue, setQueue] = useState<ReviewQueue | null>(null);
  const [pairs, setPairs] = useState<Record<string, ReviewPair>>({});
  const [vignette, setVignette] = useState<{ v: Vignette | null; remaining: number } | null>(null);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [drafts, setDrafts] = useState<Record<string, { text: string; tag: RewriteTag }>>({});
  const [reason, setReason] = useState("");

  const refresh = useCallback(async () => {
    const token = await freshToken(session.access_token);
    const q = await loadQueue(token);
    if (q.kind === "error") { setError(say(q.error)); return; }
    setError("");
    setQueue(q.data);
    const v = await nextVignette(token);
    setVignette(v.kind === "ok" ? { v: v.data.vignette, remaining: v.data.remaining } : null);
  }, [session.access_token]);

  useEffect(() => { void refresh(); }, [refresh]);

  async function act<T>(run: (token: string) => Promise<{ kind: "ok"; data: T } | { kind: "error"; error: ReviewError }>, done: string, after?: (d: T) => void) {
    setBusy(true); setNote(""); setError("");
    const out = await run(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "error") { setError(say(out.error)); return; }
    after?.(out.data);
    setNote(done);
    await refresh();
  }

  const draftOf = (id: string) => drafts[id] ?? { text: "", tag: "style" as RewriteTag };

  if (error && !queue) return <p role="alert" className="error">{error}</p>;
  if (!queue) return <p role="status">Loading…</p>;

  return (
    <>
      <h1>Review queue</h1>
      <p className="muted">Only you can see this page. Rewriting a reply never changes what the friend saw. <a href="/grants">Manage Grants</a></p>
      {error && <p role="alert" className="error">{error}</p>}
      <p role="status" aria-live="polite">{note}</p>

      <section aria-labelledby="dec-h">
        <h2 id="dec-h">What would you do?</h2>
        {vignette?.v ? (
          <div className="item">
            <p>{vignette.v.scenario}</p>
            <div className="row">
              {(["a", "b"] as const).map((k) => (
                <button key={k} type="button" disabled={busy}
                  onClick={() => void act((t) => answerVignette(t, vignette.v!.id, k, reason.trim() || undefined), "Answer saved.", () => setReason(""))}>
                  {k.toUpperCase()}: {vignette.v!.options[k]}
                </button>
              ))}
            </div>
            <div className="field"><label htmlFor="reason">Why? (optional)</label>
              <input id="reason" value={reason} onChange={(e) => setReason(e.target.value)} /></div>
            <p className="muted">{vignette.remaining} left</p>
          </div>
        ) : <p className="muted">{vignette ? "All vignettes answered." : "No vignettes available."}</p>}
      </section>

      <section aria-labelledby="leak-h">
        <h2 id="leak-h">Flags</h2>
        {queue.leak_flags.length === 0 ? <p className="muted">No flags.</p> : (
          <ul className="log">{queue.leak_flags.map((f) => (
            <li key={`${f.turn_id}-${f.index}`} className="msg">{f.kind}: {f.outcome} ({f.record_ids.length} Record{f.record_ids.length === 1 ? "" : "s"})</li>
          ))}</ul>
        )}
      </section>

      <section aria-labelledby="turn-h">
        <h2 id="turn-h">Recent replies</h2>
        {queue.turns.length === 0 && <p className="muted">Nothing to review.</p>}
        <ul className="log">
          {queue.turns.map((t) => {
            const pair = pairs[t.turn_id];
            const d = draftOf(t.turn_id);
            return (
              <li key={t.turn_id} className="msg" aria-label={`Reply ${t.turn_id}`}>
                <p className="who">{t.caller === "grantee" ? "A friend asked" : "You asked"}{t.done ? " · reviewed" : ""}</p>
                <p>{t.user_message}</p>
                <p className="who">The Twin replied</p>
                <p>{t.reply}</p>
                {t.pair && t.pair !== "unavailable" && !t.picked && t.picked !== 0 && (
                  pair?.candidates.length ? (
                    <div role="group" aria-label="Which reply is closer to you?" className="row">
                      {pair.candidates.map((c) => (
                        <button key={c.id} type="button" disabled={busy}
                          onClick={() => void act((tok) => pickCandidate(tok, t.turn_id, c.position as 0 | 1), "Pick saved.")}>
                          Pick {c.position + 1}: {c.text}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <button type="button" disabled={busy}
                      onClick={() => void act((tok) => makePair(tok, t.turn_id), "Second reply ready.", (p) => setPairs((m) => ({ ...m, [t.turn_id]: p })))}>
                      Compare two replies
                    </button>
                  )
                )}
                {!t.rewrite_tag && (
                  <form onSubmit={(e: FormEvent) => {
                    e.preventDefault();
                    if (d.text.trim()) void act((tok) => rewriteReply(tok, t.turn_id, d.text.trim(), d.tag), "Rewrite saved.");
                  }}>
                    <label htmlFor={`rw-${t.turn_id}`}>Your rewrite</label>
                    <textarea id={`rw-${t.turn_id}`} value={d.text} onChange={(e) => setDrafts((m) => ({ ...m, [t.turn_id]: { ...d, text: e.target.value } }))} />
                    <label htmlFor={`tag-${t.turn_id}`}>What kind of change?</label>
                    <select id={`tag-${t.turn_id}`} value={d.tag} onChange={(e) => setDrafts((m) => ({ ...m, [t.turn_id]: { ...d, tag: e.target.value as RewriteTag } }))}>
                      <option value="style">Style (how it sounds)</option>
                      <option value="fact">Fact (it was wrong)</option>
                      <option value="judgement">Judgement (what I would do)</option>
                    </select>
                    <div className="row"><button type="submit" disabled={busy || !d.text.trim()}>Save rewrite</button></div>
                  </form>
                )}
                {t.rewrite_tag && <p className="muted">Rewritten ({t.rewrite_tag}).</p>}
              </li>
            );
          })}
        </ul>
      </section>
    </>
  );
}
