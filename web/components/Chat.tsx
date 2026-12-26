"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabase } from "../lib/supabase";
import { ask, withdraw, type ApiError, type Notice } from "../lib/twin-api";
import { Feedback } from "./Feedback";
import { messageFor } from "./messages";

type Msg = { role: "you" | "twin"; text: string; turnId?: string };
type Pending = { conversationId: string; notice: Notice; message: string };

async function freshToken(fallback: string): Promise<string> {
  const { data } = await getSupabase().auth.getSession(); // refreshes an expired access token
  return data.session?.access_token ?? fallback;
}

export function Chat({
  session,
  onSignOut,
  onWithdrawn,
}: {
  session: Session;
  onSignOut: (notice?: string) => Promise<void>;
  onWithdrawn: () => Promise<void>;
}) {
  const [messages, setMessages] = useState<Msg[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState<Pending | null>(null);
  const [aiDisclosed, setAiDisclosed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ended, setEnded] = useState(false);
  const [coolingDown, setCoolingDown] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const confirmHeading = useRef<HTMLHeadingElement>(null);

  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  useEffect(() => { if (confirming) confirmHeading.current?.focus(); }, [confirming]);

  function fail(e: ApiError) {
    if (e.code === "unauthenticated") {
      void onSignOut("Your session has ended. Please sign in again.");
      return;
    }
    // A token minted after the Grant was revoked carries no grant claim, so the API answers a plain 403
    // `forbidden`, not `grant_inactive`. Either way this account's access has ended.
    if (e.code === "grant_inactive" || e.code === "forbidden") {
      setEnded(true);
      setPending(null);
      return;
    }
    if (e.code === "rate_limited") {
      setCoolingDown(true);
      if (timer.current) clearTimeout(timer.current); // a second 429 restarts the wait, it does not stack
      timer.current = setTimeout(() => setCoolingDown(false), e.retryAfterSeconds * 1000);
    }
    setError(messageFor(e));
  }

  async function send(message: string, opts: { agree?: boolean; conversationId: string | null }) {
    setBusy(true);
    setError("");
    const out = await ask(await freshToken(session.access_token), { conversationId: opts.conversationId, message, agree: opts.agree });
    setBusy(false);
    if (out.kind === "error") {
      fail(out.error);
      return false;
    }
    setConversationId(out.conversationId);
    if (out.disclosureShown) setAiDisclosed(true);
    if (out.kind === "notice") {
      setPending({ conversationId: out.conversationId, notice: out.notice, message });
      return true;
    }
    setPending(null);
    setMessages((m) => [...m, { role: "twin", text: out.reply, turnId: out.turnId ?? undefined }]);
    return true;
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const message = draft.trim();
    if (!message || busy || coolingDown || pending) return;
    setDraft("");
    setMessages((m) => [...m, { role: "you", text: message }]);
    const ok = await send(message, { conversationId });
    if (!ok) {
      setMessages((m) => m.slice(0, -1)); // not delivered: take it back so it can be edited and resent
      setDraft(message);
    }
  }

  async function onAgree() {
    if (!pending) return;
    const { conversationId: id, message } = pending;
    const ok = await send(message, { conversationId: id, agree: true });
    if (!ok) return; // the notice stays up so "I agree" can be pressed again
  }

  function onDecline() {
    // Nothing is sent. The question is taken back into the box and no reply is made.
    if (!pending) return;
    setMessages((m) => (m.length && m[m.length - 1].role === "you" ? m.slice(0, -1) : m));
    setDraft(pending.message);
    setPending(null);
    setConversationId(null);
    setError("");
  }

  function newConversation() {
    setMessages([]);
    setConversationId(null);
    setPending(null);
    setError("");
  }

  async function doWithdraw() {
    setBusy(true);
    setError("");
    const out = await withdraw(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "withdrawn") {
      await onWithdrawn();
      return;
    }
    if (out.error.code === "grant_inactive" || out.error.code === "forbidden") {
      setConfirming(false);
      setEnded(true);
      return;
    }
    if (out.error.code === "unauthenticated") {
      void onSignOut("Your session has ended. Please sign in again.");
      return;
    }
    setError(messageFor(out.error));
  }

  if (ended) {
    return (
      <>
        <h1>Access ended</h1>
        <p role="status">{messageFor({ code: "grant_inactive" })}</p>
        <div className="row"><button type="button" onClick={() => void onSignOut()}>Sign out</button></div>
      </>
    );
  }

  return (
    <>
      <h1>Chat with the Twin</h1>
      <p className="banner">
        {aiDisclosed || messages.length === 0
          ? "You are chatting with an AI that imitates the Owner’s writing. It is not the Owner and not a person."
          : "You are chatting with an AI."}
      </p>

      <ol className="log" aria-label="Conversation">
        {messages.map((m, i) => (
          <li key={i} className={`msg ${m.role}`}>
            <div className="who">
              {m.role === "you" ? "You" : <>Twin <span className="ai-label" title="Written by an AI">AI</span></>}
            </div>
            <div>{m.text}</div>
            {m.turnId && <Feedback key={m.turnId} turnId={m.turnId} getToken={() => freshToken(session.access_token)} onAuthError={fail} />}
          </li>
        ))}
      </ol>

      <div role="status" aria-live="polite">{busy ? "Waiting for the Twin…" : ""}</div>
      <div role="alert" aria-live="assertive">{error && <p className="error">{error}</p>}</div>

      {pending ? (
        <section aria-labelledby="notice-title">
          <h2 id="notice-title">Before the Twin replies</h2>
          <div className="notice" tabIndex={0} aria-label="Notice text">{pending.notice.text}</div>
          <div className="row">
            <button type="button" className="primary" onClick={onAgree} disabled={busy}>I agree</button>
            <button type="button" onClick={onDecline} disabled={busy}>Not now</button>
          </div>
        </section>
      ) : (
        <form onSubmit={onSubmit}>
          <label htmlFor="message">Your message</label>
          <textarea id="message" rows={3} maxLength={4000} value={draft} onChange={(e) => setDraft(e.target.value)} />
          <div className="row">
            <button type="submit" className="primary" disabled={busy || coolingDown || !draft.trim()}>Send</button>
            {messages.length > 0 && <button type="button" onClick={newConversation} disabled={busy}>New conversation</button>}
          </div>
        </form>
      )}

      {confirming && (
        <section className="confirm" role="alertdialog" aria-labelledby="withdraw-title" aria-describedby="withdraw-body">
          <h2 id="withdraw-title" tabIndex={-1} ref={confirmHeading}>Withdraw from the study?</h2>
          <div id="withdraw-body">
            <p>If you withdraw:</p>
            <ul>
              <li>Your access ends now and you are signed out. It cannot be undone from this page.</li>
              <li>Your chats with the Twin and any feedback you gave are erased, as are any ratings you gave. Encrypted backups may hold them for up to 30 days more.</li>
              <li>Counts and times are kept, and so is the record that you agreed and left. Your name and sign-in email are deleted by hand within 7 days. A correction the Owner wrote to their own Records after reading a chat is not erased.</li>
              <li>
                The Owner&rsquo;s own Records, including messages you exchanged with the Owner before, are <strong>not</strong> erased by this.
                They rest on a separate consent, which you can withdraw by contacting the Owner.
              </li>
            </ul>
          </div>
          <div className="row">
            <button type="button" className="danger" onClick={doWithdraw} disabled={busy}>Yes, withdraw and erase my chats</button>
            <button type="button" onClick={() => setConfirming(false)} disabled={busy}>Cancel</button>
          </div>
        </section>
      )}

      <div className="footer">
        <button type="button" onClick={() => void onSignOut()} disabled={busy}>Sign out</button>
        {!confirming && <button type="button" className="danger" onClick={() => setConfirming(true)} disabled={busy}>Withdraw</button>}
      </div>
    </>
  );
}
