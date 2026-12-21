"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabase } from "../lib/supabase";
import { agreeRating, loadRating, saveCovariates, saveRating, withdraw, type RatingAnswer, type RatingError, type RatingItem, type RatingResult, type RatingState } from "../lib/twin-api";

// The registered covariate questions and scales, word for word (preregistration Amendment 1 item 3). Do not reword.
const TEXTING = {
  question: "How often do you text with the Owner?",
  answers: ["Never", "Once in a blue moon (seasons greetings)", "Once/twice a month", "Once/twice a week", "Frequently: 5-10 times a week",
    "Between Frequently + All the time", "All the time"],
};
const FAMILIARITY = {
  question: "How familiar are you with AI chat assistants (ChatGPT, Claude...)?",
  answers: ["Never used or heard of them", "Have heard of them, seen how people use them", "Have tried it once or twice", "Use them occasionally",
    "Use them somewhat frequently", "Use them frequently in my workflow", "Use them frequently in my workflow and know how they work"],
};
const QUESTION = { real: "Which is the real reply?", style: "Which sounds more like the Owner?" };

async function freshToken(fallback: string): Promise<string> {
  const { data } = await getSupabase().auth.getSession();
  return data.session?.access_token ?? fallback;
}

function say(e: RatingError): string {
  switch (e.code) {
    case "unauthenticated": return "Your session has ended. Please sign in again.";
    case "grant_inactive": return "Your access has ended.";
    case "forbidden": return "This page is for invited raters only.";
    case "rate_limited": return `You are going too fast. Please wait ${e.retryAfterSeconds} seconds and try again.`;
    case "network": return "Could not reach the server, so nothing was saved. Check your connection and try again.";
    case "conflict": return "That one was already answered, perhaps in another tab. This is where you are now.";
    default: return "Something went wrong and nothing was saved. Please try again.";
  }
}

export function Rate({ session, ratingOnly, onWithdrawn }: { session: Session; ratingOnly: boolean; onWithdrawn: () => void }) {
  const [state, setState] = useState<RatingState | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [secondStarted, setSecondStarted] = useState(false);
  const [confirming, setConfirming] = useState(false);

  const call = useCallback(async (run: (token: string) => Promise<RatingResult>) => {
    setBusy(true);
    const out = await run(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "ok") { setState(out.data); setError(""); return; }
    setError(say(out.error));
    if (out.error.code === "conflict") {
      const again = await loadRating(await freshToken(session.access_token));
      if (again.kind === "ok") setState(again.data);
    }
  }, [session.access_token]);

  useEffect(() => { void call(loadRating); }, [call]);

  async function doWithdraw() {
    setBusy(true);
    const out = await withdraw(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "withdrawn") return onWithdrawn();
    setError(say(out.error));
  }

  const alert = <div role="alert" aria-live="assertive">{error && <p className="error">{error}</p>}</div>;
  if (!state) {
    if (!error) return <p role="status">Loading…</p>;
    return <>{alert}<button type="button" disabled={busy} onClick={() => void call(loadRating)}>Try again</button></>;
  }
  let body;
  if (state.state === "notice") {
    const { version, text } = state.notice;
    body = (
      <section aria-label="Before you start">
        <div className="notice" tabIndex={0} aria-label="Notice text">{text}</div>
        <div className="row">
          <button type="button" className="primary" disabled={busy} onClick={() => void call((tok) => agreeRating(tok, version))}>I agree</button>
        </div>
      </section>
    );
  } else if (state.state === "not_assigned") body = <p>There is nothing for you to rate yet.</p>;
  else if (state.state === "done") body = <p role="status">All done. Your {state.total} answers are saved. Thank you.</p>;
  else if (state.state === "covariates") body = <Covariates busy={busy} save={(t, f) => void call((tok) => saveCovariates(tok, t, f))} />;
  else if (state.item.session === 2 && !state.session_started && !secondStarted) {
    body = (
      <>
        <p role="status">The first session is done and your answers are saved. Take a break; you can close this page and come back.</p>
        <button type="button" className="primary" onClick={() => setSecondStarted(true)}>Start the second session</button>
      </>
    );
  } else {
    body = (
      <>
        <p className="muted">{state.done + 1} of {state.total} · session {state.item.session} of 2</p>
        <Item key={state.item.id} item={state.item} busy={busy} save={(answer) => void call((tok) => saveRating(tok, answer))} />
      </>
    );
  }
  return (
    <>
      <h1>Rating</h1>
      <p className="muted">
        {ratingOnly ? "“The Owner” is the person running this study; you are not expected to know them." : "“The Owner” is the person who invited you."}
        {" "}You can stop at any time and continue later.
      </p>
      {body}
      {alert}
      {confirming && (
        <section className="confirm" role="alertdialog" aria-label="Withdraw from the study?">
          <p>If you withdraw, your access ends now and your answers are erased. It cannot be undone.</p>
          <div className="row">
            <button type="button" className="danger" disabled={busy} onClick={() => void doWithdraw()}>Yes, withdraw and erase my answers</button>
            <button type="button" disabled={busy} onClick={() => setConfirming(false)}>Cancel</button>
          </div>
        </section>
      )}
      <div className="footer">
        <button type="button" onClick={() => void getSupabase().auth.signOut()}>Sign out</button>
        {/* A Grantee withdraws from the chat page, which says all that it erases. */}
        {ratingOnly && !confirming && <button type="button" className="danger" onClick={() => setConfirming(true)}>Withdraw</button>}
      </div>
    </>
  );
}

function Scale({ name, legend, answers, value, onChange }: { name: string; legend: string; answers: string[]; value: number; onChange: (v: number) => void }) {
  return (
    <fieldset className="scale">
      <legend>{legend}</legend>
      {answers.map((text, n) => (
        <label key={text} className="pick">
          <input type="radio" name={name} required checked={value === n + 1} onChange={() => onChange(n + 1)} />
          <span>{n + 1}. {text}</span>
        </label>
      ))}
    </fieldset>
  );
}

function Covariates({ busy, save }: { busy: boolean; save: (texting: number, familiarity: number) => void }) {
  const [texting, setTexting] = useState(0);
  const [familiarity, setFamiliarity] = useState(0);
  function submit(e: FormEvent) {
    e.preventDefault();
    if (texting && familiarity) save(texting, familiarity);
  }
  return (
    <form onSubmit={submit}>
      <p>Two questions before you start.</p>
      <Scale name="texting" legend={TEXTING.question} answers={TEXTING.answers} value={texting} onChange={setTexting} />
      <Scale name="familiarity" legend={FAMILIARITY.question} answers={FAMILIARITY.answers} value={familiarity} onChange={setFamiliarity} />
      <div className="row">
        <button type="submit" className="primary" disabled={busy || !texting || !familiarity}>Start</button>
      </div>
    </form>
  );
}

function Item({ item, busy, save }: { item: RatingItem; busy: boolean; save: (answer: RatingAnswer) => void }) {
  const [choice, setChoice] = useState<"left" | "right" | null>(null);
  const [confidence, setConfidence] = useState(0);
  const [ranking, setRanking] = useState<string[]>([]);
  const prompt = useRef<HTMLDivElement>(null);
  useEffect(() => { prompt.current?.focus(); }, []); // a new item: screen readers start from the prompt
  const ready = item.kind === "trial" ? choice !== null && confidence > 0 : ranking.length === item.options.length;
  function submit(e: FormEvent) {
    e.preventDefault();
    if (!ready) return;
    save(item.kind === "trial" ? { id: item.id, choice: choice!, confidence } : { id: item.id, ranking });
  }
  return (
    <form onSubmit={submit}>
      <div className="notice" ref={prompt} tabIndex={-1} role="group" aria-label="Message">{item.prompt}</div>
      {item.kind === "trial" ? (
        <>
          <fieldset>
            <legend>{QUESTION[item.question]}</legend>
            <div className="pair">
              {(["left", "right"] as const).map((side) => (
                <label key={side} className="reply">
                  <span className="who">
                    <input type="radio" name="choice" checked={choice === side} onChange={() => setChoice(side)} />
                    {side === "left" ? "Left" : "Right"}
                  </span>
                  <span className="text">{item[side]}</span>
                </label>
              ))}
            </div>
          </fieldset>
          <fieldset>
            <legend>How sure are you? 1 is a guess, 5 is certain.</legend>
            <div className="confidence">
              {[1, 2, 3, 4, 5].map((n) => (
                <label key={n} className="pick">
                  <input type="radio" name="confidence" checked={confidence === n} onChange={() => setConfidence(n)} />
                  <span>{n}</span>
                </label>
              ))}
            </div>
          </fieldset>
        </>
      ) : (
        <fieldset>
          <legend>One of these is the real reply. Tap them all in order, the most likely real one first.</legend>
          <ul className="log">
            {item.options.map((o) => {
              const rank = ranking.indexOf(o.option_id) + 1;
              return (
                <li key={o.option_id}>
                  <button type="button" className="option" aria-pressed={rank > 0}
                    onClick={() => setRanking((r) => (r.includes(o.option_id) ? r.filter((x) => x !== o.option_id) : [...r, o.option_id]))}>
                    <span className="rank">{rank || "–"}</span>
                    <span className="text">{o.text}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </fieldset>
      )}
      <p className="muted">A saved answer cannot be changed.</p>
      <div className="row">
        <button type="submit" className="primary" disabled={busy || !ready}>Save and continue</button>
      </div>
    </form>
  );
}
