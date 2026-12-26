"use client";

import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabase } from "../lib/supabase";
import { agreeRating, loadRating, saveClosing, saveCovariates, saveRating, saveSeen, withdraw, type RatingAnswer, type RatingError, type Remembered, type RatingItem, type RatingResult, type RatingState } from "../lib/twin-api";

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
const QUESTION = { real: "Which is the real reply?", style: "Which sounds more like the Owner?", writing: "Which one did the Owner write?" };

// Preregistration Amendment 2g, word for word. Do not reword.
const SEEN = { question: "Before today, had you seen either of these two texts?", answers: [["yes", "Yes"], ["no", "No"], ["unsure", "Not sure"]] as const };
const LOOKED_UP = {
  question: "While you were taking part, did you look up this study, or search for any text you were shown?",
  answers: [[true, "Yes"], [false, "No"]] as const,
};
// Preregistration Amendment 2k item 5: asked of a Grantee only, after the last trial.
const REMEMBERED = {
  question: "Some of the messages were from your own chats. When you chose, how often did you remember the real reply?",
  answers: [["never", "Never"], ["few", "A few times"], ["half", "About half the time"], ["most", "Most of the time"]] as const,
};

async function freshToken(fallback: string): Promise<string> {
  const { data } = await getSupabase().auth.getSession();
  return data.session?.access_token ?? fallback;
}

function say(e: RatingError): string {
  switch (e.code) {
    case "grant_inactive": return "Your access has ended.";
    case "forbidden": return "This page is for invited raters only.";
    case "rate_limited": return `You are going too fast. Please wait ${e.retryAfterSeconds} seconds and try again.`;
    case "network": return "Could not reach the server. Check your connection and try again."; // the answer may be saved: a retry says so
    case "conflict": return "That one was already answered, perhaps in another tab. This is where you are now.";
    default: return "Something went wrong. Please try again.";
  }
}

/** A new screen or item: show it from the top and move keyboard and screen-reader focus to it. */
function focusScreen(el: HTMLElement | null) {
  if (!el) return;
  el.ownerDocument.documentElement.scrollTop = 0;
  el.focus({ preventScroll: true });
}

type Props = { session: Session; ratingOnly: boolean; onWithdrawn: () => void; onSessionEnded: () => void };

export function Rate({ session, ratingOnly, onWithdrawn, onSessionEnded }: Props) {
  const [state, setState] = useState<RatingState | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [startedSession, setStartedSession] = useState(1);
  const [confirming, setConfirming] = useState(false);
  const [closed, setClosed] = useState(false); // the ratings were released: no item is shown again

  const withdrawButton = useRef<HTMLButtonElement>(null);
  // The browser drops focus to the page when the pressed button is disabled: give it back when the request fails.
  const pressed = useRef<HTMLElement | null>(null);
  useEffect(() => {
    if (!busy && error && document.activeElement === document.body) pressed.current?.focus();
  }, [busy, error]);

  async function call(run: (token: string) => Promise<RatingResult>) {
    pressed.current = document.activeElement as HTMLElement;
    setBusy(true);
    const out = await run(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "ok") { setState(out.data); setError(""); return; }
    if (out.error.code === "unauthenticated") return onSessionEnded();
    if (out.error.code === "conflict" && out.error.reason === "rating_closed") { setClosed(true); setError(""); return; }
    setError(say(out.error));
    if (out.error.code === "conflict") {
      const again = await loadRating(await freshToken(session.access_token));
      if (again.kind === "ok") setState(again.data);
    }
  }

  // Once. A refreshed token must not load again: that reload can answer after a save and bring the answered item back.
  useEffect(() => { void call(loadRating); }, []);

  const cancelWithdraw = () => { setConfirming(false); withdrawButton.current?.focus(); };

  async function doWithdraw() {
    pressed.current = document.activeElement as HTMLElement;
    setBusy(true);
    const out = await withdraw(await freshToken(session.access_token));
    setBusy(false);
    if (out.kind === "withdrawn") return onWithdrawn();
    if (out.error.code === "unauthenticated") return onSessionEnded();
    setError(say(out.error));
  }

  const alert = <div role="alert" aria-live="assertive">{error && !busy && <p className="error">{error}</p>}</div>;
  if (!state) {
    if (!error) return <p role="status">Loading…</p>;
    return (
      <>
        <h1>Rating</h1>
        {alert}
        <div className="row"><button type="button" disabled={busy} onClick={() => void call(loadRating)}>Try again</button></div>
      </>
    );
  }
  let body;
  if (closed || state.state === "closed") body = <p tabIndex={-1} ref={focusScreen}>Rating has closed. Thank you.</p>;
  else if (state.state === "notice") {
    const { version, text } = state.notice;
    body = (
      <section aria-label="Before you start">
        <div className="notice" tabIndex={0} role="group" aria-label="Notice text">{text}</div>
        <div className="row">
          <button type="button" className="primary" disabled={busy} onClick={() => void call((tok) => agreeRating(tok, version))}>I agree</button>
        </div>
      </section>
    );
  } else if (state.state === "not_assigned") body = <p tabIndex={-1} ref={focusScreen}>There is nothing for you to rate yet.</p>;
  else if (state.state === "done") body = <p tabIndex={-1} ref={focusScreen}>All done. Your {state.total} answers are saved. Thank you.</p>;
  else if (state.state === "covariates") body = <Covariates busy={busy} save={(t, f) => void call((tok) => saveCovariates(tok, t, f))} />;
  else if (state.state === "closing") {
    // A stranger's texts are not from their own chats, so only a Grantee is asked whether they remembered a reply.
    body = <Closing busy={busy} askRemembered={!ratingOnly} save={(looked, remembered) => void call((tok) => saveClosing(tok, looked, remembered))} />;
  } else if (state.state === "seen") {
    const { item } = state;
    body = (
      <OneQuestion key={`seen-${item.id}`} lead="Your choice is saved. One question about the same two texts." question={SEEN.question} answers={SEEN.answers}
        busy={busy} save={(v) => void call((tok) => saveSeen(tok, item.id, v))}>
        <div className="notice"><span>{item.prompt}</span></div>
        <div className="pair">
          {(["left", "right"] as const).map((side) => (
            <div key={side} className="reply">
              <span className="who">{side === "left" ? "Left" : "Right"}</span>
              <span className="text">{item[side]}</span>
            </div>
          ))}
        </div>
      </OneQuestion>
    );
  } else if (state.item.session > startedSession && !state.session_started) {
    const { item: { session: next }, sessions } = state;
    body = (
      <>
        <p tabIndex={-1} ref={focusScreen}>Session {next - 1} of {sessions} is done and your answers are saved. Take a break; you can close this page and come back.</p>
        <button type="button" className="primary" onClick={() => setStartedSession(next)}>Start session {next} of {sessions}</button>
      </>
    );
  } else {
    body = (
      <>
        <p id="progress" className="muted">{state.done + 1} of {state.total} · session {state.item.session} of {state.sessions}</p>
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
        <section className="confirm" role="alertdialog" aria-label="Withdraw from the study?" aria-describedby="withdraw-warning"
          onKeyDown={(e) => { if (e.key === "Escape" && !busy) cancelWithdraw(); }}>
          <p id="withdraw-warning">If you withdraw, your access ends now and your answers are erased. Encrypted backups may hold them for up to 30 days more. Counts, times and the record that you agreed and left are kept. Your name and sign-in email are deleted by hand within 7 days. It cannot be undone.</p>
          <div className="row">
            <button type="button" className="danger" disabled={busy} onClick={() => void doWithdraw()}>Yes, withdraw and erase my answers</button>
            <button type="button" autoFocus disabled={busy} onClick={cancelWithdraw}>Cancel</button>
          </div>
        </section>
      )}
      <div className="footer">
        <button type="button" onClick={() => void getSupabase().auth.signOut()}>Sign out</button>
        {/* A Grantee withdraws from the chat page, which says all that it erases. */}
        {!ratingOnly && <a href="/">Withdraw (on the chat page)</a>}
        {ratingOnly && <button ref={withdrawButton} type="button" className="danger" onClick={() => setConfirming(true)}>Withdraw</button>}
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

/** A question with a few fixed answers, as one radio group. */
function Choices<T extends string | boolean>({ name, question, answers, value, onChange }: {
  name: string; question: string; answers: readonly (readonly [T, string])[]; value: T | null; onChange: (v: T) => void;
}) {
  return (
    <fieldset>
      <legend>{question}</legend>
      {answers.map(([v, text]) => (
        <label key={text} className="pick">
          <input type="radio" name={name} checked={value === v} onChange={() => onChange(v)} />
          <span>{text}</span>
        </label>
      ))}
    </fieldset>
  );
}

/** The last screen: the look-up question and, for a Grantee, how often they remembered the real reply. One submit saves both. */
function Closing({ askRemembered, busy, save }: { askRemembered: boolean; busy: boolean; save: (lookedUp: boolean, remembered?: Remembered) => void }) {
  const [lookedUp, setLookedUp] = useState<boolean | null>(null);
  const [remembered, setRemembered] = useState<Remembered | null>(null);
  const ready = lookedUp !== null && (!askRemembered || remembered !== null);
  function submit(e: FormEvent) {
    e.preventDefault();
    if (ready) save(lookedUp, remembered ?? undefined);
  }
  return (
    <form onSubmit={submit}>
      <p tabIndex={-1} ref={focusScreen}>{askRemembered ? "Two last questions." : "One last question."} Your answers count either way.</p>
      <Choices name="looked-up" question={LOOKED_UP.question} answers={LOOKED_UP.answers} value={lookedUp} onChange={setLookedUp} />
      {askRemembered && <Choices name="remembered" question={REMEMBERED.question} answers={REMEMBERED.answers} value={remembered} onChange={setRemembered} />}
      <p className="muted">A saved answer cannot be changed.</p>
      <div className="row">
        <button type="submit" className="primary" disabled={busy || !ready}>Save and continue</button>
      </div>
    </form>
  );
}

/** One question with a few fixed answers; `children` is what it is about. */
function OneQuestion<T extends string | boolean>({ lead, question, answers, busy, save, children }: {
  lead: string; question: string; answers: readonly (readonly [T, string])[]; busy: boolean; save: (value: T) => void; children?: ReactNode;
}) {
  const [value, setValue] = useState<T | null>(null);
  function submit(e: FormEvent) {
    e.preventDefault();
    if (value !== null) save(value);
  }
  return (
    <form onSubmit={submit}>
      <p tabIndex={-1} ref={focusScreen}>{lead}</p>
      {children}
      <Choices name="one-question" question={question} answers={answers} value={value} onChange={setValue} />
      <p className="muted">A saved answer cannot be changed.</p>
      <div className="row">
        <button type="submit" className="primary" disabled={busy || value === null}>Save and continue</button>
      </div>
    </form>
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
      <p tabIndex={-1} ref={focusScreen}>Two questions before you start.</p>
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
  const ready = item.kind === "trial" ? choice !== null && confidence > 0 : ranking.length === item.options.length;
  function submit(e: FormEvent) {
    e.preventDefault();
    if (!ready) return;
    save(item.kind === "trial" ? { id: item.id, choice: choice!, confidence } : { id: item.id, ranking });
  }
  return (
    <form onSubmit={submit}>
      <div className="notice" ref={focusScreen} tabIndex={-1} role="group" aria-label="Message" aria-describedby="progress prompt">
        <span id="prompt">{item.prompt}</span>
      </div>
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
                    <span className="rank" aria-hidden="true">{rank || "–"}</span>
                    <span className="sr-only">{rank ? `Rank ${rank}:` : "Not ranked:"}</span>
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
