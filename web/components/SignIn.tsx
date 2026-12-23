"use client";

import { useEffect, useState, type FormEvent } from "react";
import { getSupabase } from "../lib/supabase";
import { wake } from "../lib/twin-api";

// The same words whatever the answer: an unknown email must not be told apart from an invited one.
const SENT = "If this email address has been invited, a 6-digit code is on its way. It can take a minute.";
const BAD_CODE = "That code did not work. Check it, or go back and ask for a new one.";

const focusOnce = (el: HTMLElement | null) => el?.focus();

export function SignIn({ notice }: { notice?: string }) {
  const [step, setStep] = useState<"email" | "code">("email");
  const [email, setEmail] = useState("");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => void wake(), []); // the service starts while the visitor types the code

  async function sendCode(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      // shouldCreateUser: false keeps the project invite-only. The result is ignored on purpose:
      // an error for an unknown address would reveal who is invited.
      await getSupabase().auth.signInWithOtp({ email: email.trim(), options: { shouldCreateUser: false } });
    } catch {
      // same: say nothing different
    }
    setBusy(false);
    setStep("code");
  }

  async function verify(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const { error: err } = await getSupabase().auth.verifyOtp({ email: email.trim(), token: code.trim(), type: "email" });
      if (err) setError(BAD_CODE);
    } catch {
      setError(BAD_CODE);
    }
    setBusy(false);
  }

  return (
    <>
      {/* A sign-in that replaced a page (the session ended) takes the focus that went with it. */}
      <h1 tabIndex={-1} ref={notice ? focusOnce : undefined}>Sign in</h1>
      {notice && <p role="status">{notice}</p>}
      <p className="muted">This site is by invitation only.</p>
      {step === "email" ? (
        <form onSubmit={sendCode}>
          <div className="field">
            <label htmlFor="email">Email address</label>
            <input id="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
          </div>
          <div className="row">
            <button type="submit" className="primary" disabled={busy}>Send me a code</button>
          </div>
        </form>
      ) : (
        <form onSubmit={verify}>
          <p role="status">{SENT}</p>
          <div className="field">
            <label htmlFor="code">6-digit code</label>
            <input
              id="code"
              autoFocus
              inputMode="numeric"
              autoComplete="one-time-code"
              pattern="[0-9]{6}"
              maxLength={6}
              required
              value={code}
              onChange={(e) => setCode(e.target.value)}
              aria-describedby="code-error"
            />
          </div>
          <div id="code-error" role="alert" aria-live="assertive">
            {error && <p className="error">{error}</p>}
          </div>
          <div className="row">
            <button type="submit" className="primary" disabled={busy}>Sign in</button>
            <button type="button" disabled={busy} onClick={() => { setStep("email"); setCode(""); setError(""); }}>
              Use a different email
            </button>
          </div>
        </form>
      )}
    </>
  );
}
