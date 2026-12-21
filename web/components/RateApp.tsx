"use client";

import { useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { readConfig } from "../lib/config";
import { isGrantee, isRatingOnly } from "../lib/claims";
import { getSupabase } from "../lib/supabase";
import { Rate } from "./Rate";
import { SignIn } from "./SignIn";

/** The rating page: an invited rater's own trials. The Owner does not rate; the API refuses the Owner's token with 403 anyway. */
export function RateApp() {
  const configured = readConfig() !== null;
  const [session, setSession] = useState<Session | null | undefined>(undefined);
  const [withdrawn, setWithdrawn] = useState(false);
  const [expired, setExpired] = useState(false);

  useEffect(() => {
    if (!configured) return;
    const supabase = getSupabase();
    let active = true;
    supabase.auth.getSession().then(({ data }) => { if (active) setSession((s) => s ?? data.session ?? null); });
    const { data } = supabase.auth.onAuthStateChange((_e, s) => setSession(s));
    return () => { active = false; data.subscription.unsubscribe(); };
  }, [configured]);

  if (!configured) return <p role="alert" className="error">This site is not configured yet.</p>;
  if (withdrawn) {
    return (
      <>
        <h1 tabIndex={-1} ref={(el) => el?.focus()}>You have withdrawn</h1>
        <p role="status">Your access has ended and your answers have been erased. You have been signed out. You can close this page.</p>
      </>
    );
  }
  if (session === undefined) return <p role="status">Loading…</p>;
  if (session === null) return <SignIn notice={expired ? "Your session has ended. Please sign in again." : undefined} />;
  if (!isGrantee(session)) return <p role="alert" className="error">This page is for invited raters only.</p>;
  const afterWithdrawal = () => { setWithdrawn(true); void getSupabase().auth.signOut(); };
  // The API refused the token: drop the stored session, so the sign-in form is there again.
  const onSessionEnded = () => { setExpired(true); setSession(null); void getSupabase().auth.signOut({ scope: "local" }); };
  return <Rate key={session.user.id} session={session} ratingOnly={isRatingOnly(session)} onWithdrawn={afterWithdrawal} onSessionEnded={onSessionEnded} />;
}
