"use client";

import { useCallback, useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { redirect } from "next/navigation";
import { isRatingOnly } from "../lib/claims";
import { readConfig } from "../lib/config";
import { getSupabase } from "../lib/supabase";
import { Chat } from "./Chat";
import { SignIn } from "./SignIn";

type Phase = { name: "loading" } | { name: "signed-out"; notice?: string } | { name: "signed-in"; session: Session } | { name: "withdrawn" };

export function App() {
  const configured = readConfig() !== null;
  const [phase, setPhase] = useState<Phase>({ name: "loading" });

  useEffect(() => {
    if (!configured) return;
    const supabase = getSupabase();
    let active = true;
    supabase.auth.getSession().then(({ data }) => {
      if (!active) return;
      // Do not overwrite a phase already set by a sign-in event that arrived first.
      setPhase((p) => (p.name !== "loading" ? p : data.session ? { name: "signed-in", session: data.session } : { name: "signed-out" }));
    });
    const { data } = supabase.auth.onAuthStateChange((_event, session) => {
      setPhase((p) => {
        if (session) return { name: "signed-in", session };
        return p.name === "withdrawn" ? p : { name: "signed-out" };
      });
    });
    return () => {
      active = false;
      data.subscription.unsubscribe();
    };
  }, [configured]);

  const signOut = useCallback(async (notice?: string) => {
    await getSupabase().auth.signOut();
    setPhase({ name: "signed-out", notice });
  }, []);

  const afterWithdrawal = useCallback(async () => {
    setPhase({ name: "withdrawn" });
    await getSupabase().auth.signOut();
  }, []);

  if (!configured) {
    return (
      <>
        <h1>Twin chat</h1>
        <p role="alert" className="error">This site is not configured yet.</p>
      </>
    );
  }
  if (phase.name === "loading") return <p role="status">Loading…</p>;
  if (phase.name === "withdrawn") {
    return (
      <>
        <h1>You have withdrawn</h1>
        <p role="status">
          Your access has ended and your chats, feedback and ratings have been erased. You have been signed out. The Owner&rsquo;s own Records are
          not affected by this; that is a separate consent. You can close this page.
        </p>
      </>
    );
  }
  if (phase.name === "signed-out") return <SignIn notice={phase.notice} />;
  if (isRatingOnly(phase.session)) {
    redirect("/rate"); // a stranger rater has no chat (`redirect` throws; nothing below runs)
    return null;
  }
  return <Chat session={phase.session} onSignOut={signOut} onWithdrawn={afterWithdrawal} />;
}
