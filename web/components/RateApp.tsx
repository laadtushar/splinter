"use client";

import { useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { readConfig } from "../lib/config";
import { getSupabase } from "../lib/supabase";
import { Rate } from "./Rate";
import { isGrantee } from "./Review";
import { SignIn } from "./SignIn";

/** The rating page: an invited rater's own trials. The Owner does not rate; the API refuses the Owner's token with 403 anyway. */
export function RateApp() {
  const configured = readConfig() !== null;
  const [session, setSession] = useState<Session | null | undefined>(undefined);

  useEffect(() => {
    if (!configured) return;
    const supabase = getSupabase();
    let active = true;
    supabase.auth.getSession().then(({ data }) => { if (active) setSession((s) => s ?? data.session ?? null); });
    const { data } = supabase.auth.onAuthStateChange((_e, s) => setSession(s));
    return () => { active = false; data.subscription.unsubscribe(); };
  }, [configured]);

  if (!configured) return <p role="alert" className="error">This site is not configured yet.</p>;
  if (session === undefined) return <p role="status">Loading…</p>;
  if (session === null) return <SignIn />;
  if (!isGrantee(session)) return <p role="alert" className="error">This page is for invited raters only.</p>;
  return <Rate session={session} />;
}
