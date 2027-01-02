"use client";

import { useCallback, useEffect, useState } from "react";
import type { Session } from "@supabase/supabase-js";
import { getSupabase } from "../lib/supabase";
import { loadGrants, revokeGrant, setGrantFacets, type GrantError, type GrantList, type GrantResult, type OwnerGrant } from "../lib/twin-api";

async function freshToken(fallback: string): Promise<string> {
  const { data } = await getSupabase().auth.getSession();
  return data.session?.access_token ?? fallback;
}

function say(e: GrantError): string {
  switch (e.code) {
    case "forbidden": return "This page is for the Owner only.";
    case "unauthenticated": return "Your session has ended. Please sign in again.";
    case "not_found": return "That Grant no longer exists.";
    case "invalid": return "That could not be saved. Check it and try again.";
    case "conflict":
      return ({ already_revoked: "That Grant is already revoked.", grant_revoked: "A revoked Grant cannot be changed." } as Record<string, string>)[e.reason] ?? "That is not possible right now.";
    case "rejected":
      return ({ empty_facets: "Keep at least one Facet, or revoke the Grant instead.", vault_facet: "The Vault can never be shared.",
        unknown_facet: "One of those Facets is not one you can share." } as Record<string, string>)[e.reason] ?? "That could not be saved.";
    default: return "Something went wrong. Please try again.";
  }
}

const same = (a: string[], b: string[]) => a.length === b.length && a.every((f) => b.includes(f));

export function Grants({ session }: { session: Session }) {
  const [list, setList] = useState<GrantList | null>(null);
  const [picked, setPicked] = useState<Record<string, string[]>>({});
  const [confirming, setConfirming] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    const out = await loadGrants(await freshToken(session.access_token));
    if (out.kind === "error") { setError(say(out.error)); return; }
    setError("");
    setList(out.data);
    setPicked({});
  }, [session.access_token]);

  useEffect(() => { void refresh(); }, [refresh]);

  async function act<T>(run: (token: string) => Promise<GrantResult<T>>, done: string) {
    setBusy(true); setNote(""); setError("");
    const out = await run(await freshToken(session.access_token));
    setBusy(false);
    setConfirming(null);
    if (out.kind === "error") { setError(say(out.error)); return; }
    setNote(done);
    await refresh();
  }

  if (error && !list) return <p role="alert" className="error">{error}</p>;
  if (!list) return <p role="status">Loading…</p>;

  const facetsOf = (g: OwnerGrant) => picked[g.grant_id] ?? g.facet_ids;
  // A Facet the Grant holds that the Owner's Records no longer use stays listed, so it can be seen and dropped.
  const choices = (g: OwnerGrant) => [...new Set([...list.available_facets, ...g.facet_ids])];

  return (
    <>
      <h1>Grants</h1>
      <p className="muted">Only you can see this page. A Grant is a friend's access to the Twin. To add a friend, use the command on your own computer (it needs keys this site never holds). <a href="/review">Review queue</a></p>
      {error && <p role="alert" className="error">{error}</p>}
      <p role="status" aria-live="polite">{note}</p>
      {list.grants.length === 0 && <p className="muted">No Grants yet.</p>}
      <ul className="log">
        {list.grants.map((g) => {
          const live = g.status !== "revoked";
          const chosen = facetsOf(g);
          return (
            <li key={g.grant_id} className="msg" aria-label={`Grant ${g.display_name}`}>
              <p className="who">{g.display_name} · {g.status}</p>
              <p className="muted">Added {g.created_at.slice(0, 10)}{g.revoked_at ? ` · revoked ${g.revoked_at.slice(0, 10)}` : ""}</p>
              <fieldset disabled={!live || busy}>
                <legend>What {g.display_name} can draw on</legend>
                {choices(g).map((f) => (
                  <label key={f} className="pick">
                    <input type="checkbox" checked={chosen.includes(f)}
                      onChange={(e) => setPicked((m) => ({ ...m, [g.grant_id]: e.target.checked ? [...chosen, f] : chosen.filter((x) => x !== f) }))} />
                    {f}
                  </label>
                ))}
              </fieldset>
              {live && (
                <div className="row">
                  <button type="button" disabled={busy || chosen.length === 0 || same(chosen, g.facet_ids)}
                    onClick={() => void act((t) => setGrantFacets(t, g.grant_id, chosen), "Saved.")}>
                    Save
                  </button>
                  {confirming === g.grant_id ? (
                    <>
                      <span role="group" aria-label={`Revoke ${g.display_name}?`}>
                        Revoke {g.display_name}'s access now? They can no longer chat. Their past chats are kept until they withdraw.
                      </span>
                      <button type="button" disabled={busy} onClick={() => void act((t) => revokeGrant(t, g.grant_id), "Revoked.")}>Yes, revoke</button>
                      <button type="button" disabled={busy} onClick={() => setConfirming(null)}>Cancel</button>
                    </>
                  ) : (
                    <button type="button" disabled={busy} onClick={() => setConfirming(g.grant_id)}>Revoke</button>
                  )}
                </div>
              )}
              {live && chosen.length === 0 && <p className="muted">Keep at least one Facet, or revoke the Grant.</p>}
            </li>
          );
        })}
      </ul>
    </>
  );
}
