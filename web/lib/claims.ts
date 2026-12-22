import type { Session } from "@supabase/supabase-js";

/**
 * The `app_metadata` of the access token. The hook puts `grant_id` and `grant_kind` into the token's claims only, not into
 * `session.user`, so they are read from the token. It decides what to show; the server and the database enforce the rule.
 */
function claims(session: Session): { grant_id?: string; grant_kind?: string } {
  try {
    return JSON.parse(atob(session.access_token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/"))).app_metadata ?? {};
  } catch {
    return {};
  }
}

/** True for a session that belongs to a Grantee (its token names a Grant), a stranger rater's included. */
export const isGrantee = (session: Session): boolean => Boolean(claims(session).grant_id);

/** True for a stranger rater's rating-only Grant: the rating page is all it may use. */
export const isRatingOnly = (session: Session): boolean => claims(session).grant_kind === "stranger";
