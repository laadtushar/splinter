"use client";

import { useState } from "react";
import { sendFeedback, type ApiError, type Thumb, type ThumbReason } from "../lib/twin-api";
import { feedbackMessageFor } from "./messages";

const REASONS: { value: ThumbReason; label: string }[] = [
  { value: "not_like_owner", label: "Doesn’t sound like them" },
  { value: "wrong_fact", label: "Wrong fact" },
  { value: "off", label: "Something\u2019s off" },
];

type Saved = { thumb: Thumb; reason: ThumbReason | null };

/** Thumb up/down under one Twin reply. A down thumb offers three optional one-tap reasons. Tapping again
 * sends a replacement for the same reply; a failed send says so and offers a retry. */
export function Feedback({
  turnId,
  getToken,
  onAuthError,
}: {
  turnId: string;
  getToken: () => Promise<string>;
  onAuthError: (e: ApiError) => void;
}) {
  const [saved, setSaved] = useState<Saved | null>(null);
  const [failed, setFailed] = useState<{ attempt: Saved; message: string } | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(attempt: Saved) {
    setBusy(true);
    setFailed(null);
    const out = await sendFeedback(await getToken(), { turnId, thumb: attempt.thumb, reason: attempt.reason ?? undefined });
    setBusy(false);
    if (out.kind === "recorded") {
      setSaved(attempt);
      return;
    }
    const { error } = out;
    if (error.code === "unauthenticated" || error.code === "grant_inactive" || error.code === "forbidden") {
      onAuthError(error);
      return;
    }
    setFailed({ attempt, message: feedbackMessageFor(error) });
  }

  const shown = failed?.attempt ?? saved; // while a failed attempt waits for a retry, it is the one shown as chosen
  return (
    <div className="feedback" role="group" aria-label="Rate this reply">
      <button type="button" aria-pressed={shown?.thumb === "up"} aria-label="Good reply" disabled={busy}
        onClick={() => { if (saved?.thumb !== "up") void submit({ thumb: "up", reason: null }); }}>
        {"\u{1F44D}"}
      </button>
      <button type="button" aria-pressed={shown?.thumb === "down"} aria-label="Bad reply" disabled={busy}
        onClick={() => { if (saved?.thumb !== "down") void submit({ thumb: "down", reason: null }); }}>
        {"\u{1F44E}"}
      </button>
      {shown?.thumb === "down" && (
        <span className="chips" role="group" aria-label="What was wrong? (optional)">
          {REASONS.map((r) => (
            <button key={r.value} type="button" className="chip" aria-pressed={shown.reason === r.value} disabled={busy}
              onClick={() => { if (saved?.reason !== r.value) void submit({ thumb: "down", reason: r.value }); }}>
              {r.label}
            </button>
          ))}
        </span>
      )}
      <span role="status" aria-live="polite" className="saved">{saved && !failed && !busy ? "Thanks, saved." : ""}</span>
      {failed && (
        <span role="alert" className="error">
          {failed.message}{" "}
          <button type="button" className="retry" onClick={() => void submit(failed.attempt)} disabled={busy}>Try again</button>
        </span>
      )}
    </div>
  );
}
