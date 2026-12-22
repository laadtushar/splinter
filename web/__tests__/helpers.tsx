import { vi } from "vitest";

export const SESSION = { access_token: "tok-1", user: { id: "u1" } };

/** A session whose access token carries these `app_metadata` claims, as the access-token hook's does. */
export const tokenSession = (app_metadata: object) => ({ access_token: `h.${btoa(JSON.stringify({ app_metadata }))}.s`, user: { id: "u1" } });

export type AuthMock = {
  signInWithOtp: ReturnType<typeof vi.fn>;
  verifyOtp: ReturnType<typeof vi.fn>;
  signOut: ReturnType<typeof vi.fn>;
  getSession: ReturnType<typeof vi.fn>;
  onAuthStateChange: ReturnType<typeof vi.fn>;
};

export function makeAuth(signedIn = true): AuthMock {
  return {
    signInWithOtp: vi.fn().mockResolvedValue({ data: {}, error: null }),
    verifyOtp: vi.fn().mockResolvedValue({ data: {}, error: null }),
    signOut: vi.fn().mockResolvedValue({ error: null }),
    getSession: vi.fn().mockResolvedValue({ data: { session: signedIn ? SESSION : null } }),
    onAuthStateChange: vi.fn().mockReturnValue({ data: { subscription: { unsubscribe: vi.fn() } } }),
  };
}

export function json(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });
}

export const NOTICE = { version: "1", language: "en", text: "You are talking to an AI. Your chats are stored for study." };
export const noticeBody = { conversation_id: "c1", reply: null, evidence_ids: [], blocked: false, disclosure_shown: true, notice: NOTICE };
export const replyBody = { conversation_id: "c1", reply: "Hello from the Twin", evidence_ids: [], blocked: false, disclosure_shown: true, turn_id: "t1" };
