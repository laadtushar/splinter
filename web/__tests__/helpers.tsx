import { vi } from "vitest";
import replies from "./service-replies.json";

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

/**
 * The service's own replies, one of each shape, written by `core/tests/test_web_replies.py`. A test may change a value an
 * example has, never add a field: the page would then be tested against a reply the service does not send.
 */
export type ReplyName = keyof typeof replies;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function merge(example: unknown, change: unknown, path: string): unknown {
  if (Array.isArray(change)) {
    if (!Array.isArray(example) || (change.length > 0 && example.length === 0)) throw new Error(`${path} is not a list with items in the example`);
    return change.map((v, i) => merge(example[i] ?? example[0], v, `${path}[${i}]`)); // the list's length is the override's
  }
  if (!isObject(change)) return change;
  if (!isObject(example)) throw new Error(`${path} is not an object in the example`);
  const out = { ...example };
  for (const [key, value] of Object.entries(change)) {
    if (!(key in example)) throw new Error(`${path}.${key} is not in the example`);
    out[key] = merge(example[key], value, `${path}.${key}`);
  }
  return out;
}

export function body<N extends ReplyName>(name: N, override: object = {}): (typeof replies)[N]["body"] {
  return merge(structuredClone(replies[name].body), override, name) as (typeof replies)[N]["body"];
}

export const served = (name: ReplyName, override?: object, headers?: Record<string, string>) => json(body(name, override), replies[name].status, headers);
