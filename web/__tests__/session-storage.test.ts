import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => { vi.unstubAllGlobals(); vi.unstubAllEnvs(); localStorage.clear(); });

describe("sign-in session", () => {
  it("is kept in localStorage, never in a cookie the web host would be sent", async () => {
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://example.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
    vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", "https://twin.example.test");
    const user = { id: "u1", aud: "authenticated", email: "friend@example.com" };
    const session = { access_token: "invented-access", refresh_token: "invented-refresh", token_type: "bearer", expires_in: 3600, user };
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => new Response(JSON.stringify(session), { headers: { "content-type": "application/json" } })));
    const { getSupabase } = await import("../lib/supabase");
    const { error } = await getSupabase().auth.verifyOtp({ email: "friend@example.com", token: "123456", type: "email" });
    expect(error).toBeNull();
    expect(document.cookie).toBe("");
    expect(Object.values(localStorage).join()).toContain("invented-refresh");
    expect(getSupabase()).toBe(getSupabase());
  });
});
