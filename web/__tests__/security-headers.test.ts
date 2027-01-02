import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { connectOrigins, contentSecurityPolicy, SECURITY_HEADERS } from "../lib/security-headers";

const configure = (supabase: string, twin: string) => {
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", supabase);
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", "sb_publishable_x");
  vi.stubEnv("NEXT_PUBLIC_TWIN_API_URL", twin);
};
const directives = (policy: string) => new Map(policy.split("; ").map((d) => [d.split(" ")[0], d.split(" ").slice(1)]));

beforeEach(() => configure("https://example.supabase.co", "https://twin.example.test/"));
afterEach(() => vi.unstubAllEnvs());

describe("the Content-Security-Policy", () => {
  it("lets the browser call the two configured origins and no other", () => {
    configure("https://one.supabase.co/", "https://other.example.test/base/");
    expect(directives(contentSecurityPolicy("n")).get("connect-src")).toEqual(["'self'", "https://one.supabase.co", "https://other.example.test"]);
  });

  it("names an origin once when both addresses share it", () => {
    configure("https://one.example.test/auth", "https://one.example.test/twin");
    expect(connectOrigins()).toEqual(["https://one.example.test"]);
  });

  it("adds no origin when an address is missing", () => {
    configure("https://one.supabase.co", "");
    expect(directives(contentSecurityPolicy("n")).get("connect-src")).toEqual(["'self'"]);
  });

  it.each(["twin.example.test", "http://twin.example.test", "https://*", "https://*.example.test", "javascript:alert(1)", "https://a.test; script-src *"])(
    "refuses the address %s, naming its variable", (address) => {
      configure("https://one.supabase.co", address);
      expect(connectOrigins).toThrow(/NEXT_PUBLIC_TWIN_API_URL/);
      configure(address, "https://twin.example.test");
      expect(connectOrigins).toThrow(/NEXT_PUBLIC_SUPABASE_URL/);
    });

  it("allows plain http for a local service only", () => {
    configure("http://127.0.0.1:54321", "http://localhost:8080");
    expect(connectOrigins()).toEqual(["http://127.0.0.1:54321", "http://localhost:8080"]);
  });

  it("runs only scripts and styles with the nonce, and allows nothing it does not name", () => {
    const policy = contentSecurityPolicy("abc");
    const d = directives(policy);
    expect(policy).not.toMatch(/unsafe-|strict-dynamic|\*|data:|blob:/);
    expect(d.get("script-src")).toContain("'nonce-abc'");
    expect(d.get("style-src")).toContain("'nonce-abc'");
    for (const name of ["default-src", "object-src", "base-uri", "form-action", "frame-ancestors"]) expect(d.get(name)).toEqual(["'none'"]);
  });
});

it("every response carries the other headers", () => {
  expect(SECURITY_HEADERS.map((h) => h.key)).toEqual(
    ["X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy", "Permissions-Policy", "Strict-Transport-Security"]);
});
