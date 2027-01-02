import { readConfig } from "./config";

/** What every response carries, files included (`next.config.ts`). The Content-Security-Policy is per request: `proxy.ts`. */
export const SECURITY_HEADERS = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "X-Frame-Options", value: "DENY" }, // for a browser that does not know frame-ancestors
  { key: "Referrer-Policy", value: "no-referrer" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), payment=(), usb=()" },
  // No includeSubDomains: an Owner may use a domain whose other names are not ours to decide for.
  { key: "Strict-Transport-Security", value: "max-age=63072000" },
];

const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);

function origin(name: string, value: string): string {
  const url = URL.canParse(value) ? new URL(value) : null;
  const secure = url?.protocol === "https:" || (url?.protocol === "http:" && LOOPBACK.has(url.hostname));
  if (url && secure && !url.hostname.includes("*")) return url.origin; // a policy would read a * as "any host"
  throw new Error(`${name} must be one https:// address (http:// only for localhost)`);
}

/**
 * The only other origins the browser may call: the configured Supabase project and Twin service. An address that is
 * missing adds nothing (the pages then say that the site is not configured); one that is malformed is an error, and
 * `next.config.ts` calls this so that it stops the build.
 */
export function connectOrigins(): string[] {
  const config = readConfig();
  if (!config) return [];
  return [...new Set([origin("NEXT_PUBLIC_SUPABASE_URL", config.supabaseUrl), origin("NEXT_PUBLIC_TWIN_API_URL", config.twinApiUrl)])];
}

/**
 * No 'strict-dynamic': it would also run an inline script that another script adds to the page, and every script here is
 * one of this site's own files, which 'self' covers. `dev` allows what `next dev` needs (eval for React's error stacks,
 * inline styles for hot reload); never in a build.
 */
export function contentSecurityPolicy(nonce: string, dev = false): string {
  return [
    "default-src 'none'",
    `script-src 'self' 'nonce-${nonce}'${dev ? " 'unsafe-eval'" : ""}`,
    `style-src 'self' ${dev ? "'unsafe-inline'" : `'nonce-${nonce}'`}`,
    "img-src 'self'",
    "font-src 'self'",
    ["connect-src 'self'", ...connectOrigins()].join(" "),
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'", // every form is sent by script
    "frame-ancestors 'none'",
  ].join("; ");
}
