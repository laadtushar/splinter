import { NextResponse, type NextRequest } from "next/server";
import { contentSecurityPolicy } from "./lib/security-headers";

/** A fresh nonce for each page. Next.js reads it from the request's policy and puts it on its own scripts while it renders. */
export function proxy(request: NextRequest) {
  const nonce = Buffer.from(crypto.randomUUID()).toString("base64");
  const policy = contentSecurityPolicy(nonce, process.env.NODE_ENV === "development");
  const headers = new Headers(request.headers);
  headers.set("Content-Security-Policy", policy);
  const response = NextResponse.next({ request: { headers } });
  response.headers.set("Content-Security-Policy", policy);
  return response;
}

// Everything but the built files. Prefetches are not left out, as the Next.js guide does: that page could be shown with no policy.
export const config = { matcher: "/((?!_next/static/).*)" };
