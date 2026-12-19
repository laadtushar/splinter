#!/usr/bin/env node
// Builds the web app and fails if the built output holds anything that looks like a Supabase
// service-role or secret key (spec S4 acceptance 8). The browser may hold the publishable key only.
import { spawnSync } from "node:child_process";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(fileURLToPath(import.meta.url), "..", "..");
const outDir = join(root, ".next");

// Placeholder public values so the build runs anywhere; they are not real and are inlined by design.
const env = {
  ...process.env,
  NEXT_TELEMETRY_DISABLED: "1",
  NEXT_PUBLIC_SUPABASE_URL: process.env.NEXT_PUBLIC_SUPABASE_URL || "https://example.supabase.co",
  NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY: process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY || "sb_publishable_placeholder",
  NEXT_PUBLIC_TWIN_API_URL: process.env.NEXT_PUBLIC_TWIN_API_URL || "https://twin.example.test",
};

if (!process.argv.includes("--no-build")) {
  const build = spawnSync("pnpm", ["exec", "next", "build"], { cwd: root, env, stdio: "inherit" });
  if (build.status !== 0) {
    console.error("bundle-scan: the build failed");
    process.exit(build.status ?? 1);
  }
}

// supabase-js itself tests `startsWith("sb_secret_")` (it refuses a secret key in a browser), so the bare
// prefix is not a finding; a prefix followed by key characters is. The other two are literal.
const LITERALS = ["service_role", "SUPABASE_SERVICE_ROLE"];
const SECRET_KEY = /sb_secret_[A-Za-z0-9_-]{8,}/;
const JWT = /eyJ[A-Za-z0-9_-]{5,}\.(eyJ[A-Za-z0-9_-]{5,})\.[A-Za-z0-9_-]*/g;

// Server-side source maps hold the libraries' doc comments (which name `service_role` to warn against it)
// and are never served; a map under static/ would be served, so that one is scanned.
const skip = (path) => path.endsWith(".map") && !relative(outDir, path).startsWith("static");

function* walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (relative(outDir, path) === "cache") continue; // the build cache is not shipped
    const st = statSync(path);
    if (st.isDirectory()) yield* walk(path);
    else if (st.size < 50_000_000 && !skip(path)) yield path;
  }
}

function jwtRole(payload) {
  try {
    return JSON.parse(Buffer.from(payload, "base64url").toString("utf8")).role;
  } catch {
    return null;
  }
}

const findings = [];
let files = 0;
for (const file of walk(outDir)) {
  files += 1;
  const text = readFileSync(file).toString("latin1");
  for (const lit of LITERALS) if (text.includes(lit)) findings.push(`${relative(root, file)}: contains "${lit}"`);
  if (SECRET_KEY.test(text)) findings.push(`${relative(root, file)}: contains an "sb_secret_" key`);
  for (const m of text.matchAll(JWT)) {
    if (jwtRole(m[1]) === "service_role") findings.push(`${relative(root, file)}: a JWT whose payload has "role":"service_role"`);
  }
}

if (findings.length) {
  console.error("bundle-scan FAILED:\n" + findings.map((f) => "  " + f).join("\n"));
  process.exit(1);
}
console.log(`bundle-scan ok: ${files} files under .next, no service-role or secret key material`);
