#!/usr/bin/env node
// Starts the built app and fails if a page lacks a security header, if one of its scripts has no nonce (the browser would
// refuse it and the page would stay on "Loading"), or if two visits share a nonce. Run after `pnpm build`.
import { spawn } from "node:child_process";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(fileURLToPath(import.meta.url), "..", "..");
const PORT = process.env.PORT || "3987";
const base = `http://127.0.0.1:${PORT}`;
const PAGES = ["/", "/rate", "/review", "/grants", "/no-such-page"];
const HEADERS = ["x-content-type-options", "x-frame-options", "referrer-policy", "permissions-policy", "strict-transport-security"];

const findings = [];
const need = (ok, text) => { if (!ok) findings.push(text); };

async function visit(path, init) {
  const res = await fetch(base + path, init);
  for (const name of HEADERS) need(res.headers.has(name), `${path}: no ${name}`);
  return { res, text: await res.text() };
}

async function page(path, init) {
  const { res, text } = await visit(path, init);
  const policy = res.headers.get("content-security-policy") ?? "";
  const nonce = policy.match(/script-src [^;]*'nonce-([^']+)'/)?.[1];
  need(nonce, `${path}: no policy with a nonce`);
  need(!policy.includes("unsafe-"), `${path}: the policy has an unsafe- source`);
  const scripts = text.match(/<script\b[^>]*>/g) ?? [];
  need(scripts.length > 0, `${path}: no script at all`);
  need(scripts.every((tag) => tag.includes(`nonce="${nonce}"`)), `${path}: a script without the nonce`);
  need(!/<[a-z][^>]* style="|<style\b(?![^>]*\bnonce=)/.test(text), `${path}: an inline style, which the policy refuses`);
  return { nonce, text };
}

const server = spawn(process.execPath, [join(root, "node_modules/next/dist/bin/next"), "start", "-H", "127.0.0.1", "-p", PORT],
  { cwd: root, stdio: ["ignore", "ignore", "inherit"] });
let exited = false;
server.on("exit", () => { exited = true; });
try {
  for (let i = 0; ; i++) {
    if (exited || i === 100) throw new Error("the built app did not start: run `pnpm build` first, or set PORT to a free one");
    if (await fetch(base).then(() => true, () => false)) break;
    await new Promise((done) => setTimeout(done, 200));
  }
  let file;
  for (const path of PAGES) {
    const first = await page(path);
    need(first.nonce !== (await page(path)).nonce, `${path}: two visits share a nonce`);
    await page(path, { headers: { purpose: "prefetch", "next-router-prefetch": "1" } });
    file ??= first.text.match(/src="(\/_next\/static\/[^"]+\.js)"/)?.[1];
  }
  need(file, "no built file found in the pages");
  if (file) await visit(file);
} catch (e) {
  findings.push(e.message);
} finally {
  server.kill();
}

if (findings.length) {
  console.error("headers-check FAILED:\n" + findings.map((f) => "  " + f).join("\n"));
  process.exit(1);
}
console.log(`headers-check ok: ${PAGES.length} pages and a built file`);
