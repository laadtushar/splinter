# Twin web chat (S4b)

The browser side of the Twin for invited friends (Grantees): email sign-in with a 6-digit code, the notice and "I agree" step, the chat with a thumb up/down (and three optional reasons) under each Twin reply, sign out, and one-click withdrawal. The same app holds the rating page (below). The chat talks to the Twin API (`POST /v1/ask`, `POST /v1/feedback`, `POST /v1/withdraw`, contract in the docstring of `core/src/splinter/twin/app.py`) with the user's Supabase access token as the bearer.

Next.js (App Router), TypeScript, pnpm. The pages do their work in the browser: there is no API route and no secret, and the only server code sets the security headers (below). It holds only the Supabase **publishable** key. No analytics, no third-party scripts, no telemetry (`NEXT_TELEMETRY_DISABLED=1` is set in every script and in CI).

## Environment variables

All three are public and are baked into the browser bundle at build time. Copy `.env.example` to `.env.local` for local work (never commit it).

| Variable | Value |
|---|---|
| `NEXT_PUBLIC_SUPABASE_URL` | the Owner's project URL, `https://<ref>.supabase.co` |
| `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY` | the project's publishable key (`sb_publishable_…`, or the legacy `anon` key) |
| `NEXT_PUBLIC_TWIN_API_URL` | the Twin API base URL, e.g. the Cloud Run service URL, no trailing path |

The Twin API answers this site only if its origin is listed in the API's `SPLINTER_WEB_ORIGINS` (comma-separated, `https://` origins, `http://localhost:3000` for local work; `core/src/splinter/twin/cors.py`). Without it the browser blocks every call and the chat shows "Could not reach the chat".

Never set a service-role or secret key anywhere in this app. `pnpm scan` fails the build if one reaches the output.

## Local development

```
cd web
pnpm install
cp .env.example .env.local   # fill in the three values
pnpm dev                     # http://localhost:3000
pnpm typecheck && pnpm test && pnpm scan && pnpm headers   # scan builds the app, headers starts that build
```

`pnpm scan` builds the app (with placeholder public values if none are set) and fails if `.next` contains `service_role`, `SUPABASE_SERVICE_ROLE`, an `sb_secret_…` key, or a JWT whose payload has `"role":"service_role"`. `pnpm scan --no-build` scans an existing build. Server-side source maps are skipped because the libraries' doc comments name `service_role` (to warn against it); they are never served.

For sign-in against a local Supabase stack, add `http://localhost:3000` to the stack's `site_url` / `additional_redirect_urls` and read codes from its Inbucket mail viewer. The Twin API must also answer the browser's cross-origin requests from the site's origin (see "Cross-origin calls" below).

## Security headers

Every page carries a Content-Security-Policy that runs only the app's own scripts and styles and lets the browser call only the two configured addresses (`NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_TWIN_API_URL`). Scripts are allowed by a nonce, a random value made for each visit in `proxy.ts`. The price is that every page is rendered on request and is never cached, because a page made at build time cannot carry a nonce (`connection()` in `app/layout.tsx`). The alternative, fixed headers, would have to allow every inline script, because Next.js writes its own into each page. The other headers (`nosniff`, no framing, no referrer, no camera, microphone or location, HTTPS only) are in `next.config.ts` and go on every file too. All of them are built in `lib/security-headers.ts`.

- A missing address adds nothing to the policy, and the page says "This site is not configured yet". A malformed one (not `https://`, or with a `*`) stops the build with the variable's name.
- A new outside address, an image from elsewhere, an inline `style` or a third-party script is refused until `lib/security-headers.ts` allows it. The Vercel toolbar on preview deployments is refused too.
- `pnpm headers` starts the built app and checks the headers and nonces of every page (also in CI).

## Tests

The web tests answer `fetch` with the service's own replies, from `__tests__/service-replies.json`: one example of each shape and of every reason the service gives for a refusal, taken from the real app by `core/tests/test_web_replies.py`. A new reason without an example fails that test. Never edit the file by hand. When that test fails, renew it from `core/` with `UPDATE_WEB_REPLIES=1` set on the pytest run (database needed), then run `pnpm typecheck && pnpm test` here.

## Deploy to Vercel Hobby

1. Import the repository in Vercel and set **Root Directory** to `web`. Framework preset: Next.js. Build command and output are the defaults.
2. Add the three variables above for Production (and Preview if wanted). Use the Owner's project, never one with real data for a preview that others can open.
3. Deploy, then do the Supabase URL steps in `docs/ops/supabase-setup.md` (step 14) with the production URL.
4. Turn off Vercel Web Analytics and Speed Insights (they are off by default; do not enable them).

**Licence limit.** The Hobby plan is for personal, non-commercial use only (spec §10). It fits the closed study with a few invited friends; it does not fit a hosted service for others. If the study becomes anything more, move off Hobby first.

## Cross-origin calls

The browser calls the Twin API directly, so the API (a different origin from this site) must send CORS headers. It does: `core/src/splinter/twin/cors.py` answers the `OPTIONS` preflight and sets `Access-Control-Allow-Origin` for an origin listed in `SPLINTER_WEB_ORIGINS`, allows `authorization, content-type` and exposes `Retry-After`. Set the variable as in `deploy/README.md`; a look-alike origin gets no CORS headers (`core/tests/test_threats.py`).

## Behaviour notes

- Sign-in never creates a user (`shouldCreateUser: false`) and always shows the same text after an email is submitted, whether or not it is invited. Supabase's email templates must contain `{{ .Token }}` so the email carries a code.
- A new conversation's first request returns the notice with no reply; "I agree" repeats the request with `conversation_id`, the same message and `agree: true`. Every new conversation asks again.
- Errors: 403 `grant_inactive` ends access; 403 `friend_chat_closed` says the chat is not open; 429 pauses sending for `Retry-After` seconds; 502/503 say try again; 401 signs the user out.
- Feedback: each reply that has a `turn_id` shows "Good reply" / "Bad reply" buttons (`aria-pressed`); a bad reply offers "Doesn’t sound like them", "Wrong fact" and "Something's off", all optional. A second tap sends a replacement for the same turn. A failed send shows an error with "Try again"; 401 signs out and any 403 shows "Access ended". The pause line has no `turn_id`, so no thumbs.
- Withdraw: confirm step, `POST /v1/withdraw`, sign out, confirmation page.

## Owner Grant page (S4)

`/grants` is the Owner's page for the friends' Grants: each Grant's display name, status and Facets, a Facet checkbox set with Save (narrow, or widen back; never the Vault), and Revoke behind a confirm step. It calls `POST /v1/grants/list|revoke|facets` (contract in `core/src/splinter/twin/app.py`); a Grantee's session is told the page is not for it and the API answers 403 anyway. It has no export or download, and no response carries an email or a Pseudonym. Adding a friend is not here: it needs the Pseudonym key and the Supabase admin key, so it stays the Owner's command on their own machine (`python -m splinter.twin.grants create`). A revoke ends access only; the friend's chats are erased by the friend's own withdrawal.

## Waking the service

The service sleeps when idle. When a sign-in form opens (on any page), the browser sends one `GET /healthz` to the Twin API, with no token, once per page load, and ignores the answer (`wake` in `lib/twin-api.ts`).

## Rating page (`/rate`)

A rater (a Grantee, or a stranger with a rating-only Grant) signs in as for the chat and does their own blind trials: the two registered covariate questions first, then every ranking pool, then the forced-choice trials (left and right reply, "Which is the real reply?" or "Which sounds more like the Owner?", and a 1 to 5 confidence; on the topic trials of H1t, "Which one did the Owner write?", then, once that choice is saved, whether the rater had seen either text before), over four sittings for a Grantee and two for a stranger (the page pauses before each new one), resumable at any point. The last screen asks whether they looked the study up and, for a Grantee only, how often they remembered the real reply (one submit saves both). Nothing shows feedback, a score, an arm or the real side, and a saved answer cannot be changed. Once the ratings are released (`rating_site release`), nothing more is saved and the page says "Rating has closed. Thank you." to anyone who had not finished, as soon as they open it. It calls `POST /v1/rating/next|agree|covariates|answer|seen|closing` (contract in `core/src/splinter/twin/app.py`); the Owner's session is told the page is not for it and the API answers 403. Trials are loaded and ratings exported with `python -m splinter.eval.rating_site` (`docs/runbooks/freeze-day.md` step 27). A stranger (preregistration H8) signs in the same way with a rating-only Grant (`python -m splinter.twin.grants create --rating-only --adult`): the token's `grant_kind` claim sends them from `/` to `/rate`, so they never see the chat; the database, not the page, is what refuses them everything else. `/rate` shows them Withdraw with a confirm step; a Grantee withdraws from the chat page. Before the first item every rater sees the rating notice and "I agree" (`POST /v1/rating/agree`). The page reads `grant_id` and `grant_kind` from the access token (`lib/claims.ts`): the sign-in hook's claims are not in `session.user`.

## Owner review page (S7)

`/review` is the Owner's page: recent replies, flags (kind and outcome only), compare-two-replies, rewrite with a tag (style, fact, judgement) and a "what would you do" vignette. It calls `POST /v1/review/*` (contract in `core/src/splinter/twin/app.py`); a Grantee's session is told the page is not for it and the API answers 403 anyway.
