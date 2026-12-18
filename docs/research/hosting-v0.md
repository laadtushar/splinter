# Hosting the Twin core and friend sign-in (ticket #51)

Read 2026-12-18. Tags: **[Certain]** read on the owning page, **[Likely]** inferred from sources or standard behaviour, **[Guessing]** not verified. Prices are list prices before tax.

## Constraints from earlier decisions
Supabase Pro (Postgres + pgvector); Python core holds the Twin conversation (ADR 0004); web UI on Vercel; Claude API for generation; candidate embedder Qwen3-Embedding-0.6B (BGE-M3, e5 under test). Load: tens of conversations a day. Core calls are `/v1/ask` etc. over HTTP from the web app (docs/design/2026-12-05/architecture.md).

## What a 0.6B embedder needs
- Qwen3-Embedding-0.6B: 0.6B params, BF16, 100+ languages, 1024 dims, instruction-aware queries ([model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)). [Certain]
- The card ships a CPU Text Embeddings Inference image: "Or on CPU devices as: docker run … text-embeddings-inference:1.7.2 --model-id Qwen/Qwen3-Embedding-0.6B". [Certain] CPU is a supported path.
- Memory ~1.2 GB in BF16, ~2.4 GB in fp32, plus runtime; size the instance at 4 GiB. [Likely]
- Latency: a short chat query (tens of tokens) on 2 vCPU is probably 100–400 ms; I did not benchmark. [Guessing] Bulk re-embedding of the corpus is the heavy job; run it as an offline batch (Modal or the Owner's machine), not on the live path. [Likely]
- The query path needs the same model that embedded the corpus, so the embedder choice cannot differ between ingestion and serving.

## Options

| | Monthly at this load | Cold start | Regions | CPU 0.6B | Per-Owner replication |
|---|---|---|---|---|---|
| **Cloud Run** | ~$0–5 scale-to-zero; ~$32–39 with 1 warm instance (2 vCPU, 4 GiB) | Model load on start: 10–30 s [Guessing]; startup boost or min-instance avoids it | Mumbai (asia-south1), London (europe-west2) both priced [Certain] | Yes, in-process | One service per Owner from one image; idle Owner costs ~$0 |
| **Fly.io** | 2 shared vCPU / 4 GB ≈ $25.40 always on; `shared-cpu-2x` 2 GB $13.39 | Machines can stop/start; start cost similar to model load [Likely] | London (`lhr`) listed [Certain]; no Mumbai in the regions table I read, nearest Singapore (`sin`) [Likely] | Yes | One app per Owner via Machines API |
| **Render** | Web-service tiers not confirmed from the page I read | Free tier spins down, always-on tiers don't [Likely, unverified] | Believed no Mumbai [Guessing] | Yes | One service per Owner, Blueprints |
| **Modal (embedding only)** | $0 at this load; Starter has "$30 / month free credits" | Container + model load, seconds to tens of seconds [Guessing]; snapshotting can cut it | Region choice not verified | Yes, GPU optional | One workspace/app, multi-tenant by arg |
| **Hosted API (Voyage)** | $0; voyage-4-lite $0.02 / M tokens, first 200 M free | None | Vendor-hosted, external | n/a | Trivial (one key) |
| **Supabase Edge Functions** | Included | n/a | Follows Supabase | n/a | n/a |

Sources: Cloud Run [pricing](https://cloud.google.com/run/pricing) ("Idle time (Min instance) … $0.0000025" per vCPU- or GiB-second; "2 million requests free"; Mumbai and London both in the region tiers); Fly [pricing](https://docs.fly.io/about/pricing) ("shared-cpu-2x … 4GB $25.40", "Billed by the second while running") and [regions](https://docs.fly.io/reference/regions); Modal [pricing](https://modal.com/pricing) ("CPU $0.0000131 / core / sec", "$30 / month free credits"); Voyage [pricing](https://docs.voyageai.com/docs/pricing) ("voyage-4-lite … $0.02"; "first 200 million tokens … free"). Railway was not checked and is left out; Render's page scrape was ambiguous (its plan rows looked like database tiers), so its numbers are unconfirmed.

Cloud Run idle maths: 2 vCPU × 2.59 M s × $0.0000025 ≈ $13, plus 4 GiB × 2.59 M s × $0.0000025 ≈ $26, so ≈ $39 at the base tier, ≈ $32 at the discounted tier. [Likely: I did not map each column to Mumbai or London exactly.]

### Why not Supabase Edge Functions
The built-in model is `gte-small`: "exclusively caters to English texts, and any lengthy texts will be truncated to a maximum of 512 tokens" ([docs](https://supabase.com/docs/guides/functions/ai-models)). [Certain] Friends write Hinglish and Indian-language chat, so it is wrong for the corpus, and it is not the model under evaluation. It also cannot host the Python core. Unsuitable.

### Why not a hosted embedding API now
Cheap and no cold start, but: (a) every pseudonymised Record chunk and query leaves for a third party, which ADR 0003 refuses for Adaption and which should be an explicit decision here too; (b) Hinglish quality of voyage-4 is untested [Guessing]; (c) vendor lock to one vector space. Keep as the fallback if CPU latency proves poor. The Qwen3 card also reports MTEB multilingual 64.33 vs BGE-M3 59.56 and multilingual-e5-large-instruct 63.22 [Certain, vendor-reported], so it is a sensible default to test.

## Per-Owner replication
Architecture already says Access, RLS and the Vault are per Owner (ADR 0002; vault risk "before a second Owner joins"). So replicate the stack, not tenants: one Supabase project + one core service + one Vercel project per Owner, all from one image and one migration set, created by a script. Supabase Pro is **$25/month** per project ([pricing](https://supabase.com/pricing)) [Certain], so the per-Owner floor is Supabase, not compute. Scale-to-zero (Cloud Run) keeps an idle Owner's compute near $0, which suits a later hosted service. Fly's app-per-Owner is equally scriptable but always-on costs more.

## Sign-in for friends
Recommendation: **Supabase Auth email OTP (6-digit code) with custom SMTP, invite-only.**
- Custom SMTP is mandatory: the default server sends only to team addresses and is limited to "2 messages per hour", "the same on every plan" ([docs](https://supabase.com/docs/guides/auth/auth-smtp)). [Certain]
- Enabling SMTP in the dashboard sets the limit to 30/hour; via the Management API it stays 2 until `rate_limit_email_sent` is set. [Certain] Set it explicitly.
- Prefer OTP over link: mail scanners and in-app mail browsers can consume one-time links before the friend taps them, and students on shared devices open mail on a different device from the chat. [Likely] A typed code avoids both. Supabase also recommends passwordless OTP and CAPTCHA against abuse. [Certain]
- Invite-only: disable open sign-up, create the user from the Grant flow (Admin invite), then OTP for sign-in. The existing sign-in token hook adds the Grant claims.
- Sending: SPF, DKIM, DMARC on a dedicated `auth.` subdomain, a second SMTP provider on standby (the doc lists Resend, SES, Postmark, Brevo). Test delivery to Gmail and the Indian providers friends use before launch. [Likely]
- Long sessions: fewer sign-ins, fewer mails.

## Supabase region
Facts: London `eu-west-2` and Mumbai `ap-south-1` are both available; a region "cannot be changed" later ([regions](https://supabase.com/docs/guides/platform/regions)). [Certain]

Reasoning: Each ask makes several DB round trips (RLS retrieval, brief, transcript write), so core and DB must share a region; the friend-to-core hop happens once per ask, and a Claude reply takes seconds. London↔India RTT is roughly 120–160 ms [Likely]: one extra hop, not per query. So the latency gap is small against generation time, and the decision turns on data location: the Owner's corpus is UK-held, and moving friends' pseudonymised Records to India adds a cross-border transfer question. [Guessing, not legal advice]

**Recommendation: London (`eu-west-2`) for Supabase, Cloud Run `europe-west2` for the core.** Switch to Mumbai only if a measured p95 from friends in India exceeds an agreed budget (say 4 s end to end); the web UI on Vercel is edge-cached so it is fast anyway. Because regions are fixed, run a 1-day test from India against the London stack before the first friends are invited.

## Recommendation
1. Core on **Google Cloud Run, europe-west2**, one service per Owner, 2 vCPU / 4 GiB, min-instances 0 at first, 1 once friends start (avoids model-load cold starts).
2. Qwen3-Embedding-0.6B **in-process on CPU** for live queries; bulk ingestion embedding as an offline batch (Modal or local). Voyage is the fallback.
3. Supabase Pro **London**; Auth **email OTP + custom SMTP, invite-only**.
4. Estimated infra: **~$25 Supabase + $0–5 (scale-to-zero) or ~$35 (one warm instance) Cloud Run + SMTP free tier ≈ $30–65/month per Owner**, excluding Claude API usage. SMTP price not verified. [Guessing]

Open items that could change this: measured CPU latency and cold start for the chosen embedder; Render and Railway prices; Hinglish retrieval quality across Qwen3, BGE-M3, e5 and Voyage; a legal view on India transfers.
