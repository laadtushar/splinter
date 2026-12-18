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

## Free-tier stack (added 2026-12-18; Owner: free tiers first, region irrelevant)
All pages read 2026-12-18. ⚠ marks a clause that bars or undermines commercial/production use.

**Database**
- **Supabase Free** ([pricing](https://supabase.com/pricing)): "Free projects are paused after 1 week of inactivity. Limit of 2 active projects", 500 MB database, shared CPU, 500 MB RAM, 5 GB egress, 50,000 MAU. [Certain] Backups: "Daily backups stored for 7 days" is listed under Pro only, so none on Free. [Certain] pgvector is a documented extension ([docs](https://supabase.com/docs/guides/database/extensions/pgvector)). Custom SMTP "work[s] on the Free Plan" ([docs](https://supabase.com/docs/guides/auth/auth-smtp)). [Certain]
  - ⚠ [Terms](https://supabase.com/terms): Customer "accesses and uses the Services for purposes relating to a trade, business, craft, or profession and not as a consumer." I saw no Free-plan carve-out, so it applies to Free. [Likely] The Terms define the DPA by reference ([DPA](https://supabase.com/legal/dpa)); I found no text limiting it to paid plans, but did not confirm it covers Free. [Guessing]
- **Neon Free** ([pricing](https://neon.com/pricing), [plans](https://neon.com/docs/introduction/plans)): 100 projects, "1 GB of storage per project", "100 CU-hrs monthly per project", up to 2 CU (8 GB RAM), scale to zero "after 5 minutes", no card. [Certain] It wakes on request rather than being paused for a week. pgvector support not checked on these pages.
- **Aiven Free** ([page](https://aiven.io/free-postgresql-database)): "1GB of storage, 1GB of RAM, and 1 CPU", no HA, docs-only support, "Service powers off after a period of inactivity"; pgvector listed. [Certain]
- **Nile Free** ([pricing](https://www.thenile.dev/pricing)): "No pauses, always available", 1 GB storage, 500 connections; "Unlimited # of vector embeddings". [Certain]
- **Prisma Postgres Free** ([pricing](https://www.prisma.io/pricing)): "Free forever for production apps within its limits", 2 GB, 200k operations. pgvector not checked. [Certain]
- **Xata, Tembo:** pages did not render usable text; not verified.

**Compute (embedder needs ~2–4 GiB)**
- **Cloud Run** ([pricing](https://cloud.google.com/run/pricing)): request-based free tier "180,000 vCPU-seconds", "360,000 GiB-seconds", "2 million requests" per month. [Certain] A 4 GiB instance gets ~25 h/month; at tens of chats a day with ~30 s of billed time each (including model load) that is roughly 50 × 30 × 4 ≈ 6,000 GiB-s per day, ≈180k a month, so it fits. [Likely] Billing account (card) required. [Likely]
- **Oracle Always Free** ([docs](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)): A1 gives "1,500 OCPU hours and 9,000 GB hours per month", "equivalent to 2 OCPUs and 12 GB" for Always Free tenancies (not 4/24). ⚠ "Idle Always Free compute instances may be reclaimed by Oracle" (95th-percentile CPU <20% over 7 days). [Certain] Fits the model; a chat service this quiet is exactly "idle", so it needs a keep-busy job or Pay As You Go.
- **Hugging Face Spaces** ([docs](https://huggingface.co/docs/hub/spaces-overview)): "Gradio and Docker Spaces run on compute and require a paid plan to create"; free hardware sleeps. Ruled out. [Certain]
- **Koyeb** ([pricing](https://www.koyeb.com/pricing)): Free is 0.25 vCPU, 1 GB RAM. Too small. **Railway** ([free plan](https://docs.railway.com/reference/pricing/free-trial)): Free services "up to 1 vCPU and 0.5 GB RAM", "sleeps after 5 to 10 minutes". Too small. **Render** ([free](https://render.com/docs/free)): "Do not use them for production applications"; 750 h/month; spins down after 15 min idle. ⚠ [Certain]
- **Fly.io** ([pricing](https://docs.fly.io/about/pricing)): "$5 of usage every month once you add a card", up to 3 Machines. A 2 GB machine is $13.39/month, so it is not free. [Certain]

**Embedding APIs:** Voyage: "first 200 million tokens … free" ([pricing](https://docs.voyageai.com/docs/pricing)); I did not read its terms. Jina: "free tokens" for new users, hosted API commercial use "covered by the service terms", but its open weights are CC BY-NC ([page](https://jina.ai/embeddings/)). ⚠ Cohere: "Trial keys are free but limited", "1,000 API calls a month", "Production keys are paid" ([limits](https://docs.cohere.com/docs/rate-limits)); trial is not for production. ⚠ [Certain]

**Web UI:** Vercel Hobby: "only use the Services under a Hobby plan for your personal or non-commercial use" ([terms](https://vercel.com/legal/terms)); it can also pause a Hobby team over limits. ⚠ Fine for a closed research study, not for a hosted service. Cloudflare Pages/Workers Free: 500 builds/month, 100,000 Worker requests/day ([pricing](https://developers.cloudflare.com/workers/platform/pricing/)); I saw no non-commercial clause but did not read its terms. [Guessing]

**Email (Supabase SMTP):** Resend Free "Daily limit 100" ([pricing](https://resend.com/pricing)); Brevo free "up to 300 emails per day" ([pricing](https://www.brevo.com/pricing/)); SES: free plan "available for 6 months", then paid at $0.10 per 1,000 ([pricing](https://aws.amazon.com/ses/pricing/)). Nine friends fit any of them.

### $0/month v0 stack
Supabase Free (or Neon Free to avoid weekly pausing) + Cloud Run free tier running Qwen3-0.6B in-process + Vercel Hobby + Resend free SMTP. Claude API usage is the only cost.

| What breaks first | Why | Paid fix |
|---|---|---|
| Project pause | Supabase Free pauses after 1 week idle (a quiet study will hit it) | Pro $25, or Neon Free |
| Cold starts | scale-to-zero reloads the model, ~10–30 s [Guessing] | Cloud Run min-instance 1 (~$32–39) |
| RAM | Cloud Run free GiB-seconds if traffic grows; Supabase 500 MB RAM under pgvector | larger instance; Pro |
| Storage | 500 MB database | Pro 8 GB |
| Terms | Vercel Hobby non-commercial; Supabase business-use warranty | Vercel Pro / Cloudflare before any hosted service |
