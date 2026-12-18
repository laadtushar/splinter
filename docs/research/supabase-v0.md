# Supabase plan, region and settings for v0 (2026-12-18)

Ticket: "Which Supabase plan, region and settings does v0 need?"
Context: `docs/design/2026-12-05/` (architecture.md, record-store/design.md, access/design.md). Per-grant RLS on vector queries is already covered in `docs/research/infra.md` §3 and not repeated here.

All sources were read on **2026-12-18** (pricing included). Tags: **[Certain]** = quoted from a primary source; **[Likely]** = inference from primary sources; **[Guessing]** = my estimate, not sourced.

## Answer

- **Plan: Pro ($25/month), one project on the included Micro compute.** Free works for development but not for friends: it pauses after a week of inactivity and has no backups.
- **Region: one specific region, chosen to sit next to the Twin core service.** London (`eu-west-2`) if the service runs in the UK or EU; Mumbai (`ap-south-1`) if it runs in India. Not a "general region", which may land in another country. The region cannot be changed later.
- **Must-do settings:** custom SMTP for invites (the built-in mailer only emails project team members, 2 per hour), the custom access-token hook (available on every plan), pgvector ≥ 0.8 with `hnsw.iterative_scan` turned on for RLS/Facet-filtered queries, and a weekly `supabase db dump` kept off-platform alongside the 7-day daily backups.
- **Terms:** customer data is not used to train AI models without written consent. Supabase may process data wherever it and its sub-processors have facilities; hosting is AWS. Deleted projects, backups included, are purged within 30 days.
- **Expected cost: about $25/month.** Add $10/month only if the Python service also needs a second project (for example staging).

## 1. Plan: Free vs Pro

| | Free | Pro |
|---|---|---|
| Price | $0 | from $25/mo, first project's Micro compute covered by $10 credit |
| Pausing | "Free projects are paused after 1 week of inactivity." | "Paid projects can't be paused." |
| DB size | 500 MB database size, Nano compute (up to 0.5 GB RAM, shared) | 8 GB disk per project, then $0.125/GB; Micro 1 GB RAM |
| Backups | none ("Automatic backups: Not included in free") | "Daily backups stored for 7 days"; PITR is an add-on "from $100/month" |
| Auth | 50,000 MAU; Auth Hooks: "Custom Access Token (JWT)"; custom SMTP included | 100,000 MAU |

Sources:
- https://supabase.com/pricing — "Free projects are paused after 1 week of inactivity. Limit of 2 active projects."; "500 MB database size"; "Shared CPU • 500 MB RAM"; Pro: "8 GB disk size per project then $0.125 per GB", "Daily backups stored for 7 days"; "Paid plans include $10/mo in compute credits, enough to cover one Micro instance."; Point in Time Recovery "Starts from $100/month"; Free Auth table: "Auth Hooks | Custom Access Token (JWT), Send custom email/SMS", "Custom SMTP server | Included in free". **[Certain]**
- https://supabase.com/docs/guides/platform/upgrading — "Paid projects can't be paused."; "When a project is paused, users have a 1-year window to restore the project". **[Certain]**
- https://supabase.com/docs/guides/platform/backups — "We automatically back up all Pro, Team, and Enterprise Plan projects on a daily basis … We recommend that free tier plan projects regularly export their data using the Supabase CLI". **[Certain]**
- https://supabase.com/docs/guides/platform/compute-and-disk — "Nano (free plan) and Micro (paid plans)"; Nano "Up to 0.5 GB" RAM, recommended DB size 500 MB; Micro "~$10", "1 GB", 10 GB; "Compute resources on the Free plan are subject to change." **[Certain]**

**Does 35k Records fit in Free's 500 MB?** **[Guessing]** Raw `vector(1024)` float4 is 35,000 × 1024 × 4 B ≈ 143 MB, and `vector(768)` ≈ 108 MB. An HNSW index stores the vectors again plus neighbour lists, so the vectors alone reach roughly 220–300 MB. Text, the tsvector/GIN index, Facts and Episodes come on top. That fits, with little headroom at 1024 dims. Using `halfvec` for the index (below) roughly halves the index's share. Size is therefore not the reason to pay. **Pausing and the absence of backups are**: a friend's chat after a quiet week would hit a paused project, and losing the store means re-running the pipeline. **[Likely]**

The database-size docs say the 500 MB quota is a billing/fair-use quota, while read-only mode is triggered at 95% of *disk*: "Read-only mode depends on *disk usage*. The 500 MB *database size* quota does not trigger it." (https://supabase.com/docs/guides/platform/database-size) **[Certain]**

**Recommendation:** Pro with one project. Stay on Micro (1 GB RAM) unless index plus hot data stop fitting in cache. Spend cap on, the Pro default: "The Pro Plan has a spend cap enabled by default" (pricing page). **[Certain]**

## 2. Region (users in the UK and India)

- Specific regions include "West Europe (London) `eu-west-2`" and "South Asia (Mumbai) `ap-south-1`". General regions ("Europe", "APAC") deploy to "_an_ available AWS region within that broader area"; the "Europe" one "includes London and Zurich", and APAC maps to Singapore. "Once you select a region for your project, you cannot change it." "The region you choose also determines where your primary project data is stored." (https://supabase.com/docs/guides/platform/regions) **[Certain]**
- **Recommendation [Likely]:** pick a **specific** region, not a general one, so data location is known. Put it in the same AWS region as the Twin core Python service. Each turn makes several DB round-trips (hybrid search, Facts, transcript writes), while a friend's browser talks to the service once per turn, so service↔DB latency matters more than user↔DB latency.
  - Default **London `eu-west-2`** if the service is hosted in the UK/EU. UK GDPR then applies to stored data with no third-country transfer for the primary copy.
  - Choose **Mumbai `ap-south-1`** instead if the service will be hosted in India, or if most chats will be from India.
  - London↔Mumbai adds roughly 110–130 ms per round trip **[Guessing; no primary source read]**. That is small next to LLM latency for a once-per-turn hop, but it adds up across several DB calls per turn.
- Backups, logs and support tooling are not guaranteed to stay in-region (see §4: "anywhere that Supabase or its Sub-processors maintain facilities"). **[Likely]**

## 3. Settings v0 needs

### Auth (email invites for a handful of friends)
- The built-in mailer will not reach friends: "Unless you configure a custom SMTP server for your project, Supabase Auth will refuse to deliver messages to addresses that are not part of the project's team." Its limit is "2 messages per hour", and "This limit is the same on every plan". With custom SMTP set in the Dashboard, "the email rate limit changes to 30 messages per hour". (https://supabase.com/docs/guides/auth/auth-smtp) **[Certain]**
- So v0 needs a custom SMTP provider (or the Send Email hook) before any invite goes out. Disable open sign-up and use invites only. **[Likely]**
- The custom access-token hook that Access uses to add `grant_id` is available on Free and Pro (pricing page, Auth table above). **[Certain]**

### pgvector and HNSW
- **Version on Supabase:** the Supabase Postgres image packages pgvector `0.4.0 … 0.7.4, 0.8.0, 0.8.2` for Postgres 15 and 17 (`nix/ext/versions.json` in https://github.com/supabase/postgres, `develop` branch, read 2026-12-18; `pgvector.nix`: `upstreamLatestVersion = "0.8.2"`). **[Certain]** for the repo. **[Likely]** that new projects get 0.8.2. Check with `select * from pg_extension where extname = 'vector';` (https://supabase.com/docs/guides/ai/vector-indexes).
- **Upstream has moved to 1.0.0 (2026-12-08):** "Enabled iterative index scans by default for HNSW" (https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md). Supabase has not packaged it yet. **[Certain]** On 0.8.x the default is still off, so **v0 must set it**.
- **HNSW and dimensions:** for pgvector ≥ 0.7.0, "`vector`: up to 2,000 dimensions; `halfvec`: up to 4,000" (https://supabase.com/docs/guides/ai/vector-indexes). 768 or 1024 fit either type. HNSW "should be your default choice". (https://supabase.com/docs/guides/ai/vector-indexes/hnsw-indexes) **[Certain]**
- **Filtered queries (RLS + Facets + `event_date < as_of`):** "An HNSW scan returns at most the nearest `hnsw.ef_search` rows (40 by default). If the filter removes most of them, you get fewer rows than your `LIMIT`. From pgvector 0.8.0 … iterative index scans … controlled by the `hnsw.iterative_scan` GUC. The default is `off`." (same HNSW page) **[Certain]**
  - **Setting:** `set hnsw.iterative_scan = relaxed_order` in the retrieval function or role. Consider raising `hnsw.max_scan_tuples` (default 20,000) if a narrow grant returns too few rows. **[Likely]**
  - At 35k rows the planner may choose a sequential scan for selective filters anyway, and that is exact. **[Likely]**
- **Build memory on small compute:** "Indexes build significantly faster when the graph fits into `maintenance_work_mem`", with a NOTICE when it does not; "Do not set `maintenance_work_mem` so high that it exhausts the memory on the server"; "it's faster to create an index after loading your initial data" (https://github.com/pgvector/pgvector#index-build-time). **[Certain]**
  - The default `maintenance_work_mem` on Micro is not something I confirmed in Supabase docs **[Guessing]**.
  - At 35k × 1024 the graph is about 150–200 MB **[Guessing]**. On Micro (1 GB), run the build in its own session with `set maintenance_work_mem = '256MB'` and load the data before creating the index. If the NOTICE still appears, the build is slower but completes; at this size it takes minutes, not hours. **[Likely]**
  - Supabase's own production guide sizes RAM for 1M-vector workloads ("We'd recommend at least 8XL"), which does not apply at 35k (https://supabase.com/docs/guides/ai/going-to-prod). **[Certain]** for the quote.
- **Option:** index `embedding::halfvec(1024)` with `halfvec_cosine_ops` to halve index RAM and disk. The HNSW page shows this pattern for >2,000 dims, and it works at any size. **[Likely]**

### Backups
- Pro: 7 days of daily physical backups; PITR from $100/mo is unnecessary for v0. "Database backups do not include objects you store via the Storage API". (https://supabase.com/docs/guides/platform/backups) **[Certain]**
- Add a scheduled `supabase db dump` (logical) stored off-platform. It survives project deletion; the backups doc warns: "When you delete a project, we permanently remove all associated data, including any backups". **[Certain]** It also gives a portable copy for a later move to self-hosted Postgres. **[Likely]**

## 4. What the Terms and DPA say about stored content

- **Ownership and licence:** "Customer owns all right, title, and interest … in and to the Customer Data". Supabase gets a licence to use it "as may be necessary for Supabase to provide the Services", plus a perpetual licence over "Customer Data incorporated within the Aggregated Data" (defined as data "used by Supabase in an aggregate and anonymized manner, including to compile statistical and performance information"). (https://supabase.com/terms §8b, §1a) **[Certain]**
- **Training:** "Supabase will not use, nor allow any third-party to use, Customer Data, Customer's AI Input, or any AI Output to train, fine-tune, or otherwise improve any artificial intelligence or machine learning model, without Customer's prior written consent." (https://supabase.com/terms §8b) **[Certain]**
  - Separately, the Privacy Policy says the dashboard's Supabase AI assistant sends prompts to OpenAI and Amazon Bedrock and collects schema metadata, "We will not access the content of the databases itself … without your consent" (https://supabase.com/privacy). **Setting:** do not paste Record contents into the dashboard AI assistant. **[Likely]**
- **Processor role and instructions:** "Supabase acts as a processor/service provider, and Customer as controller"; it "shall only Process Covered Data on behalf of and under the instructions of Customer". (https://supabase.com/legal/dpa §2–3) **[Certain]**
- **Data location:** "Supabase may Process Covered Data anywhere that Supabase or its Sub-processors maintain facilities". Transfers out of the EEA/UK/Switzerland are covered by the EU SCCs plus a UK Addendum (DPA §6.1, §12, Schedule 2). **[Certain]** Region choice fixes where the primary database lives; it does not contractually pin every copy. **[Likely]**
- **Sub-processors** (list dated October 12, 2026, https://supabase.com/legal/subprocessor-list/October-12-2026.pdf): hosting by "Amazon Web Services, Inc" and "Google, LLC", Cloudflare (CDN), Vercel and Upstash. Also present: "OpenAI, LLC — Provision of natural language processing and generation services", Sentry, Braintrust (monitoring/tracing) and Postmark (emails to authorised users). Most are listed as United States. You can subscribe to changes and get "at least thirty (30) days' notice" (DPA §6.3). **[Certain]**
- **Deletion:** after a project or account is deleted, Supabase deletes Covered Data "including copies contained in backups … within thirty (30) days". System logs may be kept "not exceeding 365 days". (DPA §11.2) **[Certain]**
- **Consumer-use clause (worth knowing):** the Terms say the Services "are not primarily directed at personal, family, or household use", and the customer warrants use "for purposes relating to a trade, business, craft, or profession and not as a consumer" (https://supabase.com/terms §3e). **[Certain]** A personal project built as a software project arguably counts as development use, but that is a legal reading, not a fact **[Guessing]**; flag it if it matters.
- **India:** the DPA's transfer clauses name the EEA, UK, Switzerland and Turkey. It does not name India's DPDP Act **[Certain: no "India"/"DPDP" match in the DPA text]**. What DPDP requires for this use was not researched here.

## 5. Expected monthly cost (pricing read 2026-12-18)

| Item | $/month |
|---|---|
| Pro plan (includes $10 compute credit) | 25 |
| Micro compute (1 GB) | 10, covered by the credit |
| Disk: under 8 GB included | 0 |
| Egress: under 250 GB included | 0 |
| Custom SMTP (third-party provider's free tier, likely) | 0 **[Likely]** |
| **Total** | **≈ 25** |

Optional extras: a second project (for example staging) "Additional from $10/mo"; Small compute (2 GB) $15, net $5 after credit; custom domain $10; PITR from $100. None is needed for v0. **[Certain]** for prices (https://supabase.com/pricing).

## Open questions that could change this

1. Where the Twin core Python service will be hosted. This decides London vs Mumbai.
2. Embedding dimension (768 vs 1024) and whether to index as `halfvec`. This affects headroom only on Free, not on Pro.
3. Whether Supabase ships pgvector 1.0 soon. If so, iterative scans become the default and the `set` becomes redundant (harmless).
4. The actual `maintenance_work_mem` on a new Micro project: run `show maintenance_work_mem;` after creation.
5. Whether the Terms' "not as a consumer" clause matters for a personal project with friends. That is a legal question.
