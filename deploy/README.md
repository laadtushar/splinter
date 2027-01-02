# Deploying one Owner's Twin stack

From nothing to a running stack for one Owner: a Supabase project, a Cloud Run service from the image, a Vercel web app, Resend for email. The same steps serve every Owner. **Nothing in the image, the migrations or the web app names an Owner** (`core/tests/test_owner_literals.py` fails the build if it does); what makes a stack one Owner's is its Owner id, its private config file, and its secrets.

Each step ends with **Done when:**, a check you can run. Do not start the next step until it holds. Where a step is already written up in `docs/ops/supabase-setup.md` (the dashboard settings), this page links to it instead of copying it, so the two cannot drift.

**What has been verified, and what has not.** Verified in CI and here: the migration files apply in order to an empty Postgres with Supabase's roles (the test harness), the service starts from these variables, `scripts/deploy_owner.sh` and `scripts/alert_on_errors.sh` build the right `gcloud` commands (a stub records them), the Dockerfile follows its rules (`core/tests/test_image.py`), and on every pull request CI builds the image with a tiny public search model and starts it with no network (job `image`). The memory the image needs with each of the three candidate search models was measured on 2026-12-23 (workflow "Measure image memory", started by hand): at most 4.3 GiB of the 8. **Not verified: any step against a live Supabase, Google Cloud, Vercel or Resend account.** The first real deploy is the first run of steps 3 and 5 to 12 against real services; treat a failed check there as a bug in this page and fix the page.

## Before you start

- Tools: `gcloud` (logged in, with a project that has billing, Cloud Run, Secret Manager and Artifact Registry enabled), `docker`, `psql` 17 or newer, Python 3.12, Node 22 with `pnpm` 10, the Vercel dashboard, and this repository checked out.
- Accounts: Supabase, Google Cloud, Vercel, Resend (sending domain you control), Anthropic (an API key for this Owner's chats).
- Pick **one region** for Supabase and Cloud Run (spec §10: same region).
- Make an Owner id: `python3 -c "import uuid; print(uuid.uuid4())"`. It names the Owner everywhere below as `OWNER_ID`.
- Keep real values out of this repository: the Owner's config, keys and connection strings live in Secret Manager, Vercel and the Owner's private notes.

### What only the Owner can set, in this order

No program and no agent can do these for you. Tick each one; where a step below holds the details, the line only points to it. The places in the Claude, Modal and Google consoles were read in their documentation on 2 January 2027, not clicked.

**Before step 1: what it may cost**

1. **The Claude workspace.** Make a workspace for this Owner and create the API key in it, not in the default workspace. Then Claude Console, [Spend limits](https://platform.claude.com/spending/spend-limits), "Workspace limits", choose the workspace, "Set limit" next to "Monthly spend limit". Set it above `monthly_ceiling_usd`, so that the Twin's own ceiling acts first. *Check:* the page shows the amount for that workspace.
2. **Modal**, only if you train or serve a model there. Settings, "Usage & Billing": set the [workspace budget](https://modal.com/docs/guide/budgets), a monthly cap on use. *Check:* the page shows the amount as the usage limit.
3. **Google Cloud.** Console, Billing, [Budgets & alerts](https://docs.cloud.google.com/billing/docs/how-to/budgets), "Create budget", for this project, "Alerts only". It sends mail and **stops nothing**; `--max-instances` in the deploy script is what bounds the service. *Check:* the budget is in the list with your project.

**In step 1: the private configuration file**

4. **The study's last day**, `[notice] study_ends`. *Check:* it is the date in your ethics papers and in the notice.
5. **Two addresses.** `[identity] contact_email` is the one friends read in the notice. `[budget] alert_email` gets the spending and withdrawal mails, and is the contact address when you leave it out, so set it if somebody else reads that one. *Check:* `python -c "from splinter.twin.config import OwnerConfig as C; b = C.load('<OWNER_ID>'); print(b.contact_email, b.budget.alert_email)"` prints the two you mean.
6. **The monthly ceiling**, `[budget] monthly_ceiling_usd`. The replays of freeze day count toward it: about USD 30 to 60 when the estimates in `docs/runbooks/freeze-day.md` are added up, in the month you run them, beside the chats of that month. *Check:* the ceiling is above both together, or you have planned to raise it for that month (`docs/runbooks/cost-pause.md`, step 3a).
7. **`[relationship_classes]`**: a line for everybody from the old chats you will ask the Twin about. For a person without one there is no word to put in place of their code name, so many Owner chats about them end in the refusal line.

**In steps 4 to 9: the secrets**

8. The `twin_core` password (step 4), the two Resend keys (step 5), the secrets of step 7, and the address for server errors (`ALERT_EMAIL`, step 9b).

**In step 13, before anybody but you uses it: the backup**

9. **The backup passphrase**, `DUMP_PASSPHRASE`, in the private data repository and in a second place of yours that is not GitHub. Nobody can open a backup without it. *Check:* your own copy opens the first dump.
10. **A weekly reminder** in your calendar to run the withdrawal check of `docs/runbooks/withdrawal.md` ("How you learn of a withdrawal") and copy new lines into your private withdrawal log. A restore needs that log. *Check:* the log exists, even if it is empty.

**In step 14, before the first friend**

11. **The sender of the mails**, `ALERT_FROM`, on the domain you verified in step 5. *Check:* Resend lists the domain as verified.
12. **The held-out questions**, `VIGNETTE_HELDOUT_SECRET`, whenever you give `VIGNETTE_BANK_SECRET`. *Check:* the deploy script refuses the bank without it.

### Variables the service reads

Cloud Run sets `PORT`. Secrets come from Secret Manager (`scripts/deploy_owner.sh` takes the *name* of each secret, never a value). A path variable names a file mounted from a secret, or, for a file over 64 KiB, from a private bucket (step 14).

| Variable | Needed | Secret? | What it is |
|---|---|---|---|
| `SPLINTER_OWNER_ID` | always | not a secret | The Owner's UUID. One service serves one Owner. |
| `SPLINTER_REQUIRE_EMBEDDING_PIN` | always (`scripts/deploy_owner.sh` sets it to `1`) | not a secret | With `1` the service **refuses to start** unless the Owner's config sets `[embedding] revision`, the Hub commit the model selection pinned: an unpinned model would break the research claim that the model selected is the model that serves. Unset in dev and tests. |
| `SPLINTER_OWNER_CONFIG_DIR` | always | not a secret | Directory holding `<OWNER_ID>.toml`, the private config (default in the image: `/etc/splinter/owners`). The file itself is mounted from a secret. |
| `SPLINTER_LANGUAGE_PACK` | when the config names a language pack | not a secret (a path; the file is private) | Path of the pack as one zip file, read instead of the folder that `[prompts] pack` names. Set while the config names no pack, the service stops. |
| `DATABASE_URL` | always | secret | Connection string of the `twin_core` login role (step 4), never the `postgres` role or a service-role key. |
| `SUPABASE_URL` | always | not a secret (public) | `https://<ref>.supabase.co`. Tokens are checked against its signing keys and issuer. |
| `SUPABASE_JWT_SECRET` | only while the project still signs with the legacy secret | secret | The legacy HS256 secret. Leave unset on a project that uses signing keys. |
| `ANTHROPIC_API_KEY` | always | secret | Read by the Anthropic SDK itself. |
| `SPLINTER_WEB_ORIGINS` | for the web chat | not a secret (public) | Comma-separated `https://` origins of the Owner's web app. Without it the browser is refused. |
| `RESEND_API_KEY` | with friend chat | secret | Resend key for the budget-alert email. |
| `SPLINTER_ALERT_FROM` | with friend chat | not a secret | Sender of the alert mail (budget alerts, and one mail when somebody withdraws), for example `Twin <alerts@your-domain>`, or the literal `none` to run without them on purpose (then no `RESEND_API_KEY`). |
| `SPLINTER_FROZEN_MANIFEST` | to open friend chat | not a secret (a path; the file is private) | Path of the frozen test-set manifest. Setting it turns friend chat on; unset, every Grantee turn is refused and the Owner chats as before. |
| `SPLINTER_FROZEN_WITHDRAWN` | after a withdrawal that took sealed messages | not a secret (a path; the file is private) | Path of the ids of sealed test messages that left with a person's consent, written by `store.prune --withdrawn` (`docs/runbooks/withdrawal.md`, section 9). With friend chat on, the service checks at start that every other sealed message is in the database, and stops if one is not. |
| `SPLINTER_VAULT_INDEX` | with friend chat | not a secret (a path; the file is private) | Path of the keyed hash index of the Vault's wording (`python -m splinter.twin.leak` writes it, step 14), or the literal `none` to run without the Vault flag on purpose. |
| `SPLINTER_VAULT_INDEX_KEY` | with the index | secret | The index's key, hex. |
| `SPLINTER_SELF_MODEL_BRIEF` | no | not a secret (a path; the file is private) | Path of the Owner's sealed Self-model brief (`python -m splinter.eval.self_model_brief build`, step 11 of `docs/runbooks/freeze-day.md`). Unset, no brief joins the prompt. Set, it needs `SPLINTER_SELF_MODEL_BRIEF_SHA256`; a missing file, a file readable by others or a hash that does not match stops the service. |
| `SPLINTER_SELF_MODEL_BRIEF_SHA256` | with the brief | not a secret (a hash) | The brief's published sha256 (the freeze addendum's BRIEF_SHA). |
| `SPLINTER_VIGNETTE_BANK` | optional | not a secret (a path; the file is private) | Path of the Owner's private "what would you do" vignettes: the **exemplar** bank only, never the held-out test vignettes. Unset, the decision routes answer 404. |
| `SPLINTER_VIGNETTE_HELDOUT` | with the bank | not a secret (a path; the file is private) | Path of the held-out vignette manifest (ids and scenario digests, no text; `python -m splinter.twin.vignettes heldout`), or the literal `none` to run without the check on purpose. A bank holding a held-out item, by id or scenario text, stops the service. |
| `PORT` | set by Cloud Run | not a secret | The port to listen on (default 8080). |

With friend chat on (`SPLINTER_FROZEN_MANIFEST` set) the service **refuses to start** unless the Vault index and the alert sender are each set or explicitly `none`. That is on purpose: a missing setting must not silently turn a protection off.

## Step 1. Write the Owner's private config

Copy one of the synthetic examples in `core/config/owners/` to a private place and rename it `<OWNER_ID>.toml`. Change every value: `owner_id` (must equal the file name), the identity (display name, notice contact, the name list the review queue checks), the relationship classes (Pseudonym to role), the budget (monthly ceiling, alert levels, step-down model), the daily limits, the study's last day (`[notice] study_ends = "2028-12-31"`, a quoted ISO date; the rating notice states it), the notice version and template (it must contain `{contact}` and say that people must be 18 or over, that this is an AI, the study purpose, what is stored, that the Owner can read it, which companies store or process it, how to complain and withdraw; the synthetic examples show one way), the prompt version and its sha256 (checked only when `[prompts] pack` names a language pack, `docs/REPLICATE.md` "Another language", which also says how the pack gets to the service), and the embedding model **and its revision** (`[embedding] model = "..."` and `revision = "<40-hex Hub commit>"`, both from the S9 selection report; the deployed service refuses to start without the revision, and `python -m splinter.store.embedding --owner-id <OWNER_ID> --check-pin --selection-report <retrieval_selection.json>` checks the pair against the report). Do not commit it.

**Done when:** `SPLINTER_OWNER_CONFIG_DIR=<private dir> python -c "from splinter.twin.config import OwnerConfig as C; c = C.load('<OWNER_ID>'); print(c.owner_id, c.notice_version, c.monthly_ceiling_usd)"` (run from `core/` with `pip install -e .`) prints the id, the notice version and the ceiling, and no `OwnerConfigError`.

## Step 2. Create the Supabase project and keep the Twin schemas off the Data API

Free plan, the region from "Before you start", one project per Owner (`docs/ops/supabase-setup.md` steps 1 and 2). Note the project ref and the **direct** database connection string (Settings, Database).

**Done when:** Settings, API, Exposed schemas lists none of `records`, `access`, `twin`; and `psql "$DIRECT_DB_URL" -c "show server_version_num"` answers with a number of 170000 or more.

## Step 3. Apply the migrations, in order

The migration set is `supabase/migrations/`, one file per slice, named so that a plain sort is the order. It creates the `extensions`, `records`, `access` and `twin` schemas, every table with row-level security, the access-token hook function, and the database default `hnsw.iterative_scan = relaxed_order`. Use the direct connection, not the SQL editor (the hook function uses the `?` operator, which the editor mishandles):

```
for f in supabase/migrations/*.sql; do
  echo "== $f"
  psql "$DIRECT_DB_URL" -v ON_ERROR_STOP=1 -q -f "$f" || break
done
```

**Done when:** every file printed with no error, and

```
psql "$DIRECT_DB_URL" -At -c "select count(*) from information_schema.tables where table_schema in ('records','access','twin') and table_type = 'BASE TABLE'"
cat supabase/migrations/*.sql | grep -c '^create table'          # the same number
psql "$DIRECT_DB_URL" -At -c "select count(*) from pg_class c join pg_namespace n on n.oid = c.relnamespace where n.nspname in ('records','access','twin') and c.relkind = 'r' and not c.relrowsecurity"   # 0
psql "$DIRECT_DB_URL" -At -c "show hnsw.iterative_scan"          # relaxed_order  (in a new session)
```

print the same number twice, then 0 and `relaxed_order`.

## Step 4. Create the core's connection role

Per `docs/ops/supabase-setup.md` step 7: a login role with no privileges of its own, member of `authenticated` with `NOINHERIT`, so a statement that escapes the caller's identity is refused by Postgres:

```
psql "$DIRECT_DB_URL" -c "create role twin_core login noinherit password '<generate one>'; grant authenticated to twin_core;"
```

Build `DATABASE_URL` from that role and the direct host, or, if the direct host is IPv6 only and your Cloud Run egress is IPv4, the **session** pooler (port 5432, not the transaction pooler), whose user name is `twin_core.<project ref>`. [Likely: read from Supabase's connection docs, not tried against a live project.]

**Done when:** `psql "$DATABASE_URL" -At -c "select pg_has_role(current_user, 'authenticated', 'member'), (select rolinherit from pg_roles where rolname = current_user)"` prints `t|f`, and `psql "$DATABASE_URL" -c "select count(*) from records.record"` is refused with `permission denied`.

## Step 5. Resend: a sending domain and two keys

In Resend, verify a sending domain, then make (a) SMTP credentials for Supabase sign-in mail and (b) an API key for the budget alerts and withdrawal mails. Do the Supabase side of (a) in step 6.

**Done when:** the domain shows as verified in Resend, and `curl -s -o /dev/null -w "%{http_code}" https://api.resend.com/domains -H "Authorization: Bearer $RESEND_API_KEY"` prints `200`.

## Step 6. Configure Supabase Auth

Do `docs/ops/supabase-setup.md` steps 4 and 8 to 12: signing keys, the access-token hook, invite-only sign-in, six-digit codes with `{{ .Token }}` in the templates, Resend as custom SMTP, access-token lifetime 600 seconds. Step 14 (site URL) waits for step 10 below. That page gives the check for each setting.

**Done when:** each of those steps' own "Done when" holds, and in particular a code requested for an address that is not a user returns an error and creates no user.

## Step 7. Put the secrets in Secret Manager

One secret per value, read from a file so it never lands in shell history:

```
gcloud secrets create twin-<short>-db-url --data-file=db-url.txt            # the DATABASE_URL of step 4
gcloud secrets create twin-<short>-anthropic --data-file=anthropic-key.txt
gcloud secrets create twin-<short>-owner-config --data-file=<OWNER_ID>.toml
gcloud secrets create twin-<short>-resend --data-file=resend-key.txt       # when friend chat is on
gcloud secrets create twin-<short>-pack --data-file=pack.zip               # only with a language pack (docs/REPLICATE.md)
```

Create a runtime service account (`gcloud iam service-accounts create twin-core-<short>`) and give it `roles/secretmanager.secretAccessor` on those secrets only. Delete the local files.

**Done when:** `gcloud secrets list --filter="name~twin-<short>"` lists them, `gcloud secrets get-iam-policy twin-<short>-db-url` names the runtime service account, and no value file is left on disk.

## Step 8. Build and push the image

One Dockerfile serves every Owner (`core/Dockerfile`: pinned base image, non-root user, no secret and no Owner config inside). The **search model is built into the image**, at the commit the Owner's config pins, so a start downloads nothing: Cloud Run keeps downloaded files in the instance's memory, and the model would not fit. Take both build arguments from the Owner's config, and build again whenever `[embedding] model` or `revision` changes. Build context is `core/`:

```
gcloud artifacts repositories create twin --repository-format=docker --location=$GCP_REGION    # once per project
embedding() { python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["embedding"][sys.argv[2]])' <private dir>/$OWNER_ID.toml "$1"; }
export EMBED_MODEL="$(embedding model)" EMBED_REVISION="$(embedding revision)"
IMAGE=$GCP_REGION-docker.pkg.dev/$GCP_PROJECT/twin/twin-core:$(git rev-parse --short HEAD)-${EMBED_REVISION:0:7}
docker build --build-arg EMBED_MODEL --build-arg EMBED_REVISION -t "$IMAGE" core/ && docker push "$IMAGE"
```

Giving one build argument without the other fails the build, as does a revision that is not a full 40-character commit id. Give neither and the image holds no model and downloads one at every start: do not deploy that image. The build needs a local Docker (`gcloud builds submit --tag` cannot pass build arguments) with enough memory to load the model once.

**Done when:** `docker run --rm --entrypoint python "$IMAGE" -c "import splinter.twin.serve"` exits 0, `docker run --rm --entrypoint id "$IMAGE" -u` prints `10001`, this loads the model with no network and exits 0:

```
docker run --rm --network none -e EMBED_MODEL -e EMBED_REVISION --entrypoint python "$IMAGE" -c 'import os; from sentence_transformers import SentenceTransformer as S; S(os.environ["EMBED_MODEL"], revision=os.environ["EMBED_REVISION"], device="cpu")'
```

and `gcloud artifacts docker images list $GCP_REGION-docker.pkg.dev/$GCP_PROJECT/twin` shows the tag.

## Step 9. Deploy the service

`scripts/deploy_owner.sh` runs `gcloud run deploy` for this Owner from environment variables; read its header for the full list. Start with Owner chat only (no friend-chat settings):

```
export GCP_PROJECT GCP_REGION IMAGE OWNER_ID SUPABASE_URL SERVICE_NAME=twin-core-<short> \
       SERVICE_ACCOUNT=twin-core-<short>@$GCP_PROJECT.iam.gserviceaccount.com \
       DATABASE_URL_SECRET=twin-<short>-db-url ANTHROPIC_API_KEY_SECRET=twin-<short>-anthropic OWNER_CONFIG_SECRET=twin-<short>-owner-config
# with a language pack, also: export LANGUAGE_PACK_SECRET=twin-<short>-pack
DRY_RUN=1 scripts/deploy_owner.sh     # prints the command; read it
scripts/deploy_owner.sh
```

The service allows unauthenticated invocation on purpose: it verifies each caller's Supabase token itself. It gets 8 GiB of memory (two of the three candidate search models peak above 4, files included) and a 180 second request timeout (which includes start-up).

**Done when:** with `API=$(gcloud run services describe $SERVICE_NAME --region $GCP_REGION --format='value(status.url)')`, `curl -s $API/healthz` prints `{"status":"ok"}` (the first call after idle waits for an instance to start and load the model from the image; how long that takes on Cloud Run is not measured yet), the service's logs hold one `service_started` line naming the model and revision, and `curl -s -o /dev/null -w "%{http_code}" -X POST $API/v1/ask -H "Content-Type: application/json" -d '{}'` prints `401`.

## Step 9b. Get an e-mail when the service errors

`scripts/alert_on_errors.sh` creates one e-mail notification channel and one Cloud Monitoring alert policy for this service: any 5xx answer within 5 minutes opens an incident, which sends one mail; no further mail is sent while it is open, and it closes after a day without errors. Running it again updates both and adds neither. Cloud Monitoring [does not charge for alerting until at least 1 September 2027](https://cloud.google.com/stackdriver/pricing); from then USD 0.35 a month per metric a policy refers to (here one), plus USD 0.50 per million points its query returns (read 2026-12-23).

```
gcloud services enable monitoring.googleapis.com --project $GCP_PROJECT     # once per project
export ALERT_EMAIL=<where the mail goes>
DRY_RUN=1 scripts/alert_on_errors.sh   # prints the commands and the policy; read them
scripts/alert_on_errors.sh
```

**Done when:** `gcloud monitoring policies list --project $GCP_PROJECT --filter="display_name=\"Twin server errors: $SERVICE_NAME\"" --format="value(name)"` prints one line. (No mail arrives until the first server error.)

## Step 10. Deploy the web app

On Vercel import this repository with **Root Directory** `web`, set the three public variables from `web/README.md` (`NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`, `NEXT_PUBLIC_TWIN_API_URL` = the `$API` above), deploy. Never set a service-role or secret key there (`pnpm scan` in CI fails the build if one reaches the bundle). The build stops if an address is malformed, and the browser may call only these two addresses (`web/README.md`, "Security headers"), so a changed address needs a new build. Vercel Hobby fits the closed study only; see `web/README.md`.

**Done when:** the production URL loads the sign-in page. (The chat cannot call the API yet; that is step 11. The sign-in page already sends one `GET /healthz` to wake the service.)

## Step 11. Let the web origin call the API, then finish the Auth URLs

Redeploy the service with the web app's origin, and set the Supabase URLs (`docs/ops/supabase-setup.md` step 14):

```
WEB_ORIGINS=https://<your-web-origin> scripts/deploy_owner.sh
```

**Done when:** the preflight is answered for your origin and for no other:

```
curl -si -X OPTIONS $API/v1/ask -H "Origin: https://<your-web-origin>" -H "Access-Control-Request-Method: POST" -H "Access-Control-Request-Headers: authorization,content-type" | grep -i "access-control-allow-origin"      # echoes your origin
curl -si -X OPTIONS $API/v1/ask -H "Origin: https://other.example.net" -H "Access-Control-Request-Method: POST" | grep -ci "access-control-allow-origin"       # 0
```

## Step 12. Load the Owner's Records and embed them

The Owner's Records come from the private pipeline (ingestion, privacy), which runs on the Owner's machine and calls `PostgresRecordStore(conn, OWNER_ID).write_records(records, facet_id=...)` with the **admin** connection (`SPLINTER_ADMIN_DATABASE_URL`, the Owner's own, never the service's). Then the embedding job (`pip install -e 'core[db,bench]'`):

```
SPLINTER_OWNER_CONFIG_DIR=<private dir> DATABASE_URL="$SPLINTER_ADMIN_DATABASE_URL" \
  python -m splinter.store.embedding --owner-id <OWNER_ID> --before-freeze   # the model id and the targets come from the config
```

After the freeze, replace `--before-freeze` with `--frozen <frozen.json> --expect-sha256 <SHA>`. The command refuses to run with neither: it would put the held-out test units back in the index.

Friend chat stays off until the test set is frozen (spec §12 item 3); until then embed in Owner mode as above.

**Done when:** `select count(*), count(embedding) from records.unit where owner_id = '<OWNER_ID>'` shows the units and the embedded ones equal, `select distinct embed_model from records.record` is the config's model id, and an Owner chat (sign in as the Owner on the web app, ask a question) returns a reply with evidence.

## Step 12b. Measure the database size

Spec §12 item 2 says to measure the size after the import and act at 70% of Supabase Free's 500 MB. From `core/` (`pip install -e 'core[db]'`), with the Owner's admin connection:

```
SPLINTER_ADMIN_DATABASE_URL=<admin url> python -m splinter.store.dbsize
```

It prints numbers only (the database, `records`, `access` and `twin` in bytes, the limit, the fraction used) and exits 2 at or over 0.70 (`--threshold`, and `--limit-mb` if the plan changes). At 70%, stop adding embeddings and keep the config's `[embedding] targets` at `["unit"]` (exchange units only, the default; drop `record` if it was added) or move to a paid plan; run it again after any later import.

**Done when:** it exits 0 and `used_fraction` is under 0.7.

## Step 13. Turn on the daily off-platform dump

Supabase Free keeps no backups. The dump runs in your **private data repository** once a day and is stored there, encrypted, for 30 days. This repository only holds the job (`.github/workflows/db-dump.yml`), which refuses to run for a repository that is not private.

1. In the private data repository, add the Actions secrets `SUPABASE_DB_URL` (the **session pooler** string, port 5432: the direct address is IPv6 only and [GitHub's machines have IPv4 only](https://supabase.com/docs/guides/troubleshooting/supabase--your-network-ipv4-and-ipv6-compatibility-cHe3BP)) and `DUMP_PASSPHRASE`. Keep your own copy of the passphrase outside GitHub: a secret cannot be read back, and without it no dump can be opened.
2. Put this file there as `.github/workflows/twin-backup.yml`. The `schedule` lines go in only now, because without the two secrets every run fails:

   ```yaml
   name: Twin backup
   on:
     schedule:
       - cron: "17 3 * * *"  # daily, 03:17 UTC
     workflow_dispatch:
   permissions:
     contents: read
   jobs:
     dump:
       uses: laadtushar/splinter/.github/workflows/db-dump.yml@<40-character commit>
       secrets:
         SUPABASE_DB_URL: ${{ secrets.SUPABASE_DB_URL }}
         DUMP_PASSPHRASE: ${{ secrets.DUMP_PASSPHRASE }}
   ```

   Put a full commit hash of this repository's `main` after the `@`, not a branch: the job gets the database password and the passphrase, so it must run only code you have read. To move it, read what changed in `db-dump.yml` and `scripts/db_dump.sh` since the old commit, then put the new hash.

3. Run it once by hand from the Actions page.

The dump leaves the search vectors out (they are computed again after a restore), so 30 of them fit the 500 MB of storage a private repository has on GitHub Free. That allowance is shared by all private repositories of the account.

**Done when:** the "Twin backup" run is green, its `splinter-db-dump` artifact holds one `.gpg` file, your own copy of the passphrase opens it, and the next day shows a scheduled run. Do the restore drill in `docs/runbooks/restore.md` once.

## Step 14. Open friend chat and invite the first Grantee

Only after the test set is frozen (its manifest is committed in the private data repo; the freeze, the embedding-model selection and the replay are `docs/runbooks/freeze-day.md`). Add the secrets for the manifest, the Vault index and its key, and redeploy with the friend-chat settings:

```
FROZEN_MANIFEST_SECRET=twin-<short>-frozen VAULT_INDEX_SECRET=twin-<short>-vault VAULT_INDEX_KEY_SECRET=twin-<short>-vault-key \
ALERT_FROM='Twin <alerts@your-domain>' RESEND_API_KEY_SECRET=twin-<short>-resend WEB_ORIGINS=https://<your-web-origin> scripts/deploy_owner.sh
```

Make the Vault index and its key on the machine that holds the Vault, from every file the ingestion wrote with `--vault-out` (from `core/`; it prints counts only, and a second run keeps the key):

```
python -m splinter.twin.leak --vault <private>/whatsapp_vault.jsonl --vault <private>/instagram_vault.jsonl --out <private>/vault-index.json --key-file <private>/vault-index.key
```

**Two of these files will not fit in a secret.** [A secret holds at most 64 KiB](https://docs.cloud.google.com/secret-manager/quotas). With invented data, the manifest of 800 test items takes about 180 to 280 KB and the index of 826 Vault messages 200 to 800 KB, so `gcloud secrets create` will refuse them. Put them in a private Cloud Storage bucket instead, which the service reads through a [read-only mount](https://docs.cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts). Neither file holds a message: the manifest holds hashes, and the index holds keyed hashes whose key stays in Secret Manager.

```
gcloud storage buckets create gs://twin-<short>-private --location=$GCP_REGION --uniform-bucket-level-access --public-access-prevention
gcloud storage cp <private>/frozen.json <private>/vault-index.json gs://twin-<short>-private/
gcloud storage buckets add-iam-policy-binding gs://twin-<short>-private --member=serviceAccount:$SERVICE_ACCOUNT --role=roles/storage.objectViewer
```

Then, in the deploy command above, give `PRIVATE_BUCKET=twin-<short>-private FROZEN_MANIFEST_FILE=frozen.json VAULT_INDEX_FILE=vault-index.json` in place of `FROZEN_MANIFEST_SECRET` and `VAULT_INDEX_SECRET`. The service reads both when it starts, so after changing one, deploy again. [Likely: the flags were read in Google's documentation and in `gcloud` itself; no service has run with them yet.]

If somebody from the old chats took their consent back after the freeze, add `FROZEN_WITHDRAWN_SECRET=twin-<short>-withdrawn` (or `FROZEN_WITHDRAWN_FILE`, from the bucket), the file of `docs/runbooks/withdrawal.md`, section 9. If the service stops with "sealed test messages ... are not in the store", the messages were cleaned another way since the freeze: import again with the code of freeze day.

Then create the Grant from the Owner's machine (`docs/ops/supabase-setup.md` step 13: `python -m splinter.twin.grants create --adult ...`, only for people who are 18 or over). The Grantee asks for a code on the web app. A stranger who only rates (preregistration H8) gets `create --rating-only --adult`: the same sign-in, the rating page and nothing else (`docs/runbooks/freeze-day.md` step 27).

Before the first friend chats, run the two checks of issue 247 on the real model (`ANTHROPIC_API_KEY` set, from `core/`): `python -m splinter.eval.sensitive_bench` (at most 1 USD; it fails when more than 1 in 10 sensitive replies are missed).
Then `python -m splinter.eval.attack_twin --out ~/attack_twin.json --max-cost-usd 30` (invented data; read every leak in that file before you invite anybody; the cap covers the worst case of USD 26, a run should cost far less). Add `--estimate` to either one to see the highest cost without sending anything.

**Done when:** the service starts (a missing friend-chat setting makes it exit with a message naming the variable), `python -m splinter.twin.grants list` shows the Grant `invited` and then `active` after the friend's first sign-in, and the friend sees the notice, agrees, and gets a reply. The runbooks for what can go wrong from here are in `docs/runbooks/`: `breach.md`, `withdrawal.md`, `restore.md`, `cost-pause.md`, `re-notice.md`, `study-end.md`.

## Step 15. Smoke the edge

From any machine:

```
curl -s -o /dev/null -w "%{http_code}\n" -X POST $API/v1/ask -H "Content-Type: application/json" -d '{}'                                  # 401: no token
head -c 70000 /dev/zero | tr '\0' 'a' | curl -s -o /dev/null -w "%{http_code}\n" -X POST $API/v1/ask --data-binary @- -H "Content-Type: application/json"   # 413: body over 64 KiB
for i in $(seq 1 40); do curl -s -o /dev/null -w "%{http_code} " -X POST $API/v1/ask -H "Content-Type: application/json" -d '{}'; done; echo   # 401s, then 429s past the burst
curl -s $API/healthz                                                                                                                # still ok while limited
```

**Done when:** the four commands print `401`, `413`, a run of `401` followed by `429`, and `{"status":"ok"}`.

## Replicating for another Owner

Repeat steps 1 to 15 with a new Owner id, a new Supabase project, a new service name and new secrets. What does not change: the Dockerfile (and the image itself when two Owners use the same search model and revision), the migration files, the web app's code (only its three public variables). If a step needs a code change to name the new Owner, that is a bug; the literal-scan test and the second synthetic Owner (`core/config/owners/`, `core/tests/test_two_owners.py`, CI job `core-db-owner-b`) are there to find it.
