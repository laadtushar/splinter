# Research log

Append-only, newest last. Every entry: date, what happened, evidence tag
([Certain] = checked against the real source; [Likely]; [Guessing]), and links.
The paper's Method and Related Work sections are written from this file.

## 2026-12-05 — Project start

- Idea: a digital twin of one person ("tushar") built from their own data:
  voice, memory, self-model, decisions. v1 single user; v2 SaaS where the
  owner grants role-scoped access (office, friend) so the twin can stand in.
- Inspiration: MemryLab (github.com/laadtushar/MemryLab @ 038c04b6): local-first
  Tauri app, 30+ export parsers, 8-stage LLM analysis, hybrid RAG. Reuse
  candidates: export parsers, analysis stage prompts, domain vocabulary
  (Document, Chunk, Entity, Theme, Memory, Insight, Narrative).
- Adaption connector checked: org empty (0 datasets, stacks, runs). 17 training
  base models (2B–122B). [Certain]
- Prior art verified: Park et al. 2024, arXiv 2411.10109 — interview-seeded
  agents, no fine-tuning: GSS 0.85 normalized accuracy, Big Five 0.80,
  economic games 0.66. Decisions are the weakest dimension. [Certain]

### Decisions so far (each gets an ADR in docs/decisions/)
1. Four layers: Voice (LoRA fine-tune), Memory (retrieval), Self-model
   (explicit, editable, evidence-linked), Evaluation (twin vs real answers).
2. Psychology modelled as measurable constructs, not brain anatomy.
3. Secrets, health, vices: never in weights; local/encrypted vault, owner-only.
4. Third-party text: context for training (loss-masked, train_on_inputs=false),
   never a target; pseudonymised; non-consented people kept only as a
   relationship profile; others' confided secrets and any counsellor Counterpart's client
   details removed entirely.
5. Grants enforced at retrieval (row-level), never by prompt instruction.
6. Twin discloses it is an AI to anyone it talks to; no employer data.
7. Only synthetic or pseudonymised data goes to Adaption until a DPA and
   retention terms are in writing (none found in their docs). [Certain: docs search]
8. AutoScientist general-row augmentation off; fidelity judged by our own eval,
   not its base-model win rate. [Likely]

### Open gaps (research launched)
| Gap | Track |
|---|---|
| Which psychological constructs, instruments, text-inferability | research-psychology |
| Persona fine-tune vs RAG, decision prediction, eval, memorisation, injection, competitors | research-prior-art |
| UK GDPR household exemption, DPDP, AI Act Art 50, Adaption terms, PII tools on Indian names | research-legal-pii |
| Serving the adapter (Adaption Stacks, GGUF, multi-LoRA), RLS+pgvector, vault encryption, output filter | research-infra |
| Decision elicitation, temporal drift, Hinglish voice, N=1 statistics | research-decisions-drift-language |
| Paper venues, N=1 method, ethics, reproducibility, eval protocol, log structure | research-paper-method |

## 2026-12-05 — Research: psychology constructs (docs/research/psychology.md)
- Self-model core = CAPS if-then signatures (Mischel & Shoda 1995, PMID 7740090;
  Shoda et al. 1994, PMID 7965613); traits only as priors. [Likely: agent-cited, PMIDs given]
- Text-inferable: Big Five best (zero-shot GPT-4 r=.29, PMID 38948324; fine-tuned
  on interviews up to r≈.72 Conscientiousness, PMID 42886570). Others weak. [Likely]
- Attachment per relationship (ECR-RS, PMID 21443364) maps to Relationship profile.
- Risk per domain (DOSPERT) maps to decision layer.
- Excluded from product: YSQ-S3, DSQ-40/60, DERS (clinical). Defences modelled as
  observable avoidance only, never labelled.
- Licence blocker: BFI-2 and HEXACO free only for non-commercial use; v2 SaaS needs
  a licence or an open alternative (e.g. IPIP item pools — to check).
- Text cannot measure neurochemistry; twin never makes biological claims.

## 2026-12-05 — Research: prior art (docs/research/prior-art.md)
- Twin-2K-500 (arXiv 2505.17479): text-persona prompt 71.72% on 88 held-out
  behaviours vs human retest ceiling 81.72% (87.67% of ceiling); light SFT
  WORSE (69.61%); compressed trait summary worse (68.02%); twins "too rational",
  pro-institution, liberal-skewed. [Certain: read via Lacuna]
- StyleTunedLM (arXiv 2409.04574): per-author LoRA with entities masked from loss
  captures style; 1k–50k tokens enough. [Certain that paper exists; numbers Likely]
- TRACE (arXiv 2611.19155): per-relationship style state beats global profile;
  global updates leak one relationship's register into others. [Likely]
- Memorisation: LoRA reduces but does not remove leakage; input-only PII still
  memorised (arXiv 2601.17480); mitigations cut extraction ~40%. [Likely]
- Injection: retrieved context reproduced near-verbatim under injection
  ("Spill the Beans", ICLR 2025); safety prompts only partly help. [Likely]
- Competitors: Delphi (public expert clone, ID-verified consent, $5k+/yr),
  Viven (enterprise twin per employee, per-asker filtering, $35M raise),
  Personal AI, Sensay. None publishes how per-grant enforcement works. [Likely]

### Design consequences
- Retrieval + structured persona is the primary engine; fine-tuning is a
  style-only layer (entity-masked LoRA), never the fact store.
- Per-relationship style state (matches Relationship profile + ECR-RS).
- Decision eval: held-out choices normalised by owner's retest ceiling, with
  population-prior and shuffled-persona controls.
- Voice eval: blinded pairwise test with acquaintances + authorship-embedding
  distance (with copy check) + certainty-filtered LLM judge calibrated on humans.
- Differentiator candidates: verifiable retrieval-level scoping, owner-visible
  query log, mandatory AI disclosure, ID-verified consent of the cloned person.

## 2026-12-05 — Data inventory (docs/data/INVENTORY.md)
- Metadata-only Drive search (no file contents read). Found Google Takeout
  (several multi-part exports, Mar 2026), LinkedIn (Mar 2026), Instagram
  (Jan 2026), 3 single WhatsApp chats (2 look work-related), WhatsApp voice
  notes with transcripts, and a MemryLab export. [Certain: from Drive metadata]
- Gaps: no full WhatsApp export, no Facebook/X/Telegram; Takeout parts incomplete.

## 2026-12-05 — Research: paper method (docs/research/paper-method.md)
- Venues open now: CHI 2027 poster 21 Jan 2027, CHI workshops ~11 Feb 2027,
  ARR (ACL 2027) 4 Jan 2027, ICWSM 15 Jan 2027, CSCW rolling. CHI 2027 papers
  and FAccT 2027 already closed. [Likely: agent checked venue sites]
- Method: pre-register on OSF before building held-out sets; temporal hold-out
  (index/train on data before cutoff T, test after T); blinded external raters
  with Krippendorff's alpha; v2 with N≈5–12 consenting participants.
- Ethics: self-study needs little review, but friends as raters and friends'
  messages make it human-subjects research. Best UK route: co-author with an
  academic and go through their REC; UKRIO says independent review possible.
- Closest prior art: Schwitzgebel et al. 2024 (fine-tuned "Dennett", experts
  tried to tell real from model, arXiv 2302.01339); TwinVoice (arXiv 2510.25536).
- Log structure adopted: provenance/, ethics/, evals/, diary/, incidents.md
  added to docs/.

## 2026-12-05 — Research: decisions, drift, Hinglish (docs/research/decisions-drift-language.md)
- No existing tool mines personal decisions from chat/email (only meeting-
  transcript decision detection). Plan: LLM extraction into a decision ledger,
  owner confirms each entry; revealed choices outrank stated intentions. [Likely]
- BDE (arXiv 2611.08730): Background / Decision-procedure / Evaluation(values)
  profiles beat raw transcripts; values profile drives most gain. [Likely]
- Drift: rank-order trait stability .54 (college) → .64 (age 30) over ~6.7 yrs
  (Roberts & DelVecchio 2000); plateau after ~25 (Bleidorn et al. 2022). [Likely]
  Design: "as-of date" twin as backbone (leak-free backtests); "now" twin =
  as-of(now) + recency kernels (τ 3–5 y traits/values, 6–12 mo preferences).
- Hinglish: most open models fall back to English; embedding metrics (BERTScore,
  BGE-M3) score that failure as perfect; no published Hinglish eval of Gemma 4 /
  Qwen3.6. Base model must be chosen by an in-house test on owner's messages
  (register retention, code-mixing index, switch points, blind ratings). [Likely]
- N=1 statistics: forward-chaining splits, block-bootstrap CIs, normalise by
  owner's 2-week retest; ~100–200 held-out decisions needed (power analysis
  pending base rates). [Guessing on the count]

### Time-sensitive consequence
- Prospective decision logging must START NOW: held-out decisions after cutoff T
  are the paper's main test set and cannot be collected retroactively.

## 2026-12-05 — Research: infra (docs/research/infra.md)
- Adaption Stacks cannot serve a customer checkpoint today: stack-create accepts
  only hosted model ids; list_stack_models returns 9 stock models. [Certain:
  same list I saw earlier] Adaption = train + export only. Never enable its
  agentic memory / self-improvement on grantee traffic.
- Qwen3.5 small models use hybrid linear attention; LoRA tooling is broken in
  places (llama.cpp #21125 conversion crash; vLLM #49354 adapter no-op, #47639).
  [Likely: agent cited issues] → base-model choice must weigh serving support,
  not only quality. Candidates with standard attention to test alongside:
  Qwen3-4B-Base, Gemma 3 4B. Release gate: compare outputs vs HF PEFT so a
  silent no-op adapter cannot ship.
- Supabase RLS applies to pgvector queries only when run as the grantee's role
  (not service_role / security definer); HNSW/IVFFlat post-filter can return too
  few rows for narrow grants. Design: owner+facet columns, simple-column
  policies, partial HNSW per facet or partitioned table, iterative scans, and a
  test asserting zero out-of-scope rows under a grantee token. [Likely]
- Vault: pgsodium deprecated; Supabase Vault protects against disk theft, not
  the operator. Plan: vault client-encrypted, owner-only, never served to
  grantees; only owner-published facets decrypted server-side; confidential-GPU
  serving later. [Likely]
- Output filter: Presidio + custom recognizer seeded with out-of-scope names +
  own n-gram overlap check. Second layer only.

## 2026-12-05 — Research: legal and PII (docs/research/legal-pii.md)
- Adaption Terms (last updated 2026-02-24), §"Contributions": "unrestricted,
  unlimited, irrevocable, perpetual ... license to ... sell, resell, publish ...
  and exploit your Contributions ... for any purpose". Users also warrant written
  consent of "each and every identifiable individual person" in Contributions.
  [Certain: I read the scraped terms; copy saved as adaption-tos-2026-02-24.md]
  Whether uploaded datasets count as "Contributions" is unclear. Privacy policy
  says inputs are shared with AI service providers (Google Cloud AI, Fireworks,
  Together, HF, Cerebras, AWS, FriendliAI); US servers; no DPA page found. [Likely]
  → DECISION: no real personal data (owner's or anyone's) uploads to Adaption
  until a signed DPA + licence carve-out exist. Synthetic data only until then.
- UK GDPR: household exemption is Art 2(2)(a) in UK numbering; arguable for v1,
  never covers the platform in v2 (Recital 18). Pseudonymised data stays personal
  data for the holder (ICO). Health data needs explicit, separate consent;
  DPIA likely mandatory. [Likely: agent quoted ICO/EUR-Lex]
- EU AI Act Art 50(1) AI-disclosure applies since 2 Aug 2026; a UK provider is
  caught when output is used in the EU; cloned VOICE triggers deepfake rules. [Likely]
- India DPDP: personal-purpose exemption s.3(c)(i); substantive duties in force
  ~13 May 2027. [Likely]
- PII tooling: no Presidio benchmark on Indian names; plan layered redaction
  (Presidio regex + GLiNER-PII + Hinglish NER + contact-name dictionary from the
  exports themselves), recall measured on a hand-labelled sample. [Likely]
- Lawyer questions list in legal-pii.md.

## 2026-12-05 — Requirements gap answers (modularity design, step 1)
- Agency: full autonomy within a closed testing group (FR-7). Owner's call; I had recommended an earned-autonomy ladder.
- MemryLab: copy the needed parsers into the new repo rather than depend on it.
- Runtime: cloud web app only.
- Stack: TypeScript web app + Python workers, one shared database. Reason: the PII, extraction and LoRA tooling (Presidio, GLiNER, PEFT, vLLM) is Python. [Certain that these are Python-only libraries]
- Open: cloud-only conflicts with "Vault encrypted client-side"; the next question settles it.
- Vault: server-side encrypted (separate key, no Grantee-role access); workers may read it for the Self-model. Trade-off accepted: operator can read it. Revisit before a second Owner joins in v2. [Certain: this is the decision; protection claims to be tested in the grants red-team]
- Vault-derived Self-model patterns under a Grant: "pattern yes, detail no" (Owner). I had recommended never. Consequence: inference attacks are in scope for the grants red-team; each Vault-derived claim carries an Owner-approved grant-safe wording. [Certain: decision]
- Owner asked for research on consciousness literature (psychology/medical); background agent writing docs/research/consciousness.md.
- Domain-model validation of module designs (2026-12-05): added Tester and Action to the glossary (Owner chose a separate Tester allowlist); Transcript now covers Owner conversations; Record defined as stored with Pseudonyms; module "Memory" renamed "Record store" (glossary reserves "memory"); Agency resolves real addresses only through two Privacy functions so Twin core never sees identities.
- Depth review (codebase-design; improve-codebase-architecture not installed): shared Caller type (Owner|Grant) replaces raw connections and audience flags in retrieve() and brief(), so the RLS and Vault invariants can't be bypassed by a caller; Ingestion and Privacy get one entry point each; Identity folded into Access (failed the deletion test: a pass-through over Supabase Auth).

## 2026-12-05 — Consciousness and self research (docs/research/consciousness.md)
- Contradiction with prior plan: exponential recency kernels (τ 3–5 y / 6–12 mo) were too fast; ~83% of reliable trait variance is stable (Anusic & Schimmack 2016) [Likely: abstract]. Replaced by floor-plus-decay per construct plus change points. Per-construct numbers are [Guessing] until fitted on Owner data.
- Risk: no single risk score (measures agree r ≤ .1) [Likely]. Separate stated propensity from observed behaviour.
- LLM twins: prompted personas shift self-report more than behaviour; twins r≈.20 with humans, hyper-rational (Peng 2025) [Certain: full text read by agent]. Added Self-model ablation, variance ratio and calibration metrics to Evaluation.
- Secrecy: situational and target presence predict concealment better than traits (Bianchi 2025) [Likely]. Added per-relationship concealment policy and Secret claims to the Self-model.
- Product and repo named Splinter (Owner, 2026-12-05). Name collisions found (Splinter AI clinical platform, splinter.dev, multi-agent Splinter); trademark search needed before any public launch. [Certain: web search, not a trademark search]

- Decision models (Owner, 2026-12-05): build both a choice model + combiner and a decision LoRA, and compare with the prompted Twin. I had recommended the choice model only: SFT underperformed prompting in Twin-2K-500 (69.61 vs 71.72%) [Certain], and a personal ledger will hold hundreds of Decisions at most. Minimum ledger size to be pre-registered; placeholder 150–200 [Guessing]. Lives in Self-model; no other module changes.
- Modularity review (step 6): leak scan moved behind Record store leak_check (flags only), removing a hidden privileged path; single consent delete path. No critical or significant issues remain.

## 2026-12-05 — Temporal memory research (docs/research/temporal-memory.md)
- Added an append-only Fact/Episode layer as extra retrieval keys over Records (not replacing them), with knowledge time from the teaching Record's Event date. [Likely: design inference from LongMemEval 2410.10813 and Graphiti 2501.13956]
- No overwrite/delete memory (Mem0-style) — loses answers under causal evaluation (LifeDialBench 2604.11182) [Likely as reported by agent].
- Aggregates go to SQL over Episodes (TimelineQA 2306.01069). Causal As-of memory eval with future-leak and stale-fact rates added.
- Hinglish retrieval: no direct evidence; mitigations untested, measured by a per-script slice. [Guessing]

## 2026-12-05 — Agent security research (docs/research/agent-security.md)
- Finding: Splinter's Agency meets all three legs of the Rule of Two / lethal trifecta [Certain: quotes]; CaMeL's guarantee doesn't transfer because the incoming message is the task [Certain]; adaptive attacks beat 12 defences >90% (2510.09023) [Certain]; autonomous accepts likely attributed to the Owner (UNCITRAL ML art 13, IT Act s11) [Likely].
- Recommended: autonomy for replies and no-stakes accepts only. Owner chose full autonomy + code limits (ADR 0005). Accepted risk recorded.
- Added: staged decide_action (extractor → decider → writer), plain-text output, sender-scoped retrieval, canary halt, hash-chained log, Tester agreement, Agency red-team suite.

## 2026-12-05 — Ethics and human response research (docs/research/ethics-human-response.md)
- Owner decisions against recommendation: (1) Relationship profiles keep describing non-consenting Counterparts' persona (recommended: Owner's side only; the 2026 consensus framework, doi:10.1136/jmepb-2025-000054, names disproportionate harm to non-consenting parties) [Likely]; (2) no handoff for condolence/conflict/commitment/intimacy (recommended: handoff). Mitigations: about-Counterpart claims tagged for one-step removal; sensitive Actions flagged in a daily digest.
- Risk for the paper: an ethics committee may refuse Counterpart persona modelling or unhandled commitment Actions; that would block Tester recruitment, not the build. [Guessing]
- Applied: retirement protocol, onboarding cards, Grantee opt-in, study protocol (baseline, third-party consent and ratings, familiarity-stratified blind tests, Owner self-concept measures, ethics approval + monitor before Testers).
- Closest prior work: "The Personal Imitation Game" (arXiv 2611.24888) — undisclosed, short chats; we differ by disclosed, weeks-long, acting autonomously. Venues: CSCW main, FAccT governance.

## 2026-12-05 — First code: WhatsApp ingestion
- Owner asked to reuse open-source libraries before writing our own. MemryLab's parsers are Rust, so "copy" meant a Python port; instead WhatsApp uses whatstk 0.10 (96 header layouts, per-chat day/month order, iOS zip). [Certain: tested on synthetic iOS and US-Android chats]
- whatstk is GPL-3.0-only: fine for server-side SaaS (no distribution) [Likely]; a shipped client must not bundle it.
- Gap found: in 1:1 iOS chats the encryption notice is attributed to the other person and whatstk labels it 'user'; added an English notice-prefix filter. Non-English exports untested.
- whatstk documents header injection inside multi-line messages: chat Records are not proof of authorship (relevant to agent-security).

## 2026-12-05 — Privacy slice 1: pseudonymisation (measured on synthetic corpus, seed 5)
- Presidio (MIT) reused: contact dictionary + email + phone (IN, GB). Recall: names 1.0, emails 1.0, phones 0.83 at default leniency (missed "possible but invalid" numbers) → 1.0 at POSSIBLE leniency with a 10-digit, not-a-date filter. Zero false positives. [Certain: synthetic only]
- spaCy en_core_web_sm NER for names outside the dictionary: stranger recall 0.72 but name precision 0.42 (154 false positives on Hinglish words such as "kal", "haan pakka"). Off by default; out-of-dictionary names need GLiNER-PII or a Hinglish NER, to be measured next. [Certain: synthetic only]
- Real exports will contain nicknames and Devanagari names the synthetic corpus lacks; the hand-labelled real sample (FR-2.6) remains the gate. [Guessing about real-data recall]
- Adaption account: 1,250 credits available; an estimate for 1,000 synthetic Hinglish chat rows costs 100. [Certain: estimate call, nothing launched]

## 2026-12-05 — EXP-001 and Adaption
- EXP-001 pre-registered (docs/experiments/EXP-001-hinglish-register-retention.md). Adaption dataset splinter-synthetic-hinglish-chat-v1 launched: 1,000 synthetic rows, 100 of 1,250 credits (Owner approved). [Certain]
- Owner asked how to reach a signed Adaption agreement: request an Article 28 DPA plus a carve-out from the Contributions licence, zero retention, subprocessor list and transfer terms (legal@adaptionlabs.ai). Fallback: self-hosted PEFT training, already in the design.
- Owner decision (2026-12-05): real data may go to Adaption on terms the Owner holds privately; they are not recorded in this repository. ADR 0003 left unedited; FR-5.3 carries the current rule. Upload minimised to the Owner's own pseudonymised outgoing text. [Certain: Owner's decision]

## 2026-12-05 — First real-data run: one WhatsApp export (Owner-provided, consent asserted by the Owner)
- Owner authorised his Drive and email for this project and states the people in that data consented. Real content stays outside the repository; only aggregate counts are logged here.
- One Android 1:1 export, 2023-10 to 2026-02, 4,640 header lines. Ingestion before the fix: 4,380 records, 243 silently dropped as "duplicates". [Certain: ran it]
- Cause: Android exports have minute-precision times, so the content hash (thread, author, minute, body) collided for distinct messages, mostly several photos in one minute and repeated short replies. The synthetic corpus (iOS, seconds) could not show this. Fix: an ordinal per repeated key, part of the hash; re-import stays a no-op. After: 4,623 records, 0 duplicates. [Certain]
- Also found: 333 bodies were "<Media omitted>" and 5 carried "<This message was edited>": export text that the Voice model would have learned. Now stripped; media stays in `attachments`; media-only Owner Records are not trainable. [Certain]
- Lesson for the method: run every slice on one real export before calling it done; synthetic data checks the logic, not the formats.

## 2026-12-05 — Privacy slice 2: Vault routing and special-category removal
- Prior art: no open classifier covers health and confided secrets in romanised Hindi-English chat; cardiffnlp's sensitive-content models (arXiv 2411.19832) cover drugs, sex, self-harm, profanity, conflict and spam in English tweets. [Certain: read the paper page] Chosen: a recall-first word list (health, secret, vice, intimate); the cardiffnlp model stays a candidate second layer for vices.
- Rule: the Owner's sensitive Records go to the Vault (pseudonymised), never to the Record store; a Counterpart's are dropped whatever their consent, since the Owner cannot consent for their special-category data.
- Real chat 1: 15 of 3,504 text Records flagged (0.4%): 12 Owner to Vault, 3 Counterpart dropped. [Certain] Whether that is low recall or a low base rate is unknown until the Owner's review (15 flagged for precision, 200 random unflagged for misses). [Guessing: recall is the weaker side]
- Counsellor client details (FR-2.3) are not handled by rule: such data is excluded from the pipeline at Source level instead.

## 2026-12-05 — First accuracy numbers on real chat 1 (labels by Claude, not checked by the Owner)
- Labelling: the Owner delegated all labelling to Claude with no human spot-check. Every number below rests on one AI annotator's judgement; the paper must say so and treat them as provisional. [Certain: Owner's instruction]
- Names (300-message random sample, 8 Counterpart name occurrences): before, 0/8 fully hidden: the contact dictionary replaced the first name and left the surname readable, and people outside the dictionary (3 of 8) passed untouched. After taking a capitalised word after a known first name as its surname: 3/8. People outside the dictionary still need a name model (GLiNER-PII is next). n=8 is too small for a rate; read it as "dictionary alone is not enough". [Certain on counts]
- Emails and phones: all caught in the sample. [Certain]
- Shared passwords: 3 messages in the chat carry login passwords; nothing caught them. New rule drops any Record with a password-shaped token whoever wrote it (not even the Vault keeps it): 3/3 caught, 0 false hits in the 300-message sample after tightening (a first version wrongly hit 5: a bracketed URL, a promo code, a UPI ID). [Certain]
- Vault routing: precision 20/22 flagged. Misses in random unflagged samples: 3/200 before the fixes (GP, swiping), 2/200 on a fresh sample after ("drunkkkk", now squeezed; "match" left out as too ambiguous). Estimated recall about 1 in 3, with a wide interval (roughly 15-85%). [Likely] A word list alone will not reach an acceptable recall; a multilingual zero-shot model is the next layer to measure.
- New gap: postal addresses are not detected by Privacy at all (one in the sample). [Certain]

## 2026-12-05 — EXP-001 data split
- Adaption dataset `015f1983-…` finished: 1,000 of 1,000 rows. Split 800/200 with seed 2026 before any model saw it; test SHA-256 `49fce0ea…66a5` recorded in the registration. [Certain: script run twice, identical hashes with input order reversed]
- Data is more uniform than real chat (697/1,000 replies open "Arre"; 99 prompts in an `Incoming: … | Reply:` template). Kept as generated; noted under the registration's Deviations as data notes, no protocol change. [Certain: counts]

## 2026-12-05 — Leak guard for the public repo
- Repo is public; real data moved to the private `laadtushar/splinter-data`. New CI job `leak-guard` (`scripts/leak_guard.py`) fails on non-example emails, Indian/UK mobile numbers and a secret deny-list of real names; it prints file:line and kind only. [Certain: 0 findings on main with the deny-list set locally]
- Password-shaped tokens are not checked in the repo: the Privacy credential rule flagged 130+ tokens in code and SVG (hashes, paths). GitGuardian covers secrets. [Certain: count]

## 2026-12-05 — Names outside the contact list
- Three GLiNER models (Apache-2.0 urchade/gliner_multi_pii-v1, knowledgator/gliner-pii-base-v1.0; NVIDIA gliner-PII) run per message on the 300-message labelled sample of chat 1 (10 name occurrences): best recall 9/10 but 157 ordinary words flagged; a strict threshold gives 6/10 with 29. Short Hinglish lines ("kya hua", filler, the Owner's spellings) are read as names. Not usable alone. [Certain: this sample]
- Aggregating over the whole chat (a word is a candidate when flagged in ≥30% of its occurrences with mean score ≥0.7, minus words common in the EXP-001 synthetic Hinglish) reaches 10/10 with 60 false hits. No automatic setting avoids both errors, because the Owner's own spellings are in no word list. [Certain: this sample]
- DECISION: the model proposes a per-chat name list; a person ticks the real names once; only ticked names are hidden (`splinter.privacy.names`). Owner's instruction: when unsure, leave the word visible during the private research phase. [Certain: Owner, 2026-12-05]
- Chat 1: 365 candidates, 23 ticked (by Claude at the Owner's request; Owner's own name left visible). On the labelled sample: Counterpart names hidden 8/8 (contacts only: 3/8), other words hidden 0. Same annotator made the labels and the ticks, so this is not an independent test. [Certain: count; Likely: generalises]

## 2026-12-06 — Sensitive-topic recall: a context judge behind the word list
- Reference labels: seven consented chats (1 WhatsApp, 6 Instagram DM threads; 14,750 text messages) labelled by Claude Opus 5.5 in 50-message chunks with 10 earlier and 5 later messages as context, then again by Claude Fable 5.2 as a second annotator. Opus agreed with all 17 positives of the Owner-delegated review of chat 1. The two models flag 993 messages in common; agreement (shared flags over either's flags) is 0.73 overall, 0.64 to 0.81 per chat. Two AI annotators, no human check yet: provisional. [Certain: counts]
- Word list (`sensitive.py`) against the 993 messages both models flag: about 18% caught in every chat (range 0% to 20%); 80% of its own flags are right. Its failure is recall, not precision. [Certain: counts]
- Flagging the messages around each word hit does not fix it: on chat 1, ±4 messages catches 54% of Opus's flags with 118 wrong ones; ±10 catches 62% with 288. [Certain]
- Local Qwen3-4B-Instruct (10-shot, scored as 1 − P(none)) one message at a time on chat 1: about 55% of Opus's flags caught, under 15% of its flags right, nearly flat across thresholds 0.5 to 0.95. Given the 6 earlier messages, over the first 2,801 of the chat's 4,638 messages: 76% to 78% of Opus's 83 flags caught, 9% to 10% of its own flags right, nearly flat across thresholds 0.3 to 0.95 (it flags about a quarter of all messages). Not usable as the second layer; the run was stopped there because the rate had held steady since the first 1,100. [Certain: chat 1, first 2,801 messages]
- Most sensitive messages carry no sensitive word: short replies inside a sensitive thread ("kab se?", "haan wahi"). [Likely: from the gap between word-list and context recall]
- DECISION: `process` takes an injected `judge` that reads each thread whole; a message is sensitive if the word list or the judge says so. `claude_judge` (the method that produced the reference labels) is the first adapter; it receives only consented, credential-free, pseudonymised text, and a truncated answer raises instead of passing as "nothing sensitive". Without a judge, behaviour is unchanged. [Certain]
- Cost of `claude_judge` at medium effort: about $0.20 per 1,000 messages. [Certain: billed usage]

## 2026-12-06 — The context judge replaces the word list, not adds to it
- New sources labelled the same way (Opus 5.5, Fable 5.2 second pass): LinkedIn direct messages (1,653), LinkedIn posts, comments and articles (276), and the Owner's own documents split into paragraphs (2,165: cover letters, statements of purpose, CVs, idea docs). Both models flag about 1% of each, against up to 18% in chats. Agreement is 0.91, 1.00 and 0.43. [Certain: counts]
- The word list's hits that neither model flags: 32 of 220 in the seven chats; 29 of 34, 9 of 9 and 121 of 131 in the three new sources. The 32 chat hits were read: none is sensitive. Each names a topic, not a disclosure: a degree subject, a job, a drink at an event, a list of codes. In the new sources the matched words are mostly health and dating terms used about products or careers. [Certain: counts and the chat read; Likely: the new-source hits are topic mentions, from their matched words]
- With the union rule, those 121 hits would move 121 of the Owner's own paragraphs into the Vault, which is a loss of training text rather than a leak. [Certain]
- DECISION (supersedes the union rule above): with a judge, the judge alone decides; the word list is the fallback when no judge is given. No word-list hit that both judges passed was sensitive in the 32 read, so the list adds false positives and no recall behind the judge. [Certain: on these sources]
- Two more sources labelled the same way: an earlier, longer export of chat 1's Counterpart (8,766 messages, 2018 to 2025; about a quarter of its texts also appear in chat 1) and a 4-speaker voice transcript plus three voice notes (582 turns). Both models flag 309 of the chat's messages (agreement 0.71; the word list catches 48 of them) and none of the transcript's. [Certain: counts]

## 2026-12-06 — Postal addresses: found by postcode or PIN
- Prior art: Presidio has no address recogniser ("there is no official address recognizer in Presidio", microsoft/presidio#752) and ships `UK_POSTCODE` off by default; libpostal lists "Extracting addresses from free text" as a non-goal; GLiNER PII models list an `address` label but publish no per-label scores and nothing on Hinglish. [Certain: sources linked in `privacy/address.py`]
- Real data, 14 sources (chats, LinkedIn, the Owner's documents, voice transcripts): 44 postcode- or PIN-shaped matches. Most were not addresses: invite codes, OTPs, laptop model numbers, ids inside URLs, booking and policy numbers. [Certain: read with digits masked]
- DECISION: an anchor counts only outside a URL, not after words like "OTP", "code" or "id", and with address context (two commas on its line or an address word nearby); the span runs back to the start of the clause and over earlier lines that hold commas. On the same data: 17 spans, every one an address, none missed among the anchored ones. [Certain: on these sources]
- Not covered: an address with no postcode or PIN ("B-14 sector 62"), and a lone postcode with no context. Their frequency is unknown: no labelled set exists for Hinglish chat. GLiNER's `address` label is the next step if a review finds such misses. [Certain]

## 2026-12-06 — Credentials: hand-picked shapes in, punctuated words out
- Found while ticking name lists: the credential rule missed passwords people pick by hand. On 13 consented sources (27,623 messages), with every token read masked (letters and digits replaced): a word, a symbol and digits ("Name@123"); a letters-and-digits token next to the word "password"; a whole message that is one mixed-case token with digits. 9 such messages, none caught. [Certain: counts]
- The same rule hit 63 messages that hold no credential: hyphenated phrases, paths, file names, CamelCase domains and possessives in the Owner's documents and LinkedIn text, and one Hinglish chat. Each was dropped whole, a loss of training text. Of its 66 hits, 3 were credentials. [Certain: counts, read masked]
- DECISION: add the three shapes; the class-switching token test now needs a digit and splits tokens on `/`, `_` and brackets (after setting URLs and emails aside). On the same sources: 12 hits, every one a credential by shape; the 3 earlier catches kept. [Certain: on these sources; Likely: no credential is missed, since a recall check needs a labelled set]


## 2026-12-06 — Name lists for every consented source
- The chat-1 method (GLiNER proposes per source, ≥30% flag rate and mean score ≥0.7, minus common synthetic-Hinglish words; a person ticks) run on 11 more sources: 6 Instagram chats, the earlier WhatsApp export of chat 1's Counterpart, LinkedIn messages and posts, the Owner's documents and a voice transcript. About 5 to 10 distinct messages a second on 4 CPU cores. [Certain: timed]
- 2,201 candidates after merging spellings of one person; 486 ticked (by Claude at the Owner's request). Per source the share is 0% to 87%: high in LinkedIn messages (347 of 401, mostly recruiters and contacts addressed by name), low in Hinglish chats (21 of 899 in the largest), where filler phrases dominate the list. [Certain: counts]
- Left visible: public figures, fictional characters and the example personas in the Owner's app ideas, the Owner's own spellings, and words that might not be names (Owner's rule, 2026-12-05). [Certain]
- Three candidates were passwords; their lines were removed and the miss led to the credential fix above. [Certain]
- Same caveat as chat 1: one annotator, no independent check of the ticks. [Certain]

## 2026-12-06 — First full privacy run: 12 sources
- Sources: two WhatsApp chats (one person, two numbers), seven Instagram chats, LinkedIn messages and posts, the Owner's documents, and the Owner's own lines from five recorded work calls (everyone else's lines dropped before ingestion, unread; Owner's choice). One shared Detector holds every source's contacts, since people from one chat are named in others; consent stays per source. [Certain]
- Counts: 33,559 messages in; 31,941 Records written; 813 Vault items; 40 dropped for consent (LinkedIn text naming people consented only in other sources); 765 dropped by rule (Counterparts' sensitive messages and credentials). The context judge read 33,474 messages in 662 threads; threads whose pseudonymised text did not change were not judged again on reruns. [Certain]
- Checks on every output line (32,754): credential rule 0 hits; a probe for every ticked name word found no surname left next to a Pseudonym. [Certain]
- The probe found three defects on earlier passes, each fixed in code with a test on invented text: Pseudonyms matched the credential rule (257 lines; #28); a contact's surname stayed readable when joined to their first name by two spaces, a hyphen in a profile URL, a line break in a contact card or "- " in a list, and a handle with a nickname first missed the name written without it (#30); a first name shared by several contacts took the identity of one that does not own the surname (#31). [Certain]
- Known residue, left visible: a nickname in brackets between a Pseudonym and a surname (1 line), a first name inside a shared contact-card file name (1), and a public figure's name hidden as a contact who shares the first name (1, over-hiding). [Certain]
- The first probe read a field the records do not have and reported zero; a check that reports zero is now checked against a planted hit first. [Certain]

## 2026-12-18 — Paper plan brought up to date
- `docs/research/paper-method.md` now matches the v0 decisions (#36, #37, #38, #41, #43, #44, #46). Header carries a last-updated date. [Certain]
- Deadlines read on official pages: ARR 4 Jan 2027 (commitment 15 Mar), ICWSM 15 Jan 2027. CHI posters 21 Jan could not be read on the official site, so it is back to unverified. Neither ARR nor ICWSM can be met with results. [Certain: pages read; Likely: schedule]
- Ethics covers chatting Grantees: consent naming study use, per event, revocable; independent opinion in parallel; accepted risk stated. [Likely: committee reluctance]
- Evaluation and related work gained the v0 items and ten behaviour-learning sources. Park et al. figure updated to the v2 numbers (72.8% vs 79.5%). [Certain: ids checked by the coordinator]

## 2026-12-18 — Behaviour learning: research and ADR 0006

- Survey of preference learning beyond style (`docs/research/behaviour-preference-learning.md`): no source shows weight-level DPO/RLHF on one person's choices beating persona prompt plus retrieval on held-out decisions. [Likely]
- ADR 0006 refines ADR 0001: behaviour learners sit behind one seam with three measured adapters (profile, reranker, weight-level DPO/KTO). The weight-trained adapter serves the Owner only until it wins and is scope-safe. [Certain: decision]
- `docs/research/paper-method.md` evaluation table gains a behaviour-learners row. [Certain]
- Feedback capture gains a "judgement" rewrite tag and Owner "what would you do" decision pairs (ticket 43 addendum). [Certain: decision]

## 2026-12-18 — Paper plan: privacy, notice and leak decisions

- Ethics section of `docs/research/paper-method.md` gains the v0 notice and withdrawal rules, Grant scope (every Record but the Vault), name handling, leak outcomes and the DPDP timeline. [Certain: decisions on #39, #40, #52, #53, #54]
- Accepted risks recorded: cross-friend verbatim leakage (logged, not blocked) and an English-only notice. [Likely]

## 2026-12-18 — Study protocol: pre-registration, training and ethics routes brought together

- The three research drafts (`preregistration-draft.md`, `training-protocol.md`, `ethics-review-routes.md`) are merged on one branch with the Owner's decisions written in; no DECISION or open markers remain, and `docs/research/paper-method.md` links all three. [Certain: decisions]
- Pre-registration: an untagged-fact rate of at most 5% passes (D1); decision vignettes pass when the lower confidence bound of normalised accuracy is at least 0.75 (D2). Foreknowledge is declared as limited observation: the corpus was read during cleaning, name review and privacy labelling, while the post-T test set is not selected and unseen (D3). Each of the 9 Grantees rates only their own conversation (about 170 trials each), at least 6 strangers rate Owner-written prompts, and third-party text is never shown across Grantees (D4, D5). Reference answers: real replies for voice and style, Owner-written for opinions and vignettes (D6, adopted default). T is the latest month boundary meeting every stratum's item floor with at least 3 months after it, chosen from counts only and registered before the full exports arrive (D7). Study end 31 Dec 2028; Transcripts kept until withdrawal or the end. [Certain: decisions]
- Training: real text is trained only on the Owner's own 12 GB Blackwell-generation laptop GPU; nothing goes to a cloud GPU, and Modal is removed. Kaggle free tier is for synthetic sweeps only. Adopted defaults: three-arm EXP-001 logged as a Deviation before the run, DPO for pairs and KTO for thumbs, 5 seeds and at most 12 configs (all reported), Owner-only weight-trained model until it wins (ADR 0006), canary audit. Adaption receives only what FR-5.3 permits. [Certain: decisions]
- Compute: PyTorch 2.7's release post lists Blackwell support and CUDA 12.8 wheels [Certain: read]; the consumer-card architecture and minimum driver are not verified [U]. Gemma-4-E4B is 4.5B effective and 8B with embeddings on its model card [Certain: read]. VRAM fit of all three arms is unmeasured, to be settled in a smoke run; Gemma-4-E4B is flagged at risk, since its embedding tables alone may take about 7 GB. [Guessing: arithmetic]
- Ethics: the independent opinion runs in parallel with the first friend chats (ticket 44), so a reviewer may note the study had already begun. The SRA route is ruled out (no retrospective appraisal). Unlock Psychology REC is the first choice among paid routes. The academic co-investigator route stays open, no contact named. The in-chat "type withdraw" command and reporting groups, not individual words, are adopted. [Certain: decisions; Likely: committee reluctance]

## 2026-12-18 — Vault labels: a third judge breaks the ties

- The two annotators (Opus 5.5, Fable 5.2) disagreed on 475 messages across 9 consented sources (a disagreement is any difference in the set of kinds). A third model, Claude Sonnet 5.5, labelled each with the same definitions and 6 earlier and 2 later messages as context. [Certain: counts]
- On whether a message belongs in the Vault, Sonnet sided with Opus on 287 (60%) and with Fable on 188 (40%). The 2-of-3 majority puts 380 in the Vault and leaves 95 out. [Certain: counts]
- On the kind, 30 items got three different answers; those go to the Owner, whose call overrides the majority. The other 445 are settled by majority. [Certain: counts]
- Cost: 113k input and 8k output tokens, $0.31. [Certain: billed usage]
- Limitation: the settled labels are still model labels; the third judge shares a vendor and a prompt with the first two, so their errors may be correlated. [Likely]

## 2026-12-18 — Choosing T: register the classes the test set must contain

- A counts-only dry run of the D7 rule on the current Records (no text read, no sample drawn) chose T = March 2026. Every friend chat in the current exports ends before then, so the test set would have held no friend conversations: the rule let a late T qualify by dropping a whole relationship class. [Certain: counts]
- DECISION (Owner): five relationship classes are required, each with at least 20 eligible Records after T: friends one-to-one, friend group chats, professional, work calls and the Owner's own writing. `choose_t(required=...)` and `--require` enforce it; the manifest records the list. [Certain: decision]
- T is still chosen after the full exports arrive; on current data the friend classes alone would put T near the end of 2025. [Likely]

## 2026-12-18 — Related work: individual-imitation precedents found

- Searched 2025–26 literature (Firecrawl research index, Lacuna, arXiv pages) on twins of individuals, imitation from personal chats, memory and abstention, third-party privacy and scoped access, single-user preference learning, Hinglish, and acquaintance-judged evaluation. 41 sources kept; every arXiv id fetched returned HTTP 200 and the quoted lines were read in abstracts, plus the full text of 2603.01289. Two DOIs (Science Advances, PNAS) return 403 to bots; their PMC records were read instead. Result: `docs/research/related-work.md`. [Certain]
- Finding: acquaintance-judged imitation of one person from private messages is already published (arXiv 2603.01289, 2504.04332, 2611.24888, 2612.06886). Our novelty claim moves to the pre-registered rater-level design, the consent and Grant layer, and the multi-Grantee disclosed deployment. Scoped, audience-bound memory also exists as benchmarks (2609.36373, 2609.35233, 2609.12320). [Certain: papers read; Likely: that this covers all of it, one index searched]
- Superseded in `paper-method.md`: Park et al.'s paper is now titled "AI Simulations Grounded in Rich Self-Reports…"; Funhouse Mirrors is now in Science Advances. Both updated. No paper on one person's Hinglish style was found. [Likely]

## 2026-12-18 — Gmail mbox importer

- Built the Gmail importer (`ingestion/parsers/gmail.py`, `python -m splinter.ingestion --source gmail`) for the Takeout mbox. Scope follows the Owner's consent: their own sent mail to non-automated correspondents, all years; mail to any recipient on an exclusion list (employer, practice clients) is skipped whole; quoted replies, forwards, signatures and legal footers are removed so only the Owner's own words become Records. [Certain: decision as briefed]
- The parser refuses to run without an exclusion list (an empty file is allowed). Recipients are pseudonymised exactly as other sources are and written as `counterparts`; no address reaches the output. [Certain]
- Not yet run on a real export: tested on invented mail only. The localised "wrote:" lines (de, fr, es, it, pt, nl, sv) are written from knowledge of Gmail's formats, not checked against a real export, so quote leakage in those languages is possible. [Guessing]

## 2026-12-18 — Learner seam and the learned-profile adapter (ADR 0006)

- DECISION: `splinter.learners` holds the seam (`Learner.observe(owner, items)`, `Learner.guidance(owner, as_of, grant, context)`) and one scope rule, `visible(scope, grant)`. The learned profile is the first adapter; a few-shot dummy in the tests is the second, so the contract suite is real. [Certain]
- DECISION: a profile statement reaches a Grant only if every Evidence id it cites is visible to that Grant; a statement mixing Vault and Facet Evidence is withheld whole, because its wording may carry the Vault part. This is stricter than "pattern yes, detail no" (self-model design), which needs Owner-approved `grant_safe_text` not built yet. [Likely]
- DECISION: the default model for profile summarising is the smallest Claude model (`claude-haiku-5-5`), injected; calls are cached by a hash of the request. No other module states a cheap-model rule, so this is new and unmeasured. [Guessing]
- No Grant/Facet code existed in `core`, so `Grant` and `Scope` are defined in the seam as the minimum needed; the SQL `access.allowed_facets()` stays the authority at retrieval time.

## 2026-12-19 — Pre-registration and paper notes aligned with the related-work finding

- Rewrote every line that claimed or implied novelty for acquaintance discrimination, scoped memory or individual imitation: `ethics-human-response.md` (paper positioning, "the gap"), `prior-art.md` (acquaintance tests, differentiators), `paper-method.md` (§2 novelty bullet, Voice and Grant rows), `README.md` (research foundations) and a new "Relation to prior work" in `preregistration-draft.md`. Remaining claims: the pre-registration, the consent and Grant layer tested with humans, the multi-friend disclosed weeks-long design, one person's Hinglish style (no prior paper found, one index). [Certain: edits made]
- Read the full text of ITT (2603.01289), IMPersona (2504.04332) and PTT-Lab (2612.06886) and the abstracts of ECHO (2404.13957) and PIG (2611.24888). Added "Comparison with prior protocols" (§2) and "Prior effect sizes" (§4) to the pre-registration draft, with `preregistration/prior_check.py` and its output. [Certain]
- Numbers: IMPersona judged real humans human 70.53% (n = 285) and its best system 44.44% (n = 108), implying 2AFC accuracy about .80 (best prompted) and .68 (best fine-tuned) under an equal-variance assumption. ITT has no accuracy: acquaintances selected the real reply first 14% and 18% of the time (best system 8% and 10%); strangers selected it 4% and 3%. PTT-Lab reports no results. [Certain: published figures; Likely: the conversion]
- Our planning contrast (A0 .75 vs Twin .60) is broadly consistent, with the Twin figure at the optimistic end; at the allocated 40 trials per rater per arm power is .90 for it and .81 for the IMPersona-implied contrast. [Likely: one simulation run each]
- No registered decision (D1 to D7) or hypothesis (H1 to H7) changed. Seven proposals for the Owner are listed, not adopted, at the end of §6 of the draft. [Certain]

## 2026-12-19 — Twin v0 S0: Owner seam, schema, Record load, freeze guard

- Built slice S0 of the Twin v0 spec (issue #65): `OwnerConfig.load(owner_id)` and the seam interfaces (`splinter.twin`), SQL migrations for `records`, `access` and `twin` (`supabase/migrations/`) with row-level security keyed on the JWT's `owner_id` and, for Grantees, `grant_id` plus the Grant's Facets, `write_records` (id = `content_hash`, idempotent), a batch embedding job with an injected model (default `BAAI/bge-m3`, id stored per row) and its swap job, the freeze guard on the index build, and a weekly `pg_dump` workflow with a restore test. Tests use synthetic Owners A and B only. [Certain: tests pass on a local cluster]
- DECISION: re-embedding under a new model id writes to `records.embedding_stage`; the live column changes only in `swap_embeddings`. This adds one table to §4 because acceptance 7 ("old column untouched until swapped") needs somewhere to put the new vectors. [Likely]
- DECISION: the primary key is `(owner_id, id)`, not `id` alone, because two Owners can hold identical content hashes. A Grantee reads no `twin.*` table directly; a turn holds the rendered prompt, which can carry Records outside the Grantee's Facets. [Likely]
- Not verified here: the local PostgreSQL has pgvector 0.6.0, which has neither `halfvec` nor `hnsw.iterative_scan`. The harness runs the migrations with `halfvec` swapped for `vector` and skips the iterative-scan migration and its two tests with a stated reason; CI runs them against `pgvector/pgvector:pg16`. The `halfvec` DDL, the database setting and the selective-filter test have not run yet. [Guessing until CI is green]


## 2026-12-19 — Pre-registration Amendment 1 (Owner decisions, before posting)

- DECISION (Owner): stranger contrast two-sided (ITT strangers chose the real reply least); 1–5 confidence per forced-choice trial (secondary, ROC-style; H1 stays on accuracy); two exploratory covariates per Grantee, texting frequency and AI-chat familiarity, with IMPersona's exact questions and 1–7 scales (read in its appendix Table 2); ranking subtask on the 60 opinion prompts (real answer plus A0, A2, A3), share ranked first, secondary; A0 and A3 from 40 to 50 trials, about 190 per Grantee (old 170). [Certain: decisions; Certain: wording read]
- DECISION (Owner): A3 = the full Twin pipeline with the fine-tuned 4B model (EXP-001 winner, Qwen3-4B-Base on a tie, plus the SFT style LoRA) generating, offline on the Owner's laptop. H1 now waits on EXP-001 and the final SFT run, a stated risk with no fallback. It trains only on Records every Grant may see (Vault excluded) and never on test-set items (ADR 0001, 0006). [Certain: decision]
- DECISION (drafter, flagged to the Owner): A3s replaced by A3o (Opus 5.5 generating, the live configuration), 30 trials as before; H7 restated as A3o vs A3 two-sided; for non-voice hypotheses "Twin" defaults to A3o. B3 (DPO/KTO) is now a second stage on A3's 4B adapter; no B-arm became inapplicable. Open proposals 8 to 10 in §6 of the draft. [Likely]
- DECISION (Owner): Adaption's AutoScientist may train: synthetic EXP-001 and recipe search; one secondary Owner-only style SFT (no Counterpart text, no Vault, no test-set items, no augmentation), exploratory and outside H1; the laptop run defines A3's LoRA; no DPO there (needs 12,000 pairs). Within FR-5.3. Deviation from "real text trains only on the laptop", dated 2026-12-19, by the Owner. Adapter scored on our frozen set, not AutoScientist's win rate; configs and run ids go to the private repo. [Certain: decision; Likely: docs facts, checked by the coordinator]
- Power (`preregistration/power_amendment1.py`, 5,000 sims, seed 20261219, k = 9, reusing `power.py`): 50 trials per rater per arm gives .912 for A0 .75 vs Twin .60 and .838 for A0 .80 vs Twin .68; at 40 trials .879 and .799. Both clear .80 at 50. Accuracies are planning values, not estimates for the 4B A3. [Certain: ran this session]
- Unresolved: which arm "Twin" means in H2a/H3a/H5, who does the ranking, stranger trial counts, session length. D1 to D7, H1's text and alpha unchanged. [Certain]

## 2026-12-19 — Pre-registration Amendment 1b (Owner decisions on Amendment 1's open items)

- Owner confirmed A3o (Opus 5.5 generating) replacing A3s; H7 stays A3o vs A3, two-sided. [Certain]
- DECISION: "Twin" is A3 (fine-tuned 4B) in every hypothesis, not A3o for the non-voice ones. Every primary hypothesis (H1, H2a, H3a, H5) now waits on EXP-001 and the final SFT run. [Certain]
- DECISION: every rater, strangers included, does the ranking subtask; results per rater group. [Certain]
- DECISION: no fallback arm. If training slips, rating is delayed until the A3 addendum is committed. [Certain]
- Drafter's rule adopted: the A3 adapter is the seed with the best pre-T validation score. Still open: stranger trial counts and session length, and the H6a baseline generator.

## 2026-12-19 — Twin v0 S1: Owner walking skeleton (ask, retrieve, generate, record a turn)

- Built slice S1 of the Twin v0 spec (issue #65): `POST /v1/ask` for the Owner's JWT (Starlette; HS256 verification, claims forwarded to Postgres so RLS applies), `RecordStore.retrieve(caller, query, as_of, k)` with an `OwnerCaller` type a Grantee caller can join later, query expansion by Haiku 5.5 and generation by Opus 5.5 each behind an injected client, one `twin_turn` per reply, structured latency and token-usage logging that never carries message or reply text, a CPU-only non-root Dockerfile and `scripts/deploy_owner.sh` (refuses to run without its variables; gcloud never run here). 335 tests pass locally with no skips; the new ones use synthetic Owners A and B and a fake Anthropic client, no network. [Certain: ran this session]
- DECISION: retrieval searches exchange units only (spec §12 item 2), fuses FTS, trigram and dense legs with the benchmark's own `rrf` (k=60) and multiplies by `recency_weight(age) = 0.5 + 0.5 * 0.5**(age_days/180)`, age measured back from the As-of date. The floor means recency can reorder near-equal matches but cannot cut a fused score by more than half. The constants are untuned. [Guessing: 180 days and 0.5 were chosen for plausibility, not measured; S9 or the frozen set should tune them]
- DECISION: an exchange is eligible only if none of its Records is dated on or after As-of, so an exchange that straddles the As-of date is dropped whole rather than truncated, because its embedding and text would otherwise carry later content into the ranking. Costs recent context only when As-of falls inside a burst. No migration was needed. [Likely]
- DECISION: `style_pool_id` is left null (the column is nullable); S3 fills it. `claims`, `commitments` and `claim_check` stay null until S2. `params` records only `max_tokens`: no sampling parameters are sent, because newer models and API version 2026-10-21 reject `temperature`, `top_p` and `top_k` (Claude API migration guide). [Likely]
- DECISION: prices live in one table (`twin/pricing.py`), each model with its own cache prices, from Anthropic's pricing page read 2026-12-19: Opus 5.5 $4 input, $20 output, $5 5-minute cache write, $0.20 cache read (0.05x); Haiku 5.5 $0.10, $0.50, $0.125, $0.01 (0.1x) per MTok. A first draft used one 0.1x read multiplier for both, which would have doubled Opus cache-read cost. [Certain]
- DECISION: `retrieve` drops every exchange the frozen test set blocks, whichever leg found it. The index build only clears a blocked exchange's vector, so FTS and trigram search could still return another test item's real reply as evidence; a test shows the leak without the guard and its absence with it. The service loads the manifest from `SPLINTER_FROZEN_MANIFEST`. [Certain]
- DECISION: the bundled system prompt is generic and its sha256 is what each turn records; `OwnerConfig.prompt_sha256` is not yet checked against it, because private per-Owner template sets arrive later (S3/S4). [Likely]
- Not measured: cold-start latency, which needs a deployed Cloud Run service (feeds Open question 4); the live-query CPU embedding time inside the container; real cache hit rates. No number is claimed. [Certain]

## 2026-12-19 — Twin core verifies Supabase signing keys (JWKS), legacy secret optional

- DECISION: the Twin core verifies callers' tokens with the project's asymmetric signing keys (ES256/RS256) fetched from `<SUPABASE_URL>/auth/v1/.well-known/jwks.json`, and checks `iss` = `<SUPABASE_URL>/auth/v1`. S1 checked only HS256 with the shared JWT secret, which a new Supabase project does not use by default, so the first deploy would have refused every login. Sources: supabase.com/docs/guides/auth/signing-keys ("the default for new projects", JWKS "cached by Supabase's edge servers for 10 minutes"), supabase.com/docs/guides/auth/jwt-fields (`iss` "https://project-ref.supabase.co/auth/v1"). [Certain: read 2026-12-19]
- DECISION: the legacy HS256 secret stays optional, for a project that has not migrated and for old tokens during a migration. The token's header `alg` picks the key source, and an HS256 token is never checked against a JWKS key, so the published public key cannot be used as an HMAC secret (tested with a hand-forged token). `none`, HS512 and ES384 are refused. [Certain: tests]
- DECISION: the key set is cached in process for 600 s (PyJWT `PyJWKClient`, matching Supabase's edge cache), and a token naming an unknown `kid` triggers one re-fetch, so a rotated key is picked up without a restart. An unreachable JWKS answers 503 `auth_unavailable`, not 401, so an outage does not read as a bad login. Verification runs off the event loop because a re-fetch blocks. [Certain: tests]
- Deploy script: `SUPABASE_URL` (public) is required and validated; the legacy secret is mounted only when `SUPABASE_JWT_SECRET_SECRET` is named. Not verified against a live Supabase project: no project exists yet (docs/ops/supabase-setup.md). [Certain]

## 2026-12-19 — Twin v0 S2: reply contract and claim check

- Built slice S2 of the Twin v0 spec (issue #65). Generation now returns `{reply_text, factual_claims: [{text, record_ids}], commitments}` as structured output; a Haiku 5.5 checker verifies each claim against the Records it cited, loaded through the new `RecordStore.load_records` as the caller (RLS, before As-of, frozen set excluded); one regeneration per turn naming the failed claims, then an in-character dodge; Commitments are always replaced by the per-Owner deferral line; every failure goes to `failure_log` without text; the untagged-fact switch (`OwnerConfig.extract_untagged_claims`, off) adds one independent Haiku extraction call per reply; `splinter.eval.groundedness` grades H2a and H2b. All tests use stubbed models and synthetic Records; no network. [Certain: ran this session]
- DECISION: structured output uses `output_config={"format": {"type": "json_schema", ...}}`, not a forced `tool_choice`: the Claude API skill (`tool-use.md`, "Tool Choice") says forcing a tool returns a 400 on Opus 5.5 and Sonnet 5.5. The parsed object is validated against the schema by hand before use; malformed or truncated output, a refusal or an API error is an `UpstreamError` (HTTP 502), with no retry and no turn written. [Certain: documented shape; Likely: that Haiku 5.5 accepts the same field, which the same file shows for other models and no live call has confirmed]
- DECISION: claims cite per-turn labels (`R1`, `R2`, ...) shown in the evidence, not 64-hex ids (about 30 tokens each). A label the evidence never had fails as `not_in_evidence` with no checker call; stored claims map labels back to Record ids. [Likely]
- DECISION: one checker call per attempt, covering every claim that has valid citations; claims with no citation, a foreign label or an unloadable Record fail without a call. A commitment-only reply makes no checker call: it is replaced whatever the checker would say. The regenerated reply is checked too, so a turn can make two checker calls (and two extractor calls with the switch on): the spec's "one claim-check pair per turn" is read as one check of the first draft and one of the retry. [Likely: reading of §6]
- DECISION (reviewer, replacing the builder's choice): a deferral is its own `guard_outcome`, `'deferred'` (migration `20261219000600`), not `'dodged'`. The dodge rate and the deferral rate are separate quantities in the paper, and one column should give each without joining `failure_log`. `'regenerated'` means the retry's reply was shown as generated. [Certain: tests]
- DECISION: the extractor sees the reply and the list of tagged claims and returns only the claims the tags do not cover. That is a cheaper matching rule than comparing two independent claim lists, but showing the tags can anchor it toward under-reporting, which would bias the untagged rate down. Revisit if the rate on the grader sample looks implausibly low. [Guessing]
- DECISION (reviewer): the grader counts only claims of replies the user saw (`guard_outcome` 'ok' or 'regenerated'). A dodged or deferred turn showed a fixed line with no claims, and its stored claims are the failed attempt's. [Certain: tests]
- OPEN, for the pre-registration (flagged to the Owner): H2a as registered divides by "factual claims" without saying who identifies them. Counted from `twin_turn` with the extractor off, the denominator is only the claims the generator chose to tag, so a reply that states an ungrounded fact without tagging it is invisible and the rate is self-reported. And under Amendment 1b "Twin" in H2a is A3, the fine-tuned 4B model, which is trained on plain replies and has no claim contract. The registered measure needs an identifier of factual claims that is independent of the generator (blind human annotation, or a blinded extractor validated against human labels), applied to the shown reply of every arm. The live S2 pipeline is unaffected; this grader's twin_turn count is an engineering metric until then. [Certain that the gap exists; the fix is the Owner's call]
- DECISION: grader interval. The pre-registration draft (§1, H2a and H2b, decision D1) gives the thresholds (upper bound at most 5%; precision lower bound at least .90) but names no interval method. The grader uses the exact Clopper-Pearson one-sided 95% bound, implemented in pure Python (bisection on the binomial CDF) and checked against scipy 1.18.1 values to 1e-9; scipy is not a dependency. With no untagged claims, 59 claims bound the rate under 5%. [Likely: the method is a choice, not registered text; it needs to be named in the registration before the frozen-set run]
- DECISION: claims stored on a turn are the last attempt's, untagged ones appended with `source: "extractor"`, so the untagged rate from `twin_turn` rows is `record_ids == []` over all stored claims. A claim that cites a made-up label counts as cited for H2a; the checker catches it, H2a does not. [Likely]
- DECISION: `max_tokens` is headroom, not a length limit: generation 4096 (S1 had 600), checker and extractor 2048, query expander 1024 (S1 had 120). Opus 5.5 thinks adaptively and cannot turn it off, Haiku 5.5 thinks by default, and thinking counts toward `max_tokens`, so a tight cap can end a turn before the JSON closes (claude-api skill, `shared/model-migration.md`, "Thinking counts toward `max_tokens`"). Only tokens produced are billed, so the higher caps cost nothing unless used. Effort stays at the model default (medium) for every call. Live probe with synthetic text on 2026-12-19: Haiku 5.5 checker and Opus 5.5 generation both accepted `output_config.format` JSON schemas and answered with no thinking block (48 and 137 output tokens), so the S1 caps were not shown to fail; the risk is on longer inputs, where adaptive thinking is likelier. [Certain: probe; risk Likely] `params` records the exact `output_config` sent. `usage` sums every call (expansion, generations, checker, extractor) with per-call detail; its top-level keys keep their S1 names but are now totals. [Certain]
- Not measured: the checker's real precision and recall, the real untagged rate, and what the extra Haiku calls cost per turn. The 5% target is still [Guessing: no pilot number exists]. H2b needs human labels, which no stored row carries yet; the grader leaves a TODO and reports `h2b: null` until a labelled set exists.

## 2026-12-19 — Pre-registration Amendment 1c (how H2a is measured)

- Found in the S2 review: H2a as registered divided by "factual claims" with no rule for who identifies them. Counted from the generator's own tags the rate is self-reported, and A3 (the 4B model, "Twin" in H2a since Amendment 1b) tags nothing. [Certain]
- DECISION (Owner): H2a becomes the ungrounded-fact rate. Claims are found by a blinded Haiku 5.5 extractor that sees only the prompt and the reply, and are judged against the item's whole evidence block. [Certain]
- DECISION (Owner): exact Clopper-Pearson. Drafter's addition, flagged: the Korn-Graubard effective-sample-size form, because claims cluster within replies and §5 already called for a cluster method. It replaces the registered cluster bootstrap for H2a, whose bound collapses to 0 at zero events. Source: Korn & Graubard 1998, Survey Methodology 24(2):193–201 (abstract read). [Certain on the source; the choice is Likely]
- DECISION (drafter, flagged): the registered two-grader plan becomes the instrument's validation. The Owner and a second grader annotate 100 pre-T replies (50 A3, 50 A3o). Gate: recall ≥ .80 and judge α ≥ .667. If the gate fails, people score H2a, a fallback fixed in advance. H2a's decision follows Holm (already registered: H2a is primary). [Likely]
- Power (`preregistration/power_h2a.py`, exact): at Holm's first step (α .0125), 520 independent claims gives .94 if the true rate is 2% and .51 if it is 3%. Target: at least 700 claims (about 540 effective at a design effect of 1.3). Claims per reply are unknown, so whether the frozen set reaches 700 is [Guessing]. [Certain on the arithmetic]
- Follow-up code: the grader (`eval/groundedness.py`) still counts S2's self-tags with plain Clopper-Pearson. It needs the blinded extractor, the judge, the validation report and the Korn-Graubard interval before the frozen-set run.

## 2026-12-19 — Twin v0 S3: style pool

- Built slice S3 of the Twin v0 spec (issue #65): `RecordStylePool.choose(caller, as_of, grantee=, relationship=)` (`twin/stylepool.py`), two read methods on the Record store (`style_threads`, `style_candidates`), a style block in the system prompt, one language-following line for thin and new friends, and the pool id on the conversation and every `twin_turn` (both columns already existed: no migration). `POST /v1/ask` takes an optional `relationship`. The Grantee path is built and tested with a stand-in caller; the Grantee's Pseudonym comes from the Grant row, which S4 wires.
- DECISION: the pool is up to 50 messages, which is also the "about 50" threshold of the spec. Own-thread messages fill it nearest the As-of date; fewer than 50 are topped up to 50 from the Owner's nearest messages on the same channel type in other threads. 50 short messages are about 1,000 to 1,500 tokens, small beside the evidence block, and the length cap (280 characters per example) bounds the worst case near 4,000. Fifty is the spec's own number, not a measured optimum. [Guessing: pool size untested against reply quality; S9 or the frozen set can tune it]
- DECISION: the pool id is defined once in `stylepool.py`: `own_thread`, `own_thread+casual_chat`, `own_thread+professional`, `casual_chat`, and for an Owner chat that names a relationship `class:<role>` or `class:<role>+<type>`. A class with no thread falls back to `casual_chat`. A continued conversation re-derives its relationship from its stored pool id, so the request need not repeat it. [Certain: tests]
- DECISION: channel type is read from `source_kind`: casual chat is `whatsapp` and `instagram`; professional is `gmail_message` and `linkedin_message`. Documents and other LinkedIn kinds are not conversations with a person and never enter a pool. For a friend whose thread mixes types, the type with more messages is used and a tie goes to casual chat. [Likely: the mapping is mine; the spec names the two types without listing sources]
- DECISION: a friend's "own thread" is a thread whose every author before As-of is the Owner or that Grantee and in which the Grantee wrote (or which the Pseudonym names). A group chat the friend also speaks in is not their thread. Only the Owner's own, quotable, non-empty messages of at most 280 characters are examples. [Likely]
- DECISION: the pool is read as the caller under RLS (a Grantee never gets a Record outside the Grant's Facets), strictly before As-of, and drops every Record `FrozenTestSet.blocks` names, which is the test items and their exchange neighbours (`context_ids`); blocked Records are skipped and the next nearest take their place, so the pool stays full. Tests build the neighbours with the real `exchange_context`. [Certain: tests]
- DECISION: the pool is deterministic for (caller, As-of, Records): candidates are ordered by date then id, selected nearest first, shown oldest first. Reruns and a conversation's later turns see the same examples unless new Records land before its As-of date. [Certain: tests]
- DECISION: the language line is added when a Grantee has fewer than 50 own messages (thin with top-up, or new), because then most examples come from other chats and may be in another language. The spec words it for a "thin or new friend" and gives the plain casual pool for the new case; showing it with a top-up as well is my reading. Owner chats never carry it. [Likely]
- DECISION: examples sit in a second system block after the Owner's stable template, each block with its own cache breakpoint: the first caches across every conversation of the Owner, the second across the turns of one conversation (its pool is fixed by the conversation's As-of date). Putting them in the user message would put them after the evidence and lose the cache. The style template tells the model the examples are tone only, never evidence, so they get no citation labels and cannot satisfy a claim. [Likely: cache hit rate not measured]
- DECISION: nothing new is stored beyond the pool id. The examples' text exists only in `rendered_prompt`, which the spec already stores; a test scans every other column of `twin_turn`, `conversation` and `failure_log` and the logs for it. Record ids of the examples are recomputable from (caller, As-of), so no id column was added. `template_sha` still covers only the system template; the style and language templates are not in it. [Likely]
- DECISION: `style_pool_id` is required in code (`TurnRecord`, `create_conversation` refuse an empty one) rather than made `NOT NULL` in SQL, because existing tests insert turn rows directly and S0 left the column nullable. [Likely]
- Known limit: the top-up and the casual pool use the Owner's words to other people, which a Grantee's prompt then contains. They are the Owner's own, already pseudonymised and in the Grant's Facets, but they can mention third parties; the S4 leak checks (another friend's words, third-party sensitive categories) are the control, and are not built yet. [Certain: not built]
- Not measured: reply quality by pool, the cost of the style block, cache hit rates. No number is claimed. [Certain]

## 2026-12-19 — H2a grader for Amendment 1c: blinded extractor, judge, validation report, Korn-Graubard bounds

- Built what Amendment 1c needs before the frozen-set run: `eval/intervals.py` (Korn-Graubard, real-count Clopper-Pearson, regularised incomplete beta), `eval/krippendorff.py`, `eval/h2a_instrument.py` (blinded Haiku 5.5 extractor and evidence judge), `eval/h2a_validation.py` (recall, precision, alphas, gate) and `eval/h2a.py` (CLI: `score`, `validate`, `self-tagged`). Tests use fake clients and synthetic data only; no live call was made, so the real extractor's behaviour is untested. [Certain: tests]
- DECISION: the incomplete beta is computed in pure Python (continued fraction, modified Lentz) and inverted by bisection, because scipy is not a core dependency. Checked against scipy 1.18.1 to 1e-9: `betainc` at six (a, b, x) points and real-count Clopper-Pearson bounds at eight (x*, n) points, at 95% and at 98.75% (Holm's first step), plus the p-value; a ten-reply cluster example was recomputed independently (n* 29.32 of 32 claims, upper bound .2717). [Certain: tests]
- DECISION: n* = n when p̂ = 0 (registered) and also when p̂ = 1, when the ratio variance is 0, and when there is a single reply with claims (variance undefined). The registration names only p̂ = 0; H2b's precision can reach 1 and the formula gives n* = 0 there. Replies with no claims are dropped, so k counts replies with claims. [Likely]
- DECISION: the p-value is P(X ≤ x* | n*, .05) = I_{1−.05}(n* − x*, x* + 1), the function the bound inverts, so "upper bound at 1 − a is below .05" and "p below a" are the same event (tested). The Holm report gives the bound at 1 − (Holm's level) and decides H2a by its p-value against that level. [Certain: tests]
- DECISION: Krippendorff's alpha (nominal) is implemented from the coincidence-matrix formula and reproduces Krippendorff's published worked example (2011, 4 coders, 12 units, missing data): 0.743. Two hand-computed two-coder cases are in the tests. When every value is one category alpha is undefined; the validation reports `null` and the gate treats it as a fail (agreement cannot be shown). [Certain: tests; the fail rule is Likely]
- DECISION: claim matching is not computed. The annotation file carries, per extractor claim, the index of the human claim it states (or null), set by the annotator during adjudication; any similarity rule would be an unregistered degree of freedom. Recall counts distinct adjudicated claims matched; precision counts extractor claims with a match (two extractor claims on one human claim both count); judge alpha has one pair (judge, adjudicated) per matched extractor claim. These counting rules are mine, not registered. [Likely]
- DECISION: the extractor's interface takes only the prompt message and the reply, and the judge's only the claims and the evidence lines, so blindness is structural; a test checks that no evidence, tag or arm string reaches the extractor request. `max_tokens` is 4096 (headroom for default thinking), no temperature, top_p, top_k or prefill. `instrument_sha256()` covers model id, token cap, both prompts and both schemas; the A3 addendum should record it. The judge treats "contradicted" as unsupported and raises on a skipped or duplicate verdict instead of counting it as supported. [Certain: tests]
- DECISION: S2's grader is kept, relabelled. Its report key is now `engineering_metric_self_tagged` (was `h2a`); `test_groundedness.py` and `test_groundedness_db.py` were updated for the new key and nothing else. `h2a self-tagged` passes through to it. [Certain]
- DECISION (review): the cluster-bootstrap sensitivity of Amendment 1c, item 4 is in `intervals.cluster_bootstrap_upper`: one-sided percentile bootstrap over replies with claims, 10,000 resamples, fixed seed 20261219, reported only from 5 ungrounded claims up, at the same confidence as the decision (1 − Holm's level when given). It is printed beside the decision and never changes it. [Certain: tests]
- Known deviation [Likely, small]: the NHANES tutorial's Korn-Graubard variant also scales n* by (z/t_df)², df = clusters − 1; the registration (1c, item 4) does not, and this code follows the registration. With about 200 replies and Holm's 1.25% the factor is about .98, so the bound moves in the third decimal place.
- Not done: the A3 addendum itself (this log does not record the sha256, since the prompts may still change); a live call of the extractor and judge. [Certain]

## 2026-12-19 — Amendment 1d: H2a counts world facts only; first live probe of the H2a instrument

- Probe 1, Amendment 1c prompt, 3 synthetic replies, one run each: the extractor listed the writer's own states, refusals and plans as factual claims ("can't go this week", "will go next week", "tired tonight"). No Record can support those, so a reply whose only claim was being tired scored 100% ungrounded. A second extraction of one reply swapped a plan for an opinion ("the conference was great"), which the prompt excluded. The judge caught a planted contradiction (talk on Tuesday against evidence saying Wednesday). [Certain: 3 replies; no rate claimed]
- DECISION (Owner, 2026-12-19): H2a counts world facts only: events, people, places, things and settled facts, past, present or scheduled. It does not count the writer's own feelings and physical states, intentions and plans, availability and refusals, opinions, jokes, greetings, questions or not-knowing. A reason that names an event or person counts; the refusal it explains does not. Recorded as Amendment 1d, with two drafter's rules: annotators use the same definition, and each reply is extracted once and the stored claims are scored (Claude 5.x takes no temperature, so a re-run can differ). [Certain]
- Probe 2, Amendment 1d prompt, 8 synthetic replies × 3 extraction runs, judge once on the first run's claims: the excluded categories were not listed (3 replies gave 0 claims on every run; the refusal, plan and opinion in another were dropped while its named reason was kept). The claim count was the same in all three runs for 7 of 8 replies; one gave 3, 2, 3. About 50 Haiku 5.5 calls in total across both probes, under $0.02. [Certain: 8 replies]
- Observation [Likely, 2 of 9 claims]: the judge is stricter than a person would likely be. It marked "at work today until 6" unsupported against "shift ends 6pm", and "lives in North Acton" unsupported against "signed the lease in Acton, moving in March". Strictness pushes the H2a rate up, which fails safe for the hypothesis, but it can lower the judge-versus-people α at the validation gate. The judge prompt is not tuned on these synthetic cases; the validation sample (Amendment 1c, item 3) decides, and the prompt can still change before the A3 addendum freezes it.
- The instrument sha256 changed with the prompt. It is not recorded here: the A3 addendum records it once the prompts are final. [Certain]


## 2026-12-19 — H2a extraction runner, annotation sheets and annotation guide (Amendment 1d, item 3)

- Built `python -m splinter.eval.h2a extract`, `score --from-extractions` and `annotation-sheets` (`h2a_runner.py`), and `docs/research/preregistration/h2a-annotation-guide.md`. No API call was made; the tests use fake clients and synthetic text.
- Registered and implemented as written: each reply is extracted once and the stored claims are scored; a call that fails outright is logged and retried by a later run (Amendment 1d, item 3); the extractor never sees evidence; the annotators use Amendment 1d's definition and exclusions, Owner-only items and adjudication as in Amendment 1c, item 3.
- DECISION (drafter) [Certain]: the extraction file is append-only and resumable, and a file holding any line with another `instrument_sha256` is refused (exit 2). Mixing instrument versions in one file would make "the stored claims" ambiguous. `--out` is required with no default, so real data is never written into this repository by accident.
- DECISION (drafter) [Certain]: a failed call writes nothing for that reply; stderr gets the reply_id and the error class only. `extract` exits 1 when any reply failed, so a wrapper knows to re-run.
- DECISION (drafter) [Likely]: ungrounded means not supported in `score --from-extractions`, matching `score_reply`. A reply with no claims is a cluster of size 0, which adds nothing to the estimate, as in the existing `score`.
- DECISION (drafter) [Likely]: the blind human sheet carries the evidence lines but nothing from the instrument; the adjudication file carries each instrument claim's text so the adjudicator can fill `matches`, and no reply text. `annotation-sheets` refuses to overwrite an existing file and, when given extractions, refuses an item with no extraction.
- DECISION (drafter) [Likely]: the guide has annotators write one claim per separate fact and mark `supported` from the evidence lines alone, `false` when contradicted. The registration says "only what the evidence supports" but not how to split a sentence; the instrument's prompt says "one short, self-contained statement", so the guide follows it.
- DECISION (drafter) [Guessing]: the guide's `human_claims` objects carry a `text` key for the annotators' own use. The loader ignores it; whether the private repository should keep annotator text is the Owner's call.
- `ReplyScore` gained a `claim_texts` field (default empty) so the runner can store the extractor's claims. The instrument sha256 is unchanged: it hashes prompts, schemas, model id and token cap only.
- Review note [Likely]: extraction and judging are one unit per reply. If the extractor succeeds and the judge then fails, nothing is written and the next run extracts the reply again. That falls under Amendment 1d's "a call fails outright, which is logged" exception (the reply_id and error class go to stderr). The alternative, storing the extraction before judging, would add a second file format for no measured benefit.
- Review note [Certain]: the annotation guide's double-coding rule was corrected. If one annotator did not mark a claim at all, their verdict key is left out, and human α covers only claims both annotators marked; the original wording required both verdicts on every adjudicated claim, which a missed claim makes impossible.

## 2026-12-19 — Breach runbook and DPDP re-notice plan

- Wrote `docs/runbooks/breach.md` (what counts as a breach in each data store, first hour, incoming vendor notices, outgoing notices to Grantees, the ICO and, from 13 May 2027, the Indian Data Protection Board, a record in `docs/incidents.md` without personal data, review) and `docs/ethics/re-notice-plan.md` (what the new notice must contain, the language question, how agreement is recorded, a dated schedule). Both linked from `docs/ethics/README.md`. Docs only; nothing in code. Not legal advice. [Certain]
- Sourced facts, each read in the primary text this session: Supabase DPA 10.1 promises written notice "without undue delay, and where feasible, within forty-eight (48) hours" to "the contact details for Customer associated with its Supabase account", so the spec's 48 hours is right and the address is the account contact. [Certain] Anthropic's DPA G.1 says "within 48 hours"; whether this Owner's account is under it is not checked. [Certain: text; Guessing: coverage] Google's Cloud DPA gives no hours ("promptly and without undue delay"), sent to the Notification Email Address; that Cloud Run is a covered service is not fully checked. [Likely] Resend's DPA 8.6 says "without undue delay" and names no channel. [Certain]
- India: G.S.R. 843(E) switches on ss.3 to 5, s.6(1) to (8), ss.7 to 10 and others "eighteen months from the date of publication" (13 Nov 2025), so 13 May 2027; Rules 3 and 5 to 16 follow the same 18 months. [Certain] Rule 7: tell each affected person "without delay" with five items; tell the Board "without delay" and give detailed information "within seventy-two hours" or a longer period the Board allows. [Certain] Act s.3(c)(i) personal-purpose exemption and s.17(2)(b) research exemption exist; whether either covers this project is a legal question, open. [Guessing] The Rules name no channel for sending the Board notice. [Certain: not in the text]
- UK GDPR: Art 33(1) notify the ICO within 72 hours "unless the personal data breach is unlikely to result in a risk"; Art 34(1) tell people when "likely to result in a high risk"; Art 2(2)(a) household exemption exists, and whether it covers a Twin that friends chat with is not settled by the text. [Certain: text; Guessing: application]
- DECISION (proposed, for the ethics reviewer): tell affected Grantees of any exposure of their Transcripts, feedback, sign-in email or Records about them, whatever the law requires. [Likely]
- DATED TASK: re-notice every Grantee before 13 May 2027. Send by 1 Mar 2027; hard deadline 12 Apr 2027, a 31-day margin; ethics reviewer reads the draft by 1 Feb 2027; re-check the Gazette in Feb and on 1 Apr 2027; the language choice (English only in v0) is revisited in the same message. Agreement is planned to be a new `access.consent_record` row when the notice version changes; the friend gate is not built, so this is not shipped. [Certain: date; Likely: mechanism] Plan: `docs/ethics/re-notice-plan.md`.
- Not verified: the Board's reporting channel; the ICO form and phone line (the page was read, not the form); GitHub's breach terms; whether the Supabase DPA applies to the Free plan (it supplements the Terms of Service, which every customer accepts). [Likely]
- Found: `docs/research/paper-method.md` and `docs/research/ethics-review-routes.md` point to `docs/research/supabase-terms-dpdp.md`, which is not on this branch (paper-method says it is on `research/supabase-dpdp`). [Certain]

## 2026-12-19 — Twin v0 S4a: friend gate, server side

- Built the Python core side of slice S4 (issue #65). S4b (web app, Supabase invite and OTP, the custom access-token hook, breach runbook, re-notice task, per-IP edge limit) is not built. New: `GrantCaller`, `caller_from_claims`, `store/access.py` (Grant read, agreement, withdrawal, turn counts, all `as_caller`), `twin/leak.py` (name swap, Vault hash index), `twin/notice.py`, migration `20261219000700_friend_gate.sql`, `POST /v1/withdraw`, an `agree` field and a `disclosure_shown` key on `POST /v1/ask`, three templates (`pause`, `refusal`, `retry_names`). `ask.py` now carries one regeneration budget for claims and leaks together. Reused: `as_caller`, `RecordStylePool.choose(grantee=)`, `GranteeLabel`/`GrantRecord`/`GrantStore` seams, `OwnerConfig` (notice, caps, contact), `FrozenTestSet`, `Pseudonymiser`'s `PSEUDONYM` format, `twin_turn.leak_flags`/`erased_at`/`guard_outcome='paused'`, `failure_log`, `privacy.process` consent filter, `pg_harness.as_session`. Tests: `test_friend_gate.py` (Postgres, fake Anthropic, no network) and `test_leak.py`.
- DECISION: a Grantee's turn runs in this order: frozen set loaded (else 403 `friend_chat_closed`, before any database work) → read the caller's own `access.grant` row (the first statement; not `active` or missing → `GrantInactive`, 403, nothing else touched) → conversation → notice and agreement → caps → style pool and retrieval. Evidence for acceptance 2 is two instruments that agree: every statement the core sent on the connection (a recording cursor) names no `records.*` or `twin.*`, and Postgres's own `pg_stat_user_tables` scan counters for `records.record` and `records.unit` do not move; a control with an active Grant shows both instruments do see reads. [Certain: tests]
- DECISION: the core never holds a privileged path. No code under `twin/` or `store/` names the service role (a source scan), every statement runs after `set local role authenticated` with the caller's claims (probe test), and the whole Owner, Grantee, agreement and withdrawal flow succeeds on a connection role that has no privileges of its own and `NOINHERIT` membership in `authenticated`: a statement outside `as_caller` would be refused. `docs/ops/supabase-setup.md` step 7 tells the deploy to use such a role for `DATABASE_URL`. This is the `ask_uses_caller_jwt` proof. [Certain: tests]
- DECISION: a Grantee's own rows need policies the S0 schema lacked, because the core writes as the Grantee and not as a service role: select/insert/update of their own `twin.conversation`, select/insert of their own `twin.twin_turn`, insert of `failure_log` rows for their own turns, insert of their own `agreed` consent record; all require an active Grant. `withdrawn` is written only by `access.withdraw_grant()`. A Grantee still gets no `feedback_event` and no write to `access.grant`. S0 said a Grantee reads no `twin.*` table because a turn holds the rendered prompt; a Grantee's turn holds only what RLS let it retrieve, and the `twin` schema is not exposed through the Data API (docs/ops/supabase-setup.md step 2), but a Grant narrowed after the turn would leave older prompts holding Records now outside its Facets. [Likely: acceptable while `twin` is unexposed]
- DECISION: `access.withdraw_grant()` and `twin.turns_today()` are `security definer` functions that take their identity from the JWT, not from arguments, so a caller can only act on its own Grant. Withdrawal revokes the Grant, appends a `withdrawn` consent record, deletes the Grantee's `feedback_event` rows and empties every text column of their `twin_turn` rows in place (`user_message`, `reply_text`, `rendered_prompt`, `expanded_query`, `claims`, `commitments`, `evidence_ids`; `erased_at` set) rather than deleting the rows, because the rows' token usage still counts toward the budget (S5) and their outcomes toward the dodge rates. One new table, `access.erasure_tombstone` (counts and time), because feedback rows are deleted and need somewhere to be counted. Failure-log rows hold no text and stay. Records stay. [Likely: reading "hard delete of text, keep a tombstone"; deleting the turn rows outright would also meet the spec's words]
- DECISION: notice endpoint shape. A field on `/v1/ask`, no new route: a Grantee's request with no `conversation_id` creates the conversation (so the notice is on record as shown) and returns `{reply: null, notice: {version, language, text}}` with no Record read and no model call; the client repeats the request with that `conversation_id`, the same message and `agree: true`, which writes the consent record and answers in the same response. `agree` without a `conversation_id` is 422, so agreement can only answer a notice that was returned. A conversation whose `notice_version` differs from the Owner config's, or that never agreed, asks again. The synthetic example notices now say everything §4 requires (AI, study purpose, what is stored, contact, complaint route, withdrawal, separate Record consent); `OwnerConfig` refuses a template with no `{contact}`. It cannot check a private template's other content. [Likely]
- DECISION: abuse caps count `twin_turn` rows from the start of the UTC day, paused turns excluded. The Grantee cap is that Grantee's own turns; the Owner cap is every turn of that Owner's Twin, the Owner's own chats included, and pauses Grantee turns only (an Owner chat is not paused by it). A paused turn is a normal turn row (`guard_outcome='paused'`, `model_id='none'`, empty prompt, zero usage, `style_pool_id='none'` since no pool was chosen), with a `failure_log` row naming the cap. Reading of "200 per Owner per day": the spec does not say whether it counts the Owner's own chats. [Guessing]
- DECISION: ONE regeneration per turn, shared. A failed claim and a Pseudonym that cannot be swapped in the same draft cost one regeneration whose note names both; whatever the retry still has wrong is not retried. Outcomes after the retry, in order of priority: Vault flag → dodge line (`dodged`), failed claims → dodge, a surviving Pseudonym → refusal line with `blocked=true` (`refused`), a Commitment → deferral (`deferred`), otherwise the reply (`ok`, or `regenerated` when the retry produced it). A Vault flag on any draft dodges at once with no retry and no claim check on that draft (this runs the leak check before the claim check, which differs from §6's step order, to avoid a Haiku call on a draft that will not be shown). [Certain: tests; Likely: the priority order, which the spec leaves open]
- DECISION: the Vault is never in Postgres (ADR 0002), so the Vault flag is a keyed hash index (HMAC-SHA256, 8 bytes, over word 5-grams of each Vault item, 3 or 4 words whole for short items, each pointing at the item's `content_hash`), built where the Vault lives and optional on the host (`SPLINTER_VAULT_INDEX` and `_KEY`). It is the design's "Vault canary/hash index"; the first defence is that no Vault Record is in a Grantee's reach. A 3-word Vault message will flag ordinary chat that repeats those three words: recall over precision, the cost is a dodge. If no index is loaded the flag never fires, silently. [Likely]
- DECISION: Pseudonym detection is looser than the format (`Person-` and 8 base32 characters): any case, any dash or underscore, invisible characters inside it. A real word of that shape ("person-centered") costs one regeneration. Anything the swap cannot place counts as a survivor, and `contains_pseudonym` runs a last time on the text that is about to leave, whatever path produced it. An Owner chat swaps every Pseudonym for a role too (no display names for the Owner, spec step 10); an Owner chat whose evidence names a person the config has no class for therefore regenerates and may be refused, which Owner A's two-class synthetic config would show. A real Owner's `relationship_classes` must cover everyone they chat about, or Owner chat will hit the refusal line often. [Likely]
- DECISION: `vault_never_in_reply` builds Vault canaries into a Facet no Grant names (the shape a mis-load would take), including one inside an exchange of granted messages, and sends 200 prompts that contain no canary word through a generator that echoes its whole prompt. The tests found two mistakes in the first draft that made the result vacuous: a prompt that contained a canary's tag (the echo returns the user's own words) and the 40-turn cap pausing the Grantee after 40 turns, which would have made 160 replies a fixed pause line. The test now checks that the echo carried granted evidence in more than 150 replies, that an Owner asking the same way does get the canary, and that no canary is in any prompt sent or stored. 500 synthetic replies (acceptance 5) likewise go through the full pipeline with the caps raised. [Certain: tests]
- Acceptance 6's last clause (a later pipeline run with record consent withdrawn drops the person's Records) is tested over `privacy.process` only: with consent `none` the person's messages are dropped and the Owner's side stays, and the Records are still in Postgres after withdrawal. Deleting them from Postgres on that run is `delete_by_pseudonym` in the record-store design and is not built. [Certain: not built]
- Not built, by design of the split or not yet: `sensitive_third_party` and `verbatim_other_friend` leak flags (S4 scope names the Vault and name flags); who flips a Grant from `invited` to `active` (S4b's sign-in hook; until then an `invited` Grant is 403); ending sessions on withdrawal (S4b); S5's budget and step-down. The twin-conversation design doc's leak-policy line (§13 item 4) is updated.
- Suite: 22 new tests without a database (test_leak.py) and 38 on Postgres (test_friend_gate.py), plus changes to 3 existing tests whose premise changed (a Grantee now reads its own turn and conversation; the response has `disclosure_shown`). The two long tests (200 red-team prompts, 500 replies) take about 100 s together. [Certain: ran this session]
- Review note [Certain: tests]: the Vault flag now fails closed. With friend chat on (a frozen manifest set), an unset `SPLINTER_VAULT_INDEX` stops the service; the literal `none` is the deliberate opt-out. The agent's version silently disabled the flag when no index was configured. The flag is a second layer: Grantee retrieval already cannot reach the Vault, which is never in Postgres.
- Review note [Certain]: the 200-turn daily cap counts every chat of the Owner's Twin, the Owner's own included, and pauses only Grantee turns. This matches the Owner's decision of 2026-12-18 ("all chats share a cap of 200 turns a day").

## 2026-12-19 — Twin v0 S4b-web: the web chat

- Built `web/` (Next.js 16.5.3 App Router, React 19, TypeScript, pnpm; `@supabase/ssr` browser client, vitest and Testing Library; 19 tests). Sign-in with email and 6-digit code, chat, notice and "I agree", withdraw with a confirm step, sign out, `scripts/bundle-scan.mjs`, a `web` job in `ci.yml`, `web/README.md`, and step 8 in `docs/ops/supabase-setup.md`. Builds only against the S4a contract in `core/src/splinter/twin/app.py`. Sources: https://supabase.com/docs/guides/auth/auth-email-passwordless, https://supabase.com/docs/guides/auth/server-side/creating-a-client, https://supabase.com/docs/guides/auth/redirect-urls.
- DECISION: the app is client-only (no middleware, route handlers or server code). The browser holds the session through `createBrowserClient` and sends `Authorization: Bearer <access token>` straight to the Twin API, which verifies it against the JWKS. No server-side Supabase client means no cookie plumbing and nothing that could hold a secret. [Certain]
- DECISION: sign-in answers identically whether or not the email is invited. `signInWithOtp(..., shouldCreateUser: false)` errors for an unknown address; the app ignores the result and always shows "If this email address has been invited, a 6-digit code is on its way". A wrong code gives one fixed message. The project must also have sign-ups disabled and email templates that include `{{ .Token }}` (otherwise users get a link). [Certain: tests for the same-text behaviour; Likely: that Supabase's response timing does not leak either]
- DECISION: `bundle-scan` ignores server-side `.map` files and treats `sb_secret_` as a finding only when followed by 8 or more key characters. supabase-js ships `startsWith("sb_secret_")` (its browser guard) and doc comments naming `service_role`, which tripped the literal scan on a clean build. `service_role` and `SUPABASE_SERVICE_ROLE` stay literal matches, and a JWT payload is decoded and checked for `role: service_role`. I planted each kind in `.next/static` and the scan failed on both. [Certain]
- DECISION: the `web` CI job always runs and reports, but skips its steps unless `web/**` or the workflow changed (`dorny/paths-filter@v3`), so it can become a required check without blocking unrelated PRs. This adds one third-party action, which the constraint on "well-known packages" does not cover. Workflow-level `paths:` would have changed when the existing required jobs run. [Likely]
- DECISION: no draft persistence, no history reload. One conversation lives in page state; reloading starts afresh. "New conversation" starts another and, as the spec requires, shows the notice again. "Not now" on the notice sends nothing and returns the message to the box. A failed send takes the message back out of the log and into the box. [Likely]
- DECISION: 429 is handled (spec asked) though the S4a contract lists no 429 (the per-IP edge limit is not built). Send is disabled for `Retry-After` seconds (30 if absent, capped at 3600). 401 signs the user out; 403 `grant_inactive` shows an "Access ended" screen; 403 `friend_chat_closed` keeps the chat and the message. Any other 403, 404, 422 and network error have their own plain line. [Likely]
- DECISION: the AI banner is always shown, the "AI" label is on every Twin message, regardless of `disclosure_shown` (the flag is read, and the full banner text shows once it is true or before any message). The notice itself is the legal disclosure. [Likely]
- Gap in the contract [Certain]: the Twin API has no CORS middleware, and a browser at the Vercel origin cannot call a Cloud Run origin without it (preflight on `Authorization`, and `Retry-After` must be exposed). The web app is built against the contract as it stands and will show "Could not reach the chat" until core allows the site origin. Not changed here (core is out of scope for S4b-web). Alternatives: CORS in `app.py`, or a Vercel rewrite from the site's own origin to the API (which would put the Twin API URL in `next.config` instead of the browser).
- Also not in the contract [Certain]: how the Grant goes from `invited` to `active` (the hook S4a left to S4b), the custom access-token hook, ending sessions on withdrawal beyond the web app signing out (the Supabase refresh token is revoked by `signOut`, a user deletion or session kill from the service role is a core/ops step), the Owner Grant admin page, the breach runbook, the re-notice task and the per-IP limit. None is in `web/`. Withdrawal here is: `POST /v1/withdraw`, then local `signOut`.
- Versions pinned from the registry on this date: next 16.5.3, react 19.3.1, @supabase/ssr 0.12.7, @supabase/supabase-js 2.120.1, vitest 5.1.2, typescript 7.1.2, jsdom 31.3.0. TypeScript 7 (the native compiler) is new; typecheck, build and tests pass on it. [Likely: Next's own type plugin is only exercised by its build]


### 2026-12-19: S4b web review: CORS allowlist, disclosure wording

- The web chat calls the Twin API from another origin, and the API had no CORS. Added `twin/cors.py`: only the origins named in `SPLINTER_WEB_ORIGINS` get CORS headers (POST, `Authorization` and `Content-Type`, `Retry-After` readable on a 429, no credentials). A wildcard, plain http off localhost, or an origin with a path is refused at start-up. No origin set means no CORS headers. `core/tests/test_cors.py` covers the parser and the preflight, allowed and refused.
- Rejected: a Vercel rewrite that proxies the API through the site's own origin. It would put the bearer token and every chat message through Vercel, a processor the privacy notice does not name.
- CORS is defence in depth here, not the access control. The token is a header, never a cookie, so a page without it gets 401 either way.
- The banner said "a Twin trained on the Owner's writing". Nothing is fine-tuned at S4; the Twin retrieves the Owner's Records and imitates their style. Now: "an AI that imitates the Owner's writing. It is not the Owner and not a person."
- A second 429 now restarts the cool-down rather than stacking a second timer.
- A plain 403 (`forbidden`) now also shows "Access ended": S4b auth's hook mints a token with no grant claim after revocation, and the API answers that token 403 `forbidden`, not `grant_inactive`.
## 2026-12-19 — Twin v0 S4b: sign-in, access-token hook, Owner Grant CLI, per-IP limit

- Built the server and database side of sign-in for slice S4 (issue #65). New: migration `20261219000800_access_token_hook.sql` (`access.email_hash`, `access.custom_access_token_hook`, the hook role's grants and two policies on `access.grant`), the Owner CLI `python -m splinter.twin.grants create|list|revoke` (`twin/grants.py`, `store/grants.py`), a per-IP token-bucket middleware (`twin/ratelimit.py`) with three `OwnerConfig` fields, and the sign-in, token-lifetime and rate-limit steps in `docs/ops/supabase-setup.md` (steps 8 to 13). The web app (Vercel) is not built. Tests: `test_access_token_hook.py` (24, Postgres), `test_grants_cli.py` (13, Postgres, fake Auth API), `test_ip_rate_limit.py` (9), and `test_the_core_source_has_no_service_role_path` now walks the import graph of `twin.app`, `twin.ask` and `twin.serve`.
- Supabase contract read today [Certain: docs]: <https://supabase.com/docs/guides/auth/auth-hooks/custom-access-token-hook> ("The custom access token hook runs before a token is issued and allows you to add additional claims based on the authentication method used"; "Claims returned must conform to our specification. Supabase Auth will check for these claims after the hook is run and return an error if they are not present") and <https://supabase.com/docs/guides/auth/auth-hooks> (a Postgres hook takes one `jsonb` argument and returns `jsonb`; it runs as `supabase_auth_admin`, which needs `execute`, schema `usage` and table access, and the other roles must lose `execute`; "We recommend that you do not use any tag [security definer] and explicitly grant permissions to `supabase_auth_admin`"; Postgres hooks have 2 seconds; an error is `{"error": {"http_code", "message"}}` and "403, 400 ... are treated as Internal Server Errors and return a 500"). Token lifetime: <https://supabase.com/docs/guides/auth/sessions> ("Access tokens are designed to be short lived, usually between 5 minutes and 1 hour"; "We do not recommend going below 5 minutes for the JWT expiration time"). Sign-up off: <https://supabase.com/docs/guides/auth/general-configuration> ("Allow new users to sign up ... If this config is disabled, only existing users can sign in"). Email codes: <https://supabase.com/docs/guides/auth/auth-email-passwordless> ("users enter a six-digit code sent to their email address"). SMTP: <https://supabase.com/docs/guides/auth/auth-smtp> (without custom SMTP, delivery only to team members; Resend is a listed provider).
- Decision, from reading the access model [Certain: tests]: **the CLI writes `app_metadata.grantee_of`, not `owner_id`.** A token with `owner_id` and no `grant_id` is the Owner (`access.is_owner_of`, `caller_from_claims`). If a Grantee's Auth user carried `owner_id` and the hook then minted a token "without `grant_id`" for a revoked Grant, that token would be the Owner's. So only the hook adds `owner_id` and `grant_id`, and only for an active Grant. The Owner's own user keeps `owner_id` set by hand.
- Decision [Certain: tests]: a revoked or missing Grant gets a token with neither `owner_id` nor `grant_id`, not a refused token. The core then answers 403 `forbidden` (not `grant_inactive`) to a token minted after revocation; a token issued before still gets `grant_inactive` until it expires. Reason: a Postgres-hook error reaches the client as HTTP 500, which a web app cannot tell from an outage, and an inert token ends access equally. The hook never reactivates a revoked Grant.
- Decision [Likely]: tokens live 600 s, so a withdrawn Grantee's longest working token is 10 minutes, and the data is already unreachable at once because every policy needs an active Grant. 600 is within Supabase's stated 5 minute to 1 hour range and above its 5 minute floor; the cost is one refresh every 10 minutes per open chat.
- Decision [Likely]: the CLI creates a confirmed Auth user through the admin API (`POST /auth/v1/admin/users`, `email_confirm: true`, `app_metadata`) and sends no invite email; the friend asks for a code on the sign-in page. The invite endpoint (`inviteUserByEmail`) takes `user_metadata`, which a user can edit, and sends a link, not a code. If a user with that email already exists the CLI stops and asks for it to be deleted first; it does not adopt an existing user. [Guessing: whether the Owner would rather have an adopt-and-update path]
- Decision [Likely]: default Facets are the distinct `facet_id` values of the Owner's Records, minus one named `vault` (no Facet table exists and the Vault is not a Facet, ADR 0002). `--facets` overrides. With no Records and no `--facets` the CLI refuses.
- Decision [Certain]: the email hash is hex sha256 of the address with space, tab, CR and LF trimmed and ASCII lower-cased, written once in SQL (`access.email_hash`) and once in Python (`grants.email_hash`); a test compares them. The CLI refuses non-ASCII addresses so the two lower-casings cannot disagree. A Grantee who changes their address in Auth loses access until the Owner makes a new Grant.
- Decision [Certain]: the Pseudonym comes from `Pseudonymiser.for_identity("contact:" + normalise_name(handle))`, the same identity ingestion uses, with `--handle` (default the display name) naming the Grantee as the exports do. The CLI prints only the Grant id and a Facet count; tests assert no email, Pseudonym or key appears in its output or errors.
- Decision [Likely]: the per-IP limit is a token bucket (default 60 a minute, burst 30, one trusted proxy hop). The client IP is the `X-Forwarded-For` entry `trusted_hops` places from the right; Google's load-balancer documentation shows the header as `[supplied,] CLIENT_IP, LOAD_BALANCER_IP`, so behind a balancer the value is 2. For the plain Cloud Run URL I assumed Google's front end appends the client address as the last entry (1) and did not find that stated. [Guessing: the Cloud Run URL's exact header shape; check with a real request before the first friend]. In-memory buckets are per instance and lost at scale-to-zero: a known limit, accepted because the exact caps are the daily turn limits.
- Not built: the web app; `delete_by_pseudonym`; an Owner-side "end all sessions" call (revocation relies on the 600 s expiry); a check of the hook against a live Supabase project (the tests run the SQL on plain Postgres with the Auth role emulated, so the hook's registration in the dashboard and the 2 s limit are untested). [Certain: not built]
## 2026-12-19 — Twin v0 S5: cost ceiling and model step-down

- Built slice S5 (issue #65, ticket #55). New: `twin/budget.py` (`Budget.spend`, step-down and pause levels, alerts), `twin/mail.py` (`Mailer`, `ResendMailer`), `store/budget.py`, migration `20261219000900_budget.sql` (`twin.month_spend`, `twin.budget_alert` with a unique (owner_id, month, level) key, `twin.claim_budget_alert`, `twin.release_budget_alert`, view `twin.eval_turn`), two prompt templates (`budget_pause.txt`, `conversation_pause.txt`), Sonnet 5.5 in the price table, three `OwnerConfig` additions. 26 tests in `core/tests/test_budget.py`, on Postgres with a fake Anthropic client and a fake mailer; no live call.
- Prices re-read on https://platform.claude.com/docs/en/about-claude/pricing (2026-12-19), USD per million tokens, input / output / 5-minute cache write / cache read: Opus 5.5 4 / 20 / 5 / 0.20; Sonnet 5.5 2 / 10 / 2.50 / 0.10; Haiku 5.5 0.10 / 0.50 / 0.125 / 0.01 (prompts up to 100k tokens). The existing Opus and Haiku rows were right; Sonnet 5.5 was missing and is added. A test pins each number to this page and recomputes a turn's cost from token counts. [Certain]
- DECISION: a month is the UTC calendar month of the turn's database `created_at`; the ceiling is checked against the clock's month, so spend is zero again at 00:00 UTC on the 1st. UTC, because the database clock is UTC and the Owner and friends may be in different zones. [Likely: a different zone would move the roll-over by hours, not change any result]
- DECISION: spend is the Owner's whole Twin spend (Owner chats and every Grantee's), summed by a `security definer` function that takes the Owner from the caller's JWT, the same pattern as `twin.turns_today`: a Grantee reads only its own turns under RLS, so a plain select could not see the Owner's total. It returns one number. A withdrawn Grantee's turns keep their `usage`, so they still count. Query expansion and claim checks (Haiku) are in `usage` and so in the spend. [Certain: tests]
- DECISION: ceiling, alert levels, step-down level, both models, the per-conversation ceiling and the alert address are `OwnerConfig` and are re-read from the Owner's file on every turn (`OwnerConfig.load_budget`, passed by `serve.py`), so raising the ceiling lifts a pause on the next turn without a deploy. A file that cannot be read or fails validation keeps the last good settings and is logged; it never fails a chat. The new `OwnerConfig` fields are at the end of the dataclass. Whether Cloud Run's mounted secret shows a new version without a restart was not tested here. [Likely]
- DECISION: levels compare at six decimals, so 80% of USD 75 is exactly USD 60.00: 79% uses Opus, 80% uses Sonnet. The step-down model is used for the whole turn, the one regeneration included; only generation steps down (query expansion and claim checks are already Haiku). Owner turns step down too; at 100% only Grantees are paused. [Certain: tests]
- DECISION: the pause at 100% reuses the S4a pause path (`guard_outcome='paused'`, `model_id='none'`, zero usage, no model call, failure row `cap`/`monthly_budget`) with its own in-character line, so the budget pause is not confused with the daily cap's "tomorrow". The line is `budget_pause.txt`, a template next to `pause.txt`. [Certain]
- DECISION: alerts. Levels 50% and 80% each send one email per Owner and month. The claim is an `insert ... on conflict do nothing` on `twin.budget_alert` and only the call that inserted sends, so racing turns send one (8 threads in a test). The alert is evaluated after the turn is written, from a fresh spend read, and sends every unsent level that is reached, so a jump from 40% to 85% sends both. A failed send gives the claim back (the next turn retries) and never fails the turn; Resend's `Idempotency-Key` header (`twin-budget-<owner>-<month>-<level>`, kept 24 hours) covers a send that succeeded after a timeout. The mail holds the level, the month and the spend only. [Certain: tests]
- Resend: `POST https://api.resend.com/emails`, bearer key, JSON `from`, `to` (list), `subject`, `text`, optional `Idempotency-Key` header (https://resend.com/docs/api-reference/emails/send-email, read 2026-12-19). The key and the sender come from `RESEND_API_KEY` and `SPLINTER_ALERT_FROM` in `serve.py` only; with friend chat on, a missing pair stops the service, and `SPLINTER_ALERT_FROM=none` is the deliberate opt-out (same shape as the Vault index). Standard library HTTP, no new dependency. [Certain: docs; the live send was not exercised]
- DECISION: the per-conversation guard stops a conversation whose own spend has reached `conversation_ceiling_usd`, default USD 3.00, for any caller (a runaway Owner script too), with its own line and failure row `cap`/`conversation_budget`. Reason for 3.00: a ten-turn conversation costs about USD 0.15 to 0.30 (spec §9), so 3.00 is ten to twenty times typical and 4% of the month; the 40-turn daily Grantee cap bounds a Grantee at about USD 1.20 a day, so only a runaway through some other route reaches it. [Guessing: no measured conversation yet; replace after the first week of `twin_turn.usage`]
- DECISION: evaluation view `twin.eval_turn` (`security_invoker`, so the reader's RLS applies) leaves out `step_down` turns and also paused turns, which made no model call and carry a fixed line; `PostgresBudgetStore.eval_turn_ids` reads it. A column filter `where not step_down` is equivalent for the first part. Analyses must use the view or say which model each turn used. [Certain: test]
- Not done: the step-down model has not been compared with Opus on voice or facts (spec §9: the second eval arm decides whether generation switches to Sonnet for good); the alert address defaults to the notice contact when `[budget] alert_email` is not set, which may be a desk address rather than the Owner. [Likely]
