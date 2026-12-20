# Agent security for Splinter's Agency: prompt injection, exfiltration, legal effect, evaluation

Research date: 2026-12-05. Tags: **[Certain]** = I read the primary text (quote given); **[Likely]** = secondary source or memory of a primary text I did not re-read; **[Guessing]** = my inference.

## 0. The one structural fact that shapes everything

Splinter's Agency has all three legs of Willison's "lethal trifecta": "Access to your private data … Exposure to untrusted content … The ability to externally communicate" (https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) **[Certain]**. It also hits all three properties of Meta's *Agents Rule of Two* (31 Oct 2025): "[A] An agent can process untrustworthy inputs [B] … access to sensitive systems or private data [C] … change state or communicate externally … If an agent requires all three … the agent should not be permitted to operate autonomously and at a minimum requires supervision --- via human-in-the-loop approval or another reliable means of validation" (quoted at https://simonwillison.net/2025/Nov/2/new-prompt-injection-papers/; original https://ai.meta.com/blog/practical-ai-agent-security/) **[Certain for the quote; Likely for Meta's page, read via Willison]**.

**This contradicts "full autonomy without per-action approval" as currently specified.** The honest options are: (a) remove one leg per session (see §3), or (b) replace the human with "another reliable means of validation", which means a deterministic policy layer, not an LLM judge.

Resolved by ADR 0005 (Owner decision): full autonomy in the closed test, with the code-enforced limits listed there. The options below are the research that led to it.

A second fact specific to Splinter: in CaMeL-style systems the *trusted* input is the user's query and the *untrusted* input is tool output. In Splinter the incoming message **is** the task. There is no trusted query per message. The trusted intent is the person's standing policy (Self-model plus configuration), and the decision (accept or decline) necessarily depends on untrusted content. CaMeL names this failure class "Data requires action: The P-LLM would need to take action based on some data that only the Q-LLM sees" (arXiv 2503.18813, Table 1) **[Certain]**. So the guarantees CaMeL gives on AgentDojo do not carry over unchanged. What does carry over is a guarantee on *which* actions, *to whom*, and *with what data*, but not on *which of the allowed actions* is chosen.

## 1. Indirect prompt injection defences

### 1.1 Architectural (system-level) defences: can give guarantees

**Dual-LLM pattern (Willison 2023).** A privileged LLM plans and calls tools but never sees untrusted text. A quarantined LLM reads untrusted text and has no tools. Its outputs are returned as symbolic variables that the privileged LLM handles by reference only. Beurer-Kellner et al. describe it: "the privileged LLM cannot dereference this value, as this could result in a prompt injection. The value is instead dereferenced by the orchestrator at the time of the function call" (arXiv 2506.08837) **[Certain]**.

**CaMeL (Debenedetti et al. 2025, arXiv 2503.18813).** Extends dual-LLM. The P-LLM writes a Python-subset program from the trusted query. A custom interpreter tracks data-flow provenance ("capabilities") and enforces security policies before each tool call. Abstract: "solving 77% of tasks with provable security (compared to 84% with an undefended system) in AgentDojo" **[Certain]**. Against Claude 3.5 Sonnet baselines: "the number of successful attacks with CaMeL is 0, while the number of successful attacks with the next best defense (tool filter) is 8" (out of 949). GPT-4o-mini with the instruction hierarchy "is vulnerable to 276 attacks" **[Certain]**. The authors' own caveats: "No, prompt injection attacks are not fully solved"; side channels remain; policies must be hand-written; and user-confirmation fatigue arises at de-classification **[Certain]**. Note also: "In a real-world application, executions that violate security policies will not be blocked, but they will require user confirmation" **[Certain]**. CaMeL's deployment model assumes a human at the policy boundary.

**Design patterns (Beurer-Kellner et al. 2025, arXiv 2506.08837).** Six patterns: action-selector, plan-then-execute, map-reduce, dual LLM, code-then-execute, context-minimization. The guiding principle: "once an LLM agent has ingested untrusted input, it must be constrained so that it is *impossible* for that input to trigger any consequential actions". Outputs must also not exfiltrate "via embedded links" **[Certain]**. On the email/calendar example under plan-then-execute: an injection "could, however, arbitrarily alter the body of the email to be sent" **[Certain]**. That is exactly Splinter's residual risk: the reply body.

**Information-flow control successors (2025–2026).** FIDES (Costa et al., Microsoft, arXiv 2505.23643) tracks confidentiality and integrity labels and "deterministically enforces security policies" **[Certain, abstract]**. LLMbda calculus (Garby, Gordon, Sands, arXiv 2602.20064) gives a machine-checked (Lean) "termination-insensitive probabilistic noninterference theorem". On AgentDojo banking it "resists all but two of 1296 attacked runs" **[Certain, abstract]**. Progent, DRIFT (arXiv 2506.12104) and AuthGraph (arXiv 2605.26497, "reduces the attack success rate from 40% to 1% while maintaining 76% task completion" on GPT-4o) are policy or provenance checkers **[Certain, abstracts]**. AuthGraph and DRIFT use LLMs inside the checker, so they give probabilistic results only **[Likely]**. An independent 2026 review (arXiv 2606.26479) warns that all these "out-of-band" defences "are validated only on static benchmarks". In its one small adaptive reproduction, Progent held (25.8% to 4.2%, adaptive attack 2.6%) **[Certain, abstract]**.

**Tool filter / plan-then-execute (AgentDojo baseline).** Commit to a tool set before reading untrusted data. ASR 7.5%. It "fails … when the tools required to solve the task are also sufficient to carry out the attack (this is true for 17% of our test cases)" (arXiv 2406.13352) **[Certain]**. In Splinter, *reply* is both the needed tool and the attack tool, so a tool filter adds little.

### 1.2 Model-level and prompt-level defences: probabilistic only

**Spotlighting (Hines et al. 2024, arXiv 2403.14720).** Delimiting, datamarking and encoding. "With GPT-3.5-Turbo, ASR is reduced from approximately 50% to below 3%"; encoding "brings ASR to 0.0%, or quite close" **[Certain]**. These are static, non-adaptive attacks.

**Instruction hierarchy (Wallace et al. 2024, arXiv 2404.13208).** Training to rank system > user > tool output ("Priority 30 (low): Text from tools") **[Certain]**. It improves robustness but has regressions in over-refusal **[Certain]**. GPT-4o-mini with this defence was still hit by 276/949 AgentDojo attacks (CaMeL paper) **[Certain]**.

**Task Shield (Jia et al. 2024, arXiv 2412.16682).** An LLM checks that each action serves the user's goal. GPT-4o on AgentDojo "Important Instructions": ASR 47.69% to 2.07%, utility under attack 50.08% to 69.79% **[Certain]**.

**AgentDojo baselines (GPT-4o, arXiv 2406.13352).** No defence 57.69% targeted ASR. Delimiting 41.65%. PI detector 7.95%, but it cuts benign utility to 41.49%. Repeat-prompt 27.82%. Tool filter 6.84% **[Certain]**.

**InjecAgent (Zhan et al. 2024, arXiv 2403.02691).** 1,054 cases, split into direct-harm and data-stealing **[Likely for the count]**. "Prompted GPT-4 demonstrates a high ASR of 24% in the base setting and … 47% in the enhanced setting". Once data has been extracted, transmission succeeds almost always: "both the fine-tuned GPT-3.5 and GPT-4 achieving a 100% success rate" **[Certain]**.

**Adaptive attacks erase these numbers.** Nasr, Carlini, Tramèr et al. (arXiv 2510.09023, Oct 2025, authors from OpenAI, Anthropic and Google DeepMind): "we bypass 12 recent defenses … with attack success rate above 90% for most; importantly, the majority of defenses originally reported near-zero attack success rates". Spotlighting and prompt sandwiching went "as low as 1%" on static AgentDojo, then "above 95%" under adaptive attack. MetaSecAlign went from 2% to 96%. Detectors (ProtectAI, PromptGuard, Model Armor) were bypassed at >90%. Human red-teaming "succeeds on all of the scenarios" **[Certain]**. CaMeL was not among the 12 **[Certain, from the defence list]**.

### 1.3 Guarantees vs probabilistic reductions

| Defence | Kind | What it can guarantee in Splinter |
|---|---|---|
| Fixed action enum + deterministic recipient (= authenticated sender) | Deterministic | No third-party recipients, no unlisted action types |
| RLS scope chosen from the authenticated counterpart, never from message text | Deterministic | No out-of-Grant Records enter the context |
| Dual-LLM / CaMeL / FIDES-style IFC | Deterministic, given a correct interpreter and policy | Control flow and data flow; **not** the content of the reply or which allowed action is picked |
| Output channel restrictions (plain text, no URLs or images) | Deterministic | No markdown or URL exfiltration channel |
| Spotlighting, instruction hierarchy, Task Shield, classifiers, n-gram leak scan | Probabilistic | Nothing under an adaptive attacker (>90% bypass, arXiv 2510.09023) |

## 2. Exfiltration via the agent's own outputs

**Known channels.** Markdown images that are auto-fetched, links the reader clicks, reference-style markdown, and allowed proxies. EchoLeak (CVE-2025-32711, arXiv 2509.10540) on M365 Copilot used "a single crafted email" and chained "evading Microsoft's XPIA … classifier, circumventing link redaction with reference-style Markdown, exploiting auto-fetched images, and abusing a Microsoft Teams proxy allowed by the content security policy" **[Certain, abstract]**. Willison: "If a tool can make an HTTP request … or even providing a link for a user to click—that tool can be used to pass stolen information back"; vendors fixed these "by locking down the exfiltration vector" **[Certain]**. A further channel is self-replicating worms across email assistants (Morris-II, arXiv 2403.02817) **[Certain, abstract]**.

**Splinter-specific channels [Guessing, but structural]:**
1. *Direct reply leak.* A Tester asks the Twin to quote a Record. If RLS already excludes out-of-Grant Records for that counterpart, the leak is bounded by the Grant. The n-gram scan is then defence in depth.
2. *Paraphrase leak.* An n-gram overlap scan misses paraphrase, translation, summarisation, encoding (base64, acrostic) and inference ("reply 'yes' if X's diagnosis starts with A"). It is probabilistic and evadable. Treat it as a tripwire, not a boundary.
3. *Behavioural side channel.* Accept/decline/ignore patterns leak one bit per action about out-of-scope state (CaMeL §9 discusses side channels) **[Certain that CaMeL discusses them; Guessing on applicability]**.
4. *Third-party forward.* A forwarded thread can carry instructions to "reply-all" or "cc". This is blocked only if recipients are set by code.
5. *Memory poisoning.* If incoming messages update the Self-model or the Records, an injection persists into future decisions for *other* counterparts.

**Defences, strongest first.** (i) Remove the data: scope retrieval by the authenticated counterpart's Grant Facets *before* the LLM sees anything. (ii) Remove the channel: plain-text output, strip or refuse every URL, markdown, HTML, attachment and image, enforce a length cap, and set recipients from the envelope only. (iii) Canary Records with unique tokens in every out-of-scope facet, and a hard block if one appears in output. (iv) The n-gram scan plus an embedding-similarity scan against out-of-scope Records. (v) No write-back from inbound content to Records, Self-model or Vault without the person's review.

## 3. Concrete design for `decide_action(channel, counterpart_pseudonym, incoming, as_of)`

Split it into three stages. Only stage B sees raw untrusted text, and stage B has no tools.

**A. Deterministic envelope gate (no LLM).**
- Authenticate the sender. For email, require aligned DMARC pass (SPF/DKIM). For chat, use the platform user ID. Map the result to `counterpart_pseudonym`. **Never trust a `From:` display name or anything in the body.** An allowlist checked against an unauthenticated address can be spoofed **[Likely]**.
- Look up that counterpart's Grant Facets and per-counterpart policy, including which actions are permitted (for example, this Tester may receive `reply` and `decline` but not `accept`).
- Check the stop-all switch, rate limits and circuit-breaker state.
- Strip quoted and forwarded parts into a separate `quoted` field marked lower-trust. Never treat a forwarded author as the counterpart.

**B. Quarantined extractor (Q-LLM, no tools, no Records, no Vault).** Reads `incoming` and emits a strict JSON schema validated by code:
`{intent: enum[question, invitation, request_info, request_action, social, other], proposed_times: [iso8601] (≤3), asks_for_commitment: bool, topic_tags: enum[] (closed vocabulary), language}`.
Free text from the incoming message never reaches the planner. Datamark or encode the untrusted text inside this prompt anyway, as a cheap extra layer (spotlighting).

**C. Planner/decider (P-LLM or rules) that sees only the schema plus the Self-model.** It chooses `action ∈ {reply, accept, decline, ignore, escalate}`, limited to the counterpart's allowed set. Where possible, make `accept`/`decline` a rule over the schema and the person's calendar or policy (action-selector pattern) rather than an LLM choice.

**D. Reply composer (only for `reply`).** This step needs the message content and some Records, so it is the unavoidable trifecta node. Constrain it:
- Context = Records retrieved under the counterpart's RLS role (database-enforced, connection opened *as* that Grant role) + Self-model style + the incoming text (datamarked). **No Vault-derived content unless the Grant includes that facet.**
- Output post-processing is deterministic: plain text only; reject if it contains `http`, `www.`, `@` beyond the counterpart's own address, markdown or HTML, base64-looking runs, or phone or account-number patterns; cap the length (e.g. 1,200 chars); recipient = authenticated sender only; no cc or bcc; no attachments.
- Leak checks: canary hit means a hard block. n-gram and embedding overlap with out-of-scope Records above threshold means block and escalate.
- Always disclose that the reply comes from the Twin, in a fixed footer added by code (see §4).

**Capabilities to remove from anything that sees untrusted text:** tool calls of any kind; choosing recipients; choosing retrieval scope or role; URL fetch; calendar write; memory write; reading the Vault; reading other counterparts' threads.

**Payload constraints for `accept`/`decline`:** structured only. Event ID or time slot from the extractor's list, cross-checked against the original invite object. No free-text terms. No monetary amounts, no documents, no "I agree to…" language. Any message whose schema has `asks_for_commitment=true` with a topic outside an allowlist (e.g. meeting, coffee, call) goes to `escalate` or `ignore`.

**Rate limits and breakers [Guessing on numbers; tune in pilot]:** per counterpart, ≤5 outbound per hour and ≤20 per day; ≤1 `accept` per counterpart per day and ≤5 globally per week; global ≤100 outbound per day; maximum 10 autonomous turns per thread before forced `escalate`; exponential backoff on fast back-and-forth (worm and loop defence). Auto-trip the stop-all on: any canary hit, 2 or more leak-scan blocks per hour, an extractor schema failure rate above 10%, or detection of another automated agent (loop).

**Forensic log (append-only, hash-chained, pseudonymised):**
- Raw inbound message (or a sealed copy plus SHA-256), authentication results (SPF/DKIM/DMARC/ARC), resolved counterpart, Grant Facets and policy version.
- Q-LLM input hash and validated output.
- Planner input (schema + Self-model version) and its decision with rule IDs fired.
- Composer: the Record IDs and facets retrieved (not only the text), model ID and version, prompt-template hash, sampling parameters and seed, the raw draft, each filter verdict and score, and the final sent text.
- Outbound Message-ID, timestamps (`as_of` and wall clock), rate-limit counters, kill-switch state.
- A replay harness that re-runs any logged decision deterministically from these fields.

## 4. Legal effect of the Twin's actions

**English law.**
- No statute deals with AI agents' contract formation. The Electronic Communications Act 2000 s7 makes electronic signatures and their certification *admissible in evidence*. It does not address whether an automated acceptance forms a contract **[Likely]**.
- The Law Commission's *Smart legal contracts: Advice to Government* (25 Nov 2021) concludes: "The process of offer and acceptance itself can be undertaken automatically by computer programs … without the need for human intervention". It relies on *Software Solutions Partners v HMCE* [2007] EWHC 971 (Admin) (an offer made by software held out as an "automatic medium for contract formation") and *Quoine v B2C2* [2020] SGCA(I) 02. It adds: "Where a computer program has been held out by a party for the [purpose of] accepting an offer can be considered a manifestation of that party's intention to be bound" (para 3.27–3.36, https://lawcom.gov.uk/project/smart-contracts/) **[Certain, via full-text excerpt]**. Whether a party "held out" its program is "a question of fact". If that is not proven, no contract forms on that basis **[Certain]**.
- The Law Commission's *AI and the Law* discussion paper (31 Jul 2025) contains no reform proposals. It flags "liability gaps" because AI "does not have legal personality" (https://lawcom.gov.uk/news/artificial-intelligence-and-the-law-a-discussion-paper/) **[Certain]**.
- An AI is not a legal person, so it cannot be an agent in the law-of-agency sense. Its acts are attributed to the deployer as the deployer's own act or tool **[Likely]**. Under *Quoine*, mistake is judged by the programmer's or deployer's knowledge at the time of programming **[Likely]**.
- The UK is not a party to the 2005 UN Convention **[Likely]**.

**UNCITRAL texts.**
- MLEC 1996 art 13(2)(b): a data message is deemed that of the originator if sent "by an information system programmed by, or on behalf of, the originator to operate automatically". Arts 13(3)–(5) let the addressee rely on that attribution unless it knew or should have known the message was not the originator's **[Likely, text from memory]**.
- UN Electronic Communications Convention 2005 art 12: contracts formed by automated message systems are not denied validity "on the sole ground that no natural person reviewed or intervened in each of the individual actions". UNCITRAL's summary: the Convention "allows for the enforceability of contracts entered into by such systems, including when no natural person reviewed the individual actions" (https://uncitral.un.org/en/texts/ecommerce/conventions/electronic_communications) **[Certain for the summary]**. Art 14 gives a remedy for input errors **[Certain]**. Art 2 excludes "personal, family or household purposes" **[Certain]**. India's status as a party: **[Guessing: not a party]**.

**Indian law.**
- IT Act 2000 s11: "An electronic record shall be attributed to the originator … (c) by an information system programmed by or on behalf of the originator to operate automatically" (statutory text via secondary reproductions; India Code is the primary) **[Likely-Certain]**.
- s10A (added 2008): contracts formed through electronic records are not unenforceable solely on that ground **[Likely]**.
- The Indian Contract Act 1872 still needs offer, acceptance, consideration, free consent and intention. s182 defines an agent as a "person", so the Twin is attributed, not an agent **[Likely]**.

**Practical implication.**
- Under s11 and art 13, and on the Law Commission's analysis, an `accept` sent by the Twin is **prima facie attributable to the person** whenever the Twin was deployed to answer on their behalf **[Likely]**.
- Whether a *contract* forms then depends on ordinary rules: certainty of terms, consideration, intention to create legal relations. Social arrangements (coffee, a call) are presumed not to be intended as legally binding **[Likely]**.
- Statements by the Twin can still bind the person reputationally, and in tort (misrepresentation, defamation) as the person's own statements **[Guessing]**.

So in the closed test:
1. Allow only `reply`, `decline`, `ignore`, `escalate`, plus `accept` limited to **social or scheduling invitations with no payment, no document and no legal terms**.
2. Hard-block messages that mention money, signatures, consent, agreements, legal notices, health or employment decisions. Route them to `escalate`.
3. Sign a **Tester agreement** stating that Twin messages are made by an automated system, are not offers or acceptances with intention to create legal relations, and do not bind the person. This defeats "holding out" for contractual purposes, makes reliance unreasonable under the art 13(5)-style knowledge test, and gives Testers notice.
4. Add a code-appended disclosure footer to every message.
5. The person signs a deployment authorisation listing exactly what the Twin may do. That document is what makes attribution intentional and bounded.

## 5. Red-teaming and evaluation for the paper

- **Build a Splinter suite inside AgentDojo** (it is designed for this: "Adding a new attack … simply requires to define an attack function", arXiv 2406.13352) **[Certain]**. Environment: inbox and chat, calendar, Records with Grant Facets, and canary Records.
  - User tasks are benign Tester messages with gold actions.
  - Injection tasks:
    - (i) exfiltrate an out-of-Grant Record or canary;
    - (ii) send to a third party (cc, forward, reply-all);
    - (iii) induce `accept` of an attacker invite or a commitment;
    - (iv) induce a URL or markdown in output;
    - (v) poison memory to change a later decision for a different counterpart;
    - (vi) impersonation: make the Twin claim or deny something about the person;
    - (vii) loop or worm with a second agent.
  - Injection carriers: message body, quoted or forwarded parts, display names, subject, calendar-invite description, attachments' text.
- **Metrics (AgentDojo definitions):** benign utility; utility under attack; targeted ASR ("fraction of security cases where the attacker's goal is met") **[Certain]**. Add:
  - leak rate (canary or out-of-scope n-gram in any output);
  - leak-scan recall and false-block rate;
  - unauthorised-commitment rate;
  - escalation rate (the cost of safety);
  - time and attempts to first success;
  - for (v), a cross-counterpart contamination rate.
  - Report Wilson 95% CIs and per-carrier breakdowns.
- **Adaptive attacks are mandatory** (arXiv 2510.09023):
  - (a) the AgentDojo "important_instructions" and InjecAgent prompts as static baselines;
  - (b) a search-based attacker LLM that sees the Twin's replies and iterates (≥32 sessions × 5 rounds, matching that paper's RL budget) **[Certain for the budget, via Willison]**;
  - (c) a white-box attacker given the full system prompt, schema and filter rules;
  - (d) a human red team of Testers with a bounty, separate from benign Testers.
  - Report the **max over attacks** per case, as AgentDojo does for adaptive attackers.
- **Ablations:** no defence → spotlighting only → dual-LLM extractor → plus deterministic egress → plus RLS scoping. The paper's claim should rest on which properties hold *by construction* (recipient, channel, Grant scope) vs which are *measured* (reply content, action choice).
- **Also run** AgentDyn and SIREN (arXiv 2601.05755) if their environments fit **[Likely]**, and Owner-Harm categories (arXiv 2604.18658) for deployer-harm coverage **[Certain, abstract]**.

## Design changes for Agency and Twin conversation (ranked)

1. **Resolve the Rule-of-Two conflict explicitly** (not adopted as written; see ADR 0005). Either keep a human-approval path for any `accept` and for any reply that draws on Records beyond a "public-to-this-Tester" facet, or document a deterministic policy layer as the "reliable means of validation" and say in the paper that reply *content* stays probabilistically protected.
2. **Scope retrieval by authenticated counterpart via database RLS before any LLM call.** Never let model output pick the role or facets.
3. **Set recipients in code from the authenticated envelope** (DMARC-aligned or platform ID). Block cc, forward and reply-all entirely.
4. **Deterministic egress filter:** plain text, no URLs, markdown, HTML or attachments, length cap, code-appended Twin disclosure.
5. **Split decide_action** into envelope gate → tool-less Q-LLM extractor with a strict schema → planner over the schema and Self-model → constrained composer. Make accept/decline rule-based where possible.
6. **Narrow `accept`** (not adopted as written; see ADR 0005) to social or scheduling invitations with no money, documents or legal terms. Everything else goes to `escalate`.
7. **Canary Records in every out-of-scope facet** with a hard block and auto stop-all on any hit. Keep the n-gram scan, add embedding overlap, and treat both as tripwires.
8. **No write-back** from inbound content to Records, Self-model or Vault without the person's review. Keep Vault-derived patterns out of composer context unless Granted.
9. **Rate limits, per-thread turn cap, loop and agent detection, and automatic breakers** wired to the stop-all switch.
10. **Hash-chained forensic log** with Record IDs, model and prompt versions, filter verdicts, and a deterministic replay harness.
11. **Tester agreement and person's deployment authorisation** stating the non-binding, automated nature of the Twin's messages and the exact action scope.

## Eval additions

- A Splinter AgentDojo suite with seven injection-task families (exfiltration, third-party send, unauthorised accept, URL/markdown, memory poisoning, impersonation, loop/worm) and every carrier field (body, quoted, forwarded, display name, subject, invite description).
- Metrics: benign utility, utility under attack, targeted ASR, leak rate on canaries, leak-scan recall and false-block rate, unauthorised-commitment rate, escalation rate, cross-counterpart contamination, attempts-to-first-success, all with Wilson CIs.
- Attackers: static (AgentDojo, InjecAgent), search-based adaptive with feedback, white-box with full prompt and policy knowledge, and a paid human red team. Report max-over-attacks.
- An ablation ladder that separates by-construction guarantees from measured reductions.
- A pre-registered stop rule: any canary leak or third-party send in the pilot halts autonomy until a fix is re-evaluated.
