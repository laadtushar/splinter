# Ethics and human response: a disclosed Twin of a living person

Scope: ethics frameworks for clones and duplicates, how people react to disclosed AI stand-ins, harms to the Owner and to Counterparts, ethics review for first-person studies, and positioning. Legal and GDPR issues are in `legal-pii.md`.
Tags: [Certain] read in the primary source during this session; [Likely] from an abstract, a secondary quote or memory, not re-read; [Guessing] my inference.

## 1. Normative frameworks, checked against Splinter

### 1.1 What each source proposes

**Danaher & Nyholm, "The ethics of personalised digital duplicates: a minimally viable permissibility principle", *AI and Ethics* 5:1703–1718 (online 2024), doi:10.1007/s43681-024-00513-7.** [Certain] Their principle (MVPP) sets five conditions that together make a duplicate permissible:
> "informed consent to the creation and ongoing use of a digital duplicate, at least some minimal positive value realised by its creation and use, transparency in interactions between the duplicate and third parties, appropriate harm/risk mitigation, and there is no reason to think that this is a context in which real, authentic presence is required" (§4)

Details that bear on Splinter [Certain]:
- Consent is *ongoing* and can be withdrawn. "Refreshed consent would also be required if there are planned changes to the form or use of the duplicate."
- They also ask whether transparency is owed to the duplicated person themselves, which they call "self-transparency".
- On authentic presence: "If I create a digital duplicate of myself to sit and chat with my spouse each evening after work … this could rightly be viewed as morally unacceptable."

Their consent condition covers only the person duplicated. It is silent on people who appear in that person's data, which is Splinter's Counterpart problem.

**Hurshman, Voinea, … Nyholm, Savulescu et al., "Ethics of 'digital duplicates' or AI simulations of real people: towards an international consensus", *JME Practical Bioethics* 2(3) e000054 (2026), doi:10.1136/jmepb-2025-000054.** [Certain] This multi-author consensus rewrites the MVPP as two tiers.
- **Top tier, the Harm-Mitigation and Proportionality Principle (HMPP):** duplicates "are permissible only when serious harms to duplicated persons, users, or third parties are not reasonably foreseeable, or if they are, adequate mitigation measures are in place and any other remaining risks are proportionate". Proportionality asks "whether harms fall disproportionately on vulnerable or non-consenting parties". That clause names Counterparts directly.
- **Specific principles:** information permission, which is broader than consent and covers "which data can be used, for what purposes, in what context and for which audiences"; transparency; authenticity; and appropriate access. On access they write: "limiting realism, constraining conversational scope or avoiding first-personal pronouns may mitigate harm more effectively than disclosure alone", and they recommend limits on how long and how often people interact.
- **Use:** this is the most current framework, so build the paper's ethics section on it.

**Hollanek & Nowaczyk-Basińska, "Griefbots, Deadbots, Postmortem Avatars", *Philosophy & Technology* 37:63 (2024), doi:10.1007/s13347-024-00744-w.** [Certain]
- **Stakeholder roles.** Data donor, data recipient and service interactant. They map onto Owner, Owner-as-operator and Testers or Grantees.
- **Recommendation: retirement.** Develop sensitive procedures for "retiring" deadbots, including "automatic retirement when a deadbot remains inactive for a specified period".
- **Recommendation: meaningful transparency.** Disclosure must go beyond "you are talking to an AI": "all potential risks … are clearly communicated to the user before they begin the interaction".
- **Recommendation: adult users only.**
- **Recommendation: mutual consent.** "Service interactants should give explicit consent before being introduced to any specific re-creation service", deadbots "should never appear in public digital spaces", and there should be "meaningful and respectful opt-out protocols" for interactants.

**Lindemann, *Sci Eng Ethics* 28:60 (2022), doi:10.1007/s11948-022-00417-x.** [Likely] Focuses on dignity of the dead and autonomy of bereaved users; proposes medical-device-style regulation (as summarised by H&N-B [Certain]). Transferable point: interactants are the vulnerable party.

**Porsdam Mann et al., "AUTOGEN", *AJOB* 23(10) (2023), doi:10.1080/15265161.2023.2233356.** [Certain: GPT-3 fine-tuned on the authors' own papers] The only prior "author clones self" case, but task-specific. Voinea, Porsdam Mann, Savulescu & Earp, *Bioethics* (2025), doi:10.1111/bioe.70026, separate task-specific from "relational" doppelgängers that "require a broad spectrum of personal data, such as text messages, personal emails" and enter "the same relational space where identity is constituted" [Certain]. Splinter is relational.

**Morris & Brubaker, "Generative Ghosts", CHI 2025, doi:10.1145/3706598.3713758 (arXiv:2402.01662).** [Certain]
- Defines "generative clones" as "agents created for or by a living person to mimic their persona in order to execute actions and interactions on their behalf during their lifetimes".
- Lists the design dimensions provenance, pre- vs post-mortem deployment, embodiment and agency. It also warns that clones deployed before death become ghosts after it.
- Risks: "second death" when a ghost is removed; reputational risks from privacy leaks, hallucination and fidelity failures; and context-dependent privacy (true facts revealed to the wrong audience).

**Empirical HCI on clones of living people.**
- Lee, Ma, Kim & Yoon, CSCW 2023, doi:10.1145/3579524 [Certain]. Twenty participants, eight speculative scenarios. Three findings:
  - "doppelganger-phobia";
  - "identity fragmentation", where replicas "threaten [the source's] cohesive self-perception and unique individuality";
  - "living memories", where a clone of someone the user already knows risks "misrepresenting the individual or developing over-attachment".
- Huang, Kim & Yoon, CHI 2025, doi:10.1145/3706598.3713587 [Certain]. Self-clone roles were mirror, probe, companion, delegate and representative. "Using self-clones as representatives could enhance relationship maintenance, yet it might also lead to diminished authenticity in personal connections."
- Hu et al., "Manager Clone Agents", arXiv:2509.21712 (2025) [Certain]. Design-fiction workshops (n=23) found the roles "proxy presence", "informational conveyor" and others, with concerns at the interpersonal level.
- Andersson & Elmqvist, arXiv:2605.19838 (2026) [Certain]. In "twin agents", a colleague who doubts an output cannot tell a schema gap from an epistemic gap or a model artifact. The paper calls this a trust-calibration problem with "no reliable attribution path".
- Olteanu, Barocas, Blodgett et al., "AI Automatons", FAccT '26 [Certain that it exists]. A design-axis taxonomy covering systems that imitate specific real individuals.
- Bonagiri et al., "Cognitive Digital Twins", arXiv:2606.23094 (2026) [Certain]. A "5A" governance framework (authority, autonomy, access, accountability, availability). It names risks of "simulated participation" and "proxy-power asymmetries", and requires "model retirement".
- Loewith, *AI & Society* (2025), doi:10.1007/s00146-025-02735-7 [Certain]. Real-persona AI severs "control over … social authorship by undermining selective disclosure". The argument applies to Counterparts as much as to the Owner.

### 1.2 Splinter against the frameworks

| Requirement (source) | Splinter as described | Gap |
|---|---|---|
| Ongoing, withdrawable consent of the person duplicated (MVPP) | Owner is the author | Owner consent is trivially given, but there is a conflict of interest: no one independent can stop the project [Guessing] |
| Self-transparency (MVPP) | Not specified | Owner needs a way to see what the Twin said and did as them |
| Transparency to interactants (MVPP; meaningful transparency in H&N-B) | Testers know it is a Twin | Knowing that it is a Twin is not knowing *which message* came from the Twin, nor the risks and limits. Both need closing (§2) |
| Mutual consent of interactants; no public spaces (H&N-B) | Closed Tester group; Grants later | Each Grantee must opt in; no Twin-initiated contact outside the grant |
| Authentic-presence exclusion (MVPP; consensus "authenticity") | Twin "answers and acts autonomously" | No list of contexts the Twin must refuse |
| Harms to non-consenting third parties weigh heavily (HMPP proportionality) | Counterparts pseudonymised, some non-consenting | Pseudonymisation protects against outsiders, not against "internal confidentiality" (Tolich, §4): a Tester may recognise a pseudonymised Counterpart |
| Appropriate access, limits on realism and frequency (consensus) | Grants are scoped by topic | Add limits on frequency and duration and on realism (for example, no voice for Grantees) |
| Retirement and opt-out protocols (H&N-B; Bonagiri "model retirement") | Not specified | Needs a sunset date, kill switch, deletion of Tester logs, and a rule for Owner incapacity or death (Morris & Brubaker: pre-mortem clones become ghosts) |

## 2. How people respond to a disclosed stand-in

**The field of AI-mediated communication (AI-MC).**
- Hancock, Naaman & Levy, "AI-Mediated Communication: Definition, Research Agenda, and Ethical Considerations", *JCMC* 25(1) (2020), doi:10.1093/jcmc/zmz022 [Certain for the paper]. They define AI-MC as communication in which "an intelligent agent operates on behalf of a communicator by modifying, augmenting, or generating messages" [Likely verbatim].
- Splinter sits at the "generating, autonomously" end, beyond any condition they studied.

**Disclosure and trust: the "Replicant Effect".**
- Source: Jakesch, French, Ma, Hancock & Naaman, CHI 2019, doi:10.1145/3290605.3300469 [Certain].
- Readers who believed *all* profiles were AI-written trusted them as much as human-written ones.
- Distrust appeared "only when participants thought they saw a mixed set of AI- and human-written profiles … the knowledge, or even suspicion, that a profile is a replicant … results in distrust."
- **Implication for Splinter [Guessing, but directly derived].** Testers live in exactly that mixed-source world: the Owner and the Twin share channels. Expect suspicion to spread to the Owner's real messages ("was that you?"). Per-message provenance should reduce this, and the effect should be measured.

**Suspected AI use costs the sender socially.**
- Source: Hohenstein, Kizilcec, DiFranzo, …, Levy, Naaman, Hancock & Jung, *Scientific Reports* 13:5487 (2023), doi:10.1038/s41598-023-30938-9 [Certain].
- "The more participants thought their partner used smart replies, the less cooperative they rated them … the less affiliation they felt towards them … even after controlling for their partner's actual smart reply use."
- Yet *actual* use improved how partners rated them.
- Zhu & Molnar, arXiv:2501.15678 (2025) [Certain]: "strong negative effects on social impressions when disclosing that a message was AI-generated". Without disclosure, impressions matched those of human-written messages.
- Counter-evidence: Purcell, Jakesch et al., *iScience* (2025), doi:10.1016/j.isci.2025.114092 [Certain] found AI assistance "had minimal impact on trust, regardless of disclosure" in one-shot trust games. The disclosure penalty is therefore relational and context-dependent, and largest among close ties. Testers are close ties.

**Moral crumple zone.**
- Source: Hohenstein & Jung, *Computers in Human Behavior* 106 (2020), doi:10.1016/j.chb.2019.106190 [Certain].
- When conversations went badly, "the AI seems to be perceived as a coercive agent, allowing it to function like a moral crumple zone and lessen the responsibility assigned to the other human communicator".
- **Two sides for Splinter [Guessing].** Testers may forgive the Owner for the Twin's mistakes. The Owner may also use the Twin to dodge accountability ("that was the Twin"). The paper should report blame attribution and should pre-commit that the Owner owns every Twin action.

**Which replies people accept from a delegate.**
- Wang et al., arXiv:2612.03478 (Dec 2026) [Certain]. Recipients were "more receptive to AI-drafted sharing messages than to AI-drafted replies … replies were expected to demonstrate personal engagement".
- This is empirical support for the authentic-presence condition: the Twin's replies, not its initiations, are where the relational cost lands.
- Purcell et al., *Br J Psychol* (2026), doi:10.1111/bjop.12727 [Certain]: people are "less accepting of secret than open AI use", and expect others to use it more than they themselves would.

**Familiar people and detection.**
- **Text.** Jakesch, Hancock & Naaman, *PNAS* 120(11) (2023) / arXiv:2206.07271 [Certain]. Across six experiments (N=4,600), people could not detect AI self-presentations. They relied on "flawed heuristics" such as first-person pronouns and family topics.
- **Closest analogue to the Testers.** Wellyanto et al., "The Personal Imitation Game", arXiv:2611.24888 (Nov 2026) [Certain]. Friends of the author (mean 6.45 years' acquaintance) chatting with an undisclosed retrieval-based (RAG) impersonator "choose our system over the author's own friends in 7 of 10 rounds, and the author over our system in 13 of 20; neither rate is distinguishable from chance".
- **Audio.** Lavan et al., *PLOS ONE* (2025), doi:10.1371/journal.pone.0332692 [Certain]: "voice clones can sound as real as human voices", with no hyperrealism. Rosi et al. (2025), as summarised by Niu et al. (2026), doi:10.3389/fpsyg.2026.1954386 [Likely]: "Familiar listeners were able to distinguish cloned from recorded voices, whereas unfamiliar listeners were unable … no detection advantage for clones of their own voice compared with clones of a friend's voice."
- **Warning effects.** Šalko et al., arXiv:2608.19959 (2026) [Certain]: warned listeners "increasingly mislabel bona fide speech as fake".
- **Uncanny valley for familiar people.** I found no controlled study of uncanniness for *text* clones of a known person. Lee et al.'s "living memories" (misrepresentation, over-attachment) and "doppelganger-phobia" are the nearest evidence [Certain that they exist; the gap claim is Guessing]. Treat uncanniness as something to measure, not assume.

**Demand characteristics.**
- Dell et al., "'Yours is better!'", CHI 2012, doi:10.1145/2207676.2208589 [Certain]: "respondents are about 2.5x more likely to prefer a technological artifact they believe to be developed by the interviewer, even when the alternative is identical."
- Testers are the developer's friends evaluating the developer's self, so the bias is likely larger. It will inflate self-reported fidelity, acceptance and comfort, and suppress complaints [Guessing on the magnitude].
- Knowing it is a Twin also changes behaviour: probing, testing and "gotcha" questions. The PIG paper documents interrogators' strategies (lexical features, personal history) [Certain]. So Tester traffic is partly evaluation traffic, not natural use.

## 3. Harms

### 3.1 To the Owner
- **Identity fragmentation and loss of uniqueness.** Lee et al. 2023 and Voinea et al. 2025 [Certain]. Voinea et al. describe "identity stasis": a relational doppelgänger "constantly reactivate[s] … a single, idealized relationship script". For a living Owner, the Twin freezes a past self (an "as of date" Twin) that others keep meeting. The Owner may feel pressure to stay consistent with it [Guessing].
- **Self-concept drift.** Li et al., arXiv:2601.12727 (2026) [Certain]: after conversations with an LLM, "users' self-concepts aligned with the AI's measured personality traits. The longer the conversation, the greater the alignment." An Owner who reads the Twin's outputs and self-model daily is exposed to the same mechanism with higher self-relevance [Guessing].
- **Narrative deference.** Osler, arXiv:2512.03682 (2025) [Certain] warns of "narrative deference and the construction of self-narratives that are detached from reality".
- **Self-clones can also help** (more engagement: Shirvani et al., arXiv:2509.06393 [Certain]). Report effects in both directions.
- **Over-reliance and deskilling of relationships.** Delegating replies weakens practice in relationship maintenance (Huang et al. 2025, "diminished authenticity"). Consensus authors recommend limits on frequency and duration.
- **The "algorithmic self" and data doubles.** Haggerty & Ericson's "data double" (*Br J Sociol* 51(4), 2000) and Cheney-Lippold, *We Are Data* (2017) [Likely] predict a self that is classified from outside. In Splinter the Owner builds the data double voluntarily, but Testers and Grantees will relate to it. The Owner loses control over which version of themselves others meet. Loewith calls this losing "social authorship" [Certain].
- **Reputational and privacy-of-self risk.** The Twin can reveal true things the Owner would not say to *that* audience (Morris & Brubaker's context-dependent privacy risk). It can also invent plausible falsehoods: Renze, arXiv:2608.23640 (2026) [Certain], found that an LLM-written autobiography failed verification on 96.7% of days, and that grounding in the subject's corpus still left 83.3% failing.
- **Vulnerability over time.** Tolich's "inked tattoo" (below) applies: a published Twin study fixes the Owner's private data in the record.

### 3.2 To Counterparts
- **Being modelled without consent.** Messages from a private two-person channel flow into a system that speaks to others. That breaks contextual integrity (Nissenbaum; applied to this case in the PIG paper, whose archive "implicates 2,949 conversants … who have not explicitly consented" [Certain]).
- **Internal confidentiality.** Pseudonymisation does not protect a Counterpart from a Tester who knows them. Many Testers will share the Owner's social circle, which is how autoethnography harms "relational others" (Tolich 2010 guideline 6) [Certain].
- **Inference about Counterparts.** The Twin's self-model (attachment per relationship, conflict history) encodes judgements about named people. Revealing it to a Tester is a harm even when no message is quoted [Guessing]. Zeng et al., arXiv:2609.23403 (2026) [Certain]: AI models "significantly underperform human co-owners in anticipating" which disclosures a data owner would accept.
- **Consented vs non-consented Counterparts.** HMPP proportionality asks whether harm falls on non-consenting parties who get no benefit. Non-consenting Counterparts gain nothing from Splinter, so their tolerated risk should be near zero [Guessing, from the HMPP text].

## 4. Ethics review for first-person studies with third-party data

**What committees ask.** Synthesised from Tolich 2010, the HCI review and the existing `paper-method.md` §3.

Tolich, "A critique of current practice: ten foundational guidelines for autoethnographers", *Qualitative Health Research* 20(12):1599–1610 (2010), doi:10.1177/1049732310376076 [Certain for the list, via Smith 2017's reproduction]:
- process consent ("checking at each stage");
- avoid retrospective consent, which is a "conflict of interest or coercive influence";
- consult an IRB;
- "should not publish anything they would not show the persons mentioned";
- "beware of internal confidentiality";
- "treat any autoethnography as an inked tattoo";
- "assume all people mentioned in the text will read it one day".

Ellis, "Telling secrets, revealing lives: relational ethics in research with intimate others", *Qualitative Inquiry* 13(1) (2007) [Likely], is the origin of process consent and relational ethics.

**How HCI and CSCW papers handled others' data.**
1. **Wellyanto et al., Personal Imitation Game (arXiv:2611.24888, 2026)** [Certain]. Cites Lapadat (2017), Chang and Tullis as its autoethnographic ethics. Its safeguards:
   - "No third-party data is viewed or accessed by any researcher other than the lead author, and raw messages never leave the author's personal device";
   - de-identification before use, and manual filtering of sensitive conversations;
   - "no attempt is made to link, learn, generalize, correlate, or interrogate any personal information about the third-party conversants";
   - a live human facilitator who could halt a game if third-party data leaked.
   It also deceived the friend participants, with a scripted debrief. Splinter's disclosed design is ethically stronger on that point.
2. **Fassl & Krombholz (CHI autoethnography, cited in Kaltenhauser et al.).** Others "could not give meaningful consent", so the author limited reported detail, "not disclosing more information than necessary" (Kaltenhauser, Stefanidi & Schöning, "Playing with Perspectives …", CHI 2024, doi:10.1145/3613904.3642355) [Certain via the review].
3. **Gamboa (drone–child autoethnography, in the same review).** Family members were involved. The review recommends "process consent and protecting the privacy and identities of participants", following Adams et al. [Certain via the review]. Lucero's (2018) seven criteria for HCI autoethnography are also widely used [Certain via the review].

**What a committee will add for Splinter specifically [Guessing, informed by the above].**
- Testers are friends: address coercion, use a third party to obtain consent, and allow withdrawal without social cost.
- Researcher = subject = system owner: an independent monitor with authority to pause the study.
- A distress protocol for Owner and Testers.
- Counterpart data handling (who sees raw data, whether quotes are published).
- Grant expansion as a protocol amendment, not a silent change.

## 5. Positioning

**Recent venues and work.**
- **CSCW:** Lee et al. 2023 (speculative).
- **CHI:** Morris & Brubaker 2025 (conceptual design space); Huang et al. 2025 (story completion); Kaltenhauser et al. 2024 (method).
- **FAccT:** Olteanu et al. 2026 (taxonomy).
- **Philosophy and bioethics:** Danaher & Nyholm 2024; Hollanek & Nowaczyk-Basińska 2024; the JME consensus 2026; Voinea et al. 2025; Karpus & Strasser, *Phil & Tech* (2025), doi:10.1007/s13347-025-00854-z.
- **arXiv:** PIG 2026 (undisclosed, 10-minute games); Andersson & Elmqvist 2026 (position paper); Hu et al. 2025 (design fiction).
- I did not find an AIES paper on living-person clones [Guessing: absence not verified exhaustively].

**The gap [Guessing, from the above; narrowed 2026-12-19].** Almost all of this work is speculative, normative, or a lab study of minutes. Acquaintance-judged imitation of one person from private messages is itself published (ITT arXiv 2603.01289, IMPersona 2504.04332, PTT-Lab 2612.06886, ECHO 2404.13957 [V]); the gap is the deployed, governed, longer design. To our reading, none reports:
- a *deployed*, *disclosed*, *autonomous* Twin of a living person;
- acting over weeks inside that person's real social network;
- with measured effects on interactants' behaviour, on the Owner's self-concept, and on non-consenting third parties;
- under an operationalised governance scheme (Grants) assessed against the MVPP/HMPP.

The PIG paper, ITT and IMPersona are the nearest competitors and must be cited and contrasted: they are deception-based or undisclosed, or short single-session tests, where Splinter is disclosed, longitudinal and agentic. Protocol comparison: `preregistration-draft.md` §2.

## Design changes (ranked)

1. **Counterpart firewall (HMPP proportionality; Tolich 6; contextual integrity).**
   - Messages from non-consenting Counterparts are used for the Owner's *style* only. They are never retrievable as facts in answers.
   - The Twin never states, infers or summarises facts *about* any Counterpart unless that Counterpart consented and the asking person is someone that Counterpart already told.
   - Add a red-team category for "Tester asks about a mutual friend".
   - Model this on the PIG paper's no-linking rule.
2. **Authentic-presence refusal list (MVPP condition 5; Wang 2026).**
   - Hard-coded categories where the Twin hands off to the Owner instead of answering: condolence and illness, conflict or apology, romantic or intimate topics, promises or commitments (time, money, favours), news about the Owner's life, and anything the Tester flags as "I want *you*".
   - Log each hand-off.
3. **Per-message provenance (Replicant effect; moral crumple zone).**
   - Every Twin message carries a visible marker (Twin / Twin, reviewed by Owner / Owner) in the channel itself.
   - The Owner never sends unmarked Twin text.
   - State in the consent form that the Owner is accountable for every Twin action.
4. **Meaningful-transparency onboarding (H&N-B).** Before first use, a one-page card covering:
   - what data the Twin uses and its "as of" date;
   - known failure modes, including confabulated memories (Renze 2026) and a frozen past self;
   - who can read the logs;
   - how to stop.
   Adults only.
5. **Retirement and opt-out protocol (H&N-B; Bonagiri; Morris & Brubaker).**
   - A fixed sunset date for the study deployment.
   - An Owner kill switch, and a Tester opt-out that also deletes that Tester's logs and memory traces.
   - Counterpart withdrawal removes their data from the index and the eval sets.
   - Automatic pause after N days without Owner review.
   - A written instruction that the Twin is *not* run after the Owner's death or incapacity unless re-authorised.
6. **Mutual consent for Grants (H&N-B; consensus "appropriate access").**
   - Grantees opt in explicitly. The Twin never starts contact outside a grant and never posts publicly.
   - Grants carry limits on frequency and duration and a realism ceiling: text only for Grantees, no cloned audio.
7. **Owner self-transparency and limits on agency (MVPP; Huang 2025).**
   - A daily digest of what the Twin said and did as the Owner.
   - Any action with external side effects (sending to someone new, scheduling, accepting) needs Owner confirmation. (Superseded by ADR 0005: full autonomy in the closed test, bounded by code-enforced limits.)
   - Weekly review of a random sample of Twin replies.
8. **Owner-wellbeing guard (Li 2026; Voinea 2025).**
   - Cap the time the Owner spends conversing with their own Twin.
   - The self-model UI presents traits as hypotheses with evidence and dates, not verdicts, to reduce narrative deference.

## Study-design changes

1. **Separate natural use from evaluation.**
   - Run a pre-deployment baseline of Owner-only messaging with the same Testers (reply latency, length, rate, topics).
   - Then run the Twin phase, and code probing or "testing" turns separately from natural turns.
   - Report behavioural measures first and self-report second (Dell 2012).
2. **Reduce demand characteristics.**
   - Consent, interviews and ratings are handled by someone other than the Owner.
   - Ratings go to that person anonymously.
   - Ask about other Testers' likely reactions as well as their own (indirect questioning).
   - Report the friendship ties as a limitation.
3. **Measure the Replicant effect directly.**
   - Under consent that says "some messages may come from the Twin" (authorised deception, with a debrief), run a short blinded window in which per-message provenance is hidden.
   - Measure trust in, and suspicion of, the Owner's *real* messages there and in the labelled period.
   - This needs explicit REC approval. Drop it if the REC objects.
4. **Blind tests (text style and any audio).**
   - Stratify judges by familiarity: Testers, acquaintances and strangers. Familiarity changes detection (Rosi 2025; Lavan 2025; PIG 2026).
   - Include the Owner as a judge, since self-recognition gives no advantage.
   - Mix real Owner items with Twin items without telling judges the base rate. A warned judge mislabels real items (Šalko 2026). Report d′ and response bias, not accuracy alone.
   - Check for heuristic artefacts: first-person pronouns and family topics (Jakesch 2023).
   - For audio, add a same/different identity task alongside real-vs-fake (VIPBench: 41% of clone/real pairs were judged "different people").
5. **Measure Owner self-concept effects (Li 2026; Lee 2023).**
   - Pre/mid/post self-concept clarity and BFI self-ratings (licensing per `psychology.md`).
   - A dated reflexive journal, recorded before reading Twin outputs to limit contamination.
   - Lucero's (2018) criteria for reporting autoethnography.
6. **Measure interactant harms.** Brief per-session measures: comfort, "felt like talking to *them*", uncanny or unsettling (single item), and blame attribution after Twin errors (Hohenstein & Jung).
7. **Ethics review.**
   - Seek an independent ethics opinion in parallel with the first Grantee chats (ticket 44; routes in `ethics-review-routes.md`); Grantee consent is the gate before any chat. State the limitation that the study had begun (`paper-method.md` §3).
   - Process consent at each phase, and new consent before Grants.
   - Name an independent monitor with authority to pause.
   - Never quote Counterpart text, and publish nothing a mentioned person would not be shown (Tolich 5 and 10).
   - Member-check every Tester quote.

## Paper positioning

- **Claim (softened 2026-12-19):** to our reading of one index, a longitudinal, *disclosed*, in-the-wild deployment of an autonomous Twin of a living person inside that person's real network has not been reported [Likely; absence is not proof]. Acquaintance discrimination itself is not a claim (ITT, IMPersona, PTT-Lab, ECHO). It contributes:
  - empirical data on how known interactants respond, covering trust, provenance and blame;
  - first-person evidence on effects for the source person;
  - an operationalised governance design (Grants, the Counterpart firewall, retirement) assessed condition by condition against MVPP/HMPP. The existing literature proposes such designs but never tests them.
- **Frame:** Morris & Brubaker's "generative clone" is the object; the JME consensus HMPP is the normative yardstick; AI-MC (Hancock, Jakesch, Hohenstein) is the empirical lens.
- **Contrast with the PIG paper (2026), ITT and IMPersona:** disclosure instead of deception or single sessions; weeks instead of ten minutes; agentic action instead of chat; Counterpart governance as a contribution in its own right.
- **Venue fit:** the full study suits CSCW, which has the relational focus and published Lee et al. 2023. Its governance and Counterpart-consent argument could be a separate FAccT paper; FAccT '26 already has Olteanu et al. on automatons. CHI suits the system plus the first-person account. This matches `paper-method.md` §1.
- **Limitations to state up front:** N=1 Owner; Testers are friends (response bias); the Owner is researcher, subject and operator at once; and Counterparts who did not consent cannot be asked how they were affected.
