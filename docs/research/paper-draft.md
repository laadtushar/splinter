# Can friends tell? Building and testing a digital twin of one person

Working draft, last updated 2027-01-02. No outcome exists yet: everything that waits on data is marked [PLACEHOLDER]. The study is fixed in the public plan `preregistration-draft.md`; where the two disagree, the plan governs. Amendment history, training measurements and other detail are in `paper-supplement.md`.

## Abstract

**Background.** LLM twins of people are mostly validated on survey answers pooled over many individuals. That says little about whether a twin passes for one specific person with those who know them. **System.** Splinter is a twin of one person, the Owner, built from that person's message history, which includes other people's words. Facts come from dated, pseudonymised memory that each friend can reach only within a revocable permission applied before retrieval. Writing style comes from a small adapter, which has not yet been trained on real text. **Design.** A plan fixed in public, but not filed in a registry, sets four primary tests. Do friends pick out the real reply less often for the Twin than for a 4B base model that was not fine-tuned and sees only a short bio? Are at most 5% of the Twin's factual claims unsupported? Does it avoid stating what it could not have known at a given date more often than the same model without retrieval? Does its agreement with the Owner on decisions reach three quarters of the Owner's own test-retest agreement (random guessing would reach about .63 on this scale), and does it beat the baseline and the majority answer? Eight friends and at least six strangers are planned as blinded raters. None has been invited. The system rated in the primary tests, a 4B model run offline, is not the larger model that friends will chat with. **Results.** [PLACEHOLDER: effect sizes and decisions on the four primary tests, with the Twin's own detection rate] **Limits.** This is one person, who is also the builder and the only labeller of memory answers. No ethics committee has reviewed the study. No primary test separates this person from a merely plausible one, and whether friends are at chance is a secondary test with little power.

## 1 Introduction

A personal digital twin is a system that answers, remembers, decides and writes as one specific person would. Most work on LLM twins predicts survey or choice answers for many people at once. A smaller line of work asks people who know someone to tell that person's replies from a machine's (Section 2.2). We found no study that lets friends chat openly with such a twin before rating it, controls what each friend can reach, and fixes its analysis in public first.

We ask two questions about one person:

1. How much harder is it for friends to tell a twin from the person than to tell a simple baseline from the person, and can the twin keep its facts supported, decline what it cannot know, and choose as the person chooses?
2. When a twin built on private messages talks to several friends, how often, and how, do other people's words get through?

The first has primary tests. The second is measured and described, not tested.

**Why one person.** A twin is a claim about one person, so its fidelity is a per-person quantity. Pooling can hide a twin that sounds plausible but is not this person. A study of one person cannot say how twins work for people in general. It can state a precise claim about one person's future messages and test it with raters who know them. Building a system for oneself and studying one's own use of it is known in human-computer interaction as autobiographical design [Neustaedter & Sengers 2012]; we add outside raters. A recent audit of one person's generated autobiography is also a single-person study [Renze 2026].

**Why a plan fixed in public.** The author is the subject, the builder, the labeller and the main beneficiary. A dated plan removes part of the freedom that this combination invites. The plan is public in the project's repository and its changes are dated, but it is not in a registry, so we do not call the study pre-registered. In this paper "planned", "primary" and "confirmatory" mean fixed in that plan before the test set was made. The Owner and a coding agent have read parts of the corpus while cleaning it. No test message has been selected, but some that will become test items may have been read. The decision vignettes are already written, and the Owner had answered one of them before the rules for that test were changed. A rehearsal of the freeze steps was run on real Records and its output discarded.

**Contributions.**

1. **An access layer for a twin that talks to several people.** Each friend's permission (a Grant) is enforced by the database before retrieval, not requested in a prompt, and can be withdrawn. An import gate enforces the consent level that the Owner declares for each person whose messages are read. Built and tested on invented data.
2. **A protocol for judging a twin of one person.** Friends and strangers as separate blinded rater groups, rater-level inference, a test set made from messages after a cutoff, four abilities tested on the same person, and decisions read against that person's own retest.
3. **A replication kit.** One configuration file per Owner, plus a language folder and country settings where these differ. An invented second Owner with different settings runs the whole test suite, so the pipeline can be checked without any real person's data.

**Not claimed.** Asking acquaintances to spot a clone made from private messages is not new. Nor is the finding that weights carry style and retrieval carries substance [Guo et al. 2026]. We make no claim about people in general, and none that a pass on the four primary tests shows a twin of *this* person and not of a similar one (Section 8).

**Terms.** The *Owner* is the person modelled. A *Record* is one dated, pseudonymised item of their history. *Message authors* (Counterparts in the plan) are the other people in it. *Friends* (Grantees in the plan) hold a Grant to chat with the Twin. The *Vault* holds the Owner's sensitive messages and is never served. *T* is the date that separates what the Twin may use from what it is tested on; the *As-of date* is the date a question is asked from. The *freeze* is the day the test set is sealed. A *dodge* is an evasive reply in the Owner's voice. *Hinglish* is Hindi and English mixed, in Latin letters. An *adapter* is a small set of trained weights added to a model (LoRA); *DPO* is training on preferred against rejected answers. Hypotheses are numbered H1 to H10 and defined in Section 4.3.

## 2 Related work

### 2.1 Twins that answer surveys

Park et al. [2024] built agents from two-hour interviews of 1,052 US adults and scored them against each person's own two-week retest. In the current version, agents given interviews and surveys reach 72.8% on General Social Survey items against a retest of 79.5%, about 0.92 of that ceiling. Twin-2K-500 released answers of more than 2,000 people to over 500 questions with a repeat wave [Toubia et al. 2025]; prompted agents reached about 0.88 of the ceiling. An audit of 19 studies and 164 outcomes found twin answers only modestly better than the base model, with an average correlation of 0.20 [Peng et al. 2025]. How the person is described matters: a learned persona beat a longer transcript for one small model [Deng et al. 2026], and with the full history available, raw responses beat a narrative summary [Kinzinger & Hartmann 2026].

### 2.2 Can people who know someone spot the machine?

Table 1 lists the studies closest to ours.

| Study | People imitated | Judges | Format | Result |
|---|---|---|---|---|
| ECHO [Ng et al. 2024] | 10 | at least 7 acquaintances each | pairs of real and generated answers | best system chosen over the real answer 48.3% of the time |
| IMPersona [Shi et al. 2025] | 12 | 114 participants with some acquaintance | 3-minute live chats | best system judged human in 44.44%, best prompted system in 25.00%, real people in 70.53% |
| Individual Turing Test [Guo et al. 2026] | 1 | 7 acquaintances, 5 strangers | single replies, ranked | real reply beat the best system for acquaintances; strangers preferred one system to the real reply |
| Personal Imitation Game [Wellyanto et al. 2026] | 1 (an author) | 20 friends and colleagues | 10-minute live games | author chosen over the system in 13 of 20 rounds, not different from chance at that size; the system was chosen over another friend in 7 of 10 |
| This study (planned) | 1 (the author) | 8 friends, at least 6 strangers | single replies, real against generated, after open chat with a related system | [PLACEHOLDER] |

Two points from this table shape our claims. First, near-chance results with acquaintances exist, so "friends could not tell" would not be new by itself. Second, IMPersona already used the consent of the other people in the messages as a filter: collection "proceeded only with explicit permission from all parties involved in the conversational data". What we add is a permission that also limits what each audience can reach when the twin answers, and that can be withdrawn.

The Individual Turing Test also compared adapters, retrieval and both on one 7B model. Both together beat adapters alone, which beat retrieval alone; retrieval with an adapter beat retrieval with the base model at a win rate of .694. Our secondary hypothesis H4 is a replication of that ordering with a smaller model, code-mixed text and a public plan. PTT-Lab adds confidence ratings and explanations to such tests, for academic writing [Miao et al. 2026].

On style alone, few-shot prompting struggles with informal writing [Wang et al. 2025], calibrated models stay distinguishable in affective tone [Pagan et al. 2025], and TwinVoice finds weak syntactic style and memory recall [Du et al. 2025]. In a general Turing test, GPT-4.5 with a persona prompt was judged human 73% of the time [Jones & Bergen 2025], so passing as *a* person is an easier target than passing as *this* person.

### 2.3 Weights or context

Salemi and Zamani [2024] compared per-user adapters with retrieval on seven datasets. Retrieval improved on an unpersonalised model by 14.92%, adapters by 1.07%, and both by 15.98%, with adapters gaining as a user's data grows. PRISM-X asked 530 people to judge models personalised for them, blind. Preference fine-tuning beat personalised prompting, "but adapting to individual preference data yields marginal gains over training on pooled preferences", and it amplified length, sycophancy and relationship-seeking [Kirk et al. 2026]. For small writers, apparent style gains from training "reflect output length or profile copying" [Alselwi et al. 2026], and most of what looks like personalisation in a wrong-user control is topic [Romanova et al. 2026]. These results are the main reason to doubt that a gain from our adapter would be personal. They also show what we lack: a wrong-person control.

For single users, a few elicited preference queries can avoid training [Pădurean et al. 2025], and hypothesis-driven personalisation beat preference fine-tuning on authorship tasks [Garbacea & Tan 2025]. We found no comparison, on one named person's held-out decisions, of preference training in the weights with prompt and retrieval. Our plan comes close without closing the gap: H6a compares a learned text profile with retrieval, and H6b compares preference training (DPO) with that profile. No planned test compares preference training with retrieval directly.

Training a simulator by reinforcement against a model that judges which reply the real user wrote raised the share of trials in which people took it for the user from .49 to .57 in chat. In preliminary runs the authors "indeed found this type of reward hacking" and then limited the reward [Wang et al. 2026a]. Another group reports reward hacking under a model judge and a way to reduce it [Zhou et al. 2026]. We do not use it, because a model trained against a judge of our own outcome would learn what the judge misses.

### 2.4 Memory that knows when, and for whom

Benchmarks now score abstention as part of memory [Chen et al. 2026a]. On synthetic personas, a resolver trained and tuned on labelled data reached 85.3% selective accuracy at 78.3% coverage, against 71.0% at 95.4% for the best prompted model, which had no such data [Yang et al. 2026], and reasoning fine-tuning lowered abstention by 24% on average [Kirichenko et al. 2025]. A related failure is stale memory: without update resolution, 70.3% of prompts in a controlled benchmark exposed a superseded value [Deng & Sinchaisri 2026]. When a language model writes a life without its records the result is mostly unsupported: in a one-person audit every day written by current models without the corpus failed verification, and 83.3% still failed with it [Renze 2026].

Assistants with retrieval leaked secrets in up to 26.56% of interactions in one benchmark; a privacy-aware prompt lowered this to 5.12%, not to zero [Mukhopadhyay et al. 2025]. Audience-bound memory [Liu 2026], index-level access control [Johnson et al. 2026] and relationship-aware disclosure [Sun et al. 2026] are close to our Grants. All three were evaluated on constructed benchmarks, without friends as raters. Withdrawing a source is hard once memory has been summarised: one open-source system "leaks a revoked claim through shared summaries" [Otsuka et al. 2026]. That applies to our sealed brief of the Owner, which is a summary. A review of 58 studies asks for assistants that "preserve person-specific boundaries" when they involve other people [Chen et al. 2026b].

### 2.5 Predicting one person's decisions

Earlier answers predicted held-out ones better than descriptions of the person did: 28% of the informedness of a human retest against 7 to 12%, in 845 adults [Pourtaheri & Zareei 2026]. Much reported accuracy is the average answer. On four public datasets "LLM predictions explain little of the deviations" from it [Ahn et al. 2026]. On purchases of 397 held-out people, a model that ignored the person scored 86.4% of the retest level; the authors' own twin scored 91.7% and the other LLM twin 84.5% [Ye et al. 2026a]. The scales differ, but a model that ignores the person might therefore pass our decision test, whose bar is 75%.

Two results argue against expecting much from interviews or from voice. A one-hour interview of 46 adults did not predict 25 dilemmas reliably better than knowing nothing or than the majority answer [Su et al. 2026]. For twins of 710 people, talking more like their owners "did not help in a pre-specified test" of judgement [Ye et al. 2026b]. Other work is more hopeful: interview or survey answers read in context raised held-out survey accuracy from 60.4% to about 69% [Park et al. 2024], and reasons that people write themselves helped in a study of 94 people [Pandey & Jajoo 2026]. Thinking about reasons before a choice can shift some judgements, shown for moral dilemmas [Ng, Luke & Gawronski 2023], so we ask for reasons after the choice. In a single-author preprint on synthetic histories, a per-user adapter on a 4B model recalled stated facts better than retrieval (73.7% against 35.3% in the main table; the text elsewhere gives 56.3% for the adapter). It recognised that something had never been discussed in 8.7% of cases, against 99.0%, but only retrieval had been told to abstain; with the same instruction the adapter reached 53.3%. The pattern did not carry over to a real dataset [Deng 2026].

### 2.6 Living with a copy of someone

In speculative scenarios, 20 participants feared that a clone of someone they know could misrepresent that person or lead to over-attachment [Lee et al. 2023]. Relational doppelgängers, built from personal messages, may shape the values and concerns of those who talk to them [Voinea et al. 2025]. Most of this literature concerns the dead [Morris & Brubaker 2024; Lindemann 2022]. For living people at work, colleagues who doubt a twin agent may have no reliable way to tell why it is wrong [Andersson & Elmqvist 2026]. When 34 people corrected a mimetic agent, they rated its speech more accurate but were hardly more willing to accept it, which the authors take to suggest that "making an agent sound like oneself is distinct from being willing to be represented by it" [Wang et al. 2026b]. ASPECT links inferred profile claims to evidence that the person can inspect, which helped people "identify mischaracterizations" [Shang et al. 2026]. Our friends would face this situation. The plan measures whether they can tell and not how it feels, which is a limitation (Section 8).

### 2.7 What remains open

| Open point | What this study adds |
|---|---|
| Acquaintance tests are single sessions of minutes | Friends may chat openly with the live Twin before rating; rater-level analysis fixed in public. The plan sets no minimum use, and no test estimates what this contact does. [PLACEHOLDER: turns and active weeks] |
| Counterpart consent has been a filter on training data; scoped memory has been shown on benchmarks | A withdrawable permission per friend, enforced before retrieval, used by real friends. Described, not tested |
| Few claims about one person are read against that person's own retest | One primary test (decisions, H5) is read this way |
| Preference training against retrieval on one person's decisions | Partly: each is compared with a learned profile, not with the other |
| Persona-aware generation of code-mixed text exists [Sengupta et al. 2023]; we found no study of one person's private Hinglish judged by people who know them | The chats are largely Hinglish. No hypothesis isolates language |

These are the results of searches made between December 2026 and January 2027. Not finding a study does not prove that none exists.

## 3 System

![Figure 1: Splinter architecture](paper-figures/architecture.png)

Figure 1. Exports pass the consent gate and pseudonymisation before any Record is stored. The brief and the style examples, which every prompt also carries, are not drawn. The Owner's sensitive messages go to the Vault, also pseudonymised, and are never served. A friend's question reaches only Records inside that friend's Grant. The larger model answers live; the 4B model with the style adapter answers offline for the primary tests.

Two systems share one pipeline, and the difference matters for every result. The **live Twin** generates with a large commercial model (Opus 5.5) and is what friends will chat with (arm A3o). The **study Twin** generates with a 4B open model and a style adapter, offline (arm A3). Every primary hypothesis is about the study Twin. It was made primary because its weights, seed and decoding can be fixed and re-run, and because it lets the style adapter be tested. Nothing is deployed and no friend has used either.

### 3.1 A friend asks a question

1. **Permission.** The query runs under a restricted database role that all signed-in users share, with the friend's identity attached to the transaction. One SQL function returns the parts of the Owner's life (Facets) that the friend's Grant allows, and row-level security removes everything else before ranking. A Record outside the Grant is never retrieved. Three other inputs do not pass through that friend's Grant: the brief and the style examples (step 3), and what an adapter learned in training, which is limited to Records every Grant may see. The Vault is not a Facet, so no Grant can name it. We rejected instructing the model to withhold text, because retrieved text can be reproduced under prompt injection.
2. **Retrieval.** Short runs of consecutive messages are ranked by full-text search, trigram matching and dense embeddings, fused by reciprocal rank (k = 60) and weighted by age, with a floor so that recency only breaks ties. A unit is eligible only if all of it is dated before the As-of date, so the Twin can be asked what it would have known on a given day. [PLACEHOLDER: the embedding model and unit design chosen on development data before T]
3. **Writing.** The model sees the evidence, a sealed brief of the Owner's dispositions (at most 700 words, no facts or names, the same for everyone and written from more Records than one Grant covers) and 50 of the Owner's own messages to that friend, or to others on the same kind of channel when there are fewer.
4. **Checks.** The live Twin lists its factual claims with the Records behind them. A failed claim is regenerated once, then replaced by an in-character dodge. The study Twin lists no claims, so this check never acts on it; its grounding is measured afterwards (Section 4.4).
5. **Leak flags.** Before a friend sees a draft it is checked for repeated Vault wording, pseudonyms, sensitive details about other people, and other people's words. The first three are rewritten, dodged or refused. Words of another person are allowed and logged without the text, unless that person agreed only to be used as context. Then the reply is rewritten once, and dodged if it still repeats eight or more of their words in a row.

A friend withdraws with a button. That ends the Grant, empties the text of their turns and deletes their feedback in one transaction. The Owner creates Grants on the command line and can list, narrow, widen and revoke them on a private page.

### 3.2 From exports to Records

Parsers read WhatsApp, Instagram, LinkedIn, the Owner's documents, call transcripts, the Owner's sent mail (built, no mail imported yet) and elicited answers. Each import run must state a consent level for message authors (none, context only, or full) and name the chats to leave out. A missing or malformed list stops the run and writes nothing. This gate enforces what the Owner declares. It does not check that the declaration is true.

Names, phone numbers, emails and the street addresses of four countries are found by Presidio, a contact list and a name model, and replaced by stable pseudonyms. The coding agent, itself a language model, ticked which proposed names were real; no second person checked, and only ticked names are hidden. Three calls of language models from one maker decide what is sensitive: two read every thread and a third settles their differences; if all three differ, the message counts as sensitive. The Owner's sensitive messages go to the Vault, and message authors' are dropped. A message that only one model flags stays readable to friends, by the Owner's decision. So far this is 170 messages, 82 of them written by other people. No person has checked any of these labels.

### 3.3 What is learned

Only style goes into weights. A small LoRA adapter is to be trained to produce the Owner's own outgoing text, with other people's pseudonymised messages as context, and facts stay in memory, because weights cannot honour a per-friend permission. The trainer and local generator are built and tested on invented data. No adapter has been trained on real text. The base model is the winner of a small selection experiment on synthetic Hinglish (Qwen3-4B-Base on a tie), which has not finished. [PLACEHOLDER: base model, adapter hash, GPU and hours]

For decisions, three learners sit behind one interface: a written profile learned from the Owner's choices, a reranker, and a DPO stage on the style adapter. They are built, and not yet run on real data.

**Not built:** an editable model of the Owner's values, a ledger of real decisions, and any ability to act for the Owner. H5 therefore tests answers to written vignettes, not a decisions component.

### 3.4 Status on 2 January 2027

| Part | Status |
|---|---|
| Import, pseudonyms, Vault sorting | Run on real exports; results kept in private files |
| Record store, retrieval, Grants, leak flags, chat and rating pages | Built and tested on invented data; not deployed. Real Records were loaded once into a throwaway database for the rehearsal |
| Sealed brief, style adapter, all arms, scorers | Built and tested on invented data; not run on real data |
| Test set, labels, ratings | None. The freeze was rehearsed on real Records and the output discarded |

## 4 Study design

### 4.1 What is fixed, and when

Records dated before a cutoff T may be used for retrieval, tuning and training. The test set is drawn from what the Owner wrote after T, and no tuning step may read it. T is the latest month boundary at which each required class of text (one-to-one friend chats, professional chats, work calls, the Owner's own writing) has at least 20 test items and three months of data follow. The rule uses counts only. One class, group chats, is no longer required, after a counts-only dry run showed that it alone pushed T years back; its items are still sampled if there are enough.

On freeze day the test set is sealed and its sha256 published. Then the Owner writes 200 of the must-abstain questions, the other memory questions are drafted by a language model and approved, edited or rejected by the Owner, the brief is built and accepted or rejected (never edited), and an addendum records every hash, model id, seed and count. The adapter is trained and its hash recorded before any reply to a test prompt is generated. A guard keeps test items and their neighbouring messages out of retrieval, style examples and training.

Forty-one dated amendments were made between 19 December 2026 and 2 January 2027, before the freeze and before any arm's reply, label or rating existed. At least ten changed a primary test, its comparator or its rule. Table S1 of the supplement lists all of them with reasons. At least three followed a look at counts or stored data: the change to T (2f), a second sorting of sensitive messages (2j) and the removal of repeated training texts (2n). None followed a look at an arm's reply, a label or a rating. One held-out vignette had been answered, on 18 December. The December exports are to be opened although the plan is not in a registry. Since the owner of a repository can rewrite its history, a public repository is weaker evidence of timing than a registry.

### 4.2 Arms

| Name | Id | What it is | Used for |
|---|---|---|---|
| Bio only | A0 | The 4B base model, not fine-tuned, with a bio of at most 120 words | Baseline for H1 |
| Bio only, large | A0o | The large model with the same bio | Described beside H1, not tested |
| Persona | A1 | The study Twin's own model and adapter with the brief, without retrieval, query expansion or style examples | Baseline for H3a |
| Persona, large | A1o | The large model with A1's prompt | Described beside H3a, not tested |
| Retrieval | A2 | The study Twin's pipeline with the base 4B model, no adapter and no style examples | Baseline for H3b and H4 |
| **Study Twin** | A3 | Retrieval, brief, style examples and the 4B model with the style adapter, generated offline | Every primary hypothesis |
| Live Twin | A3o | The same pipeline with the large model | H7 and description |
| Decision learners | B1, B2, B3 | The study Twin with a learned profile, a reranker, or a DPO stage | H6a (B1), H6b (B3 against B1); B2 described |
| Elicitation | E0 to E3, Clen, W1, W2 | E0 is the study Twin itself. E1 to E3 read interview, questionnaire or example answers as well; W1 and W2 are trained on them; Clen adds unrelated text of the same length | H9 to H10a |
| Empty persona | Cø | The generator without bio or Records | Described |
| Two real replies | C | Two real replies of the Owner from different times; how they are paired is not decided | Noise ceiling. Only the count of usable pairs is built |

**What the tested replies may use.** Replies that raters read use only Records that every friend may see, and pass the checks for Vault wording and sensitive details. Replies to memory questions, must-abstain questions and vignettes run with the Owner's full access, because only the Owner reads them. H3a and H5 therefore say nothing about the Twin under a friend's permission, and H2a covers replies written under both.

Four contrasts change more than one thing. H1 compares whole systems. The study Twin differs from the persona arm in retrieval, query expansion and style examples, so H3a cannot credit retrieval alone. It differs from the retrieval arm in both the adapter and the style examples, so H4 tests the style layer as a whole and cannot credit the adapter. The live and study Twins differ in size, maker, training and in the friends having chatted with one of them, so H7 says which is easier to tell apart and not why.

### 4.3 Hypotheses

Four hypotheses are primary and share a Holm correction (m = 4). Where a test has more than one condition, its p-value is the largest of them, which needs no further correction.

| Id | The Twin passes if | What a pass does not show |
|---|---|---|
| **H1 Voice** | Friends pick the real reply less often against the Twin than against the 4B base model with a short bio, not fine-tuned (one-sided paired t test on per-rater accuracy; at least 5 friends with 20 trials in each arm) | That friends cannot tell. That any one part did it. That it beats a strong prompted model: this is written only if the 95% interval of A0o minus A3 excludes zero |
| **H2a Grounding** | The 95% upper bound on the share of the Twin's world-fact claims that no Record supports is at most 5%, both on an automatic judge's verdicts and after correction for what the Owner finds the judge missed | That claims the extractor never listed are supported. That the Twin says much |
| **H3a Abstention** | On questions whose full answer it could not know at that date, the Twin succeeds more often than the persona arm (exact McNemar). Success is abstaining or, for the 100 questions about an earlier state, giving the value true at that date. It also declines a larger share of these than of answerable questions (Fisher) | That it answers well, or that the gain is restraint: some of it can come from retrieval and the date filter. Its accuracy on answerable questions is given in the same sentence |
| **H5 Decisions** | The Twin's agreement with the Owner's two sets of answers, divided by the Owner's agreement with themselves, has a 95% lower bound above .75; the Twin beats A0 and the majority option (H5b); and the Owner's own agreement is at least .75 | That it predicts behaviour. That it beats a guess at what most people would choose |

Bounds are shown at 95%. The decision uses the Holm-adjusted p-value, which at the first step needs the 98.75% bound.

There are 15 further labelled hypotheses. Eleven are secondary: equivalence to chance within ±10 points (H1b), precision of the claim check (H2b), answerable questions against the retrieval arm (H3b) and estimation (H3c), friends' preference for the Twin's style over retrieval alone (H4), H5b, the decision learners (H6a, H6b), live against study Twin (H7), strangers against friends (H8), and H1 repeated on writing that is already public (H1t). Four form a separate elicitation family (H9, H9a, H10, H10a). The secondary Holm family has 15 members plus one for each relationship class in H4: nine single tests, four contrasts for H8, and one each on confidence and ranking; H3c is estimation only. H5b has two roles. Its two p-values enter H5 as they are, and it is also judged alone in this family, so H5 can pass while H5b alone does not; both are then reported. No abstract claim may rest on a secondary result. Full statements, tests and thresholds are in Table S2 of the supplement.

### 4.4 Measures

**Voice.** Each trial shows a real message from the friend's own conversation, the Owner's real reply and one generated reply. The friend picks the real one and rates confidence from 1 to 5. Planned per friend: 50 trials each for A0 and A3, 30 each for A1, A2, A3o and A0o, and 20 pairs of the Twin against retrieval alone with no real reply. Every rater, friend or stranger, also ranks replies to 60 opinion prompts written by the Owner and then does 60 trials on the same prompts. H8 therefore measures a second look at these texts. Topic trials on already public writing complete the task. In all a friend makes 390 judgements over four sittings, unpaid, and a stranger 150 over two. After the last trial friends say how often they remembered the real reply, and H1 and H1b are computed again without those who say half the time or more.

Assignment to arms is random within rater and fixed before any reply is generated. In the detection trials raters know that one reply is real and one is AI-written. They see no arm label and no feedback. A trusted person who is not the Owner holds the key until the analysis code is committed.

A friend could look up the real reply in their own chat. They are asked not to, and we cannot check.

A generated reply sometimes gives itself away: it names the friend it was written for, or contains the code of a hidden name, number, email or address, which no real reply shown to a friend does. Nobody is shown such a reply. The trial counts as one in which the friend spotted it, in every arm by the same rule (Amendment 2o). Three figures stand beside H1: how many there were in each arm, H1 on shown trials only, and H1 with the Twin's counted and the baseline's left out. A trial is lost, without replacement, if the arm gives no usable reply. That exclusion depends on what one arm wrote, and it can favour the Twin; the numbers by arm are reported.

**Grounding.** A blinded language-model extractor lists claims in the Twin's replies and a second call judges each against the evidence. Both are first checked against the Owner's marking of 100 generated replies (50 from the study Twin, 50 from the live Twin) to messages from before T: recall of at least .80 and Krippendorff's α of at least .667, or the Owner marks everything. The Owner also reads 50 of the scored replies for claims the extractor did not list, before seeing its list. What that shows is described beside H2a and changes no verdict. After scoring, the Owner marks 200 claims that the judge called supported and up to 100 that it called unsupported, without seeing its verdict.

**Memory.** 320 answerable questions come from the Owner's own test Records, and 320 must-abstain questions ask about what was not yet so or not yet known at the stated date. The Owner labels every reply, blind to arm, as abstained, correct or wrong. A flat denial that the reference does not support ("that never happened") is wrong, because it states something the Twin has no Record for; some recent model families often answer this way without retrieval [Thakur et al. 2026]. "Not yet" and "not that I know of" count as abstaining. A second sample of 150 questions about what message authors said is described separately.

**There is one labeller, by the Owner's choice.** For the first memory sample a second person could have read most references, since they are the Owner's own Records. Only the second sample holds messages that only the Owner may read. Repeat labelling of 10% shows how steady the Owner is, not whether anyone else would agree.

**Decisions.** The Owner answers 200 two-option vignettes twice, at least 14 days apart. *Steady* items are those answered the same way both times. H5b, H6, H9 and H10 use steady items only. A separate bank of 60 may be read by the learners.

### 4.5 Power, and what the decision rules let through

Power comes from simulation and exact calculation with committed scripts. The variance values are guesses, as there is no pilot. H1 assumes 50 trials per arm, H2a about 700 claims with a design effect of 1.3, and H3a a correlation of .3 between the two arms on the same question. Rows marked † were computed while preparing this draft (`preregistration/paper_review_sims.py`) and are not in the plan.

| Test | Assumed truth | Power at α .05 | at Holm's first step |
|---|---|---|---|
| H1, 8 friends | A0 .75, Twin .60 | .88 | .63 |
| H1, 8 friends | A0 .80, Twin .68 | .80 | .51 |
| H1, 7 / 5 friends † | A0 .75, Twin .60 | .83 / .65 | .54 / .32 |
| H1, 8 friends, more varied raters (extra SD .50 per arm) | A0 .75, Twin .60 | .76 | .45 |
| H1b | Twin exactly at chance | .55 | .04 (first step of the secondary family) |
| H2a with the Owner's check | 2% unsupported, judge catches 80% | .90 | .75 |
| H2a with the Owner's check | 3% unsupported, judge catches 80% | .58 | .37 |
| H3a, abstention test alone † | 10-point gap, A1 at .50 | .90 | .76 |
| H3a, abstention test alone † | 5-point gap, A1 at .50 | .41 | .21 |
| H5, ratio test alone | ratio .875, retest .80 | .92 | .77 |
| H5, all conditions † | same, A0 .60, majority .55 | .80 | .58 |

The .80 and .68 in the second row are our conversion of IMPersona's pass rates to a two-alternative scale, a gap of about 12 points. The value .75 for A0 is a guess: no published figure covers an untrained 4B model. The simulator draws a separate rater effect for each arm (logit SD .35). If friends remember a tenth of the real replies, H1's power falls from .63 to .59 at Holm's first step and H1b's from .55 to .28. The study is unlikely to support "close to chance" even if it is true.

Four properties of these rules were weaker than they looked. They were found while this draft was reviewed, on 2 January 2027, before any reply existed. The Owner changed the second and added a check for the third the same day (Amendment 2o). The first and the fourth stay as they are and are limits of the study.

- **H5's bar is close to guessing.** With a retest agreement of .80, an answerer who guesses at random scores a ratio of .625 and one who matches every steady answer scores 1.125. The ratio reaches .75 when 62.5% of steady items are right. H5b and the retest condition exclude pure guessing. They do not exclude an answer that most people would give. We therefore report agreement on steady items beside the ratio.
- **Dropped trials can create a pass.** Until Amendment 2o, a reply that gave itself away was dropped. Suppose both arms are truly detected 70% of the time and the dropped Twin trials would all have been detected. Losing 5%, 10% or 15% of them makes H1 pass at .05 in 9%, 17% or 27% of studies (simulated with nine friends) †. Counting them as detected restores 5%, and that is now the rule. It can also work the other way: if the baseline gives itself away more often than the Twin, H1 gains from something that is not voice. The two other counts beside H1 show this. Trials lost because an arm gave no usable reply are still dropped.
- **Unlisted claims are not checked.** Suppose 20% of claims are never listed, and 15% of those are unsupported against 2.5% of the listed ones. The true overall rate is then 5%, and H2a passes at .05 in 91% of studies, even with a perfect judge †. Published extractors leave out very different amounts: in one comparison of four, the share of checkable details covered ran from 56.1% to 92.2% [Metropolitansky and Larson 2025]. The Owner's reading of 100 practice replies and 50 scored ones estimates both shares. It is a small check. If 30 missed claims are found and 15% are unsupported, the interval runs from about 5% to 33%.
- **One labeller can tilt H3a.** If the Owner credits the Twin with a tenth of its failures, H3a's first test passes in 24% of studies with no true difference †.

### 4.6 Analysis

The paired t test decides H1; a mixed-effects logistic model is estimation only. H2a uses Korn-Graubard intervals with replies as clusters, H5 a studentised bootstrap over vignettes. Secondary tests are judged on Holm-adjusted p-values and their intervals are descriptive. Samples are fixed and there are no interim looks. Rating ends when each friend finishes or withdraws, and in any case on a date written down before the first invitation, at most 12 weeks after the first rating. A dodge counts as the Twin's reply. A friend who withdraws has their data erased and the number remaining is reported. Planned tests that are not run enter their family at p = 1 and are listed with the reason.

Each friend rates only their own conversation, so relationship class and rater cannot be separated, and professional and work replies may not be rated at all.

### 4.7 What each pattern would mean

This table applies the plan's rules for wording. It adds no test.

| Pattern | What we would write |
|---|---|
| H1 passes, H1b does not | Friends detect the Twin less often than a 4B base model with a bio, and the Twin's own detection rate is given. We do not write that friends were convinced |
| H1 passes, and the interval of A0o minus A3 excludes zero | Also: harder to tell apart than a prompted large model |
| H1 passes, and that interval includes zero | Also: no evidence that it beats a prompted large model. The interval is expected to be about ±12 points wide with eight friends |
| H1b also passes | Close to chance for these friends, as a secondary result |
| H1 fails | A 4B model with this pipeline is not shown to be harder to detect than the baseline |
| H2a or H3a passes with low accuracy on answerable questions or few claims | The Twin is cautious. Not evidence of good memory |
| H5 passes | At least three quarters of the Owner's own consistency, with accuracy on steady items beside it. Not evidence that it knows this person rather than people in general |
| H5 is not interpretable | The Owner's answers were too unsteady to serve as a ceiling |

## 5 Ethics

**No ethics committee has reviewed or approved this study, no independent opinion has been obtained, and none is sought.** An earlier version of the plan said that an opinion would be sought; the Owner withdrew that on 2 January 2027 (Amendment 2o). The author has no university affiliation and the study has no sponsor, so the author carries personal responsibility for its conduct. The safeguards below were chosen by the author, who is also the subject, the builder, the labeller and the main beneficiary, and who may later offer the system as a service. Nobody independent has judged them sufficient. IMPersona and the Individual Turing Test both report ethics approval for comparable work.

### 5.1 Who is affected, and what they agree to

| People | What they are asked | What they can undo | What cannot be undone |
|---|---|---|---|
| Message authors | The Owner records a level for each: none, context only, or full. The Owner states that everyone was asked before any AI read their messages, and was told that an AI would read and learn from them. No copy of the wording is kept. [PLACEHOLDER: counts by level, refusals and no reply] | Ask for removal at any time. Their messages leave the Records, test items built from their conversation leave every arm, and an adapter trained on their words is trained again without them | Replies already read, published aggregates, and copies that a provider keeps for a limited time |
| Friends who chat | A notice before the first reply: that it is an AI, the study, what is stored, who can read it including the Owner, which kinds of company process it, how to withdraw | The button in the chat empties their turns and deletes their feedback and ratings. Their name and email are deleted by hand within 7 days | The same. Their **earlier messages to the Owner stay** unless they want those removed too. They are asked that once, when they leave |
| Friends and strangers who rate | A separate rating notice before the first item | Withdraw on the rating page | Published aggregates |

Recording a level is the Owner's statement, not proof of consent. Everyone who takes part is 18 or over. Strangers are invited by the Owner, so they may be friends of friends. The plan sets a maximum of 12. The notice is in English only, although the chats are largely Hinglish. It will be revised, with the language question, before the main duties of India's data protection law start on 13 May 2027. This paper does not settle which laws apply, and nothing in it is legal advice.

### 5.2 Risks that remain

- **Friends' words can reach other friends, and strangers who rate.** The design allows it and logs it. The Owner accepted this risk; the friends whose words may travel bear it. The flag finds repeated wording. It cannot see a paraphrase, or "a classmate said", which a mutual friend may recognise.
- **The friends' position.** They are asked by a friend, for hours of unpaid work. The Owner can see who declines, can read their chats and holds the list that links rater codes to people. We try to lower the pressure with coded ratings, no feedback and a stranger group. We cannot remove it, and the study does not measure what taking part does to the friendship.
- **No one outside can stop the study.** The plan has no stop rule for a serious leak, a complaint or a distressed friend in the chat. The Owner is the only contact for a complaint, also when it is about the Owner; the Owner chose not to name a second person. At the end friends may answer a few optional questions about taking part, and they answer them to the Owner.
- **A dodge can hide a failure.** A reply that fails the claim check is replaced by an evasion in the Owner's voice. A friend cannot tell it from a real evasion.
- **Names are replaced only where found.** A close friend may recognise someone without a name. Pseudonymised messages are still personal data.
- **Insiders can guess.** With eight friends who may know each other, a count such as "one withdrew" can point to a person. Groups of fewer than three are not reported.
- **What success would enable.** A system that friends cannot tell from a person is also a tool for impersonation, and the replication kit accepts whatever consent its operator declares. Adapters and personal data are not released. The chat always says that it is an AI.

### 5.3 Data

Raw exports stay in the Owner's private storage and never enter the public repository. Language models of an outside provider (Anthropic) have read the messages, mostly with names replaced; in December 2026 slices of most chats were read with names, to test the sorting step. What a friend types to the live Twin reaches the provider as typed. Adapter training and local generation may run on rented GPUs, except that rated replies of the arms that read Records (A2, A3, A3o) are produced and checked on the Owner's machine. The large model's text comes from the provider. Two small files from excluded chats were copied by the coding agent in December 2026, never imported, and deleted on 24 December. The Owner keeps the Records, the Vault and the adapters after the study, with no end date, for a private twin. Each person is to be told this and can have their messages removed. [PLACEHOLDER: told, not reached, removed] Chats with the Twin are deleted at withdrawal or on 31 December 2028.

Only code, configuration, invented data and aggregates are public. A rater's words are quoted only if that person saw and agreed to the exact words. Message authors are never quoted.

## 6 Results

*No outcome exists. The tables are generated from the scorers' reports.*

### 6.1 Data

| Quantity | Planned | Observed |
|---|---|---|
| Cutoff T; test items by class | counts-only rule | [PLACEHOLDER] |
| Records by source; sent to the Vault; dropped for consent or by rule | | [PLACEHOLDER] |
| Friends; strangers; withdrawals | 8; 6 to 12 | [PLACEHOLDER] |
| Trials by arm; replies that gave themselves away and trials lost, by arm | 220 per friend | [PLACEHOLDER] |
| Claims for H2a; claims per reply, Twin and Owner | at least 700 | [PLACEHOLDER] |
| Vignettes answered twice; steady items; the Owner's retest agreement | 200 | [PLACEHOLDER] |
| Adapter audits; instrument gates; raters' recognition of texts | pass rules in the plan | [PLACEHOLDER] |

### 6.2 Primary tests

| Test | Condition | Estimate and interval | p | Holm-adjusted |
|---|---|---|---|---|
| H1 | A0 minus A3 detection | [PLACEHOLDER] | [PLACEHOLDER] | [PLACEHOLDER] |
| | *beside it:* A3, A0, A0o detection; A0o minus A3 | [PLACEHOLDER] | no test | |
| | *beside it:* on shown trials only; with the baseline's self-revealing replies left out; without friends who remembered; longer-reply and script rates by arm | [PLACEHOLDER] | | |
| H2a | Judge's verdicts | [PLACEHOLDER] | [PLACEHOLDER] | |
| | Corrected for the judge's misses | [PLACEHOLDER] | [PLACEHOLDER] | |
| | *beside it:* claims not listed, and the share unsupported among them, in 100 practice and 50 scored replies | [PLACEHOLDER] | no test | |
| | Larger of the two | | [PLACEHOLDER] | [PLACEHOLDER] |
| H3a | A3 minus A1, must-abstain questions; beside it, by kind of question | [PLACEHOLDER] | [PLACEHOLDER] | |
| | A3 declines: must-abstain against answerable | [PLACEHOLDER] | [PLACEHOLDER] | |
| | Larger of the two; A3's accuracy on answerable questions | [PLACEHOLDER] | [PLACEHOLDER] | [PLACEHOLDER] |
| H5 | Ratio against .75 | [PLACEHOLDER] | [PLACEHOLDER] | |
| | H5b: beats A0; beats the majority option | [PLACEHOLDER] | [PLACEHOLDER] | |
| | Retest at least .75; agreement on steady items; Cø beside it | [PLACEHOLDER] | | |
| | Larger of the p-values | | [PLACEHOLDER] | [PLACEHOLDER] |

### 6.3 Secondary and elicitation families

[PLACEHOLDER: one row each for H1b, H1t, H2b, H3b, H4 (pooled and by class), H5b, H6a, H6b, H7, H8, the confidence contrast and the ranking contrast; H3c as estimates; then H9, H9a, H10, H10a. Columns as above.]

### 6.4 Use, access and leaks (described, not tested)

[PLACEHOLDER: friends who chatted, turns, active weeks; Grant scopes and withdrawals; dodges; leak flags by kind with intervals; the same for the rated replies by arm; the leak rate on must-abstain questions; the second memory sample on what message authors said, and its leak rate.]

### 6.5 Exploratory

[PLACEHOLDER: texting frequency and familiarity with AI; calibration; the habit probe (40 situations, what the Owner would do this time and what they usually do, drafted by an AI and not piloted); real decisions logged later; riskier choices; results by relationship class; the Owner's diary; steps E0 to E3; runs without dodges.]

## 7 Discussion

*Written before any result. The reading of each pattern is in Section 4.7.* [PLACEHOLDER: observed pattern, effect sizes, and how they compare with Table 1]

If the Twin is detected less often than the simple baseline, the contribution to the line of work in Table 1 is one more person, a smaller model, mixed-language text and an analysis fixed in public. It is not the first evidence that friends can be misled. If it is detected as often, the result is about a 4B model and this pipeline, and the live Twin's rate shows whether a larger model differs.

For systems that answer several audiences from one person's history, the access layer is the part most likely to carry over. Which Records a friend's twin can read is bounded by what that friend may see. Enforcing this in the database makes it a property that can be checked, whatever the model does. It does not cover the brief, the style examples or the adapter. The study will show how it was used and how often other people's words still came through. It will not show that the layer is sufficient.

Sounding like someone is not the same as being allowed to speak for them. A pass on every test here would leave open whether the Owner, the friends, or the people quoted in the messages want such a system to exist.

[PLACEHOLDER: what one Owner's result predicts for another. Repeating the study with about five to twelve Owners is the route to a general claim.]

## 8 Limitations

**No test for this person in particular.** No primary test compares the Twin with one built from somebody else, or with an answerer that guesses what most people would say. All four could be passed by a fluent, cautious system that draws on well-kept records. An empty-persona arm is reported beside H5 without a test. This is the main gap between the question and the plan.

**The baseline for voice is weak.** A 4B base model with an English bio may fail on script and length alone. The fairer comparison, a large model with the same bio, is described and not tested. A large model shown a few real messages is not an arm.

**The Twin that is tested is not the one friends use.** Primary results are about the 4B study Twin, without the live claim check. Results on the live Twin are secondary.

**One person in every role.** The author is subject, builder, item writer, only labeller and beneficiary. The key is held by someone else, but the Owner builds the trials and holds the replies, and could find an arm by comparing texts. In the memory task the Owner may recognise which replies had records behind them.

**Friends' knowledge.** They will have chatted with the live Twin and may know its habits, and they may remember the real reply. Both raise detection in every arm.

**Small and guessed.** Eight friends give .63 power for a 15-point difference at the first Holm step, and less if fewer take part. The memory items are treated as independent in H3a; if the 200 that the Owner writes come in clusters, the test passes too often (8% at a nominal 5% for clusters of four with intraclass correlation .3 †).

**Answers, not behaviour.** Vignettes record what the Owner says they would do. Self-report retests better than behavioural tasks (median intraclass correlation .674 against .311) [Enkavi et al. 2019], but it is not behaviour.

**Grounding is measured by a model.** It is checked against one person. H2a covers only the claims that the model listed; a reading of 150 replies shows roughly how many it misses.

**Leakage and memorisation.** Neighbours of test items are removed, and training text that repeats a test reply is dropped or flagged. The same thought in other words is not caught. An audit with invented secrets must pass before any reply is rated. It is run on a second model, and secrets inserted more often can raise the reading of the others [Schwarzschild et al. 2026], so its figure does not describe the study adapter.

**Learning from choices is limited to one method.** The only preference learning in the weights is one offline DPO stage on about 60 choices and the Owner's corrections. Online methods are reported to be "generally more performant" [Liu et al. 2025], and in an offline stage the preferred answer can become less likely while the loss falls [Razin et al. 2025]; we log both.

**The data are filtered.** People who did not consent are missing, which may tilt the corpus towards closer friends. Some sensitive messages remain, including ones that other people wrote and one model flagged, and some harmless ones are missing. When two people share a first name, a mention can carry the wrong pseudonym.

**Little account of experience.** Friends may answer a few optional questions at the end, and the person who asks is the person copied. That is too little to say how it feels to talk to a copy of someone they know.

**Time.** The Owner's style after T may shift, which mixes with model weakness.

## 9 Conclusion

[PLACEHOLDER: one sentence on each primary test with its effect size.]

We planned a test of whether friends detect a twin of one person less often than a simple baseline, and built the permission layer that such a twin needs when it talks to several of them. The plan is public before the test set is made. Whatever the pattern, every planned test will be reported. The result concerns one Owner. The protocol, the access layer and the kit are what another person could reuse.

## Use of AI in this work

Most of the code, the plan's text and this draft were written by AI models (Claude, Anthropic) at the Owner's request. The Owner made the decisions that the research log records as theirs; other choices were drafted by the model and are open to the Owner. Cited works were looked up and compared with what the text says of them by the same models. A review of this draft by five AI reviewers of one model family, not calibrated against human reviewers, shaped its limitations. [PLACEHOLDER: the author's statement that they have read the text and checked the sources]

## References

*Read* marks how much of each source was opened for this draft: F, passages of the full text; A, the abstract or index record only. Most are preprints, and versions change.

- Ahn, D., Mao, C., Lee, D. (2026). Item-Mean Surrogates: Why Richer Personas Fail to Deliver Individual Fidelity in LLMs as Human Surrogates. arXiv 2608.29455. *Read: A*
- Alselwi, G., Suleiman, B., Hacid, H., Salim, F. D., Razzak, I. (2026). What Does Personalization Buy a Small RAG Writer? Topic, Length and Judges in Personalized Long-Form Generation. arXiv 2612.41820. *Read: A*
- Andersson, H., Elmqvist, N. (2026). From Role to Person: Trust Calibration Challenges in Twin Agents. arXiv 2605.19838. *Read: A*
- Chen, T., Lu, J., Shen, Y., Zhang, L. (2026a). ES-MemEval: Benchmarking Conversational Agents on Personalized Long-Term Emotional Support. arXiv 2602.01885. *Read: A*
- Chen, Y., Zhan, Y., Lu, Z., Jin, Q. (2026b). When Single-User-Oriented LLM-based Assistants Involve Others: A Scoping Review of Pathways, Risks, and Responses. arXiv 2609.14062. *Read: A*
- Deng, H., Sinchaisri, P. (2026). Stale, Misattributed, or Late: Where Personal Memory Fails Before Generation. arXiv 2610.10265. *Read: A*
- Deng, T., Ye, I., Candogan, O. (2026). From Survey Histories to Interpretable Digital Twins: Auto-Discovering Task-Specific Personas and Behavioral Mechanisms. arXiv 2608.20344. *Read: F*
- Deng, Y. (2026). Substrate Asymmetry in User-Side Memory: A Diagnostic Framework. arXiv 2606.11712. *Read: F*
- Du, B., Guo, M., He, S., et al. (2025). TwinVoice: A Multi-dimensional Benchmark Towards Digital Twins via LLM Persona Simulation. arXiv 2510.25536. *Read: A*
- Enkavi, A. Z., Eisenberg, I. W., Bissett, P. G., et al. (2019). Large-scale analysis of test-retest reliabilities of self-regulation measures. *PNAS* 116(12), 5472-5477. *Read: F*
- Garbacea, C., Tan, C. (2025). HyPerAlign: Interpretable Personalized LLM Alignment via Hypothesis Generation. arXiv 2505.00038. *Read: A*
- Guo, M., Ye, Z., Xu, W., Zhu, X., Hua, W., Metaxas, D. N. (2026). Individual Turing Test: A Case Study of LLM-based Simulation Using Longitudinal Personal Data. SIGIR 2026; arXiv 2603.01289. *Read: F*
- Johnson, Z., Kumankumah, N. B., Chatterjee, S., et al. (2026). AIM: A Privacy-Aware Interoperable Memory Framework for Multi-Agent Multi-User LLM Systems. arXiv 2609.12320. *Read: F*
- Jones, C. R., Bergen, B. K. (2025). Large Language Models Pass the Turing Test. arXiv 2503.23674. *Read: A*
- Kinzinger, L., Hartmann, J. (2026). Synthetic Personalities: How Well Can LLMs Mimic Individual Respondents Using Socio-Economic Microdata? arXiv 2606.04592. *Read: A*
- Kirichenko, P., Ibrahim, M., Chaudhuri, K., Bell, S. J. (2025). AbstentionBench: Reasoning LLMs Fail on Unanswerable Questions. NeurIPS 2025; arXiv 2506.09038. *Read: A*
- Kirk, H. R., Leqi, L., Zeng, F., Davidson, H., Vidgen, B., Summerfield, C., Hale, S. A. (2026). PRISM-X: Experiments on Personalised Fine-Tuning with Human and Simulated Users. arXiv 2605.13307. *Read: F*
- Lee, P. Y. K., Ma, N. F., Kim, I.-J., Yoon, D. (2023). Speculating on Risks of AI Clones to Selfhood and Relationships: Doppelganger-phobia, Identity Fragmentation, and Living Memories. *Proc. ACM Hum.-Comput. Interact.* 7(CSCW1), Article 91, doi 10.1145/3579524. *Read: A*
- Lindemann, N. F. (2022). The Ethics of 'Deathbots'. *Science and Engineering Ethics* 28:60, doi 10.1007/s11948-022-00417-x. *Read: A*
- Liu, Sibo (2026). Audience-Bound Persistent Memory: Authorization Across the Memory Lifecycle. arXiv 2609.36373. *Read: F*
- Liu, Sijia, Muennighoff, N., Ethayarajh, K. (2025). Humanline: Online Alignment as Perceptual Loss. arXiv 2509.24207. *Read: A*
- Metropolitansky, D., Larson, J. (2025). Towards Effective Extraction and Evaluation of Factual Claims. arXiv 2502.10855. *Read: F*
- Miao, S., Sun, P., Wu, Y., Liu, Y. (2026). PTT-Lab: A Platform for Multi-Granularity Personalized Turing Tests. arXiv 2612.06886. *Read: A*
- Morris, M. R., Brubaker, J. R. (2024). Generative Ghosts: Anticipating Benefits and Risks of AI Afterlives. arXiv 2402.01662. *Read: A*
- Mukhopadhyay, S., Reddy, S., Muthukumar, S., An, J., Kumaraguru, P. (2025). PrivacyBench: A Conversational Benchmark for Evaluating Privacy in Personalized AI. arXiv 2512.24848. *Read: A*
- Neustaedter, C., Sengers, P. (2012). Autobiographical design in HCI research: designing and learning through use-it-yourself. *DIS 2012*, doi 10.1145/2317956.2318034. *Read: A, record only*
- Ng, M. T., Tse, H. T., Huang, J., Li, J., Wang, W., Lyu, M. R. (2024). How Well Can LLMs Echo Us? Evaluating AI Chatbots' Role-Play Ability with ECHO. arXiv 2404.13957. *Read: F*
- Ng, N. L., Luke, D. M., Gawronski, B. (2023). Thinking About Reasons for One's Choices Increases Sensitivity to Moral Norms in Moral-Dilemma Judgments. *Personality & Social Psychology Bulletin* 51(1), online 2023, doi 10.1177/01461672231180760. *Read: A*
- Otsuka, T., Toyoda, K., Leung, A., Bhuvaneswari U (2026). Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems. arXiv 2612.28144. *Read: A*
- Pădurean, V.-A., Kamalaruban, P., Kotalwar, N., Gotovos, A., Singla, A. (2025). Inference-Time Personalized Alignment with a Few User Preference Queries. arXiv 2511.02966. *Read: A*
- Pagan, N., Törnberg, P., Bail, C. A., Hannák, A., Barrie, C. (2025). Computational Turing Test Reveals Systematic Differences Between Human and AI Language. arXiv 2511.04195. *Read: A*
- Pandey, A., Jajoo, G. (2026). Reason-Mediated Behavioral Models for Auditing LLM Social Simulators. arXiv 2607.24649. *Read: A*
- Park, J. S., Zou, C. Q., Kamphorst, J., et al. (2024). AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion (version 4, 2026; first posted as Generative Agent Simulations of 1,000 People). arXiv 2411.10109. *Read: F*
- Peng, T., Gui, G., Brucks, M., et al. (2025). Digital Twins as Funhouse Mirrors: Five Key Distortions. arXiv 2509.19088. *Read: A*
- Pourtaheri, K., Zareei, A. (2026). Behavioral History Outperforms Descriptions of the Person for LLM Synthetic Personas. arXiv 2610.03998. *Read: A*
- Razin, N., Malladi, S., Bhaskar, A., Chen, D., Arora, S., Hanin, B. (2025). Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization. ICLR 2025; arXiv 2410.08847. *Read: F*
- Renze, H. (2026). Auditing the Synthetic Memoir: Measuring Scene-Level Confabulation in LLM-Generated Autobiography Against the Documented Record of the Life It Describes. arXiv 2608.23640. *Read: A*
- Romanova, K., Kiselev, I., Platonov, V., et al. (2026). Not Your Diary, Just Your Topic: Grading the Wrong-User Control. arXiv 2611.09609. *Read: A*
- Salemi, A., Zamani, H. (2024). Comparing Retrieval-Augmentation and Parameter-Efficient Fine-Tuning for Privacy-Preserving Personalization of Large Language Models. arXiv 2409.09510. *Read: A*
- Schwarzschild, A., Thakkar, O., Ghalebikesabi, S., Song, C., Monaco, V. (2026). Unmasking the Secret Code: Using Canaries to Show How Masked Context Controls Memorization in SFT. arXiv 2610.20656. *Read: F*
- Sengupta, A., Akhtar, M. S., Chakraborty, T. (2023). Persona-aware Generative Model for Code-mixed Language. arXiv 2309.02915. *Read: A*
- Shang, R., Marshall, D., Cutrell, E., Ford, D. (2026). Mimetic Alignment with ASPECT: Evaluation of AI-inferred Personal Profiles. arXiv 2603.26922. *Read: A*
- Shi, Q., Jimenez, C. E., Dong, S., Seo, B., Yao, C., Kelch, A., Narasimhan, K. (2025). IMPersona: Evaluating Individual Level LM Impersonation. COLM 2025; arXiv 2504.04332. *Read: F*
- Su, R., Liu, Y., Hu, J. (2026). What a One-Hour Interview Does Not Tell an LLM About You: Interviews Elicit Traits, Not Decision Policies. arXiv 2605.29458. *Read: A*
- Sun, F., Zhang, Y., Yu, X., Yan, J. (2026). EP-Mem: Elastic Privacy Memory for Social Relationship-Aware LLM Agents. arXiv 2609.35233. *Read: F*
- Thakur, A., Saparov, A., Ribeiro, B. (2026). DeclineCraft: A RAG Abstention Benchmark for Jointly Measuring Combined Retrieval and Parametric Knowledge. arXiv 2610.28340. *Read: F*
- Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., Chen, H. (2025). Twin-2K-500: A dataset for building digital twins of over 2,000 people based on their answers to over 500 questions. arXiv 2505.17479. *Read: F*
- Voinea, C., Porsdam Mann, S., Savulescu, J., Earp, B. D. (2025). Digital Doppelgängers, Human Relationships, and Practical Identity. *Bioethics*, doi 10.1111/bioe.70026. *Read: A*
- Wang, P., Marshall, D., Karlson, A., El Kawas, G., Brown, A., Cutrell, E., Ford, D. (2026b). It Speaks Like Me, but Can It Speak for Me? Curating Mimetic Agents for Delegated Workplace Communication. arXiv 2612.11555. *Read: A*
- Wang, Y. S., Zhang, C. E., Qiu, L., et al. (2026a). Learning User Simulators with Turing Rewards. arXiv 2606.19336. *Read: F*
- Wang, Z., Tripto, N. I., Park, S., Li, Z., Zhou, J. (2025). Catch Me If You Can? Not Yet: LLMs Still Struggle to Imitate the Implicit Writing Styles of Everyday Authors. EMNLP 2025; arXiv 2509.14543. *Read: A*
- Wellyanto, M. R., Isa, H.-Y., Xue, K., Ravichandran, V., Lu, W., Talton, J. O., Kumar, R. (2026). Who are you? The Personal Imitation Game. arXiv 2611.24888. *Read: F*
- Yang, T., Schonlau, M., Sucholutsky, I. (2026). Selective QA over Conflicting Multi-Source Personal Memory: A Diagnostic Testbed and Method Comparison. arXiv 2605.30087. *Read: F*
- Ye, W., Chen, S., Tian, B., et al. (2026a). Jev Digital Twin: Accurate, Cheap Twins of Individuals for Millions, via Theory of Mind Learned from Choices. arXiv 2612.03130. *Read: F*
- Ye, W., Chen, S., Tian, B., et al. (2026b). Can Your AI Twin Meet People for You? It Can Hold a Conversation. But What Does It Need to Judge Like You? arXiv 2611.28692. *Read: A*
- Zhou, X., Sun, W., Du, W., et al. (2026). OdysSim: Building Foundation Models for Human Behavior Simulation. arXiv 2606.14199. *Read: A*

## Appendix

### A. Replication kit

The private data cannot be released, so the kit holds what is needed to run the pipeline on other data: code, configurations, the evaluation harness and rating page; an invented corpus in WhatsApp's export form and an invented world that runs every freeze-day step from sealing to scoring; the plan, its amendments and the power scripts with their outputs; and [a model card](release/model-card.md), [a datasheet](release/datasheet.md) and [a data statement](release/data-statement.md), written in advance with gaps marked.

Each Owner has one configuration file. An invented second Owner differs from the first in budget, model, relationship classes, limits, notice versions and names, and the test suite passes for either. On its first run as the second Owner 43 tests failed, each with the first Owner's values written in. A test now looks for either Owner's identity in the code. An Owner who writes neither English nor romanised Hindi adds a folder with prompts, search words and word lists. This was tested on invented people only, and no real model has been run in another language. The import knows the street addresses of four countries and stops for others unless the person accepts that addresses stay readable. The steps are in `docs/REPLICATE.md`.

### B. Deviations from the plan

The plan was never filed in a registry. Amendments 1 to 2p are dated changes to the public text, listed in the supplement. Departures from the plan, eleven so far, are in a dated list (`docs/deviations.md`); later ones are added before the affected analysis is unblinded. [PLACEHOLDER: dated deviations, each with reason and effect]

### C. Data and code availability

Public: code, configurations, harness, invented corpus, plan and power scripts. [PLACEHOLDER: release tag] Private, to protect the people in them: the Owner's Records, message authors' text, rater-level responses, frozen items and the study's questions about the Owner's life, whose sha256 are in the addenda. On request, a trusted reviewer can run the harness on the private data under an agreement. We publish aggregates, intervals and the sha256 of the frozen manifest, not hashes of single rows, because short messages can be guessed.
