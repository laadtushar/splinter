# Supabase Terms and India's DPDP Act: do they constrain a friends-shared Twin?

*Read 2026-12-18. **Not legal advice.** Tags: [Certain] = read in the primary text; [Likely] = reasoned from it; [Guessing] = open. UK GDPR is in `legal-pii.md`; not repeated.*

## 1. Supabase Terms

**The clause** (supabase.com/terms, §3(e), undated page, read today): "The Services are not primarily directed at personal, family, or household use. Customer represents and warrants that Customer ... accesses and uses the Services for purposes relating to a trade, business, craft, or profession and not as a consumer."

- **Effect on v0.** [Certain] It is a warranty you give by accepting the Terms, not a ban on a data type. [Likely] A research project run to publish a paper and prototype a service is defensible as "profession", but a hobby account for friends is not. Breach risks termination (§12(b), uncurable material breach), not a legal penalty. **Action:** open the account in a business capacity (sole trader or company) and state the purpose.
- **Paid service.** The warranty then fits. [Certain] Customer data duties move to you: §7(b) says Customer ensures its data "complies with this Agreement and any applicable law" and no HIPAA data without a BAA. [Likely] Clients' friends' data makes you a processor (or controller) with Supabase as sub-processor (DPA §2: "Supabase acts as a sub-processor"), so your client contract must flow the terms down.
- **DPA.** [Certain] §7(b): "The Parties agree to comply with the Data Processing Addendum, which is incorporated into this Agreement" (the only carve-out is Turso's free tier). Nothing gates it to Pro; supabase.com/legal/dpa has a request-or-view link. [Guessing] whether a countersigned copy needs a paid plan.
- **DPA content** (supabase.com/legal/customer-resources/data-processing-addendum): Supabase is processor; breach notice "without undue delay, and where feasible, within forty-eight (48) hours"; SCCs and the UK Addendum. "Applicable Data Protection Laws" is non-exhaustive ("including (without limitation)") and names GDPR, Swiss, Turkish and US laws, **not DPDP** [Certain]; DPDP s.8(2) wants a "valid contract" with a processor, which [Likely] the DPA satisfies.
- **Region is not residency.** [Certain] Data Residency FAQ (v1, 6 Oct 2026): database, Auth, Storage and backups stay in the chosen region, but account data, support access, usage logs (stored in EU) and CDN content may leave it; Supabase Pte. Ltd. (Singapore) is the primary processor, Supabase, Inc. (US) gives support. "Mumbai" does not mean "never leaves India".

## 2. DPDP Act 2023 and Rules 2025

**Dates** (G.S.R. 843(E), 13 Nov 2025) [Certain]: on 13 Nov 2025 the Board, definitions and s.1(2); on **13 Nov 2026** (now in force) s.6(9) and s.27(1)(d), i.e. Consent Manager registration; **18 months, about 13 May 2027**: ss.3-5, 6(1)-(8) and (10), 7-17, 27 (except (d)), 28-34, 36, 37. The Rules are G.S.R. 846(E), 13 Nov 2025 (corrected by G.S.R. 892(E), 10 Dec 2025). Rules text below comes from a secondary summary (verhelm.com, 8 Dec 2026), because I could not retrieve the Rules PDF: [Likely] on Rule numbers. A 5 Oct 2026 Removal of Difficulties Order is reported to have corrected wording of ss.9(1) and 10(2)(c)(ii) only [secondary, not in Gazette read]. I found no gazetted shortening.

**So today no DPDP duty binds you** [Certain]; the substantive duties start about five months out.

**Does it apply from May 2027?**
- **Roles.** [Likely] Friends are Data Principals; you are the Data Fiduciary (s.2(i): "determines the purpose and means"); Supabase is a Data Processor.
- **s.3(a)** covers "processing of digital personal data within the territory of India". [Likely] Hosting in Mumbai invites this reading regardless of where you live. **s.3(b)** covers processing abroad "in connection with any activity related to offering of goods or services to Data Principals within the territory of India". [Guessing] whether a free, invitation-only research chat is an "offering"; a paid service to Indian clients [Likely] is.
- **s.3(c)(i)** exempts data "processed by an individual for any personal or domestic purpose". [Likely] This fails once friends' chats feed a paper and a product.
- **s.17(2)(b)** disapplies the whole Act for processing "necessary for research, archiving or statistical purposes if the personal data is not to be used to take any decision specific to a Data Principal and ... in accordance with such standards as may be prescribed" (Rule 16 and Second Schedule). [Likely] It can cover analysing transcripts for the paper. [Guessing] whether a Twin whose replies depend on a friend's Grant counts as a "decision specific to" them. [Likely] It does not cover a commercial service. Do not rely on it alone.
- **Pseudonymised data.** [Likely] The Act has no pseudonymisation concept; s.2(t) says "identifiable by or in relation to such data", so data stays personal while you hold the key.
- **Third parties in group chats** have not consented to being Records. [Certain] s.7's legitimate uses do not include research; only s.17(2)(b) would cover them.

**Notice and consent (s.5, s.6)** [Certain]: a notice must accompany or precede each consent request, stating the data and purpose, how to withdraw (s.6(4)) and use s.13 rights, and how to complain to the Board; it must be offered "in English or any language specified in the Eighth Schedule" (s.5(3)). Consent must be "free, specific, informed, unconditional and unambiguous" with "a clear affirmative action" (s.6(1)), carry contact details (s.6(3)), be as easy to withdraw as to give (s.6(4)), and **you** bear the burden of proving notice and consent (s.6(10)). s.5(2): consent given before commencement needs a fresh compliant notice "as soon as it is reasonably practicable". [Likely] Consents recorded now will need that re-notice.

**Hosted service.** [Certain] s.8: security safeguards (s.8(5), penalty up to ₹250 crore), breach intimation to the Board and each affected person (s.8(6), up to ₹200 crore), erasure on withdrawal or when the purpose ends (s.8(7)), published contact (s.8(9)), grievance redress (s.8(10)). [Likely, Rules] Rule 7: notify without delay, detailed Board report within 72 hours; Rule 14: grievance answered within a published period of at most 90 days; Rule 8(3): keep logs and data at least a year. **Significant Data Fiduciary** (s.10) is a government designation by volume and sensitivity; [Likely] unlikely for a small service, and none was reported designated on 8 Dec 2026. **Children (s.9):** "child" is under 18 (s.2(f)); verifiable parental consent, no "tracking or behavioural monitoring" of children. [Likely] Make the service 18+ with an age gate.

## 3. What v0 must have

1. Business-capacity Supabase account, DPA saved, region chosen knowing it does not pin logs, support access or CDN content.
2. Per-friend consent record that also logs: the notice version shown, its language, the purpose, and withdrawal events.
3. Notice text with the three s.5(1) items and an English-or-Eighth-Schedule language choice.
4. A named contact and a way to complain, in the notice (s.6(3), s.8(9)).
5. Withdrawal that stops processing and erases or excludes that friend's Records, tested, and documented for the Supabase backups.
6. A breach runbook: Supabase's 48h notice in, friends and (from May 2027) the Board out.
7. Exclude non-consenting third parties' text from anything the Twin can quote.
8. A re-notice to every friend before 13 May 2027.

## 4. Before a hosted service

1. Treat DPDP as applying (s.3(a)/(b)): notice, consent, withdrawal, erasure, grievance (≤90 days), contact, breach flow, and a retention schedule.
2. Decide controller or processor per client; pass the Supabase DPA terms down in a client DPA.
3. Age gate 18+; no behavioural monitoring of minors.
4. Re-check the Rules, the Board's guidance and any s.17(3) startup exemption; verify the Rules text against G.S.R. 846(E).
5. Counsel review of s.3(b) and s.17(2)(b).
