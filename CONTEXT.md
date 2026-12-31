# Splinter

Splinter is a service that builds a conversational stand-in of one real person from their own data, answering as that person would at a given date, and lets that person share scoped access to it with others.

## Language

### People

**Owner**:
The real person a Twin is built from and who controls it.
_Avoid_: User (ambiguous: grantees use it too), subject, account

**Twin**:
The stand-in of one Owner: what grantees talk to, and what speaks in the Owner's voice.
_Avoid_: Persona (reserved for nothing; too overloaded), clone, model, avatar, bot

**Grantee**:
A person the Owner has given access to talk to their Twin.
_Avoid_: Viewer, guest, user

**Counterpart**:
A person who appears in the Owner's data because the Owner interacted with them.
_Avoid_: Contact, entity, third party (as a noun)

**Tester**:
A Counterpart who knows the Twin exists and whom the Owner allows to receive the Twin's Actions before it is released; independent of any Grant.
_Avoid_: Beta user, test group member, Grantee (a Tester need not hold a Grant)

### Data

**Record**:
One dated item of the Owner's data from a Source, such as a message, email or post; once stored, Counterparts in it appear only as Pseudonyms.
_Avoid_: Document, memory, entry

**Fact**:
A statement about the Owner's life drawn from Records, known from the date of the Record that taught it and, if later contradicted, superseded from the date of the Record that changed it; never deleted.
_Avoid_: Memory, belief, knowledge

**Source**:
One export or connection the Owner's Records come from, such as an Instagram export.
_Avoid_: Import, dataset, integration

**Event date**:
When the thing a Record describes happened, as opposed to when it was exported or ingested.
_Avoid_: Timestamp, created date

**Pseudonym**:
The stable label that replaces a Counterpart's identity everywhere the Twin can see it.
_Avoid_: Alias, anonymised name

**Consent status**:
What a Counterpart has agreed to: none, context-only, or full.
_Avoid_: Permission, opt-in

**Vault**:
The Owner-only part of their data (secrets, health, vices). Its content is never shown to a Grantee and never trained on; patterns the Self-model learns from it may shape how the Twin behaves under a Grant without revealing what they rest on.
_Avoid_: Private memory, secrets store

**Language pack**:
The folder that holds one Owner's language: the prompts, the lines a Grantee reads and the word lists that replace the shipped English and romanised Hindi ones.
_Avoid_: Locale, translation, prompt set

### Self-model

**Self-model**:
The Owner's explicit, editable description of who they are, where every claim links to the Records that support it.
_Avoid_: Profile, persona, personality

**Signature**:
An if-then pattern in the Self-model: in this kind of situation, the Owner tends to respond this way.
_Avoid_: Trait, behaviour, rule

**Relationship profile**:
What the Twin may know about one Counterpart: role, closeness, dynamics and how the Owner behaves around them, without their words.
_Avoid_: Contact card, person profile

**Decision**:
A real choice the Owner made, recorded with its context, options, choice, reasons and outcome.
_Avoid_: Choice, event, Action (an Action is the Twin's, a Decision is the Owner's)

**Action**:
Something the Twin did on its own as the Owner towards a Tester, such as sending a reply or accepting an invitation; when the Owner overrides one, the Owner's choice becomes a Decision.
_Avoid_: Task, decision, automation

**Decision model**:
A model trained on the Owner's Decisions that predicts which option the Owner would choose in a new situation, with a probability; it records which Decisions and Counterparts it was trained with.
_Avoid_: Decision engine, predictor, brain

**Factual claim**:
A statement in a Twin reply about events, dates, places, work, study, money, health, possessions or another person; it may be made only with the Records that ground it cited, and is otherwise replaced by an in-character dodge. Tastes are grounded when Records show them; opinions, banter and style are not Factual claims.
_Avoid_: Fact (the Record-derived layer), assertion, statement

**Commitment**:
An agreement, promise or plan a reply would make on the Owner's behalf; a Twin conversation never makes one and defers it to the Owner.
_Avoid_: Promise, booking, Action (an Action is carried out, a Commitment only spoken)

**As-of date**:
The date a Twin answers from; only evidence with an Event date before it may be used.
_Avoid_: Snapshot, version, point in time

**Voice model**:
A trained style layer for one Twin, recording which Counterparts' Records it was trained with so a consent withdrawal marks it stale.
_Avoid_: Fine-tune, adapter, model, clone

### Access

**Facet**:
A named slice of what a Twin may draw on when answering, such as work or friends.
_Avoid_: Scope, partition, persona, role

**Grant**:
The Owner's permission for one Grantee to talk to their Twin through a set of Facets until it expires or is revoked; a Grantee may hold several Grants, each a separate conversation context that never draws on another's Facets.
_Avoid_: Share, access, invite, permission

**Rating-only Grant**:
A Grant of kind `stranger`: for a rater who does not know the Owner (preregistration H8). It names no Facet and allows the blind rating and withdrawal, nothing else.
_Avoid_: Stranger account, guest

**Role template**:
A preset set of Facets the Owner can apply when creating a Grant, such as office or friend.
_Avoid_: Role (alone), preset, persona

**Transcript**:
The full record of one conversation with a Twin, whether by the Owner or by a Grantee under one Grant; always readable by the Owner, and once its Grant is revoked, the Grantee can no longer read it.
_Avoid_: Chat log, session, history
