# Ethics

A data protection impact assessment is drafted and not signed. It is in the Owner's private data repository, because it says where private data is kept and how it is protected; a summary can go with the paper. The procedure that removes one person's messages from the Records is in the same place. No ethics review exists and none is sought (Amendment 2o item 4). Complaints go to the Owner; no second person is named. The rating notice every rater agrees to is drafted (`core/src/splinter/twin/templates/rating_notice.txt`) and has had no ethics review. Written so far: the documents below.

## Who takes part, and for how long

- Only people who are 18 or over. The Owner confirms it for each invitation (`grants create --adult`) and each notice says so.
- The study's last day is `[notice] study_ends` in the Owner's config (31 December 2028 in the synthetic examples). The rating notice states it.
- Somebody who withdraws has their name and sign-in email deleted by hand within 7 days. On the last day every name, sign-in email, background answer and link from a rater code to a person is deleted; the choices are kept without them.

## Documents

- [Re-notice plan](re-notice-plan.md): re-notice every Grantee before the Indian data protection duties start on 13 May 2027.
- [Breach runbook](../runbooks/breach.md): what to do when a vendor reports a breach, and how to tell Grantees and regulators.
- [Withdrawal runbook](../runbooks/withdrawal.md): how the Owner learns of a withdrawal and what is still to be done by hand.
- [Study end runbook](../runbooks/study-end.md): what is deleted on the last day, or on the day the study is stopped early.
