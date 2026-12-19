-- A Commitment replaced by the per-Owner deferral line is its own guard outcome (spec §6 step 8),
-- not a dodge: the dodge rate and the deferral rate are reported separately.
alter table twin.twin_turn drop constraint twin_turn_guard_outcome_check;
alter table twin.twin_turn add constraint twin_turn_guard_outcome_check
  check (guard_outcome in ('ok', 'regenerated', 'dodged', 'deferred', 'refused', 'paused'));
