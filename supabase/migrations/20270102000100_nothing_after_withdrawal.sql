-- Nothing of a Grantee is written once they have withdrawn (laadtushar/splinter#272).
--
-- The row policies and `access.withdraw_grant` each look at the database as it was when their statement began. A turn that
-- was being stored while its Grantee withdrew could pass the policy before the withdrawal and land after the erasure, so its
-- text stayed in the database. The same held for what the Owner writes about that Grantee's turn (a second candidate, a
-- rewrite, a pick), for a thumb, and for an "I agree" that would then stand after the `withdrawn` record.
--
-- The rule is now checked when the row is written, for every caller: the trigger takes a share lock on the Grant, so it waits
-- for a withdrawal that is running (which holds that row `for update`), and then refuses when the Grant has an erasure
-- tombstone. In the other order the withdrawal waits for the row and erases it. Refused with 42501, as a row policy refuses.
--
-- `twin.failed_turn` is left out on purpose: it holds counts and costs, never text, and the money was spent.
create function access.refuse_after_withdrawal() returns trigger
language plpgsql security definer set search_path = '' as $$
declare
  g uuid;
begin
  if tg_table_name in ('candidate', 'feedback_event') then
    select t.grant_id into g from twin.twin_turn t where t.id = new.twin_turn_id and t.owner_id = new.owner_id;
  else
    g := new.grant_id;
  end if;
  if g is not null then
    perform 1 from access.grant where id = g for key share;
    if exists (select 1 from access.erasure_tombstone e where e.grant_id = g) then  -- a new statement, so it sees what just committed
      raise exception 'this Grant was withdrawn: nothing more is written for it' using errcode = '42501';
    end if;
  end if;
  return new;
end $$;
revoke execute on function access.refuse_after_withdrawal() from public;

create trigger refuse_after_withdrawal before insert or update on twin.conversation
  for each row execute function access.refuse_after_withdrawal();
create trigger refuse_after_withdrawal before insert or update on twin.twin_turn
  for each row execute function access.refuse_after_withdrawal();
create trigger refuse_after_withdrawal before insert or update on twin.candidate
  for each row execute function access.refuse_after_withdrawal();
create trigger refuse_after_withdrawal before insert or update on twin.feedback_event
  for each row execute function access.refuse_after_withdrawal();
create trigger refuse_after_withdrawal before insert on twin.rating_rater
  for each row execute function access.refuse_after_withdrawal();
create trigger refuse_after_withdrawal before insert on access.consent_record
  for each row when (new.event = 'agreed') execute function access.refuse_after_withdrawal();
