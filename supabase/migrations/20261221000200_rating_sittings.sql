-- Four rating sittings and the posts test (preregistration Amendment 2d).
--  * A rater's trials are split over up to four sittings (a Grantee four, a stranger two), so `session` runs 1 to 4.
--  * H1t's topic trials ask which text the Owner wrote: the question 'writing'.
-- Nothing else changes: the same rows, the same policies, and `twin.record_rating` still takes them in `seq` order.

alter table twin.rating_item drop constraint rating_item_session_check;
alter table twin.rating_item add constraint rating_item_session_check check (session between 1 and 4);
alter table twin.rating_item drop constraint rating_item_question_check;
alter table twin.rating_item add constraint rating_item_question_check check (question in ('real', 'style', 'writing'));
