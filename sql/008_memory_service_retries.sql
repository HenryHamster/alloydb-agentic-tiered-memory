-- Memory service, review fixes.
-- 1. Transient retain errors (outages, quota) are counted apart from permanent ones, so an
--    outage does not use up a turn's attempts.
ALTER TABLE memory_turns ADD COLUMN IF NOT EXISTS retries int NOT NULL DEFAULT 0;

-- 2. The service stores each client session as its own Retain session but recalls across
--    sessions, so facts and observations tagged session-visible could never be recalled. New
--    ones are widened to the memory (project) at extraction; widen the ones already stored.
--    In this database the project of every row is the memory name.
UPDATE memory_facts SET visibility = 'project'
 WHERE visibility = 'session' AND project_id IS NOT NULL;
UPDATE observations SET visibility = 'project'
 WHERE visibility = 'session' AND project_id IS NOT NULL;
UPDATE macro_memories SET visibility = 'project'
 WHERE visibility = 'session' AND project_id IS NOT NULL;
