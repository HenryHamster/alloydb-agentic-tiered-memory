-- Memory service: named memories and a durable queue of conversation turns to retain.
-- A memory name is the Scope user_id of everything stored in it. Clients attach to a memory by
-- naming it; naming one that does not exist creates it. Sharing is two clients naming the same
-- memory.
CREATE TABLE IF NOT EXISTS memories (
    name        text PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    created_by  text
);

-- One row per conversation turn sent by a client. episode_id is unique per memory, so a client
-- re-sending a turn (a retried hook, a resumed transcript) stores nothing twice.
CREATE TABLE IF NOT EXISTS memory_turns (
    id              bigserial PRIMARY KEY,
    memory          text NOT NULL REFERENCES memories(name) ON DELETE CASCADE,
    episode_id      text NOT NULL,
    client          text NOT NULL,
    project         text,
    session_id      text NOT NULL,
    user_text       text NOT NULL,
    assistant_text  text NOT NULL,
    occurred_at     timestamptz NOT NULL,
    status          text NOT NULL DEFAULT 'pending',  -- pending | done | failed
    attempts        int NOT NULL DEFAULT 0,
    next_attempt_at timestamptz NOT NULL DEFAULT now(),  -- backoff after a failure
    error           text,
    queued_at       timestamptz NOT NULL DEFAULT now(),
    done_at         timestamptz,
    facts           int,
    UNIQUE (memory, episode_id)
);
CREATE INDEX IF NOT EXISTS memory_turns_pending ON memory_turns (id) WHERE status = 'pending';
