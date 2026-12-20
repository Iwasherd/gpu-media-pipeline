-- Idempotency key of the claim that leased the task. A worker retries a claim
-- whose response was lost with the same key and gets the same lease back
-- instead of leasing (and wasting an attempt on) another task.
ALTER TABLE tasks ADD COLUMN claim_key TEXT;
