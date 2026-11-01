-- Review is frozen with publication intent so transport retries cannot change approved results.
ALTER TABLE publications ADD COLUMN review_json jsonb;
