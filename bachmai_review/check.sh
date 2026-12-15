#!/bin/sh
# Do not run destructive restore or write tests on the working project.
set -eu
cd "$(dirname "$0")"
umask 077
export WEB_PORT=18463
project="bachmai-review-check-$(openssl rand -hex 5)"
qa_compose() { docker compose -p "$project" "$@"; }
if [ "$#" -eq 1 ]; then
  snapshot=$1
else
  snapshot=$(./backup.sh)
fi
sha256sum -c "$snapshot.sha256"
qa_compose up -d --wait db
trap 'qa_compose down -v' EXIT
qa_compose exec -T db psql -v ON_ERROR_STOP=1 -U registry_owner registry -c 'create role registry_web login'
qa_compose exec -T db pg_restore -U registry_owner -d registry --clean --if-exists --no-owner --exit-on-error < "$snapshot"
qa_compose run --rm ops init
qa_compose exec -T db psql -v ON_ERROR_STOP=1 -U registry_owner registry -c 'create table public.qa_only(id integer)'
qa_compose run --rm -e QA_ISOLATED=yes --entrypoint python ops -m pytest -q -p no:cacheprovider /checks/review_integration.py --tb=short
qa_compose build web
qa_compose up -d --wait
node web/check.mjs

