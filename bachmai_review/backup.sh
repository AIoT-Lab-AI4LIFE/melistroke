#!/bin/sh
# A private, restorable local archive. Do not place it in a web/static directory.
set -eu
cd "$(dirname "$0")"
umask 077
name="private/review-$(date -u +%Y%m%dT%H%M%SZ)-$$.dump"
trap 'rm -f "$name.part"' EXIT
docker compose exec -T db pg_dump -U registry_owner -Fc --exclude-table-data=review.sessions registry > "$name.part"
docker compose exec -T db pg_restore --list < "$name.part" >/dev/null
mv "$name.part" "$name"
sha256sum "$name" > "$name.sha256"
printf "%s\n" "$name"

