#!/bin/sh
set -eu
cd "$(dirname "$0")"
./setup.sh
docker compose build api web
docker compose up -d --wait db
docker compose run --rm ops init
docker compose run --rm ops import
docker compose up -d --wait
docker compose run --rm ops stats
docker compose ps

