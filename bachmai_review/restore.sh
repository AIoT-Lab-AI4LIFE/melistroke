#!/bin/sh
# Restore this study snapshot on a fresh host. All application tools run in Docker.
set -eu
umask 077

fail() { printf 'Lỗi: %s\n' "$*" >&2; exit 1; }
[ "$#" -le 1 ] || fail "Cách dùng: sh restore.sh [/đường/dẫn/bachmai_review.dump]"
archive=${1:-}
case "$archive" in
  "") ;;
  /*) ;;
  *) archive="$PWD/$archive" ;;
esac
cd "$(dirname "$0")"
archive=${archive:-"$PWD/private/bachmai_review.dump"}
[ -f "$archive" ] && [ -r "$archive" ] && [ ! -L "$archive" ] || fail "Không đọc được tệp thường $archive"
[ -f compose.yaml ] && [ -f setup.sh ] || fail "Đặt restore.sh trong thư mục bachmai_review của dự án."
docker compose version >/dev/null || fail "Cần Docker và Docker Compose v2."
docker info >/dev/null || fail "Không kết nối được Docker daemon."

# This archive was sanitized on an isolated server. Never run SQL from a different file.
expected=2e41e961532375faac400acdf12095fd5a5497be7e9ec10b456430c9c5e42bee
echo '[1/6] Kiểm tra SHA-256 của bản chuyển...'
checksum=$(docker run --rm -i --network none --entrypoint sha256sum postgres:17-alpine < "$archive")
[ "${checksum%% *}" = "$expected" ] || fail "Sai checksum. Kiểm tra lại bản sao bachmai_review.dump."

echo '[2/6] Chuẩn bị .env và chứng chỉ localhost...'
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD,target=/review" --workdir /review \
  --entrypoint /bin/sh nginx:latest ./setup.sh

# The ops service normally mounts the raw data and the report directories.
# Remove these mounts for a code-only checkout, including during initialization.
ops_compose() {
  docker compose -f compose.yaml -f - "$@" <<'YAML'
services:
  ops:
    volumes: !reset []
YAML
}
ops_compose config --quiet || fail "Cần Docker Compose v2 hỗ trợ !reset (đã thử với 2.28.1)."
docker compose up -d --no-recreate --wait db
query() {
  docker compose exec -T db psql -X -U registry_owner -d registry -v ON_ERROR_STOP=1 -Atqc "$1"
}
# Exclude PostgreSQL's system schemas and the built-in public schema.
empty=$(query "SELECT NOT EXISTS (
  SELECT FROM pg_namespace WHERE nspname NOT IN ('public','information_schema')
    AND nspname !~ '^pg_'
) AND NOT EXISTS (
  SELECT FROM pg_class WHERE relnamespace='public'::regnamespace
) AND NOT EXISTS (
  SELECT FROM pg_proc WHERE pronamespace='public'::regnamespace
)")
[ "$empty" = t ] || fail "Database registry đã có dữ liệu hoặc schema. Dừng để tránh ghi đè."

echo '[3/6] Build API và web trong Docker...'
docker compose build api web
# Fail before writing clinical data if the destination account or API image is unusable.
ops_compose run --rm --no-deps -T --entrypoint python ops -c '
import os
from admin import account, init
if os.environ["DOCTOR_USER"] != "bacsi" or len(os.environ["DOCTOR_PASSWORD"]) < 14:
    raise SystemExit("Cần DOCTOR_USER=bacsi và DOCTOR_PASSWORD đủ 14 ký tự trên máy đích.")
'
echo '[4/6] Nạp dữ liệu vào PostgreSQL 17 trong một giao dịch...'
docker compose exec -T db pg_restore --username=registry_owner --dbname=registry \
  --single-transaction --exit-on-error --no-owner --no-privileges < "$archive"

echo '[5/6] Đối chiếu dữ liệu, phân quyền và đặt mật khẩu bác sĩ cho máy mới...'
counts=$(query "SELECT
  (SELECT count(*) FROM clinical.patients),
  (SELECT count(*) FROM clinical.active_visits),
  (SELECT count(*) FROM source.files),
  (SELECT count(*) FROM source.source_records),
  (SELECT count(*) FROM clinical.records),
  (SELECT count(*) FROM extraction.proposal_evidence),
  (SELECT count(*) FROM review.assignments),
  (SELECT count(*) FROM review.decisions),
  (SELECT count(*) FROM review.sessions)")
[ "$counts" = '7023|12013|14787|15684|475599|146771|1|0|0' ] || fail "Số liệu chưa khớp. Chưa khởi động web."
# This Python interpreter belongs to the API image, not the host.
ops_compose run --rm --no-deps -T --entrypoint python ops -c '
import os
from admin import account, engine, init, one
init()
with engine.begin() as conn:
    row = one(conn, "SELECT display, secret FROM review.users WHERE username=:u FOR UPDATE", u="bacsi")
    if not row or row["secret"] != "RESET_ON_RESTORE":
        raise SystemExit("Tài khoản không đúng trạng thái khôi phục.")
    account(conn, "bacsi", os.environ["DOCTOR_PASSWORD"], row["display"], reset=True)
'
docker compose exec -T db vacuumdb -U registry_owner -d registry --analyze-only --quiet
echo '[6/6] Khởi động và kiểm tra web...'
docker compose up -d --wait api web
docker compose exec -T web curl --fail --silent --show-error \
  --cacert /etc/nginx/site.crt https://127.0.0.1/api/v1/health
printf '\nĐã khôi phục 7.023 bệnh nhân, 12.013 lượt. Tài khoản bacsi, mật khẩu DOCTOR_PASSWORD trong .env của máy này.\n'
docker compose port web 443
