#!/bin/sh
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p private
chmod 700 private
if [ ! -f .env ]; then
  {
    echo "WEB_PORT=8463"
    echo "POSTGRES_PASSWORD=$(openssl rand -hex 32)"
    echo "APP_PASSWORD=$(openssl rand -hex 32)"
    echo "DOCTOR_USER=bacsi"
    echo "DOCTOR_PASSWORD=$(openssl rand -hex 16)"
    echo "LOCAL_UID=$(id -u)"
    echo "LOCAL_GID=$(id -g)"
  } > .env
fi
chmod 600 .env
if [ ! -f private/site.crt ]; then
  openssl req -x509 -newkey rsa:3072 -sha256 -days 365 -nodes -subj '/CN=localhost' \
    -addext 'subjectAltName=DNS:localhost,IP:127.0.0.1' -keyout private/site.key -out private/site.crt 2>/dev/null
fi
