#!/usr/bin/env bash
# ?????????????? https ? localhost ??????
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -keyout certs/key.pem -out certs/cert.pem -days 365 \
  -subj "/CN=roadmap-demo" -addext "subjectAltName=IP:$(hostname -I | awk '{print $1}'),DNS:localhost" 2>/dev/null
echo "certs/cert.pem + certs/key.pem generated"
