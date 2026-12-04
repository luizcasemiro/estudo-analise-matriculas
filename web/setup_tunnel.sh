#!/usr/bin/env bash
# Requer: cloudflared tunnel login (gera ~/.cloudflared/cert.pem)
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-pdf-extrator}"
HOST="${2:-pdf.luizcasemiro.com.br}"
BIN=.tools/cloudflared

if [ ! -f "$HOME/.cloudflared/cert.pem" ]; then
  echo "falta ~/.cloudflared/cert.pem: rode $BIN tunnel login"
  exit 1
fi

if ! $BIN tunnel list 2>/dev/null | grep -q " $NAME "; then
  $BIN tunnel create "$NAME"
fi
UUID=$($BIN tunnel list 2>/dev/null | awk -v n="$NAME" '$2==n {print $1; exit}')
$BIN tunnel route dns "$NAME" "$HOST" || true

cat > "$HOME/.cloudflared/config.yml" <<YML
tunnel: $UUID
credentials-file: $HOME/.cloudflared/$UUID.json
ingress:
  - hostname: $HOST
    service: http://127.0.0.1:${WEB_PORT:-8000}
  - service: http_status:404
YML

echo "config: ~/.cloudflared/config.yml"
echo "rodar:  $BIN tunnel run $NAME"
