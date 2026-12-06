#!/usr/bin/env bash
# 把本机 8000 端口暴露成公网 HTTPS 链接（localhost.run，免注册、纯 SSH，不用装东西）。
# 必须是 HTTPS：浏览器只在安全上下文里允许 getUserMedia 拿麦克风。
# 注意：免费隧道域名是临时的，断线重连会换一个，当前地址见 logs/tunnel_url.txt。
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
PORT="${PORT:-8000}"

while true; do
  ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes -o TCPKeepAlive=yes \
      -R "80:127.0.0.1:${PORT}" nokey@localhost.run 2>&1 |
    while IFS= read -r line; do
      printf '%s\n' "$line" >> logs/tunnel.log
      url=$(printf '%s' "$line" | grep -oE 'https://[a-z0-9-]+\.lhr\.life' | head -1)
      if [[ -n "$url" ]]; then
        printf '%s\n' "$url" > logs/tunnel_url.txt
        printf '[%s] tunnel up: %s\n' "$(date +%H:%M:%S)" "$url"
      fi
    done
  printf '[%s] tunnel dropped, reconnect in 5s\n' "$(date +%H:%M:%S)" | tee -a logs/tunnel.log
  sleep 5
done
