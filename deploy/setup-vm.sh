#!/usr/bin/env bash
# One-time setup for a fresh Ubuntu 22.04/24.04 VM (Oracle Cloud free tier, Hetzner, ...).
#   curl -fsSL https://raw.githubusercontent.com/zahrafatima9432/secure-rag-llmops/main/deploy/setup-vm.sh | bash
# Then: cd ~/secure-rag && cp .env.example .env && nano .env   (set DOMAIN, secrets)
set -euo pipefail

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
  echo ">> docker installed. Log out and back in (or run 'newgrp docker') before using it."
fi

[ -d ~/secure-rag ] || git clone https://github.com/zahrafatima9432/secure-rag-llmops.git ~/secure-rag

# Ubuntu images on Oracle Cloud ship iptables rules that drop 80/443 even when the
# VCN security list allows them. Open them (no-op elsewhere).
if sudo iptables -L INPUT -n 2>/dev/null | grep -q "REJECT"; then
  sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
  sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
  sudo netfilter-persistent save 2>/dev/null || true
fi

cat <<'MSG'

Next:
  cd ~/secure-rag
  cp .env.example .env && nano .env      # JWT_SECRET, GROQ_API_KEY, passwords, DOMAIN=<ip-with-dashes>.sslip.io
  docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
  docker compose logs -f api             # wait for "startup complete"

If the GHCR package is private, either make it public (GitHub > Packages > secure-rag >
Package settings) or run:  echo <PAT with read:packages> | docker login ghcr.io -u zahrafatima9432 --password-stdin
MSG
