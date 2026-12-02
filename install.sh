#!/usr/bin/env bash
# Install and start the whole platform with one command (Linux and macOS). Safe to run again: it then updates
# and restarts. Run from the repository folder:
#
#   ./install.sh            (or: bash install.sh)
#   ./install.sh --gpu      NVIDIA GPU for Ollama and the reranker (needs the NVIDIA Container Toolkit)
#   ./install.sh --no-browser
#
# 1. checks Docker  2. makes .env with random passwords if there is none (never overwritten)  3. with --gpu,
# switches on docker-compose.gpu.yml in .env  4. docker compose up -d --build  5. waits until the console, the
# chat page and the local models are ready. Passwords are never printed. The first start downloads about 14 GB.
set -u
cd "$(dirname "$0")"

GPU=0; OPEN=1; TIMEOUT_MINUTES=60
for arg in "$@"; do
  case "$arg" in
    --gpu) GPU=1 ;;
    --no-browser) OPEN=0 ;;
    --timeout=*) TIMEOUT_MINUTES="${arg#*=}" ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)"; exit 1 ;;
  esac
done

step() { printf '\033[36m==> %s\033[0m\n' "$1"; }
fail() { printf '\033[31mERROR: %s\033[0m\n' "$1"; exit 1; }
env_value() { local v; v="$(grep -E "^$1=" .env | tail -n1 | cut -d= -f2-)"; echo "${v:-$2}"; }
url_ok() { local code; code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$1")"; [ "$code" != "000" ] && [ "$code" -lt 500 ]; }

# ---------------------------------------------------------------- 1. Docker
step "Checking Docker"
command -v docker >/dev/null || fail "Docker is not installed. Install Docker Engine (Linux) or Docker Desktop (macOS), then run this again."
docker info >/dev/null 2>&1 || fail "Docker is not running (or you may need sudo / the docker group). Start it, then run this again."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is missing. Install the compose plugin, then run this again."
command -v curl >/dev/null || fail "curl is needed to check that the services are up. Install it, then run this again."

# ---------------------------------------------------------------- 2. .env
if [ -f .env ]; then
  step ".env found; keeping it"
else
  step "Making .env with random passwords"
  docker run --rm -v "${PWD}:/work" -w /work --user "$(id -u):$(id -g)" python:3.12-alpine python scripts/make_env.py \
    || fail "Could not make .env (see above)."
fi

# ---------------------------------------------------------------- 3. GPU
if grep -qE '^COMPOSE_FILE=.*docker-compose\.gpu\.yml' .env; then GPU_ON=1; else GPU_ON=0; fi
if [ "$GPU" = 1 ] && [ "$GPU_ON" = 0 ]; then
  step "Switching on the GPU in .env"
  grep -vE '^#?[[:space:]]*COMPOSE_(FILE|PATH_SEPARATOR)=' .env > .env.tmp
  printf 'COMPOSE_PATH_SEPARATOR=:\nCOMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml\n' >> .env.tmp
  mv .env.tmp .env
  GPU_ON=1
elif [ "$GPU_ON" = 0 ] && command -v nvidia-smi >/dev/null; then
  printf '\033[33m    An NVIDIA GPU was found. Run again with --gpu to use it (local answers many times faster).\033[0m\n'
fi
[ "$GPU_ON" = 1 ] && echo "    Mode: GPU" || echo "    Mode: CPU"

# ---------------------------------------------------------------- 4. Build and start
step "Building and starting the services (the first time downloads about 14 GB)"
docker compose up -d --build \
  || fail "Starting failed. See 'docker compose ps' and 'docker compose logs <service>' (for example migrate)."

# ---------------------------------------------------------------- 5. Wait until ready
ADMIN_PORT="$(env_value ADMIN_PORT 5510)"; API_PORT="$(env_value API_PORT 5530)"; ADMIN_USER="$(env_value ADMIN_USER admin)"
# Where each port listens (change 0056): 127.0.0.1 or 0.0.0.0 are reached as localhost, one other address as itself
reach() { case "$1" in ""|0.0.0.0|::|127.0.0.1|localhost|::1) echo localhost ;; *:*) echo "[$1]" ;; *) echo "$1" ;; esac; }
CONSOLE="http://$(reach "$(env_value CONSOLE_BIND_ADDRESS 127.0.0.1)"):$ADMIN_PORT"
API="http://$(reach "$(env_value API_BIND_ADDRESS 127.0.0.1)"):$API_PORT"
PUBLIC="$(env_value PUBLIC_API_URL "")"; PUBLIC="${PUBLIC%/}"; [ -n "$PUBLIC" ] || PUBLIC="$API"
CHAT="$PUBLIC/chat"
DEADLINE=$(( $(date +%s) + TIMEOUT_MINUTES * 60 ))

step "Waiting for the console and the chat page"
until url_ok "$CONSOLE/health" && url_ok "$API/health"; do
  [ "$(date +%s)" -gt "$DEADLINE" ] && fail "Not ready after $TIMEOUT_MINUTES minutes. See 'docker compose ps' and 'docker compose logs'."
  sleep 5
done

step "Waiting for the local models (first start: several GB, can take a while)"
SHOWN=""
while :; do
  LOG="$(docker compose logs --no-color worker 2>/dev/null)"
  echo "$LOG" | grep -qE 'worker [^ ]+ started' && break
  NOW="$(echo "$LOG" | grep -oE 'pulling Ollama model [^ ]+' | tail -n1 | awk '{print $4}')"
  if [ -n "$NOW" ] && [ "$NOW" != "$SHOWN" ]; then echo "    Downloading $NOW..."; SHOWN="$NOW"; fi
  [ "$(date +%s)" -gt "$DEADLINE" ] && fail "Models not ready after $TIMEOUT_MINUTES minutes. Follow with 'docker compose logs -f worker'; run this again to keep waiting."
  sleep 10
done

echo
printf '\033[32mReady.\033[0m\n'
echo "  Console:  $CONSOLE   (sign in as '$ADMIN_USER'; the password is ADMIN_PASSWORD in .env)"
echo "  Chat:     $CHAT"
echo "  API docs: $PUBLIC/docs"
echo '  Next: on the dashboard, click "Add the sample knowledge base", then ask questions in the chat.'
if [ "$OPEN" = 1 ]; then
  if command -v xdg-open >/dev/null; then xdg-open "$CONSOLE" >/dev/null 2>&1 || true
  elif command -v open >/dev/null; then open "$CONSOLE" || true; fi
fi
