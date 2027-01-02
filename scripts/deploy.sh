#!/usr/bin/env bash
# Deploy the RAG stack on this host: fetch secrets, check out one commit,
# run the images CI published for that same commit, and wait until ready.
#
#   scripts/deploy.sh                    deploy the latest commit on main
#   scripts/deploy.sh <commit>           deploy (or roll back to) a specific commit
#   scripts/deploy.sh --boot             restart what is already on this host
#                                        (used by systemd; no GitHub, no pulls)
#   SMOKE=1 scripts/deploy.sh [commit]   also ask one question end to end
#
# Host settings (not secrets) can live in /etc/rag-llmops.env, read here so
# that manual runs and systemd behave the same:
#   PROFILE      cpu (llama.cpp, default) or gpu (vLLM)
#   SECRETS      ssm (AWS Parameter Store, default) or gcp (Secret Manager)
#   LLM_MODEL    model served by vLLM, e.g. Qwen/Qwen3-4B-Instruct-2507
#   LLM_MAX_LEN  vLLM context length (default 8192)
#   LLM_DTYPE    vLLM weight type (default half: works on every GPU, T4 included)
#   WHOLE_ARTICLE  send whole articles to the model (default: true on gpu,
#                false on cpu, where long prompts are slow)
#
# On deploy, the index is checked against the configuration and rebuilt when
# it is missing or outdated (from data/ai_act.pdf, which is in the repository).
#   AWS_REGION   region of the SSM parameters (default eu-north-1)
set -euo pipefail

# Everything runs inside main, so bash reads the whole script before running
# it: checking out another commit replaces this file while it runs.
main() {
  if [ -f /etc/rag-llmops.env ]; then
    set -a
    # shellcheck disable=SC1091
    . /etc/rag-llmops.env
    set +a
  fi

  PROFILE="${PROFILE:-cpu}"
  SECRETS="${SECRETS:-ssm}"

  # Whole articles make prompts 2-3x longer: right for a GPU, slow on CPU.
  if [ "$PROFILE" = "cpu" ]; then
    WHOLE_ARTICLE="${WHOLE_ARTICLE:-false}"
  fi
  export WHOLE_ARTICLE="${WHOLE_ARTICLE:-}"
  REGION="${AWS_REGION:-eu-north-1}"
  SMOKE="${SMOKE:-0}"

  MODE="deploy"
  TARGET="${1:-origin/main}"
  if [ "${1:-}" = "--boot" ]; then
    MODE="boot"
  fi

  cd "$(dirname "$0")/.."

  show_logs_and_fail() {
    echo "$1" >&2
    docker compose --profile "$PROFILE" logs app --tail 40 >&2
    exit 1
  }

  # Secrets live in the cloud's secret store; the machine's identity can read
  # them, so nothing secret is written to disk.
  #   ssm: SSM Parameter Store, /rag-llmops/langfuse/<name>, read by the instance role
  #   gcp: Secret Manager, rag-llmops-langfuse-<name>, read by the VM service account
  get_param() {
    case "$SECRETS" in
      ssm)
        aws ssm get-parameter --region "$REGION" --name "/rag-llmops/langfuse/$1" \
          --with-decryption --query Parameter.Value --output text
        ;;
      gcp)
        gcloud secrets versions access latest --secret "rag-llmops-langfuse-$1" --quiet
        ;;
      *)
        echo "Unknown SECRETS=$SECRETS (use ssm or gcp)." >&2
        exit 1
        ;;
    esac
  }
  # Assigned before export: "export X=$(cmd)" would hide a failed read.
  LANGFUSE_PUBLIC_KEY="$(get_param public_key)"
  LANGFUSE_SECRET_KEY="$(get_param secret_key)"
  LANGFUSE_BASE_URL="$(get_param base_url)"
  export LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_BASE_URL

  # Files (compose.yaml, configs) and images always come from the same commit.
  if [ "$MODE" = "deploy" ]; then
    previous="$(git rev-parse HEAD)"
    git fetch --quiet origin main
    git checkout --quiet --detach "$TARGET"
    export APP_TAG="$(git rev-parse HEAD)"

    if ! docker compose --profile "$PROFILE" pull; then
      # Keep the host on the commit that is still running.
      git checkout --quiet --detach "$previous"
      echo "No images for commit $APP_TAG in the registry. Has CI finished?" >&2
      exit 1
    fi
  else
    export APP_TAG="$(git rev-parse HEAD)"
  fi

  echo "Starting commit $APP_TAG ($MODE)."

  # The index must match the configuration: build it on a new host, rebuild
  # it when a setting needs vectors it lacks (e.g. BM25 sparse vectors).
  # The API cannot start without it, so this runs before the API starts.
  # Only on deploy: on boot nothing changed since the last deploy.
  if [ "$MODE" = "deploy" ]; then
    docker compose --profile "$PROFILE" up -d --no-build --wait qdrant tei \
      || show_logs_and_fail "Qdrant or TEI did not start."

    state="$(docker compose --profile "$PROFILE" run --rm --no-deps -T app \
      python -m rag_llmops.index_check 2>/dev/null | tail -n 1)" || state="unknown"
    echo "Index: $state"

    case "$state" in
      ok) ;;
      missing|outdated)
        if [ ! -f data/ai_act.pdf ]; then
          show_logs_and_fail "Index is $state and data/ai_act.pdf is not on this host."
        fi
        # A running API keeps the old collection's layout: stop it first.
        docker compose --profile "$PROFILE" stop app ui
        echo "Building the index with the images of commit $APP_TAG..."
        docker compose --profile "$PROFILE" run --rm ingestion \
          || show_logs_and_fail "Ingestion failed."
        ;;
      *)
        show_logs_and_fail "Could not check the index (got: '$state')."
        ;;
    esac
  fi

  docker compose --profile "$PROFILE" up -d --no-build \
    || show_logs_and_fail "The containers did not start."

  # Readiness: the index is available and matches the configuration.
  echo "Waiting for the API to be ready..."
  ready=false
  for _ in $(seq 1 60); do
    if curl -fsS http://localhost:8080/ready >/dev/null 2>&1; then
      ready=true
      break
    fi
    sleep 5
  done
  "$ready" || show_logs_and_fail "Not ready after 5 minutes."
  echo "Ready."

  # Optional smoke test: one real question through embedding, retrieval and
  # generation. Off by default to keep boot fast; run with SMOKE=1 after changes.
  if [ "$SMOKE" = "1" ]; then
    echo "Smoke test: asking one question..."
    response="$(curl -fsS --max-time 180 -X POST http://localhost:8080/query \
      -H "Content-Type: application/json" \
      -d '{"question": "What is the purpose of this Regulation?"}')" \
      || show_logs_and_fail "Smoke test failed: the API did not answer."

    # The Python code starts at column 0: indentation would be a syntax error.
    python3 -c '
import json, sys
body = json.load(sys.stdin)
assert body["answer"].strip(), "empty answer"
assert body["sources"], "no sources"
' <<<"$response" || show_logs_and_fail "Smoke test failed: empty answer or no sources."
    echo "Smoke test passed."
  fi
}

main "$@"
exit