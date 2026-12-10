#!/usr/bin/env bash
set -Eeuo pipefail

IMAGE="${1:?Usage: deploy_ec2.sh ghcr.io/bilal-ahmed-7/mlops-sentiment-api:tag expected-run-id}"
EXPECTED_RUN_ID="${2:?Expected MLflow source run ID is required}"
case "$IMAGE" in
  ghcr.io/bilal-ahmed-7/mlops-sentiment-api:*) ;;
  *) echo "Refusing unexpected image: $IMAGE" >&2; exit 2 ;;
esac
if [[ ! "$EXPECTED_RUN_ID" =~ ^[0-9a-f]{32}$ ]]; then
  echo "Expected MLflow source run ID must be 32 lowercase hexadecimal characters." >&2
  exit 2
fi

if ! command -v docker >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  echo "This instance must have Docker and curl installed." >&2
  exit 2
fi

docker pull "$IMAGE"
docker inspect sentiment-api >/dev/null 2>&1 || {
  echo "Expected existing container 'sentiment-api'; refusing an unreviewed first deployment." >&2
  exit 2
}

BACKUP="sentiment-api-previous-$(date -u +%Y%m%dT%H%M%SZ)"
docker stop sentiment-api
docker rename sentiment-api "$BACKUP"

restore_previous() {
  docker rm -f sentiment-api >/dev/null 2>&1 || true
  docker rename "$BACKUP" sentiment-api
  docker start sentiment-api
}

if ! docker run -d \
  --name sentiment-api \
  --restart unless-stopped \
  -p 8000:8000 \
  "$IMAGE"; then
  restore_previous
  exit 1
fi

for attempt in $(seq 1 30); do
  if curl --fail --silent http://127.0.0.1:8000/health >/dev/null; then
    if ! MODEL_INFO="$(curl --fail --silent http://127.0.0.1:8000/model-info)"; then
      echo "Could not read deployed model metadata; restoring previous container." >&2
      restore_previous
      exit 1
    fi
    if ! printf '%s' "$MODEL_INFO" | python3 -c \
      'import json, sys; raise SystemExit(0 if json.load(sys.stdin).get("metadata", {}).get("source_run_id") == sys.argv[1] else 1)' \
      "$EXPECTED_RUN_ID"; then
      echo "Deployed model source run ID did not match the approved run; restoring previous container." >&2
      printf '%s\n' "$MODEL_INFO" >&2
      restore_previous
      exit 1
    fi
    echo "Deployment healthy. Previous container retained as $BACKUP."
    # Keep the two newest backups (names sort by timestamp) so the disk does not fill over many deployments.
    docker ps -a --filter "name=^sentiment-api-previous-" --format '{{.Names}}' \
      | sort -r | tail -n +3 | xargs -r docker rm -f >/dev/null || true
    docker image prune -f >/dev/null || true
    printf '%s\n' "$MODEL_INFO"
    exit 0
  fi
  sleep 2
done

echo "New container failed its health check; restoring previous container." >&2
docker logs --tail 50 sentiment-api >&2 || true
restore_previous
exit 1
