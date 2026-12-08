#!/usr/bin/env bash
set -Eeuo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: run_ssm_command.sh INSTANCE_ID DOCUMENT_NAME PARAMETERS_JSON" >&2
  exit 2
fi

INSTANCE_ID="$1"
DOCUMENT_NAME="$2"
PARAMETERS_JSON="$3"

COMMAND_ID="$(aws ssm send-command \
  --instance-ids "$INSTANCE_ID" \
  --document-name "$DOCUMENT_NAME" \
  --parameters "$PARAMETERS_JSON" \
  --query 'Command.CommandId' \
  --output text)"

for attempt in $(seq 1 180); do
  STATUS="$(aws ssm get-command-invocation \
    --command-id "$COMMAND_ID" \
    --instance-id "$INSTANCE_ID" \
    --query 'Status' \
    --output text 2>/dev/null || true)"
  case "$STATUS" in
    Success)
      aws ssm get-command-invocation \
        --command-id "$COMMAND_ID" \
        --instance-id "$INSTANCE_ID" \
        --query 'StandardOutputContent' \
        --output text
      exit 0
      ;;
    Failed|Cancelled|TimedOut|DeliveryTimedOut|ExecutionTimedOut|Undeliverable|Terminated)
      aws ssm get-command-invocation \
        --command-id "$COMMAND_ID" \
        --instance-id "$INSTANCE_ID" \
        --query '{Status:Status,StatusDetails:StatusDetails,Stdout:StandardOutputContent,Stderr:StandardErrorContent}' \
        --output json
      exit 1
      ;;
  esac
  sleep 5
done

echo "Timed out waiting for SSM command $COMMAND_ID on $INSTANCE_ID" >&2
exit 1
